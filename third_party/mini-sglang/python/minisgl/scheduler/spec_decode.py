"""Speculative verification with temporary pages and explicit page ownership."""

from __future__ import annotations

from copy import copy
from itertools import zip_longest
import json

import torch
import torch.distributed as dist

from minisgl.attention.fi import FIMetadata, FlashInferBackend
from minisgl.core import Batch
from minisgl.distributed import get_tp_info
from minisgl.env import ENV
from minisgl.message import DetokenizeMsg
from minisgl.models.qwen2 import Qwen2ForCausalLM
from spec_engine.draft import DraftHead
from spec_engine.tree import Node, accept_path, grow_trees


def ancestor_mask(prefix, nodes):
    mask = torch.zeros((len(nodes), prefix + len(nodes)), dtype=torch.bool)
    mask[:, :prefix] = True
    for row, _ in enumerate(nodes):
        ancestor = row
        while ancestor >= 0:
            mask[row, prefix + ancestor] = True
            ancestor = nodes[ancestor].parent
    return mask.flatten()


def page_partition(pages, kept):
    retain = torch.zeros(len(pages), dtype=torch.bool, device=pages.device)
    keys = torch.tensor(kept, dtype=torch.long, device=pages.device)
    retain[keys] = True
    return pages[keys], pages[~retain]


class SingleRequestVerifyGraph:
    def __init__(self, decoder, batch):
        from flashinfer import BatchPrefillWithPagedKVCacheWrapper

        self.decoder = decoder
        self.batch = copy(batch)
        self.batch.input_ids = batch.input_ids.clone()
        self.batch.positions = batch.positions.clone()
        self.batch.out_loc = batch.out_loc.clone()
        device = decoder.device
        max_pages = decoder.engine.max_seq_len + batch.input_ids.numel()
        mask_bytes = (max_pages * batch.input_ids.numel() + 7) // 8
        self.wrapper = None
        if batch.attn_metadata.tree_bits is not None:
            metadata = copy(batch.attn_metadata)
            metadata.indices = torch.empty(max_pages, dtype=torch.int32, device=device)
            metadata.cu_seqlens_q_gpu = metadata.cu_seqlens_q_gpu.clone()
            metadata.tree_kptr = metadata.tree_kptr.clone()
            metadata.tree_bits = metadata.tree_bits.clone()
            self.batch.attn_metadata = metadata
        else:
            self.wrapper = BatchPrefillWithPagedKVCacheWrapper(
                decoder.backend.float_workspace_buffer, kv_layout="NHD", backend="fa2",
                use_cuda_graph=True,
                qo_indptr_buf=torch.empty(2, dtype=torch.int32, device=device),
                paged_kv_indptr_buf=torch.empty(2, dtype=torch.int32, device=device),
                paged_kv_indices_buf=torch.empty(max_pages, dtype=torch.int32, device=device),
                paged_kv_last_page_len_buf=torch.empty(1, dtype=torch.int32, device=device),
                custom_mask_buf=torch.empty(mask_bytes, dtype=torch.uint8, device=device),
                mask_indptr_buf=torch.empty(2, dtype=torch.int32, device=device),
            )
        self._replan(batch)
        with decoder.engine.ctx.forward_batch(self.batch):
            decoder.engine.model.forward()
        decoder.engine.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=decoder.engine.stream):
            with decoder.engine.ctx.forward_batch(self.batch):
                self.logits = decoder.engine.model.forward()
        self.graph.replay()

    def _replan(self, batch):
        metadata = batch.attn_metadata
        if self.wrapper is None:
            stable = self.batch.attn_metadata
            stable.indices[:len(metadata.indices)].copy_(metadata.indices)
            stable.cu_seqlens_q_gpu.copy_(metadata.cu_seqlens_q_gpu)
            stable.tree_kptr.copy_(metadata.tree_kptr)
            stable.tree_bits.copy_(metadata.tree_bits)
            return
        metadata.wrapper = self.wrapper
        metadata.disable_split_kv = True
        self.decoder.backend._initialize_metadata_once(metadata)
        self.batch.attn_metadata = metadata

    def replay(self, batch):
        self.batch.input_ids.copy_(batch.input_ids)
        self.batch.positions.copy_(batch.positions)
        self.batch.out_loc.copy_(batch.out_loc)
        self._replan(batch)
        self.graph.replay()
        return self.logits, self.batch.draft_features



class SpecDecoder:
    def __init__(self, scheduler, path):
        self.scheduler = scheduler
        self.engine = scheduler.engine
        self.device = self.engine.device
        self.backend = self.engine.attn_backend
        if not isinstance(self.backend, FlashInferBackend) or not isinstance(self.engine.model, Qwen2ForCausalLM):
            raise ValueError("Draft verification requires Qwen2 with the FlashInfer backend.")
        if scheduler.cache_manager.page_size != 1:
            raise ValueError("The FlashInfer verification path requires page_size=1.")
        self.tp = get_tp_info()
        self.head = None
        self.layers = ()
        if self.tp.is_primary():
            self.head, layers = DraftHead.from_checkpoint(path, self.device)
            if self.head.hidden_size != self.engine.model.model.embed_tokens.weight.shape[1]:
                raise ValueError("Draft features do not match the target hidden size.")
            self.head.to(dtype=self.engine.dtype)
            self.layers = tuple(layers)
        self.features = {}
        self.verify_graph = None
        self.verify_mode = "eager"
        self.generators = {}
        self.depth = ENV.SPEC_DEPTH.value
        self.top_k = ENV.SPEC_TOP_K.value
        self.budget = ENV.SPEC_BUDGET.value
        if min(self.depth, self.top_k, self.budget) < 1:
            raise ValueError("Draft depth, branch limit and candidate budget must be positive.")

    def drop(self, uid):
        self.features.pop(uid, None)
        self.generators.pop(uid, None)

    def observe(self, req, batch, row, *, finished):
        if finished or not self.tp.is_primary():
            return
        features = batch.draft_features
        assert features is not None
        index = batch.attn_metadata.get_last_indices(batch.size)[row] if batch.is_prefill else row
        self.features[req.uid] = features[index].clone()
        if batch.is_prefill:
            self._record({"event": "prefill", "uid": req.uid,
                          "reused_prefix_tokens": req.cache_handle.cached_len})

    @staticmethod
    def _record(stats):
        if ENV.SPEC_STATS.value:
            with open(ENV.SPEC_STATS.value, "a") as output:
                output.write(json.dumps(stats) + "\n")

    def _draft(self, requests, budget):
        trees = None
        if self.tp.is_primary() and all(req.uid in self.features for req in requests):
            roots = [int(req.input_ids[-1]) for req in requests]
            trees = [[Node(token, -1, 0, 0.0)] for token in roots]
            active = [i for i, req in enumerate(requests) if req.remain_len > 1]
            contexts = [(self.features[requests[i].uid], roots[i], min(self.depth, requests[i].remain_len))
                        for i in active]
            for index, tree in zip(active, grow_trees(self.head, contexts, top_k=self.top_k, budget=budget), strict=True):
                trees[index] = tree
        if self.tp.size > 1:
            package = [trees]
            dist.broadcast_object_list(package, src=0, group=self.engine.tp_cpu_group)
            trees = package[0]
        return trees

    def _metadata(self, query_lengths, page_lists, *, mask=None):
        cpu = {"dtype": torch.int32, "device": "cpu", "pin_memory": True}
        lengths = [len(pages) for pages in page_lists]
        qptr = torch.tensor([0] + query_lengths, **cpu).cumsum_(0)
        return FIMetadata(
            cu_seqlens_q_cpu=qptr,
            cu_seqlens_k_cpu=torch.tensor([0] + lengths, **cpu).cumsum_(0),
            cu_seqlens_q_gpu=qptr.to(self.device, non_blocking=True),
            indices=torch.cat(page_lists),
            last_page_len_cpu=self.backend._get_ones_cpu(len(query_lengths)),
            num_qo_heads=self.backend.qo_head_local,
            num_kv_heads=self.backend.kv_head_local,
            head_dim=self.backend.config.head_dim,
            page_size=1,
            pos_encoding_mode="NONE",
            seq_lens_cpu=torch.tensor(lengths, **cpu),
            dtype=self.backend.kvcache.dtype,
            wrapper=self.backend.prefill_wrapper if mask is not None else self.backend.decode_wrappers,
            custom_mask=mask.to(self.device, non_blocking=True) if mask is not None else None,
        )

    def _verify(self, requests, trees, scratch):
        query_lengths = list(map(len, trees))
        committed = self.engine.page_table
        pages = [
            torch.cat([committed[req.table_idx, :req.cached_len], temporary])
            for req, temporary in zip(requests, scratch, strict=True)
        ]
        custom = ENV.TRITON_TREE.value and max(query_lengths) <= 32
        mask = None if custom else torch.cat(
            [ancestor_mask(req.cached_len, tree) for req, tree in zip(requests, trees, strict=True)],
        )
        batch = Batch(requests, "verify", draft_layers=self.layers)
        batch.padded_reqs = requests
        batch.input_ids = torch.tensor(
            [node.token for tree in trees for node in tree], dtype=torch.int32, device=self.device,
        )
        batch.positions = torch.tensor(
            [req.cached_len + node.depth for req, tree in zip(requests, trees, strict=True) for node in tree],
            dtype=torch.int32, device=self.device,
        )
        batch.out_loc = torch.cat(scratch)
        batch.attn_metadata = self._metadata(query_lengths, pages, mask=mask)
        if custom:
            from kernels.tree_attention import ancestor_bits

            metadata = batch.attn_metadata
            metadata.tree_bits = torch.tensor(
                [bitmap for tree in trees for bitmap in ancestor_bits(tree)],
                dtype=torch.int32, device=self.device,
            )
            metadata.tree_kptr = metadata.cu_seqlens_k_cpu.to(self.device, non_blocking=True)
            metadata.tree_max_queries = max(query_lengths)
        if ENV.SPEC_GRAPH.value and query_lengths == [self.budget + 1]:
            if self.verify_graph is None:
                self.verify_graph = SingleRequestVerifyGraph(self, batch)
                logits, taps = self.verify_graph.logits, self.verify_graph.batch.draft_features
                self.verify_mode = "capture"
            else:
                with torch.cuda.nvtx.range("minisgl:verify_graph"):
                    logits, taps = self.verify_graph.replay(batch)
                self.verify_mode = "replay"
        else:
            with torch.cuda.nvtx.range("minisgl:verify"), self.engine.ctx.forward_batch(batch):
                logits = self.engine.model.forward()
            taps = batch.draft_features
            self.verify_mode = "eager"
        generated = list(logits.split(query_lengths))
        captured = (list(taps.split(query_lengths)) if self.tp.is_primary()
                    else [None] * len(requests))
        return generated, captured

    def _canonical(self, req, nodes, temporary, visited):
        path = temporary[torch.tensor(visited, dtype=torch.long, device=self.device)]
        prefix = self.engine.page_table[req.table_idx, :req.cached_len]
        node = nodes[visited[-1]]
        batch = Batch([req], "decode")
        batch.padded_reqs = [req]
        batch.input_ids = torch.tensor([node.token], dtype=torch.int32, device=self.device)
        batch.positions = torch.tensor([req.cached_len + node.depth], dtype=torch.int32, device=self.device)
        batch.out_loc = path[-1:]
        batch.attn_metadata = self._metadata([1], [torch.cat([prefix, path])])
        with self.engine.ctx.forward_batch(batch):
            logits = self.engine.model.forward()
        return int(logits[0].argmax().item())

    def _apply(self, req, nodes, temporary, logits, features):
        params = req.sampling_params
        generator = self.generators.setdefault(req.uid, torch.Generator().manual_seed(5641 + req.uid))
        canonical_rows = 0

        def greedy_check(row, visited):
            nonlocal canonical_rows
            top = row.float().topk(2).values
            if float(top[0] - top[1]) <= ENV.SPEC_GREEDY_MARGIN.value:
                canonical_rows += 1
                return self._canonical(req, nodes, temporary, visited)
            return int(row.argmax().item())

        visited, fallback = accept_path(
            nodes, logits, temperature=0.0 if params.is_greedy else params.temperature, generator=generator,
            remaining=req.remain_len + 1, greedy_check=greedy_check,
        )
        produced = [nodes[i].token for i in visited[1:]]
        if fallback is not None:
            produced.append(fallback)
        finished = len(produced) == req.remain_len
        if not params.ignore_eos and self.scheduler.eos_token_id in produced:
            end = produced.index(self.scheduler.eos_token_id) + 1
            produced = produced[:end]
            visited = visited[:end + 1]
            finished = True

        kept, rejected = page_partition(temporary, visited)
        table = self.engine.page_table[req.table_idx]
        table[req.cached_len:req.cached_len + len(kept)] = kept
        self.scheduler.cache_manager.free_verification(rejected)
        req.cached_len += len(kept)
        req.append_host(torch.tensor(produced, dtype=torch.int32))
        old_length = req.device_len
        req.device_len = len(req.input_ids)
        self.scheduler.token_pool[req.table_idx, old_length:req.device_len] = req.input_ids[old_length:].to(self.device)
        if finished:
            self.scheduler.decode_manager.remove_req(req)
            self.scheduler._free_req_resources(req)
        elif self.tp.is_primary():
            self.features[req.uid] = features[visited[-1]].clone()
        if self.tp.is_primary() and ENV.SPEC_STATS.value:
            stats = {
                "uid": req.uid, "committed_pages": len(kept), "rejected_pages": len(rejected),
                "drafted": len(nodes) - 1, "accepted": len(kept) - 1,
                "canonical_rows": canonical_rows, "emitted": len(produced), "finished": finished,
                "verify_mode": self.verify_mode,
            }
            self._record(stats)
        return [DetokenizeMsg(req.uid, token, finished and i + 1 == len(produced))
                for i, token in enumerate(produced)]

    def try_decode(self, requests):
        if any(req.sampling_params.top_p != 1.0 or req.sampling_params.top_k not in (-1, 1)
               for req in requests):
            return False
        cache = self.scheduler.cache_manager
        budget = min(self.budget, cache.available_size // len(requests) - 1)
        if budget < 1:
            return False
        trees = self._draft(requests, budget)
        if trees is None:
            return False
        scratch = cache.allocate_verification(sum(map(len, trees))).split(list(map(len, trees)))
        try:
            logits, features = self._verify(requests, trees, scratch)
        except Exception:
            for pages in scratch:
                cache.free_verification(pages)
            raise
        messages = [
            self._apply(req, nodes, temporary, row_logits, row_features)
            for req, nodes, temporary, row_logits, row_features in
            zip(requests, trees, scratch, logits, features, strict=True)
        ]
        for wave in zip_longest(*messages):
            self.scheduler.send_result([msg for msg in wave if msg is not None])
        return True
