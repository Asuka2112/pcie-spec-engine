#!/usr/bin/env python3
"""Measure isolated kernels on a guarded GPU with CUDA events and PyTorch Profiler."""

from __future__ import annotations

import argparse
import itertools
import json
import os
from pathlib import Path
import statistics

import torch
from flashinfer import BatchPrefillWithPagedKVCacheWrapper

from kernels.cuda_reference import cuda_residual_rms_fp8
from kernels.reference import dense_tree_masks, torch_residual_rms_fp8, torch_tree_attention
from kernels.rmsnorm_fp8 import residual_rms_fp8
from kernels.tree_attention import ancestor_bits, tree_paged_attention
from spec_engine.tree import Node


PEAK_GB_S = 1008.0


def samples(fn, warmups, repeats, *, unroll=1):
    for _ in range(warmups):
        fn()
    if unroll > 1:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(unroll):
                fn()
        fn = graph.replay
        fn()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    stops = [torch.cuda.Event(enable_timing=True) for _ in starts]
    for start, stop in zip(starts, stops, strict=True):
        start.record()
        fn()
        stop.record()
    stops[-1].synchronize()
    return [start.elapsed_time(stop) * 1000 / unroll for start, stop in zip(starts, stops, strict=True)]


def tree_case(batch, prefix, nodes):
    kv_heads, query_heads, hidden = 2, 10, 128
    dtype, device = torch.bfloat16, "cuda"
    q = torch.randn((nodes * batch, query_heads, hidden), device=device, dtype=dtype)
    length = prefix + nodes
    pages = torch.randperm(batch * length, device=device, dtype=torch.int32)
    k = torch.randn((len(pages), kv_heads, hidden), device=device, dtype=dtype)
    v = torch.randn_like(k)
    qptr = torch.arange(batch + 1, dtype=torch.int32, device=device) * nodes
    kptr = torch.arange(batch + 1, dtype=torch.int32, device=device) * length
    shape = [Node(0, (i - 1) // 2 if i else -1, 0, 0.0) for i in range(nodes)]
    bits = ancestor_bits(shape) * batch
    bitmap = torch.tensor(bits, device=device, dtype=torch.int32)
    masks = dense_tree_masks([nodes] * batch, [length] * batch, bits, device)
    page_views = pages.split(length)
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD", backend="fa2")
    wrapper.plan(qptr, kptr, pages, torch.ones(batch, device=device, dtype=torch.int32),
                 query_heads, kv_heads, hidden, 1, custom_mask=torch.cat([m.flatten() for m in masks]),
                 q_data_type=dtype, kv_data_type=dtype)

    variants = {
        "pytorch": lambda: torch_tree_attention(q, k, v, page_views, masks),
        "flashinfer": lambda: wrapper.run(q, (k[:, None], v[:, None])),
        "triton": lambda: tree_paged_attention(q, k, v, qptr, kptr, pages, bitmap, max_queries=nodes),
    }
    payload = (2 * q.numel() + k.numel() + v.numel()) * 2 + 4 * (
        len(pages) + len(bitmap) + len(qptr) + len(kptr)
    )
    flops = 4 * query_heads * hidden * sum(prefix + (bits_i & 0xffffffff).bit_count() for bits_i in bits)
    return variants, payload, flops


def norm_case(batch, length, width):
    rows = batch * length
    x = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    residual = torch.randn_like(x)
    weight = torch.randn(width, device="cuda", dtype=x.dtype)
    variants = {
        "pytorch": lambda: torch_residual_rms_fp8(x, residual, weight),
        "cuda_cpp": lambda: cuda_residual_rms_fp8(x, residual, weight),
        "triton": lambda: residual_rms_fp8(x, residual, weight),
    }
    payload = rows * (7 * width + 4) + 2 * width
    return variants, payload, rows * width * 7


def cases():
    for batch, prefix, nodes in itertools.product((1, 4), (128, 512, 2048, 8192), (1, 7, 13)):
        yield "tree_attention", {"batch": batch, "seq_len": prefix, "tree_size": nodes}, tree_case
    for batch, length, width in itertools.product((1, 4), (1, 128, 512), (1024, 5120)):
        yield "rmsnorm_fp8", {"batch": batch, "seq_len": length, "width": width}, norm_case


def profile(output):
    targets = {"tree": tree_case(4, 512, 13)[0], "rmsnorm": norm_case(4, 128, 5120)[0]}
    for _, routes in targets.items():
        for fn in routes.values():
            fn()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                            torch.profiler.ProfilerActivity.CUDA]) as prof:
        for name, routes in targets.items():
            for backend, fn in routes.items():
                with torch.profiler.record_function(f"{name}/{backend}"):
                    for _ in range(3):
                        fn()
        torch.cuda.synchronize()
    prof.export_chrome_trace(str(output / "torch_profile_trace.json"))
    rows = [{"name": e.key, "count": e.count, "self_device_time_us": e.self_device_time_total,
             "cpu_total_us": e.cpu_time_total} for e in prof.key_averages()
            if e.self_device_time_total or "/" in e.key]
    (output / "torch_profile_summary.json").write_text(json.dumps(rows, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=25)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--unroll", type=int, default=16)
    parser.add_argument("--probe", action="store_true", help="Run only the two named Triton kernels for ncu.")
    args = parser.parse_args()
    if not os.getenv("PCIE_SPEC_GPU_INDICES") or torch.cuda.device_count() != 1:
        parser.error("Use scripts/with_gpus.py --count 1.")
    torch.manual_seed(72)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.probe:
        tree_case(4, 512, 13)[0]["triton"]()
        norm_case(4, 128, 5120)[0]["triton"]()
        torch.cuda.synchronize()
        return
    with (args.output / "microbench.jsonl").open("x") as raw:
        for family, shape, setup in cases():
            variants, payload, flops = setup(*shape.values())
            for backend, fn in variants.items():
                timings = samples(fn, 4, args.repeats, unroll=args.unroll)
                median = statistics.median(timings)
                bw = payload / (median * 1000)
                measured = {
                    "kernel": family, "backend": backend, **shape, "median_us": median,
                    "samples_us": timings, "logical_bytes": payload,
                    "logical_gb_s": bw, "logical_fraction_of_peak": bw / PEAK_GB_S,
                    "logical_float_ops": flops, "physical_gpu": os.environ["PCIE_SPEC_GPU_INDICES"],
                    "graph_unroll": args.unroll,
                }
                raw.write(json.dumps(measured) + "\n")
            raw.flush()
    if args.profile:
        profile(args.output)


if __name__ == "__main__":
    main()
