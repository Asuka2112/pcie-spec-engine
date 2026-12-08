"""Tiled GQA over a paged prefix and a packed tree, with online softmax."""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _tree_attention(
    Q, K, V, OUT, QPTR, KPTR, PAGES, ANCESTORS,
    q0: tl.constexpr, q1: tl.constexpr, q2: tl.constexpr,
    k0: tl.constexpr, k1: tl.constexpr, k2: tl.constexpr,
    v0: tl.constexpr, v1: tl.constexpr, v2: tl.constexpr,
    HQ: tl.constexpr, GQA: tl.constexpr, D: tl.constexpr,
    SM_SCALE: tl.constexpr, M: tl.constexpr, N: tl.constexpr, BD: tl.constexpr,
):
    request = tl.program_id(0)
    head = tl.program_id(1)
    row = tl.program_id(2) * M + tl.arange(0, M)
    channel = tl.arange(0, BD)
    q_start = tl.load(QPTR + request)
    q_len = tl.load(QPTR + request + 1) - q_start
    k_start = tl.load(KPTR + request)
    k_len = tl.load(KPTR + request + 1) - k_start
    prefix = k_len - q_len
    kv_head = head // GQA

    q = tl.load(Q + (q_start + row[:, None]) * q0 + head * q1 + channel[None, :] * q2,
                (row[:, None] < q_len) & (channel[None, :] < D), other=0)
    ancestors = tl.load(ANCESTORS + q_start + row, row < q_len, other=0).to(tl.uint32)
    row_max = tl.full((M,), -1.0e30, tl.float32)
    row_sum = tl.zeros((M,), tl.float32)
    accumulator = tl.zeros((M, BD), tl.float32)

    for block in range(tl.cdiv(k_len, N)):
        col = block * N + tl.arange(0, N)
        page = tl.load(PAGES + k_start + col, col < k_len, other=0).to(tl.int64)
        k = tl.load(K + page[None, :] * k0 + kv_head * k1 + channel[:, None] * k2,
                    (col[None, :] < k_len) & (channel[:, None] < D), other=0)
        v = tl.load(V + page[:, None] * v0 + kv_head * v1 + channel[None, :] * v2,
                    (col[:, None] < k_len) & (channel[None, :] < D), other=0)
        shift = tl.minimum(tl.maximum(col - prefix, 0), 31).to(tl.uint32)
        ancestor_allowed = (ancestors[:, None] >> shift[None, :]) & 1
        valid = ((col[None, :] < k_len) & (row[:, None] < q_len)
                 & ((col[None, :] < prefix) | (ancestor_allowed != 0)))
        scores = tl.where(valid, tl.dot(q, k) * SM_SCALE, -1.0e30)
        maximum = tl.maximum(row_max, tl.max(scores, axis=1))
        alpha = tl.exp2(row_max - maximum)
        weights = tl.where(valid, tl.exp2(scores - maximum[:, None]), 0.0)
        accumulator = tl.dot(weights.to(v.dtype), v, accumulator * alpha[:, None])
        row_sum = row_sum * alpha + tl.sum(weights, axis=1)
        row_max = maximum

    result = accumulator / tl.maximum(row_sum[:, None], 1.0e-20)
    out = OUT + ((q_start + row[:, None]) * HQ + head) * D + channel[None, :]
    tl.store(out, result, (row[:, None] < q_len) & (channel[None, :] < D))


def tree_paged_attention(q, k, v, query_ptr, page_ptr, pages, ancestors, *, max_queries):
    """Use one int32 ancestor bitmap per query, with the request prefix implicit."""
    if q.ndim != 3 or k.ndim != 3 or k.shape != v.shape:
        raise ValueError("Expected [tokens, heads, channels] Q, K and V.")
    if not q.is_cuda or q.dtype not in (torch.float16, torch.bfloat16) or q.dtype != k.dtype or k.dtype != v.dtype:
        raise ValueError("Q, K and V must use the same CUDA half precision.")
    if any(t.device != q.device for t in (k, v, query_ptr, page_ptr, pages, ancestors)):
        raise ValueError("Tree attention inputs must share a device.")
    if any(t.dtype != torch.int32 or t.ndim != 1 or not t.is_contiguous()
           for t in (query_ptr, page_ptr, pages, ancestors)):
        raise ValueError("Page pointers, page lists and ancestor maps require contiguous int32.")
    _, query_heads, width = q.shape
    if width != k.shape[-1] or query_heads % k.shape[1] or not 1 <= max_queries <= 32:
        raise ValueError("Invalid GQA geometry or bitmap width.")
    if len(query_ptr) != len(page_ptr) or len(ancestors) != len(q):
        raise ValueError("Tree pointer and query lengths disagree.")
    output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
    block_m, block_n = 16, 64
    grid = (len(query_ptr) - 1, query_heads, triton.cdiv(max_queries, block_m))
    _tree_attention[grid](
        q, k, v, output, query_ptr, page_ptr, pages, ancestors,
        *q.stride(), *k.stride(), *v.stride(),
        query_heads, query_heads // k.shape[1], width, math.log2(math.e) / math.sqrt(width),
        block_m, block_n, max(16, triton.next_power_of_2(width)), num_warps=4,
    )
    return output


def ancestor_bits(nodes):
    """Return int32 bitmaps in node order. Node i may see i and its ancestor chain."""
    if len(nodes) > 32:
        raise ValueError("Tree attention supports at most 32 nodes per request.")
    bitmaps = []
    for index, node in enumerate(nodes):
        bits = (1 << index) | (bitmaps[node.parent] if node.parent >= 0 else 0)
        bitmaps.append(bits)
    return [bits if bits < 2**31 else bits - 2**32 for bits in bitmaps]
