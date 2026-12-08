"""PyTorch references used by the numerical tests and operator benchmarks."""

import math

import torch


def dense_tree_masks(query_lengths, page_lengths, bitmaps, device):
    masks = []
    offset = 0
    for q_len, p_len in zip(query_lengths, page_lengths, strict=True):
        prefix = p_len - q_len
        m = [[col < prefix or bool(bits & (1 << (col - prefix)))
              for col in range(p_len)] for bits in bitmaps[offset:offset + q_len]]
        masks.append(torch.tensor(m, dtype=torch.bool, device=device))
        offset += q_len
    return masks


def torch_tree_attention(q, k, v, page_views, masks):
    heads = torch.arange(q.shape[1], device=q.device) // (q.shape[1] // k.shape[1])
    results = []
    for queries, ids, mask in zip(q.split([len(mask) for mask in masks]), page_views, masks, strict=True):
        keys = k[ids][:, heads].transpose(0, 1).float()
        values = v[ids][:, heads].transpose(0, 1).float()
        query = queries.transpose(0, 1).float()
        scores = (query @ keys.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        scores.masked_fill_(~mask, -torch.inf)
        results.append((scores.softmax(dim=-1) @ values).transpose(0, 1).to(q.dtype))
    return torch.cat(results)


def torch_residual_rms_fp8(x, residual, weight, eps=1e-6):
    merged = x.float() + residual.float()
    rms = (merged.square().mean(dim=-1, keepdim=True) + eps).rsqrt()
    normalized = (merged * rms * weight.float()).to(x.dtype).float()
    scale = (normalized.abs().amax(dim=-1, keepdim=True) / 448.0).clamp_min(torch.finfo(torch.float32).tiny)
    quant = (normalized / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return merged.to(x.dtype), quant, scale.flatten()
