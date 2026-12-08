"""One CUDA launch for residual addition, RMSNorm, and dynamic E4M3 quantization."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _residual_rms_fp8(X, R, W, RESIDUAL, QUANT, SCALE, D: tl.constexpr,
                      EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    offset = row * D + col
    x = tl.load(X + offset, col < D, 0).to(tl.float32)
    r = tl.load(R + offset, col < D, 0).to(tl.float32)
    weight = tl.load(W + col, col < D, 0).to(tl.float32)
    merged = x + r
    inverse_rms = tl.rsqrt(tl.sum(merged * merged, axis=0) / D + EPS)
    normalized = (merged * inverse_rms * weight).to(X.dtype.element_ty).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(normalized), axis=0) / 448.0, 1.1754943508222875e-38)
    quant = tl.minimum(tl.maximum(normalized / scale, -448.0), 448.0)
    tl.store(RESIDUAL + offset, merged, col < D)
    tl.store(QUANT + offset, quant.to(tl.float8e4nv), col < D)
    tl.store(SCALE + row, scale)


def residual_rms_fp8(x, residual, weight, eps=1e-6):
    if x.ndim != 2 or x.shape != residual.shape or tuple(weight.shape) != (x.shape[-1],):
        raise ValueError("Expected [rows, hidden] activations and [hidden] RMS weight.")
    if any(t.device != x.device or t.dtype != x.dtype or not t.is_contiguous() for t in (residual, weight, x)):
        raise ValueError("Fused FP8 normalization requires contiguous inputs with matching device and dtype.")
    if not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16) or not 1 <= x.shape[1] <= 16384:
        raise ValueError("Fused FP8 normalization requires CUDA half precision and hidden size 1–16384.")
    merged = torch.empty_like(x)
    quant = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty(x.shape[0], device=x.device, dtype=torch.float32)
    if len(x):
        width = x.shape[1]
        _residual_rms_fp8[(len(x),)](x, residual, weight, merged, quant, scale, width, eps,
                                     triton.next_power_of_2(width), num_warps=4 if width <= 8192 else 8)
    return merged, quant, scale


@triton.jit
def _row_scaled_silu(X, S, Y, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    scale = tl.load(S + row)
    gate = tl.load(X + row * (2 * D) + col, col < D, 0).to(tl.float32) * scale
    up = tl.load(X + row * (2 * D) + D + col, col < D, 0).to(tl.float32) * scale
    tl.store(Y + row * D + col, gate * tl.sigmoid(gate) * up, col < D)


def row_scaled_silu_and_mul(x, scale):
    """Apply the per-token activation scale after scalar-scale GEMM on Ada."""
    width = x.shape[-1] // 2
    output = torch.empty((len(x), width), device=x.device, dtype=x.dtype)
    _row_scaled_silu[(len(x), triton.cdiv(width, 256))](x, scale, output, width, 256)
    return output
