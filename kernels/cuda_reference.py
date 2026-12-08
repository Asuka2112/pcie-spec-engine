"""Build and call the independent Ada CUDA C++ fused RMSNorm kernel."""

from __future__ import annotations

import ctypes
from functools import cache
import hashlib
import os
from pathlib import Path
import subprocess

import torch


@cache
def _load():
    source = Path(__file__).with_name("rmsnorm_fp8_cuda.cu")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    dest = source.parents[1] / ".cache" / "native-kernels" / f"rmsnorm-fp8-{digest}.so"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        nvcc = Path(os.getenv("CUDA_HOME", "/usr/local/cuda-12.4")) / "bin" / "nvcc"
        temporary = dest.with_suffix(f".{os.getpid()}.so")
        subprocess.run([str(nvcc), "-O3", "-arch=sm_89", "-shared", "-Xcompiler", "-fPIC",
                        str(source), "-o", str(temporary)], check=True)
        temporary.replace(dest)
    library = ctypes.CDLL(str(dest))
    entry = library.launch_residual_rms_fp8
    entry.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_void_p]
    entry.restype = ctypes.c_int
    return entry


def cuda_residual_rms_fp8(x, residual, weight, eps=1e-6):
    if x.ndim != 2 or not x.is_cuda or not 1 <= x.shape[1] <= 8192:
        raise ValueError("CUDA comparison expects [rows, hidden] and hidden size 1–8192.")
    if x.shape != residual.shape or tuple(weight.shape) != (x.shape[-1],):
        raise ValueError("Residual and RMS weights must match the activation geometry.")
    if any(t.device != x.device or t.dtype != torch.bfloat16 or not t.is_contiguous()
           for t in (x, residual, weight)):
        raise ValueError("CUDA comparison requires contiguous BF16 tensors on one device.")
    merged = torch.empty_like(x)
    quant = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scale = torch.empty(x.shape[0], dtype=torch.float32, device=x.device)
    with torch.cuda.device(x.device):
        result = _load()(*(t.data_ptr() for t in (x, residual, weight, merged, quant, scale)),
                         *x.shape, eps, torch.cuda.current_stream(x.device).cuda_stream)
    if result:
        raise RuntimeError(f"CUDA RMSNorm launch failed with status {result}.")
    return merged, quant, scale
