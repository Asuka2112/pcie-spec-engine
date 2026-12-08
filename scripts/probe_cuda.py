#!/usr/bin/env python3
"""Phase 0 CUDA smoke probe, run on one freshly leased GPU."""

import json
import os

import torch
import triton
import triton.language as tl


@triton.jit
def increment(x, out, n: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    tl.store(out + i, tl.load(x + i, i < n, other=0) + 1.0, i < n)


if __name__ == "__main__":
    assert os.environ.get("PCIE_SPEC_GPU_INDICES"), "Launch through scripts/with_gpus.py."
    assert torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    x = torch.arange(257, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    increment[(triton.cdiv(x.numel(), 128),)](x, y, x.numel())
    torch.testing.assert_close(y, x + 1)
    m = torch.ones((128, 128), device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(m @ m, torch.full_like(m, 128))
    fp8 = {"status": "unverified"}
    try:
        a = m.to(torch.float8_e4m3fn)
        b = m.to(torch.float8_e4m3fn).T
        scale = torch.ones((), device="cuda", dtype=torch.float32)
        actual = torch._scaled_mm(a, b, scale_a=scale, scale_b=scale, out_dtype=torch.bfloat16)
        torch.testing.assert_close(actual, torch.full_like(m, 128))
        fp8["status"] = "pass"
    except (RuntimeError, AssertionError) as error:
        fp8.update(status="failed", error=str(error))
    print(json.dumps({
        "gpu_name": props.name,
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "physical_index": int(os.environ["PCIE_SPEC_GPU_INDICES"]),
        "visible_count": torch.cuda.device_count(),
        "memory_bytes": props.total_memory,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "nccl": list(torch.cuda.nccl.version()),
        "bf16_check": "pass",
        "triton_check": "pass",
        "fp8_scaled_mm_check": fp8,
    }, indent=2))
