#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
out=${1:-"$root/benchmarks/raw/env/$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p "$out"
printf 'probe,exit_status\n' > "$out/status.csv"

capture() {
    local name=$1 rc=0
    shift
    "$@" > "$out/$name.txt" 2>&1 || rc=$?
    printf '%s,%d\n' "$name" "$rc" >> "$out/status.csv"
}

capture timestamp date -u +%Y-%m-%dT%H:%M:%SZ
capture kernel uname -srm
capture disk df -h "$root" /dev/shm
capture memory free -h
capture topology nvidia-smi topo -m
capture gpus nvidia-smi --query-gpu=index,name,driver_version,memory.total,memory.used,utilization.gpu,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
for kind in r w p a n; do
    capture "p2p_$kind" nvidia-smi topo -p2p "$kind"
done
capture nvcc nvcc --version
capture nsys nsys --version
capture ncu "${PCIE_NCU:-ncu}" --version
python=${PCIE_PYTHON:-"$root/.venv/bin/python"}
capture packages env CUDA_VISIBLE_DEVICES='' "$python" -c '
import importlib.metadata as md
import platform
import torch
print("Python", platform.python_version())
print("PyTorch CUDA build", torch.version.cuda)
for name in ("torch", "minisgl", "triton", "tilelang", "flashinfer-python",
             "sgl-kernel", "transformers", "datasets", "modelscope", "apache-tvm-ffi"):
    try:
        print(name, md.version(name))
    except md.PackageNotFoundError:
        print(name, "missing")
'
printf '%s\n' "$out"
