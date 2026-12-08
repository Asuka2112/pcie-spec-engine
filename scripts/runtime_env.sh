#!/usr/bin/env bash
# Source in the GPU workload shell so JIT products stay in the project directory.
pcie_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export PATH="$pcie_root/.venv/bin:$PATH"
export PYTHONPATH="$pcie_root:$pcie_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.4}
export TVM_FFI_CACHE_DIR="$pcie_root/.cache/tvm-ffi"
export FLASHINFER_WORKSPACE_BASE="$pcie_root/.cache/flashinfer"
export TRITON_CACHE_DIR="$pcie_root/.cache/triton"
export TILELANG_CACHE_DIR="$pcie_root/.cache/tilelang"
export TORCH_CUDA_ARCH_LIST=8.9
export TVM_FFI_CUDA_ARCH_LIST=8.9

# PyTorch's NCCL wheel may ship only the versioned shared library.
pcie_nccl=$("$pcie_root/.venv/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/nccl")')
if [[ -f "$pcie_nccl/include/nccl.h" && -f "$pcie_nccl/lib/libnccl.so.2" ]]; then
    mkdir -p "$pcie_root/.runtime/lib"
    ln -sfn "$pcie_nccl/lib/libnccl.so.2" "$pcie_root/.runtime/lib/libnccl.so"
    export CPATH="$pcie_nccl/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$pcie_root/.runtime/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
    export LD_LIBRARY_PATH="$pcie_nccl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
unset pcie_root pcie_nccl
