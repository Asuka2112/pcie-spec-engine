#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
source scripts/runtime_env.sh
out=${1:-benchmarks/raw/env/phase0-runtime}
mkdir -p "$out"
if [[ -x "$CUDA_HOME/bin/ncu" ]]; then
    export PCIE_NCU="$CUDA_HOME/bin/ncu"
fi
scripts/capture_env.sh "$out"
CUDA_VISIBLE_DEVICES='' python -m minisgl --help > "$out/minisgl-help.txt" 2> "$out/minisgl-help.stderr"
CUDA_VISIBLE_DEVICES='' python -c 'import flashinfer, tilelang, triton; print(flashinfer.__version__, tilelang.__version__, triton.__version__)' > "$out/kernel-imports.txt" 2> "$out/kernel-imports.stderr"
python3 scripts/with_gpus.py --count 1 -- python scripts/probe_cuda.py > "$out/cuda.json" 2> "$out/cuda.stderr"
