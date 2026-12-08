#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/runtime_env.sh
if [[ ${1:-} != --suite ]]; then
    exec python benchmarks/baseline.py "$@"
fi
output=${2:?Specify a new suite output directory}
shift 2
python benchmarks/baseline.py --output "$output/tp4-bf16" --tp 4 --dp 1 --precision bf16 --port 31940 "$@"
python benchmarks/baseline.py --output "$output/tp4-fp8" --tp 4 --dp 1 --precision fp8 --port 31948 "$@"
python benchmarks/baseline.py --output "$output/tp2-dp2-fp8" --tp 2 --dp 2 --precision fp8 --port 31956 "$@"
