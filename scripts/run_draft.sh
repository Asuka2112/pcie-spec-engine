#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
source scripts/runtime_env.sh
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
model=${1:?Pass the path of the local 32B model}
prompts=${2:?Pass the normalized prompts.jsonl}
name=${3:?Choose a name for this run}
[[ "$name" =~ ^[a-zA-Z0-9._-]+$ ]]
scratch=".cache/draft-runs/$name"
results="benchmarks/raw/draft/$name"
mkdir -p "$scratch" "$results"
python scripts/with_gpus.py --count 4 --wait-seconds 1800 -- python training/extract_features.py \
    --model "$model" --data "$prompts" --output "$scratch/features.pt"
cp "$scratch/features.json" "$results/features.json"
python scripts/with_gpus.py --count 1 --wait-seconds 1800 -- python training/train_draft.py \
    --features "$scratch/features.pt" --output "$scratch/checkpoints" --metrics "$results/training.jsonl"
python scripts/with_gpus.py --count 4 --wait-seconds 1800 -- python benchmarks/evaluate_draft.py \
    --model "$model" --data "$prompts" --checkpoints "$scratch/checkpoints" --output "$results/evaluation"
