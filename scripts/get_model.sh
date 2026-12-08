#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
model=${1:-Qwen2.5-32B-Instruct}
case "$model" in
    Qwen2.5-32B-Instruct) required_gib=70 ;;
    Qwen2.5-14B-Instruct) required_gib=35 ;;
    *) echo "Unsupported target: $model" >&2; exit 2 ;;
esac

cache=${MODELSCOPE_CACHE:-"$HOME/.cache/modelscope/hub"}
path="$cache/models/Qwen/$model"
if .venv/bin/python scripts/model_inventory.py "$path" >/dev/null; then
    printf '%s\n' "$path"
    exit 0
fi

mkdir -p "$cache"
df -h "$cache" >&2
available_kib=$(df -Pk "$cache" | awk 'END {print $4}')
if (( available_kib < required_gib * 1024 * 1024 )); then
    echo "Insufficient cache space for a fresh $model checkpoint." >&2
    exit 1
fi

export MODELSCOPE_CACHE="$cache" CUDA_VISIBLE_DEVICES=''
.venv/bin/python -u - "$model" "${PCIE_MODEL_REVISION:-master}" <<'PY'
import sys
from modelscope.hub.snapshot_download import snapshot_download

name, revision = sys.argv[1:]
print(snapshot_download(
    f"Qwen/{name}",
    revision=revision,
    max_workers=4,
    ignore_file_pattern=["*.gguf", "*.h5", "*.msgpack", "pytorch_model*.bin"],
))
PY
.venv/bin/python scripts/model_inventory.py "$path"
