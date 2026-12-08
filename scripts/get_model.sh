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
for path in "$cache/models/Qwen/$model" "$cache/models/Qwen/${model//./___}"; do
    if .venv/bin/python scripts/model_inventory.py "$path" >/dev/null; then
        printf '%s\n' "$path"
        exit 0
    fi
done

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
from pathlib import Path
from scripts.model_inventory import describe

path = snapshot_download(
    f"Qwen/{name}",
    revision=revision,
    max_workers=4,
    ignore_file_pattern=["*.gguf", "*.h5", "*.msgpack", "pytorch_model*.bin"],
)
if describe(Path(path))["status"] != "present":
    raise SystemExit("ModelScope download did not leave all expected weight shards.")
print(path)
PY
