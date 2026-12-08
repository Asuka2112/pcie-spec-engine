#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $(uname -s) != Linux ]]; then
    echo 'Mini-SGLang CUDA setup requires Linux.' >&2
    exit 2
fi
export UV_CACHE_DIR="$PWD/.cache/uv" PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES=''
export UV_INDEX_URL=${PCIE_PYPI_INDEX:-https://pypi.org/simple}
bootstrap=${PCIE_BOOTSTRAP_PYTHON:-/usr/bin/python3}
df -h .
if [[ ! -x .bootstrap/bin/uv ]]; then
    "$bootstrap" -m venv .bootstrap
    .bootstrap/bin/python -m pip install --index-url "$UV_INDEX_URL" uv==0.13.13
fi
uv=.bootstrap/bin/uv
if [[ ! -x .venv/bin/python ]]; then
    "$uv" venv --python "$bootstrap" --no-python-downloads .venv
fi
if ! .venv/bin/python -c 'import torch; assert torch.__version__ == "2.8.0+cu126"' >/dev/null 2>&1; then
    "$uv" pip install --python .venv/bin/python --index https://download.pytorch.org/whl/cu126 'torch==2.8.0+cu126'
fi
"$uv" pip install --python .venv/bin/python \
    -r scripts/requirements-phase0.txt -c scripts/requirements-linux-x86_64-cu126.lock \
    -e third_party/mini-sglang "$@"
"$uv" pip check --python .venv/bin/python
