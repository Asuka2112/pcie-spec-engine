#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
if [[ $(uname -sm) != 'Linux x86_64' ]]; then
    echo 'This pinned Nsight Systems CLI package requires Linux x86_64.' >&2
    exit 2
fi
name=NsightSystems-linux-cli-public-2025.4.1.172-3634357.deb
sha256=c9213d056662be41b12c5c0dfedc87149ddd3aef76e8130a9fb34359888d2a23
base=https://developer.download.nvidia.com/devtools/repos/ubuntu2204/amd64
root="$PWD/.cache/nsight-cli"
mkdir -p "$root"
if [[ ! -f "$root/$name" ]]; then
    curl -fsSL --max-time 240 --retry 2 "$base/$name" -o "$root/$name.partial"
    mv "$root/$name.partial" "$root/$name"
fi
printf '%s  %s\n' "$sha256" "$root/$name" | sha256sum -c >&2
dpkg-deb -x "$root/$name" "$root/extracted"
nsys=$(find "$root/extracted/opt" -path '*/target-linux-x64/nsys' -type f -print -quit)
test -x "$nsys"
"$nsys" --version >&2
printf '%s\n' "$nsys"
