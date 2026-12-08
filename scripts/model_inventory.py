#!/usr/bin/env python3
"""Verify all shards referenced by a local HF/ModelScope checkpoint index."""

import argparse
import hashlib
import json
from pathlib import Path
import sys


def describe(root):
    report = {"model": root.name.replace("___", "."), "status": "unavailable"}
    index = root / "model.safetensors.index.json"
    if not index.is_file():
        return report
    payload = index.read_bytes()
    weight_map = json.loads(payload)["weight_map"]
    expected = set(weight_map.values())
    missing = [name for name in sorted(expected) if not (root / name).is_file()]
    report.update(
        status="incomplete" if missing else "present",
        index_sha256=hashlib.sha256(payload).hexdigest(),
        missing_shards=missing,
        shard_count=len(expected),
        total_bytes=sum((root / name).stat().st_size for name in expected if name not in missing),
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    reports = [describe(root) for root in parser.parse_args().checkpoints]
    json.dump(reports, sys.stdout, indent=2)
    print()
    sys.exit(0 if any(report["status"] == "present" for report in reports) else 1)
