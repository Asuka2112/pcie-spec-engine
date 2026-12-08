#!/usr/bin/env python3
"""Attribute decode CUDA work via NVTX and CUDA launch correlations."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sqlite3
import subprocess


def kernel_family(name):
    name = name.lower()
    if "nccl" in name:
        return "nccl"
    if any(fragment in name for fragment in (
        "attention", "prefillwithpagedkv", "decodewithpagedkv", "fmha",
        "mergestateskernel", "store_kv_cache",
    )):
        return "attention"
    if any(fragment in name for fragment in ("gemm", "matmul", "cublas", "gemv")):
        return "gemm"
    return "other"


NVTX_SQL = """
SELECT n.start, n.end, n.globalTid
FROM NVTX_EVENTS n LEFT JOIN StringIds s ON s.id = n.textId
WHERE COALESCE(n.text, s.value) = 'minisgl:decode' AND n.end > n.start
"""

CUDA_RUNTIME_SQL = """
SELECT r.rowid, r.correlationId, r.globalTid, r.start, r.end, s.value
FROM CUPTI_ACTIVITY_KIND_RUNTIME r JOIN StringIds s ON s.id = r.nameId
WHERE EXISTS (
    SELECT 1 FROM decode_ranges d
    WHERE r.globalTid = d.globalTid AND r.start >= d.start AND r.end <= d.end
)
"""

CUDA_KERNEL_SQL = """
SELECT k.deviceId, k.globalPid, k.correlationId, k.start, k.end, COALESCE(d.value, s.value)
FROM CUPTI_ACTIVITY_KIND_KERNEL k
JOIN StringIds s ON s.id = k.shortName
LEFT JOIN StringIds d ON d.id = k.demangledName
"""


def union_host_ns(runtime, *, launches_only=False):
    by_thread = defaultdict(list)
    for _, _, thread, start, end, name in runtime:
        if not launches_only or "launch" in name.lower():
            by_thread[thread].append((start, end))
    total = 0
    for intervals in by_thread.values():
        active_end = 0
        for start, end in sorted(intervals):
            total += max(0, end - max(start, active_end))
            active_end = max(active_end, end)
    return total


def attribute(sqlite_path: Path):
    with sqlite3.connect(sqlite_path) as db:
        db.execute("CREATE TEMP TABLE decode_ranges AS " + NVTX_SQL)
        db.execute("CREATE INDEX decode_thread_end ON decode_ranges(globalTid, end, start)")
        ranges = db.execute("SELECT start, end, globalTid FROM decode_ranges").fetchall()
        runtime = db.execute(CUDA_RUNTIME_SQL).fetchall()
        keys = {(tid >> 24, correlation) for _, correlation, tid, *_ in runtime}
        by_device = Counter()
        by_name = Counter()
        count = 0
        for device, pid, correlation, start, end, name in db.execute(CUDA_KERNEL_SQL):
            if (pid >> 24, correlation) not in keys:
                continue
            by_device[device, kernel_family(name)] += end - start
            by_name[device, kernel_family(name), name] += end - start
            count += 1
    if not ranges or not runtime or not count:
        raise ValueError("The capture does not contain correlated decode NVTX and CUDA kernel events.")
    cpu_range = sum(end - start for start, end, _ in ranges)
    cpu_api = union_host_ns(runtime)
    cpu_launch = union_host_ns(runtime, launches_only=True)
    total = sum(by_device.values())
    families = sorted({family for _, family in by_device})
    return {
        "decode_nvtx_ranges": len(ranges), "decode_cuda_runtime_calls": len(runtime),
        "decode_cuda_kernels": count, "decode_host_range_ms_sum_per_rank": cpu_range / 1e6,
        "decode_host_cuda_api_ms_sum_per_rank": cpu_api / 1e6,
        "decode_host_launch_api_ms_sum_per_rank": cpu_launch / 1e6,
        "decode_host_outside_cuda_api_ms_sum_per_rank": (cpu_range - cpu_api) / 1e6,
        "cuda_kernel_ms_sum_per_gpu": total / 1e6,
        "kernel_family_pct": {
            family: 100 * sum(duration for (_, kind), duration in by_device.items() if kind == family) / total
            for family in families
        },
        "kernel_ms_by_device": {
            str(device): {family: by_device[device, family] / 1e6 for family in families}
            for device in sorted({device for device, _ in by_device})
        },
    }, by_name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--nsys", default="nsys")
    parser.add_argument("--existing-sqlite", action="store_true")
    args = parser.parse_args()
    sqlite_path = args.trace.with_suffix(".sqlite")
    if not args.existing_sqlite:
        subprocess.run([args.nsys, "export", "--type=sqlite", "--force-overwrite=true",
                        "--output", str(sqlite_path), str(args.trace)], check=True)
    summary, kernels = attribute(sqlite_path)
    (args.trace.parent / "decode_profile.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (args.trace.parent / "decode_kernels.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(("gpu", "category", "kernel", "ms_sum"))
        for (device, family, name), duration in kernels.most_common():
            writer.writerow((device, family, name, duration / 1e6))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
