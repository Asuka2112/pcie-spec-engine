#!/usr/bin/env python3
"""Run and summarize matched, order-counterbalanced TP4 inference experiments."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from baseline import ROOT, parse_ints, percentile

VARIANTS = ("bf16", "fp8", "fp8-spec", "fp8-spec-graph", "fp8-spec-graph-kernels")
ORDER = ((0, 1, 2, 3, 4), (4, 3, 2, 1, 0), (1, 3, 0, 4, 2), (2, 4, 0, 3, 1))
SPEC_SETTINGS = {
    "MINISGL_SPEC_DEPTH": "5",
    "MINISGL_SPEC_TOP_K": "4",
    "MINISGL_SPEC_BUDGET": "12",
}


def read_jsonl(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def file_digest(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
        return digest.hexdigest()


def source_fingerprints():
    source_roots = ("src", "kernels", "third_party/mini-sglang/python")
    paths = [
        path for folder in source_roots for path in (ROOT / folder).rglob("*")
        if path.is_file() and path.suffix in {".py", ".cu", ".cc", ".cpp", ".h", ".cuh"}
    ]
    paths += [ROOT / f for f in (
        "benchmarks/baseline.py", "benchmarks/full_eval.py",
        "scripts/run_full_eval.sh", "scripts/with_gpus.py", "scripts/runtime_env.sh",
    )]
    return {path.relative_to(ROOT).as_posix(): file_digest(path) for path in sorted(paths)}


def plan(args):
    return {
        "model": args.model.name,
        "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": file_digest(args.checkpoint),
        "source_sha256": source_fingerprints(),
        "batches": list(args.batches), "contexts": list(args.contexts),
        "gpu_indices": list(args.devices), "output_tokens": args.output_tokens,
        "warmup_context": args.warmup_context, "memory_ratio": args.memory_ratio,
        "draft_settings": SPEC_SETTINGS, "graph_policy": "one request with a complete tree",
        "blocks": [
            {"id": block + 1, "seed": args.seed + 1_000_003 * block,
             "order": [VARIANTS[index] for index in ORDER[block % len(ORDER)]]}
            for block in range(args.rounds)
        ],
    }


def run_variant(args, block, variant, position):
    run = args.output / f"block-{block['id']:02d}" / variant
    if (run / "completed.json").is_file():
        return 0
    run.parent.mkdir(exist_ok=True)
    log = run.with_suffix(".log")
    if run.exists() or log.exists():
        # Keep an interrupted run separate. It never contributes to the summary.
        failed = args.output / "attempts" / f"{run.parent.name}-{variant}-{time.time_ns()}"
        failed.mkdir(parents=True)
        if run.exists():
            run.rename(failed / "data")
        if log.exists():
            log.rename(failed / "run.log")

    i = VARIANTS.index(variant)
    env = dict(
        os.environ, **SPEC_SETTINGS,
        NCCL_P2P_DISABLE="1", NCCL_SHM_DISABLE="0",
        MINISGL_DISABLE_OVERLAP_SCHEDULING="1", MINISGL_FP8_COMM="0",
        MINISGL_SPEC_CHECKPOINT=str(args.checkpoint) if i >= 2 else "",
        MINISGL_SPEC_GRAPH=str(int(i >= 3)),
        MINISGL_TRITON_TREE=str(int(i == 4)), MINISGL_TRITON_FP8_NORM=str(int(i == 4)),
        MINISGL_SPEC_STATS=str(run / "spec-stats.jsonl") if i >= 2 else "",
    )
    command = [
        sys.executable, str(ROOT / "benchmarks/baseline.py"),
        "--output", str(run), "--model", str(args.model),
        "--tp", "4", "--dp", "1", "--graph", "0",
        "--precision", "fp8" if i else "bf16",
        "--devices", ",".join(map(str, args.devices)),
        "--wait-seconds", str(args.wait_seconds),
        "--batches", ",".join(map(str, args.batches)),
        "--contexts", ",".join(map(str, args.contexts)),
        "--warmup-context", str(args.warmup_context), "--seed", str(block["seed"]),
        "--output-tokens", str(args.output_tokens), "--memory-ratio", str(args.memory_ratio),
        "--port", str(args.port),
    ]
    started = datetime.now(timezone.utc).isoformat()
    print(f"{started} block {block['id']} [{position}/{len(VARIANTS)}] {variant}", flush=True)
    with log.open("x") as stream:
        status = subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
    if status:
        print(f"Benchmark returned {status}. See {log}.", file=sys.stderr, flush=True)
        return status
    data = read_jsonl(run / "requests.jsonl")
    if len(data) != len(args.contexts) * len(args.batches):
        raise RuntimeError(f"Incomplete measurement in {run}")
    write_json(run / "completed.json", {
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "position": position, "cells": len(data),
    })
    return 0


def stats(prefix, values):
    return {
        f"{prefix}_mean": statistics.mean(values),
        f"{prefix}_p95": percentile(values, 0.95),
        f"{prefix}_p99": percentile(values, 0.99),
    }


def paired_tokens(before, after):
    left = {r["request_index"]: r["token_ids"] for r in before["requests"]}
    right = {r["request_index"]: r["token_ids"] for r in after["requests"]}
    if before["seed"] != after["seed"] or left.keys() != right.keys():
        raise RuntimeError("Paired arms use different workload seeds or request IDs.")
    matching = tokens = exact = 0
    for key, expected in left.items():
        actual = right[key]
        matching += sum(a == b for a, b in zip(expected, actual, strict=True))
        tokens += len(expected)
        exact += expected == actual
    return matching, tokens, exact


def summarize(output, manifest):
    cells = list(itertools.product(manifest["contexts"], manifest["batches"]))
    collected = {}
    for block in manifest["blocks"]:
        for variant in VARIANTS:
            run = output / f"block-{block['id']:02d}" / variant
            completion = json.loads((run / "completed.json").read_text())
            config = json.loads((run / "config.json").read_text())
            raw = read_jsonl(run / "requests.jsonl")
            gpus = read_jsonl(run / "gpus.jsonl")
            lookup = {(row["context"], row["batch"]): row for row in raw}
            if (list(lookup) != cells or len(raw) != len(cells)
                    or completion["cells"] != len(cells)
                    or config["gpu_indices"] != manifest["gpu_indices"]
                    or not gpus or {int(row["index"]) for row in gpus} != set(manifest["gpu_indices"])
                    or completion["position"] != block["order"].index(variant) + 1):
                raise RuntimeError(f"Run does not match the plan or telemetry is missing: {run}")
            for context, batch in cells:
                row = lookup[context, batch]
                if (row["seed"] != block["seed"] + 10 * context + batch
                        or len(row["requests"]) != batch
                        or any(len(r["token_ids"]) != manifest["output_tokens"] for r in row["requests"])):
                    raise RuntimeError(f"Incomplete or mismatched requests in {run} at {(context, batch)}.")
            collected[block["id"], variant] = lookup, gpus

    summary = []
    paired = []
    for context, batch in cells:
        sampled = {}
        for variant in VARIANTS:
            runs = [collected[block["id"], variant] for block in manifest["blocks"]]
            rows = [lookup[context, batch] for lookup, _ in runs]
            sampled[variant] = rows
            requests = [request for row in rows for request in row["requests"]]
            telemetry = [gpu for _, gpus in runs for gpu in gpus]
            summary.append({
                "variant": variant, "context": context, "concurrency": batch,
                "blocks": len(rows), "requests": len(requests),
                **stats("ttft_ms", [x["ttft_ms"] for x in requests]),
                **stats("tpot_ms", [x["tpot_ms"] for x in requests]),
                **stats("output_tokens_s", [x["output_tokens_per_s"] for x in rows]),
                "output_tokens_s_p05": percentile([x["output_tokens_per_s"] for x in rows], 0.05),
                "variant_run_peak_mib": max(int(gpu["memory.used"]) for gpu in telemetry),
                "variant_run_peak_c": max(int(gpu["temperature.gpu"]) for gpu in telemetry),
            })
        for before, after in zip(VARIANTS, VARIANTS[1:]):
            for block, a, b in zip(manifest["blocks"], sampled[before], sampled[after], strict=True):
                matching, tokens, exact = paired_tokens(a, b)
                paired.append({
                    "context": context, "concurrency": batch, "block": block["id"],
                    "before": before, "after": after,
                    "ttft_change_ms": b["ttft_mean_ms"] - a["ttft_mean_ms"],
                    "tpot_change_ms": b["tpot_mean_ms"] - a["tpot_mean_ms"],
                    "tpot_ratio": a["tpot_mean_ms"] / b["tpot_mean_ms"],
                    "throughput_change_tokens_s": b["output_tokens_per_s"] - a["output_tokens_per_s"],
                    "throughput_ratio": b["output_tokens_per_s"] / a["output_tokens_per_s"],
                    "matching_tokens": matching, "tokens": tokens, "exact_requests": exact,
                })
    write_csv(output / "summary.csv", summary)
    write_csv(output / "paired.csv", paired)
    print(f"Summarized {len(summary)} rows and {len(paired)} matched comparisons.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cache = Path(os.getenv("MODELSCOPE_CACHE", Path.home() / ".cache/modelscope/hub"))
    parser.add_argument("--model", type=Path, default=cache / "models/Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".cache/draft-data/checkpoints/general.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batches", type=parse_ints, default=(1, 4, 16, 32))
    parser.add_argument("--contexts", type=parse_ints, default=(512, 2048, 8192))
    parser.add_argument("--devices", type=lambda s: tuple(map(int, s.split(","))), default=(0, 1, 2, 3))
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--output-tokens", type=int, default=16)
    parser.add_argument("--warmup-context", type=int, default=512)
    parser.add_argument("--seed", type=int, default=8021)
    parser.add_argument("--memory-ratio", type=float, default=0.85)
    parser.add_argument("--port", type=int, default=32080)
    parser.add_argument("--wait-seconds", type=int, default=2700)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.summarize_only:
        summarize(args.output, json.loads((args.output / "plan.json").read_text()))
        return 0
    if (not args.model.is_dir() or not args.checkpoint.is_file() or not 1 <= args.rounds
            or len(args.devices) != 4 or len(set(args.devices)) != 4
            or not 0 <= args.warmup_context <= max(args.contexts)
            or args.output_tokens < 2 or not 0 < args.memory_ratio < 1
            or len(set(args.contexts)) != len(args.contexts) or len(set(args.batches)) != len(args.batches)):
        parser.error("Provide a local target, draft checkpoint, 4 distinct GPUs and a valid workload.")
    args.model, args.checkpoint = args.model.resolve(), args.checkpoint.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".full-eval.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.output / "plan.json"
        manifest = plan(args)
        if path.exists():
            if json.loads(path.read_text()) != manifest:
                parser.error("Resume with the identical workload, checkpoint and source, or choose a new output.")
        else:
            write_json(path, manifest)
        for block in manifest["blocks"]:
            for position, variant in enumerate(block["order"], 1):
                if status := run_variant(args, block, variant, position):
                    return status
        summarize(args.output, manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
