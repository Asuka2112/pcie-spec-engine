#!/usr/bin/env python3
"""Summarize complete baseline matrices from the original request timestamps."""

import argparse
from collections import defaultdict
import csv
import itertools
import json
from pathlib import Path
import statistics

from baseline import percentile


def read_jsonl(path):
    with path.open() as handle:
        for line in handle:
            yield json.loads(line)


def summarize_run(path):
    config = json.loads((path / "config.json").read_text())
    result = list(read_jsonl(path / "requests.jsonl"))
    expected = set(itertools.product(config["contexts"], config["batches"], range(config["repeats"])))
    actual = [(cell["context"], cell["batch"], cell["repeat"]) for cell in result]
    if set(actual) != expected or len(actual) != len(expected):
        raise ValueError(f"Incomplete or duplicated result cells in {path}")
    max_memory = defaultdict(int)
    telemetry_path = path / "gpus.jsonl"
    if telemetry_path.is_file():
        for gpu in read_jsonl(telemetry_path):
            index, used = gpu["index"], gpu["memory.used"]
            if used.isdigit():
                max_memory[index] = max(max_memory[index], int(used))
    for context, batch in itertools.product(config["contexts"], config["batches"]):
        samples = [cell for cell in result if (cell["context"], cell["batch"]) == (context, batch)]
        requests = [req for cell in samples for req in cell["requests"]]
        if len(requests) != batch * config["repeats"]:
            raise ValueError(f"Invalid request count for {(context, batch)} in {path}")
        ttft = [req["ttft_ms"] for req in requests]
        tpot = [req["tpot_ms"] for req in requests]
        yield {
            "run": path.name, "model": config["model"], "tp": config["tp"], "dp": config["dp"],
            "precision": config["precision"], "graph": config["graph"], "context": context,
            "concurrency": batch, "repeats": len(samples), "measured_requests": len(requests),
            "ttft_mean_ms": statistics.mean(ttft), "ttft_p95_ms": percentile(ttft, 0.95),
            "ttft_p99_ms": percentile(ttft, 0.99), "tpot_mean_ms": statistics.mean(tpot),
            "tpot_p95_ms": percentile(tpot, 0.95), "tpot_p99_ms": percentile(tpot, 0.99),
            "output_tokens_s_mean": statistics.mean(cell["output_tokens_per_s"] for cell in samples),
            "gpu_indices": ",".join(map(str, config["gpu_indices"])),
            "run_sampled_peak_mib": max(max_memory.values(), default=None),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--csv", type=Path, required=True)
    args = parser.parse_args()
    rows = [row for path in args.runs for row in summarize_run(path)]
    with args.csv.open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
