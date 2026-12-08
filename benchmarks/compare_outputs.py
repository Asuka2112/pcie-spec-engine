#!/usr/bin/env python3
"""Compare greedy output token IDs between paired benchmark runs."""

import argparse
import json
from pathlib import Path


def records(path):
    rows = {}
    with path.open() as stream:
        for line in stream:
            cell = json.loads(line)
            key = (cell["context"], cell["batch"], cell["repeat"], cell["seed"])
            for request in cell["requests"]:
                rows[key + (request["request_index"],)] = request["token_ids"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("speculative", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    native, candidate = records(args.native), records(args.speculative)
    missing = candidate.keys() - native.keys()
    if not candidate or missing:
        raise RuntimeError("The speculative run and native reference must have paired requests.")
    mismatches = []
    count = sum(map(len, candidate.values()))
    same = 0
    for key, actual in candidate.items():
        expected = native[key][:len(actual)]
        equal = sum(a == b for a, b in zip(actual, expected))
        same += equal
        if equal != len(actual) or len(expected) != len(actual):
            mismatches.append({"request_key": key, "native": expected, "speculative": actual})
    report = {"paired_requests": len(candidate), "tokens": count, "matching_tokens": same,
              "exact": not mismatches, "mismatches": mismatches}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "mismatches"}, indent=2))
    return int(bool(mismatches))


if __name__ == "__main__":
    raise SystemExit(main())
