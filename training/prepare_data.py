#!/usr/bin/env python3
"""Normalize small deterministic subsets of the public training and evaluation splits."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pair(prompt, answer):
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    src = args.source
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(domain, split, examples, limit):
        for identity, messages in list(examples)[:limit]:
            rows.append({"id": str(identity), "domain": domain, "split": split, "messages": messages})

    for source, split, limit in (("train", "train", 96), ("test", "validation", 16)):
        payload = json.loads((src / f"ultrachat_{source}.json").read_text())
        add("chat", split, ((r["row"]["prompt_id"], r["row"]["messages"][:2])
                            for r in payload["rows"] if len(r["row"]["messages"]) >= 2), limit)
    mbpp = read_rows(src / "mbpp.jsonl")
    for lower, upper, split, limit in ((601, 974, "train", 128), (511, 600, "validation", 16)):
        add("code", split, ((r["task_id"], pair(r["text"], r["code"]))
                           for r in mbpp if lower <= r["task_id"] <= upper), limit)
    for source, split, limit in (("train", "train", 128), ("test", "validation", 16)):
        add("math", split, ((i, pair(r["question"], r["answer"]))
                            for i, r in enumerate(read_rows(src / f"gsm8k_{source}.jsonl"))), limit)
    add("chat", "evaluation", ((r["question_id"], [{"role": "user", "content": r["turns"][0]}])
                               for r in read_rows(src / "mtbench.jsonl")), 8)
    add("code", "evaluation", ((r["task_id"], [{"role": "user", "content": r["prompt"]}])
                               for r in read_rows(src / "humaneval.jsonl.gz")), 8)
    add("math", "evaluation", ((i, [{"role": "user", "content": r["question"]}])
                               for i, r in enumerate(read_rows(src / "gsm8k_test.jsonl"))
                               if i >= 16), 8)
    counts = Counter(f"{r['domain']}/{r['split']}" for r in rows)
    assert len(counts) == 9 and min(counts.values()) >= 8
    with (args.out / "prompts.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(src.iterdir()) if p.is_file()}
    report = {"counts": dict(counts), "sha256": sources}
    (args.out / "dataset_manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
