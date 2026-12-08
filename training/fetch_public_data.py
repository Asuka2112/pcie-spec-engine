#!/usr/bin/env python3
"""Fetch the public source rows used by the draft experiment."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen


HF = "https://datasets-server.huggingface.co/rows?dataset=HuggingFaceH4%2Fultrachat_200k&config=default"
RAW = "https://raw.githubusercontent.com"
SOURCES = {
    "ultrachat_train.json": HF + "&split=train_sft&offset=0&length=100",
    "ultrachat_test.json": HF + "&split=test_sft&offset=0&length=32",
    "mbpp.jsonl": RAW + "/google-research/google-research/cd1487a47bbe6d08ab025cd7a522ca3da0c79a58/mbpp/mbpp.jsonl",
    "gsm8k_train.jsonl": RAW + "/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/train.jsonl",
    "gsm8k_test.jsonl": RAW + "/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl",
    "humaneval.jsonl.gz": RAW + "/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz",
    "mtbench.jsonl": RAW + "/lm-sys/FastChat/587d5cfa1609a43d192cedb8441cac3c17db105d/fastchat/llm_judge/data/mt_bench/question.jsonl",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expected = (json.loads(args.manifest.read_text())["sha256"] if args.manifest else {})

    def download(item):
        name, url = item
        path = args.output / name
        payload = path.read_bytes() if path.exists() else None
        if payload is None:
            with urlopen(url, timeout=60) as response:
                payload = response.read()
        actual = hashlib.sha256(payload).hexdigest()
        if name in expected and actual != expected[name]:
            raise ValueError(f"{name} differs from the experiment manifest (SHA-256 {actual}).")
        if not path.exists():
            temporary = path.with_suffix(path.suffix + ".partial")
            temporary.write_bytes(payload)
            temporary.replace(path)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(download, SOURCES.items()))


if __name__ == "__main__":
    main()
