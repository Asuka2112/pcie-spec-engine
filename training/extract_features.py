#!/usr/bin/env python3
"""Cache target-layer activations with next-token teacher labels."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import torch

from spec_engine.teacher import Teacher


def feature_examples(teacher, data, *, max_length, batch_size, horizon, stride):
    grouped = defaultdict(list)
    for row in data:
        if row["split"] != "evaluation":
            tokens = teacher.encode(row["messages"])[:max_length]
            if len(tokens) > horizon + 2:
                grouped[row["domain"], row["split"]].append(tokens)
    offsets = torch.arange(1, horizon + 1)
    for (domain, split), examples in grouped.items():
        for offset in range(0, len(examples), batch_size):
            batch = examples[offset:offset + batch_size]
            width = max(map(len, batch))
            blank = teacher.tokenizer.pad_token_id or teacher.tokenizer.eos_token_id
            tokens = torch.full((len(batch), width), blank, dtype=torch.long)
            mask = torch.zeros_like(tokens)
            for i, sequence in enumerate(batch):
                tokens[i, :len(sequence)] = torch.tensor(sequence)
                mask[i, :len(sequence)] = 1
            logits, features = teacher.forward(tokens, attention_mask=mask)
            labels = logits.argmax(-1).cpu()
            for i, sequence in enumerate(batch):
                start = torch.arange(0, len(sequence) - horizon - 1, stride)
                rollout = start[:, None] + offsets
                yield domain, split, features[i, start], tokens[i, rollout], labels[i, rollout]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--stride", type=int, default=4)
    args = parser.parse_args()
    data = [json.loads(line) for line in args.data.read_text().splitlines()]
    teacher = Teacher(args.model)
    items = defaultdict(list)
    for domain, split, inputs, tokens, labels in feature_examples(
        teacher, data, max_length=args.max_length, batch_size=args.batch_size,
        horizon=args.horizon, stride=args.stride,
    ):
        items[f"{domain}/{split}"].append((inputs, tokens, labels))
    packed = {key: [torch.cat(parts) for parts in zip(*rows, strict=True)]
              for key, rows in items.items()}
    metadata = {
        "layers_zero_based": teacher.layer_indices, "hidden_size": teacher.hidden_size,
        "vocab_size": teacher.vocab_size, "horizon": args.horizon,
        "max_length": args.max_length, "stride": args.stride,
        "placement": {key: str(value) for key, value in teacher.model.hf_device_map.items()},
        "feature_rows": {key: len(value[0]) for key, value in packed.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"metadata": metadata, "features": packed}, args.output)
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata["feature_rows"], indent=2))
    teacher.close()


if __name__ == "__main__":
    main()
