#!/usr/bin/env python3
"""Compare packed and canonical target logits at the first speculative root."""

import argparse
import json
from pathlib import Path

import torch
from spec_engine.draft import DraftHead
from spec_engine.teacher import Teacher
from spec_engine.tree import grow_tree, verification_layout


def top(logits):
    values, ids = logits.float().topk(5)
    return list(zip(ids.tolist(), values.tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    args = parser.parse_args()
    target = Teacher(args.model, attention="eager")
    row = next(row for row in map(json.loads, args.data.read_text().splitlines())
               if row["split"] == "evaluation")
    prompt = target.encode(row["messages"], generation=True)[-256:]
    y, features = target.forward(torch.tensor([prompt]))
    root = int(y[0, -1].argmax())
    head, _ = DraftHead.from_checkpoint(args.draft, target.device)
    nodes = grow_tree(head, features[0, -1], root, depth=4, top_k=1, budget=4)
    mask, positions = verification_layout(len(prompt), nodes, dtype=torch.bfloat16)
    canonical, reference_features = target.forward(torch.tensor([prompt + [root]]))
    packed_tokens = torch.tensor([prompt + [node.token for node in nodes]])
    packed, packed_features = target.forward(packed_tokens, attention_mask=mask, positions=positions)
    native_chain, _ = target.forward(packed_tokens)
    index = len(prompt)
    delta = canonical[0, -1].float() - packed[0, index].float()
    print(json.dumps({
        "domain": row["domain"], "sample": row["id"], "prompt_tokens": len(prompt), "root": root,
        "canonical_top5": top(canonical[0, -1]), "packed_root_top5": top(packed[0, index]),
        "native_extended_chain_top5": top(native_chain[0, index]),
        "max_logit_abs_diff": float(delta.abs().max()),
        "mean_logit_abs_diff": float(delta.abs().mean()),
        "mask_vs_native_extended_max_logit_diff": float((packed[0, index] - native_chain[0, index]).abs().max()),
        "feature_max_abs_diff_by_tap": (reference_features[0, -1].float() -
                                        packed_features[0, index].float()).reshape(3, -1).abs().amax(1).tolist(),
    }, indent=2))


if __name__ == "__main__":
    main()
