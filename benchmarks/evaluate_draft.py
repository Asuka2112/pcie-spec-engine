#!/usr/bin/env python3
"""Measure real draft acceptance and verify greedy equivalence to the frozen target."""

import argparse
import collections
import itertools
import json
from pathlib import Path

import torch

from spec_engine.draft import DraftHead
from spec_engine.teacher import Teacher
from spec_engine.tree import accept_path, draw, grow_tree, verification_layout


TOPOLOGIES = {
    "chain": (4, 1, 4),
    "tree-d3-k2": (3, 2, 6),
    "tree-d5-k4": (5, 4, 12),
}


@torch.inference_mode()
def greedy_target(teacher, prompt, n_tokens):
    tokens = list(prompt)
    for _ in range(n_tokens):
        logits, _ = teacher.forward(torch.tensor([tokens]))
        tokens.append(int(logits[0, -1].argmax().item()))
    return tokens[len(prompt):]


@torch.inference_mode()
def speculative(teacher, head, prompt, n_tokens, topology, temperature, seed, greedy_margin):
    tokens = list(prompt)
    depth, top_k, budget = topology
    rng = torch.Generator().manual_seed(seed)
    logits, features = teacher.forward(torch.tensor([tokens]))
    known = draw(logits[0, -1], temperature, rng)
    prior = features[0, -1]
    accepted = 0
    rounds = 0
    drafted = 0
    canonical_rows = 0
    while len(tokens) - len(prompt) < n_tokens:
        pending = n_tokens - (len(tokens) - len(prompt))
        draft = grow_tree(head, prior, known, depth=depth, top_k=top_k, budget=budget)
        base = len(tokens)
        mask, positions = verification_layout(base, draft, dtype=torch.bfloat16)
        logits, features = teacher.forward(torch.tensor([tokens + [node.token for node in draft]]),
                                           attention_mask=mask, positions=positions)
        def check_greedy(row_logits, indices):
            nonlocal canonical_rows
            best = row_logits.float().topk(2).values
            if float(best[0] - best[1]) > greedy_margin:
                return int(row_logits.argmax().item())
            canonical_rows += 1
            path = tokens + [draft[i].token for i in indices]
            reference, _ = teacher.forward(torch.tensor([path]))
            return int(reference[0, -1].argmax().item())

        visited, known = accept_path(draft, logits[0, base:], temperature=temperature,
                                     generator=rng, remaining=pending, greedy_check=check_greedy)
        tokens.extend(draft[i].token for i in visited)
        prior = features[0, base + visited[-1]]
        accepted += len(visited) - 1
        drafted += len(draft) - 1
        rounds += 1
    return {"tokens": tokens[len(prompt):], "accepted_draft_tokens": accepted,
            "drafted_tokens": drafted, "verification_rounds": rounds,
            "mean_accept_length": accepted / rounds, "greedy_canonical_rows": canonical_rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-domain", type=int, default=4)
    parser.add_argument("--new-tokens", type=int, default=12)
    parser.add_argument("--max-prompt", type=int, default=256)
    parser.add_argument("--temperatures", default="0.0,0.6,1.0")
    parser.add_argument("--greedy-margin", type=float, default=0.5)
    args = parser.parse_args()
    temperatures = [float(value) for value in args.temperatures.split(",")]
    teacher = Teacher(args.model, attention="eager")
    heads = {}
    for name in ("general", "code", "math"):
        heads[name], layers = DraftHead.from_checkpoint(args.checkpoints / f"{name}.pt", teacher.device)
        assert tuple(layers) == teacher.layer_indices
    subsets = collections.defaultdict(list)
    for line in args.data.read_text().splitlines():
        row = json.loads(line)
        if row["split"] == "evaluation" and len(subsets[row["domain"]]) < args.per_domain:
            subsets[row["domain"]].append(row)
    args.output.mkdir(parents=True, exist_ok=True)
    aggregates = collections.defaultdict(collections.Counter)
    with (args.output / "acceptance.jsonl").open("x") as raw:
        for domain, rows in subsets.items():
            modes = ("general",) if domain == "chat" else ("general", domain)
            for sample, row in enumerate(rows):
                prompt = teacher.encode(row["messages"], generation=True)[-args.max_prompt:]
                baseline = greedy_target(teacher, prompt, args.new_tokens) if 0 in temperatures else None
                for name, topology, temperature in itertools.product(modes, TOPOLOGIES, temperatures):
                    result = speculative(teacher, heads[name], prompt, args.new_tokens,
                                         TOPOLOGIES[topology], temperature, seed=990 + sample,
                                         greedy_margin=args.greedy_margin)
                    entry = {"domain": domain, "id": row["id"], "draft": name,
                             "topology": topology, "temperature": temperature, **result}
                    if temperature == 0:
                        entry["target_tokens"] = baseline
                        entry["greedy_exact"] = result["tokens"] == baseline
                    raw.write(json.dumps(entry) + "\n")
                    raw.flush()
                    if temperature == 0 and not entry["greedy_exact"]:
                        raise RuntimeError(f"Greedy output diverged for {domain}/{row['id']} {topology}.")
                    group = aggregates[domain, name, topology, temperature]
                    group.update(samples=1, accepted=result["accepted_draft_tokens"],
                                 rounds=result["verification_rounds"],
                                 greedy_canonical_rows=result["greedy_canonical_rows"])
            print(f"Completed {domain}: {len(rows)} held-out examples", flush=True)
    summary = [
        {"domain": domain, "draft": name, "topology": topology, "temperature": temp,
         **totals, "mean_accept_length": totals["accepted"] / totals["rounds"]}
        for (domain, name, topology, temp), totals in sorted(aggregates.items())
    ]
    (args.output / "acceptance_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    teacher.close()


if __name__ == "__main__":
    main()
