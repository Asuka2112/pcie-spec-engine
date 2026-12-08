#!/usr/bin/env python3
"""Train general and specialist draft heads with a fixed three-token rollout."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import torch

from spec_engine.draft import DraftHead


def online_features(model_path, data_path, horizon):
    # In-process teacher extraction. No features are written to disk.
    from extract_features import feature_examples
    from spec_engine.teacher import Teacher

    teacher = Teacher(model_path)
    data = [json.loads(line) for line in data_path.read_text().splitlines()]
    items = defaultdict(list)
    for domain, split, features, parents, labels in feature_examples(
        teacher, data, max_length=160, batch_size=2, horizon=horizon, stride=4,
    ):
        items[f"{domain}/{split}"].append((features, parents, labels))
    metadata = {"hidden_size": teacher.hidden_size, "vocab_size": teacher.vocab_size,
                "layers_zero_based": teacher.layer_indices}
    teacher.close()
    del teacher
    torch.cuda.empty_cache()
    return {"metadata": metadata,
            "features": {key: [torch.cat(x) for x in zip(*rows, strict=True)]
                         for key, rows in items.items()}}


def batch(store, rows, device):
    return [array[rows].to(device, non_blocking=True) for array in store]


@torch.no_grad()
def validate(model, store, device):
    totals = torch.zeros(5)
    model.eval()
    for start in range(0, len(store[0]), 64):
        x, tokens, labels = batch(store, slice(start, start + 64), device)
        logits = model.rollout(x, tokens)
        local = model.local_labels(labels)
        valid = local != -100
        top = model.token_ids[logits.topk(min(5, model.token_ids.numel()), dim=-1).indices]
        totals += torch.stack([
            model.objective(logits, labels) * valid.sum(),
            valid.sum(),
            (top[..., 0] == labels).sum(),
            (top == labels.unsqueeze(-1)).any(-1).sum(),
            torch.tensor(labels.numel(), device=device),
        ]).cpu().float()
    loss, coverage, top1, top5, n = map(float, totals)
    return {"loss": loss / max(coverage, 1), "coverage": coverage / n,
            "top1": top1 / n, "top5": top5 / n, "target_labels": int(n)}


def fit(model, train, validation, *, steps, args, domain, metrics):
    device = model.token_ids.device
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    rng = torch.Generator().manual_seed(args.seed)
    started = time.perf_counter()

    def report(step, train_loss):
        row = {"domain": domain, "step": step, "train_loss": train_loss,
               "elapsed_sec": time.perf_counter() - started, **validate(model, validation, device)}
        print(json.dumps(row), flush=True)
        metrics.write(json.dumps(row) + "\n")
        metrics.flush()

    report(0, None)
    for step in range(1, steps + 1):
        model.train()
        indices = torch.randint(len(train[0]), (args.batch_size,), generator=rng)
        x, tokens, labels = batch(train, indices, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model.objective(model.rollout(x, tokens), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step % args.log_every == 0 or step == steps:
            report(step, float(loss.detach().cpu()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--features", type=Path)
    modes.add_argument("--online-model", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, required=True)
    parser.add_argument("--base-steps", type=int, default=300)
    parser.add_argument("--finetune-steps", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--vocab-budget", type=int, default=8192)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=420)
    args = parser.parse_args()
    if args.online_model and not args.data:
        parser.error("--online-model requires --data")
    if not torch.cuda.is_available():
        parser.error("Use the guarded CUDA launcher for training.")
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    data = (torch.load(args.features, map_location="cpu", weights_only=True) if args.features else
            online_features(args.online_model, args.data, horizon=3))
    meta, stores = data["metadata"], data["features"]
    target_labels = torch.cat([rows[2].flatten() for key, rows in stores.items() if key.endswith("/train")])
    ids, counts = target_labels.unique(return_counts=True)
    candidates = ids[counts.topk(min(args.vocab_budget, ids.numel())).indices]
    device = torch.device("cuda:0")
    args.output.mkdir(parents=True, exist_ok=True)
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    model = DraftHead(meta["hidden_size"], meta["vocab_size"], candidates, args.width).to(device)
    with args.metrics.open("x") as metrics:
        fit(model, stores["chat/train"], stores["chat/validation"],
            steps=args.base_steps, args=args, domain="chat", metrics=metrics)
        general = args.output / "general.pt"
        model.checkpoint(general, layers=meta["layers_zero_based"])
        for domain in ("code", "math"):
            specialist, _ = DraftHead.from_checkpoint(general, device)
            fit(specialist, stores[f"{domain}/train"], stores[f"{domain}/validation"],
                steps=args.finetune_steps, args=args, domain=domain, metrics=metrics)
            specialist.checkpoint(args.output / f"{domain}.pt", layers=meta["layers_zero_based"])


if __name__ == "__main__":
    main()
