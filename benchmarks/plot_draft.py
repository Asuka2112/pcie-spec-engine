#!/usr/bin/env python3
"""Plot held-out draft loss and top-five accuracy from training JSONL."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = defaultdict(list)
    for line in args.metrics.read_text().splitlines():
        row = json.loads(line)
        groups[row["domain"]].append(row)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), layout="constrained")
    for name, color in (("chat", "#2563eb"), ("code", "#047857"), ("math", "#b45309")):
        rows = groups[name]
        steps = [row["step"] for row in rows]
        for axis, metric, scale in zip(axes, ("loss", "top5"), (1, 100)):
            axis.plot(steps, [scale * row[metric] for row in rows], color=color,
                      label=name.title(), linewidth=2, marker="o", markersize=4)
    for axis, title, ylabel in zip(axes, ("Held-out loss", "Held-out top-5 accuracy"),
                                   ("Cross-entropy", "Accuracy (%)")):
        axis.set(title=title, xlabel="Training step", ylabel=ylabel)
        axis.grid(alpha=0.18)
        axis.spines[["right", "top"]].set_visible(False)
        axis.legend(frameon=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor="white")


if __name__ == "__main__":
    main()
