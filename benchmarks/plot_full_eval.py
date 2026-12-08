#!/usr/bin/env python3
"""Build the publication figures from the checked-in RTX 4090 experiment records."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
COLORS = ["#314866", "#78568B", "#A35833", "#287D82", "#15624A"]
ARMS = {
    "bf16": "BF16 native",
    "fp8": "+ FP8",
    "fp8-spec": "+ SpecDecode",
    "fp8-spec-graph": "+ Verify graph",
    "fp8-spec-graph-kernels": "+ Custom kernels",
}
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titleweight": "bold", "axes.labelcolor": "#283443",
    "axes.edgecolor": "#87919C", "text.color": "#172A3D", "grid.color": "#CDD7DF",
    "grid.alpha": 0.6, "figure.facecolor": "white", "axes.facecolor": "white",
}


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def save(fig, path):
    fig.savefig(path, dpi=175, bbox_inches="tight", pad_inches=0.24)
    plt.close(fig)


def title(fig, heading, subtitle):
    fig.text(0.02, 1.015, heading, fontsize=18, weight="bold", ha="left", va="top")
    fig.text(0.02, 0.964, subtitle, fontsize=10, ha="left", va="top", color="#43576B")


def end_to_end(summary_path, output):
    with summary_path.open() as stream:
        rows = list(csv.DictReader(stream))
    table = {(r["variant"], int(r["context"]), int(r["concurrency"])): r for r in rows}
    contexts = sorted({key[1] for key in table})
    batches = sorted({key[2] for key in table})
    blocks = int(rows[0]["blocks"])
    figure, axes = plt.subplots(2, len(contexts), figsize=(4 * len(contexts), 7.1),
                               sharex="col", sharey="row", squeeze=False)
    for col, context in enumerate(contexts):
        for row, (metric, label) in enumerate((
            ("output_tokens_s_mean", "Output tokens/s"), ("tpot_ms_mean", "TPOT (ms/token)"),
        )):
            ax = axes[row, col]
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ticks = (2, 4, 8, 16, 32, 64) if row == 0 else (20, 50, 100, 200, 500, 1000, 2000, 5000)
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:,.0f}"))
            ax.grid(axis="y")
            ax.set_xticks(batches, labels=[str(batch) for batch in batches])
            if not row:
                ax.set_title(f"{context:,} input tokens", loc="left", pad=10)
            if not col:
                ax.set_ylabel(label)
            if row:
                ax.set_xlabel("Client concurrency")
            for (variant, name), color, marker in zip(ARMS.items(), COLORS, ("o", "s", "^", "D", "P")):
                values = [float(table[variant, context, batch][metric]) for batch in batches]
                ax.plot(batches, values, marker=marker, linewidth=1.9, markersize=5, color=color, label=name)
    legend_handles, legend_labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(legend_handles, legend_labels, loc="lower center", ncol=len(ARMS),
                  bbox_to_anchor=(0.5, 0.015), frameon=False)
    figure.subplots_adjust(top=0.865, bottom=0.16, left=0.09, right=0.97, wspace=0.16, hspace=0.21)
    title(figure, "Five matched inference configurations",
          f"Qwen2.5-32B-Instruct on 4 × RTX 4090 · {blocks} counterbalanced blocks · Arithmetic means")
    save(figure, output / "end_to_end.png")


def acceptance(raw, output):
    rows = json.loads((raw / "draft/evaluation/acceptance_summary.json").read_text())
    table = {(x["domain"], x["draft"], x["topology"], x["temperature"]): x["mean_accept_length"]
             for x in rows}
    figure, axes = plt.subplots(1, 3, figsize=(11.8, 4.75), sharey=True)
    topologies = ["chain", "tree-d3-k2", "tree-d5-k4"]
    temperatures = (0.0, 0.6, 1.0)
    for ax, domain, heading in zip(axes, ("chat", "code", "math"), ("Chat", "Code", "Math")):
        drafts = ("general",) if domain == "chat" else ("general", domain)
        ax.set_title(heading, loc="left", pad=10)
        ax.set_xticks(range(3), ["Chain\nD4 K1 N4", "Tree\nD3 K2 N6", "Tree\nD5 K4 N12"])
        ax.grid(axis="y")
        ax.set_axisbelow(True)
        ax.margins(x=0.14)
        for temp, color, marker in zip(temperatures, COLORS[:3], ("o", "s", "^")):
            for draft in drafts:
                values = [table[domain, draft, topology, temp] for topology in topologies]
                specialized = draft != "general"
                ax.plot(range(3), values, color=color, marker=marker, linewidth=1.8,
                        linestyle="--" if specialized else "-",
                        markerfacecolor="white" if specialized else color,
                        label=f"T = {temp:.1f}" if not specialized else None)
    axes[0].set_ylabel("Accepted extra tokens / verification round")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.015))
    figure.subplots_adjust(top=0.78, bottom=0.23, left=0.115, right=0.975, wspace=0.22)
    title(figure, "Draft acceptance by domain and tree topology",
          "Four held-out prompts per domain · Solid: general head · Dashed: domain-tuned head")
    save(figure, output / "draft_acceptance.png")


def communication(raw, output):
    profile = json.loads((raw / "baseline/tp4-bf16-profile-2025/decode_profile.json").read_text())
    parts = profile["kernel_family_pct"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(11.5, 5.1), gridspec_kw={"width_ratios": [1, 1.35]})
    left.set_title("Nsight Systems · GPU decode kernels", loc="left", pad=8)
    labels = {"gemm": "GEMM / GEMV", "nccl": "NCCL", "attention": "Attention / KV", "other": "Other"}
    keys = list(labels)
    values = [parts[key] for key in keys]
    wedges, _ = left.pie(values, colors=[COLORS[0], COLORS[2], COLORS[3], "#B1BCC4"],
                         startangle=90, counterclock=False, wedgeprops={"width": 0.36, "edgecolor": "white"})
    left.text(0, 0.1, f"{parts['nccl']:.1f}%", ha="center", fontsize=22, weight="bold")
    left.text(0, -0.15, "NCCL", ha="center", fontsize=10)
    left.legend(wedges, [f"{labels[key]} · {parts[key]:.2f}%" for key in keys],
                loc="lower center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False, fontsize=9)
    comparison = [
        ("NODE · BF16 SHM", "node-shm", "bf16_median_ms"),
        ("SYS · BF16 SHM", "cross-shm", "bf16_median_ms"),
        ("NODE · BF16 Socket", "node-socket", "bf16_median_ms"),
        ("NODE · FP8 ring SHM", "node-shm", "fp8_median_ms"),
    ]
    right.set_title("TP4 collective of 5,120 elements", loc="left", pad=8)
    milliseconds_to_us = 1000
    times = [
        milliseconds_to_us * median(rank[meter] for rank in jsonl(raw / f"spec/comm-{scope}.jsonl")
                                    if rank["elements"] == 5120)
        for _, scope, meter in comparison
    ]
    right.barh(range(len(comparison)), times, color=[COLORS[0], COLORS[3], COLORS[1], COLORS[2]], height=0.56)
    right.set_yticks(range(len(comparison)), [route for route, _, _ in comparison])
    right.set_xscale("log")
    right.set_xlim(10, 2200)
    right.invert_yaxis()
    right.set_xlabel("Median of rank medians (μs, log scale)")
    right.grid(axis="x", which="both")
    right.set_axisbelow(True)
    for y, value in enumerate(times):
        right.text(value * 1.07, y, f"{value:,.1f}", va="center", fontsize=9)
    figure.subplots_adjust(top=0.79, bottom=0.16, left=0.06, right=0.97, wspace=0.52)
    title(figure, "PCIe communication on 4 × RTX 4090",
          "No NVLink or peer access · GPU time shares sum CUDA kernel durations across ranks")
    save(figure, output / "pcie_communication.png")


def kernels(raw, output):
    rows = jsonl(raw / "kernels/microbench-graph/microbench.jsonl")
    filters = (
        ("tree_attention", "Tree attention · B4, 13 nodes", "Prefix tokens",
         lambda r: r["tree_size"] == 13, "flashinfer", "FlashInfer FA2"),
        ("rmsnorm_fp8", "RMSNorm / FP8 · B4, H5120", "Rows per sequence",
         lambda r: r["width"] == 5120, "cuda_cpp", "CUDA C++"),
    )
    figure, axes = plt.subplots(2, 2, figsize=(11, 7.3))
    for column, (kernel, heading, xlabel, include, backend, optimized) in enumerate(filters):
        table = {(r["backend"], r["seq_len"]): r for r in rows
                 if r["kernel"] == kernel and r["batch"] == 4 and include(r)}
        sizes = sorted({length for _, length in table})
        positions = list(range(len(sizes)))
        top, lower = axes[:, column]
        top.set_title(heading, loc="left", pad=8)
        top.set_yscale("log")
        top.set_ylabel("Speedup vs PyTorch (×)")
        top.axhline(1, color="#647789", linewidth=1, linestyle="--")
        lower.set_yscale("log")
        lower.set_ylabel("Logical GB/s ÷ 1008 GB/s (%)")
        lower.axhline(100, color="#647789", linewidth=1, linestyle="--")
        lower.set_xlabel(xlabel)
        for ax in (top, lower):
            ax.set_xticks(positions, [f"{value:,}" for value in sizes])
            ax.grid(axis="y", which="both")
        for name, label, color, mark in zip(
            ("pytorch", backend, "triton"), ("PyTorch", optimized, "Triton"), COLORS, ("o", "s", "^"),
        ):
            top.plot(positions, [table["pytorch", x]["median_us"] / table[name, x]["median_us"] for x in sizes],
                     color=color, marker=mark, linewidth=1.9, label=label)
            lower.plot(positions, [100 * table[name, x]["logical_fraction_of_peak"] for x in sizes],
                       color=color, marker=mark, linewidth=1.9)
        top.legend(frameon=False, loc="lower center", ncol=3,
                   bbox_to_anchor=(0.5, 0.16), fontsize=8.5, handlelength=1.2)
    figure.subplots_adjust(top=0.86, bottom=0.145, left=0.10, right=0.97, hspace=0.35, wspace=0.27)
    title(figure, "Fused kernel speedup and effective bandwidth",
          "25 CUDA Event samples · 16 calls per graph replay · Cached logical traffic can exceed DRAM peak")
    save(figure, output / "fused_kernels.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, default=ROOT / "benchmarks/raw")
    parser.add_argument("--eval", type=Path, help="Directory containing the final summary.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "docs/assets")
    parser.add_argument("--skip-end-to-end", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        acceptance(args.raw, args.output)
        communication(args.raw, args.output)
        kernels(args.raw, args.output)
        if not args.skip_end_to_end:
            end_to_end((args.eval or args.raw / "full-eval") / "summary.csv", args.output)


if __name__ == "__main__":
    main()
