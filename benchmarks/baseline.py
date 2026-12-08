#!/usr/bin/env python3
"""Measure token streams from dense Mini-SGLang on a guarded GPU group."""

from __future__ import annotations

import argparse
import asyncio
import csv
from contextlib import ExitStack
import itertools
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import statistics
import subprocess
import sys
import time
from threading import Event, Thread

import aiohttp

ROOT = Path(__file__).resolve().parents[1]


def parse_ints(value: str) -> tuple[int, ...]:
    result = tuple(int(x) for x in value.split(","))
    if not result or min(result) < 1:
        raise argparse.ArgumentTypeError("Expected positive comma-separated integers.")
    return result


def percentile(values: list[float], fraction: float) -> float:
    sorted_values = sorted(values)
    lower = math.floor((len(values) - 1) * fraction)
    upper = min(lower + 1, len(values) - 1)
    weight = (len(values) - 1) * fraction - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def kill_server(process: subprocess.Popen, report_timeout: int) -> None:
    try:
        os.killpg(process.pid, signal.SIGINT)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=report_timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=10)


def start_server(args, rank_mask: str, port: int, replica: int, stack: ExitStack):
    for candidate in (port, port + 1):
        with socket.socket() as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", candidate))
    command = [
        sys.executable, "-u", "-m", "minisgl", "--model", str(args.model),
        "--tp-size", str(args.tp), "--dtype", "bfloat16", "--port", str(port),
        "--host", "127.0.0.1", "--attn", "fi", "--graph", str(args.graph),
        "--max-running-requests", str(max(args.batches)),
        "--max-seq-len-override", str(max(args.contexts) + args.output_tokens + 8),
        "--memory-ratio", str(args.memory_ratio),
    ]
    if args.disable_pynccl:
        command.append("--disable-pynccl")
    if args.nsys:
        command = [
            args.nsys, "profile", "--trace=cuda,nvtx", "--sample=none",
            "--cpuctxsw=none",
            "-o", str(args.output / f"replica-{replica}"), *command,
        ]
    log = stack.enter_context((args.output / f"replica-{replica}.log").open("w"))
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES=rank_mask, OMP_NUM_THREADS="2",
        HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
        MINISGL_LINEAR_FP8=str(int(args.precision == "fp8")),
    )
    env.setdefault("NCCL_P2P_DISABLE", "1")
    process = subprocess.Popen(
        command, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
    )
    stack.callback(kill_server, process, 180 if args.nsys else 30)
    return process


async def await_server(client, port, process, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Mini-SGLang on port {port} exited with status {process.returncode}.")
        try:
            async with client.get(f"http://127.0.0.1:{port}/v1/models", timeout=2) as response:
                if response.status == 200:
                    return
        except (aiohttp.ClientError, asyncio.TimeoutError):
            pass
        await asyncio.sleep(0.25)
    raise TimeoutError(f"Mini-SGLang on port {port} did not become ready.")


async def measure_request(client, port, prompt, n_output, req_index):
    start = time.perf_counter_ns()
    timestamps = []
    token_ids = []
    done = False
    payload = {
        "prompt": prompt, "max_tokens": n_output, "temperature": 0.0,
        "return_token_ids": True, "ignore_eos": True,
    }
    async with client.post(f"http://127.0.0.1:{port}/generate", json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"Generation request failed ({response.status}): {await response.text()}")
        async for raw_line in response.content:
            line = raw_line.strip()
            if not line.startswith(b"data: "):
                continue
            value = line[6:]
            if value == b"[DONE]":
                done = True
                break
            stamp = time.perf_counter_ns()
            token_ids.append(int(json.loads(value)["token_id"]))
            timestamps.append(stamp)
    if not done or len(token_ids) != n_output:
        raise RuntimeError(f"Expected {n_output} tokens and stream completion, got {len(token_ids)}.")
    return {
        "request_index": req_index, "replica_port": port, "input_tokens": len(prompt),
        "token_ids": token_ids, "start_ns": start, "token_ns": timestamps,
        "ttft_ms": (timestamps[0] - start) / 1e6,
        "tpot_ms": (timestamps[-1] - timestamps[0]) / ((n_output - 1) * 1e6),
    }


def summarize(requests):
    ttft = [row["ttft_ms"] for row in requests]
    tpot = [row["tpot_ms"] for row in requests]
    start = min(row["start_ns"] for row in requests)
    stop = max(row["token_ns"][-1] for row in requests)
    return {
        "ttft_mean_ms": statistics.mean(ttft), "ttft_p95_ms": percentile(ttft, 0.95),
        "ttft_p99_ms": percentile(ttft, 0.99), "tpot_mean_ms": statistics.mean(tpot),
        "tpot_p95_ms": percentile(tpot, 0.95), "tpot_p99_ms": percentile(tpot, 0.99),
        "output_tokens_per_s": sum(len(row["token_ids"]) for row in requests) / ((stop - start) / 1e9),
    }


async def cancel_request(client, port, prompt, output_tokens):
    payload = {"prompt": prompt, "max_tokens": output_tokens, "temperature": 0.0,
               "ignore_eos": True, "return_token_ids": True}
    async with client.post(f"http://127.0.0.1:{port}/generate", json=payload) as response:
        response.raise_for_status()
        async for line in response.content:
            if line.startswith(b"data: "):
                response.close()
                return
    raise RuntimeError("Cancellation probe did not receive an initial token.")


async def measure_matrix(args, ports, processes):
    timeout = aiohttp.ClientTimeout(total=args.request_timeout)
    async with aiohttp.ClientSession(timeout=timeout) as client:
        await asyncio.gather(*(await_server(client, port, process, args.startup_timeout)
                               for port, process in zip(ports, processes, strict=True)))
        await asyncio.gather(*(measure_request(client, port, [1001] * 32, 4, replica)
                               for replica, port in enumerate(ports)))
        if args.warmup_context:
            warm_rng = random.Random(args.seed ^ 0xBEEF)
            for batch in args.batches:
                await asyncio.gather(*(
                    measure_request(
                        client, ports[i % len(ports)],
                        [warm_rng.randrange(1000, 40000) for _ in range(args.warmup_context)],
                        4, i,
                    )
                    for i in range(batch)
                ))
        if args.abort_smoke:
            for port in ports:
                await cancel_request(client, port, [3001] * min(args.contexts), args.output_tokens)
            await asyncio.sleep(0.3)
            (args.output / "cancelled.json").write_text(json.dumps({"client_cancelled": len(ports)}) + "\n")
        prefix = [6000 + i % 256 for i in range(args.shared_prefix_tokens)]
        with (args.output / "requests.jsonl").open("x") as raw:
            for context, batch, repeat in itertools.product(args.contexts, args.batches, range(args.repeats)):
                seed = args.seed + 100000 * repeat + 10 * context + batch
                rng = random.Random(seed)
                prompts = [prefix + [rng.randrange(1000, 40000) for _ in range(context - len(prefix))]
                           for _ in range(batch)]
                requests = await asyncio.gather(*(
                    measure_request(client, ports[i % len(ports)], prompt, args.output_tokens, i)
                    for i, prompt in enumerate(prompts)
                ))
                row = {"context": context, "batch": batch, "repeat": repeat,
                       "seed": seed, **summarize(requests), "requests": requests}
                raw.write(json.dumps(row) + "\n")
                raw.flush()
                print(json.dumps({k: v for k, v in row.items() if k != "requests"}), flush=True)


def monitor_gpus(indices, output, stop):
    fields = ("index", "memory.used", "utilization.gpu", "temperature.gpu",
              "pcie.link.gen.current", "pcie.link.width.current")
    fields += ("clocks.current.sm", "clocks.current.memory", "power.draw")
    with (output / "gpus.jsonl").open("x") as raw:
        while not stop.is_set():
            snapshot = subprocess.run(
                ["nvidia-smi", "--id=" + ",".join(indices), "--query-gpu=" + ",".join(fields),
                 "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10,
            )
            if snapshot.returncode != 0:
                print(f"GPU telemetry stopped: {snapshot.stderr.strip()}", file=sys.stderr)
                return
            for row in csv.reader(snapshot.stdout.splitlines(), skipinitialspace=True):
                raw.write(json.dumps({"unix_ns": time.time_ns(), **dict(zip(fields, row, strict=True))}) + "\n")
            raw.flush()
            stop.wait(0.75)


def worker(args):
    mask = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    indices = os.environ["PCIE_SPEC_GPU_INDICES"].split(",")
    assert len(mask) == len(indices) == args.tp * args.dp
    args.output.mkdir(parents=True, exist_ok=False)
    configuration = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    configuration["model"] = args.model.name.replace("___", ".")
    configuration["gpu_indices"] = [int(i) for i in indices]
    configuration["nccl_p2p_disable"] = os.getenv("NCCL_P2P_DISABLE", "1")
    draft = os.getenv("MINISGL_SPEC_CHECKPOINT")
    configuration["draft_checkpoint"] = Path(draft).name if draft else None
    configuration["verify_graph"] = os.getenv("MINISGL_SPEC_GRAPH", "0") == "1"
    configuration["fp8_ring"] = os.getenv("MINISGL_FP8_COMM", "0") == "1"
    configuration["triton_tree"] = os.getenv("MINISGL_TRITON_TREE", "0") == "1"
    configuration["triton_fp8_norm"] = os.getenv("MINISGL_TRITON_FP8_NORM", "0") == "1"
    configuration["scheduling_mode"] = (
        "synchronous" if draft or os.getenv("MINISGL_DISABLE_OVERLAP_SCHEDULING") == "1" else "overlap"
    )
    (args.output / "config.json").write_text(json.dumps(configuration, indent=2) + "\n")
    ports = [args.port + replica * 4 for replica in range(args.dp)]
    with ExitStack() as stack:
        stop = Event()
        monitor = Thread(target=monitor_gpus, args=(indices, args.output, stop), daemon=True)
        monitor.start()
        stack.callback(monitor.join, timeout=12)
        stack.callback(stop.set)
        processes = []
        for replica, port in enumerate(ports):
            rank_mask = ",".join(mask[replica * args.tp : (replica + 1) * args.tp])
            processes.append(start_server(args, rank_mask, port, replica, stack))
        asyncio.run(measure_matrix(args, ports, processes))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default_model = Path(os.getenv("MODELSCOPE_CACHE", str(Path.home() / ".cache/modelscope/hub")))
    parser.add_argument("--model", type=Path, default=default_model / "models/Qwen/Qwen2.5-32B-Instruct")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tp", type=int, choices=(1, 2, 4), default=4)
    parser.add_argument("--dp", type=int, choices=(1, 2), default=1)
    parser.add_argument("--precision", choices=("bf16", "fp8"), default="bf16")
    parser.add_argument("--batches", type=parse_ints, default=(1, 4, 16, 32))
    parser.add_argument("--contexts", type=parse_ints, default=(512, 2048, 8192))
    parser.add_argument("--graph", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=3538)
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--port", type=int, default=31919)
    parser.add_argument("--memory-ratio", type=float, default=0.87)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--request-timeout", type=float, default=600)
    parser.add_argument("--disable-pynccl", action="store_true")
    parser.add_argument("--shared-prefix-tokens", type=int, default=0)
    parser.add_argument("--warmup-context", type=int, default=0,
                        help="Warm each client concurrency at this prompt length before measurement.")
    parser.add_argument("--abort-smoke", action="store_true")
    parser.add_argument("--nsys", metavar="EXECUTABLE")
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--devices", help="Optional comma-separated physical GPU indices.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not args.model.is_dir():
        parser.error(f"Local model checkpoint not found: {args.model}")
    count = args.tp * args.dp
    if count > 4 or args.output_tokens < 2 or args.repeats < 1:
        parser.error("Use 1–4 GPUs, at least 2 output tokens, and at least 1 repeat.")
    if not 0 <= args.shared_prefix_tokens < min(args.contexts):
        parser.error("The shared prefix must be shorter than every input context.")
    if not 0 <= args.warmup_context <= max(args.contexts):
        parser.error("Warmup context must fit the configured context range.")
    if args.worker:
        worker(args)
        return 0
    command = [
        sys.executable, str(ROOT / "scripts/with_gpus.py"), "--count", str(count),
        "--wait-seconds", str(args.wait_seconds),
    ]
    if args.devices:
        command.extend(["--devices", args.devices])
    command.extend(["--", sys.executable, __file__, *sys.argv[1:], "--worker"])
    return subprocess.call(command)


if __name__ == "__main__":
    sys.exit(main())
