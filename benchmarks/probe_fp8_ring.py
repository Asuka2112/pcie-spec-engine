#!/usr/bin/env python3
"""Measure scaled FP8 ring packets against native BF16 NCCL AllReduce."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import statistics
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from minisgl.distributed.fp8_ring import fp8_payload_bytes, fp8_ring_sum
from minisgl.kernel.pynccl import init_pynccl


def timing(op, source, repeats):
    values = []
    for _ in range(repeats):
        x = source.clone()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        op(x)
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end))
    return values


def experiment(rank, world, rendezvous, repeats):
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    dist.init_process_group("gloo", rank=rank, world_size=world, init_method=rendezvous,
                            timeout=timedelta(seconds=60))
    communicator = init_pynccl(tp_rank=rank, tp_size=world, tp_cpu_group=dist.group.WORLD,
                                max_size_bytes=16 * 1024 * 1024)
    physical = [int(text) for text in os.environ["PCIE_SPEC_GPU_INDICES"].split(",")]
    for elements in (5120, 32768, 262144):
        coordinates = torch.arange(elements, dtype=torch.float32, device=device)
        source = (coordinates * 0.001 + rank * 0.37).sin().bfloat16()

        def bf16(value):
            communicator.all_reduce(value, "sum")
            return value

        def fp8(value):
            return fp8_ring_sum(value, communicator.exchange_bytes, rank, world)

        exact = bf16(source.clone()).float()
        actual = fp8(source.clone()).float()
        relative_l2 = float((actual - exact).norm() / exact.norm())
        assert relative_l2 < 0.12, relative_l2
        native_ms = timing(bf16, source, repeats)
        compressed_ms = timing(fp8, source, repeats)
        expected_native_ring_payload = 2 * (world - 1) * (elements // world) * 2
        print(json.dumps({
            "elements": elements, "rank": rank, "world": world, "gpu": physical[rank],
            "relative_l2": relative_l2, "max_abs_error": float((actual - exact).abs().max()),
            "native_ring_reference_bytes": expected_native_ring_payload,
            "compressed_application_bytes": fp8_payload_bytes(elements, world),
            "bf16_allreduce_ms": native_ms, "fp8_ring_ms": compressed_ms,
            "bf16_median_ms": statistics.median(native_ms), "fp8_median_ms": statistics.median(compressed_ms),
        }), flush=True)
    torch.cuda.synchronize()
    dist.barrier()
    del communicator
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    world = torch.cuda.device_count()
    assert os.environ.get("PCIE_SPEC_GPU_INDICES") and world in (2, 4)
    with tempfile.TemporaryDirectory() as folder:
        rendezvous = (Path(folder) / "rendezvous").as_uri()
        mp.spawn(experiment, nprocs=world, args=(world, rendezvous, args.repeats))
