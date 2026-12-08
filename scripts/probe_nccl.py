#!/usr/bin/env python3
"""Check that two eligible GPUs can form an intra-node NCCL group."""

from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def rank_main(rank, rendezvous, physical):
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=30))
    try:
        x = torch.full((16,), rank + 1, device=f"cuda:{rank}", dtype=torch.bfloat16)
        dist.all_reduce(x)
        torch.testing.assert_close(x, torch.full_like(x, 3))
        print(json.dumps({
            "rank": rank,
            "physical_index": physical[rank],
            "peer_access": torch.cuda.can_device_access_peer(rank, 1 - rank),
            "bf16_all_reduce": "pass",
        }), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    selected = os.environ.get("PCIE_SPEC_GPU_INDICES", "").split(",")
    assert all(selected) and len(selected) == torch.cuda.device_count() == 2
    with tempfile.TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "nccl-rendezvous").as_uri()
        mp.spawn(rank_main, args=(rendezvous, [int(index) for index in selected]), nprocs=2)
