#!/usr/bin/env python3
"""Select idle RTX 4090s and keep a project lease until the foreground job exits."""

import argparse
import csv
from dataclasses import dataclass
import fcntl
from itertools import combinations
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


@dataclass(frozen=True)
class GPU:
    index: int
    uuid: str
    name: str
    memory_mib: int
    utilization: int

    @property
    def idle(self):
        return self.name.endswith("RTX 4090") and self.memory_mib < 500 and self.utilization < 5


TOPOLOGY_COST = {"NV": 0, "PIX": 1, "PXB": 2, "PHB": 3, "NODE": 4, "SYS": 5}
ROOT = Path(__file__).resolve().parents[1]


def smi(*args):
    return subprocess.check_output(("nvidia-smi", *args), text=True, timeout=15)


def gpu_snapshot():
    fields = "--query-gpu=index,uuid,name,memory.used,utilization.gpu"
    rows = csv.reader(smi(fields, "--format=csv,noheader,nounits").splitlines())
    devices = {}
    for index, uuid, name, memory, util in rows:
        if memory.strip().isdigit() and util.strip().isdigit():
            gpu = GPU(int(index), uuid.strip(), name.strip(), int(memory), int(util))
            devices[gpu.index] = gpu
    occupied = {
        line.strip()
        for line in smi("--query-compute-apps=gpu_uuid", "--format=csv,noheader,nounits").splitlines()
        if line.strip().startswith("GPU-")
    }
    return {index: gpu for index, gpu in devices.items() if gpu.idle and gpu.uuid not in occupied}


def parse_topology(output):
    lines = [line.split() for line in re.sub(r"\x1b\[[0-9;]*m", "", output).splitlines()]
    header = [int(token[3:]) for token in lines[0] if re.fullmatch(r"GPU\d+", token)]
    links = {}
    for words in lines[1:]:
        if words and re.fullmatch(r"GPU\d+", words[0]):
            src = int(words[0][3:])
            for dest, code in zip(header, words[1:]):
                links[src, dest] = TOPOLOGY_COST.get("NV" if code.startswith("NV") else code, 6)
    return links


def ordered_groups(indices, count, links):
    def score(group):
        costs = [links.get((a, b), 6) for a, b in combinations(group, 2)]
        return max(costs, default=0), sum(costs), group

    return sorted(combinations(sorted(indices), count), key=score)


def launch(args):
    snapshot = gpu_snapshot()
    if args.devices:
        requested = tuple(args.devices)
        if len(set(requested)) != args.count or len(requested) != args.count:
            raise ValueError("--devices must list exactly COUNT distinct physical indices")
        groups = [requested] if all(i in snapshot for i in requested) else []
    else:
        links = parse_topology(smi("topo", "-m")) if args.count > 1 else {}
        groups = ordered_groups(snapshot, args.count, links)

    for group in groups:
        fresh = gpu_snapshot()
        if not all(index in fresh and fresh[index].uuid == snapshot[index].uuid for index in group):
            continue
        mask = ",".join(fresh[index].uuid for index in group)
        print(json.dumps({"physical_indices": group, "usable": len(fresh)}), file=sys.stderr, flush=True)
        if not args.command:
            return 0
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=mask)
        env["PCIE_SPEC_GPU_INDICES"] = ",".join(map(str, group))
        status = subprocess.run(args.command, env=env).returncode
        return 128 - status if status < 0 else status
    return None


def run(args):
    runtime = ROOT / ".runtime"
    runtime.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + args.wait_seconds
    notice = False
    while True:
        with (runtime / "gpu-job.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                message = "A GPU workload already holds the project lease."
            else:
                status = launch(args)
                if status is not None:
                    return status
                message = f"Need {args.count} eligible, idle RTX 4090s."
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            print(message, file=sys.stderr)
            return 75
        if not notice:
            print(f"{message} Waiting for a fresh eligible group.", file=sys.stderr, flush=True)
            notice = True
        time.sleep(min(remaining, 15))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, choices=range(1, 5), required=True)
    parser.add_argument("--wait-seconds", type=int, default=0)
    parser.add_argument("--devices", type=lambda value: [int(x) for x in value.split(",")])
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.wait_seconds < 0:
        parser.error("--wait-seconds must be nonnegative.")
    if args.command[:1] == ["--"]:
        args.command.pop(0)
    try:
        return run(args)
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        parser.exit(2, f"GPU preflight failed: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
