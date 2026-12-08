import argparse
import subprocess
import unittest
from unittest.mock import patch

from scripts import with_gpus


class GpuPreflightTests(unittest.TestCase):
    def test_busy_at_either_threshold(self):
        self.assertTrue(with_gpus.GPU(0, "GPU-a", "NVIDIA GeForce RTX 4090", 499, 4).idle)
        self.assertFalse(with_gpus.GPU(0, "GPU-a", "NVIDIA GeForce RTX 4090", 500, 4).idle)
        self.assertFalse(with_gpus.GPU(0, "GPU-a", "NVIDIA GeForce RTX 4090", 499, 5).idle)

    def test_running_compute_process_excludes_otherwise_idle_gpu(self):
        status = "0, GPU-a, NVIDIA GeForce RTX 4090, 32, 0\n1, GPU-b, NVIDIA GeForce RTX 4090, 17, 0\n"
        with patch.object(with_gpus, "smi", side_effect=[status, "GPU-a\n"]):
            self.assertEqual(tuple(with_gpus.gpu_snapshot()), (1,))

    def test_topology_prefers_one_group(self):
        topology = "\x1b[4mGPU0 GPU1 GPU2\x1b[0m\nGPU0 X SYS SYS\nGPU1 SYS X NODE\nGPU2 SYS NODE X\n"
        links = with_gpus.parse_topology(topology)
        self.assertEqual(with_gpus.ordered_groups([0, 1, 2], 2, links)[0], (1, 2))

    def test_abandons_gpu_that_becomes_busy_before_launch(self):
        chosen = with_gpus.GPU(1, "GPU-b", "NVIDIA GeForce RTX 4090", 17, 0)
        args = argparse.Namespace(count=1, devices=[1], command=["workload"])
        with patch.object(with_gpus, "gpu_snapshot", side_effect=[{1: chosen}, {}]):
            with patch.object(with_gpus.subprocess, "run") as process:
                self.assertEqual(with_gpus.launch(args), 75)
                process.assert_not_called()

    def test_passes_only_selected_devices_to_workload(self):
        chosen = with_gpus.GPU(3, "GPU-d", "NVIDIA GeForce RTX 4090", 17, 0)
        args = argparse.Namespace(count=1, devices=[3], command=["workload"])
        with patch.object(with_gpus, "gpu_snapshot", return_value={3: chosen}):
            with patch.object(with_gpus.subprocess, "run", return_value=subprocess.CompletedProcess([], 0)) as process:
                self.assertEqual(with_gpus.launch(args), 0)
                env = process.call_args.kwargs["env"]
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "GPU-d")
                self.assertEqual(env["PCIE_SPEC_GPU_INDICES"], "3")


if __name__ == "__main__":
    unittest.main()
