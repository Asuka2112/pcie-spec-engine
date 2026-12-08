# Phase 0 · 硬件拓扑与环境

## 服务器观测

2026 年 12 月 8 日 19:14（北京时间），在目标 Linux 服务器采集 [原始探测日志](../benchmarks/raw/env/phase0-host/)。以下负载与链路状态对应这一次快照。

| 项目 | 观测 |
| --- | --- |
| GPU | 8 张 NVIDIA GeForce RTX 4090，每张 24,564 MiB |
| 驱动 | 550.144.03 |
| GPU 0–3 | NUMA 0，组内任意两卡为 `NODE` |
| GPU 4–7 | NUMA 1，组内任意两卡为 `NODE` |
| 跨 NUMA 组 | 任意两卡为 `SYS` |
| PCIe | 8 张卡最大 Gen4 ×16，空闲采样时为 Gen1 ×16 |
| 空闲情况 | GPU 0–1 各用 18 MiB，GPU 2–7 各用 17 MiB，全部利用率 0% |
| GPU 间 P2P | 读写矩阵所有非对角项均为 `CNS`。PCIe、原子操作与 NVLink 能力矩阵对应非对角项均为 `NS` |
| 工作盘、共享内存 | 项目磁盘约 1.2 TiB 可用，`/dev/shm` 约 221 GiB 可用 |
| Nsight | Systems 2023.4.4.54，CUDA Toolkit 中的 Compute 2024.1.1.0 |
| 系统 CUDA Toolkit | 12.4.131 |

该拓扑没有 `PIX` 卡对。4 卡优先选一个 NUMA 组内的空闲卡。卡位、链路状态与通信路径需按每次实验的日志复核，尤其是跨 NUMA 对照。

## CUDA 功能验证

- 通过启动器取用单张卡。CUDA 只枚举一个设备，计算能力为 8.9。使用 PyTorch 2.8.0+cu126、Triton 3.4.0，BF16 GEMM、Triton 内核与 E4M3 原生 FP8 GEMM 均通过张量对齐。见 [原始 JSON](../benchmarks/raw/env/phase0-host/cuda_smoke.json)。
- 使用两张同 NUMA 卡验证 NCCL 2.27.3。两张卡均报告无法直接访问对端，在 `NCCL_P2P_DISABLE=1` 下通过 BF16 AllReduce 张量对齐。见 [原始 JSONL](../benchmarks/raw/env/phase0-host/nccl_smoke.jsonl)。
- `nsys status --environment` 报告 kernel perf 权限不足，CUDA 与 NVTX 追踪留待基线验证。见 [环境检查](../benchmarks/raw/env/phase0-host/nsys_environment.txt)。

## 隔离环境与权重

- 使用仓库内 `.bootstrap` 和 `.venv` 管理依赖和解释器。在服务器上运行 `scripts/setup_env.sh`。
- Mini-SGLang 以源码编辑模式安装，基线固定在 [上游 commit](https://github.com/sgl-project/mini-sglang/tree/9a91cfafe754aa85daee49998176275667eb58f2)。训练依赖与现有推理环境兼容，SpecForge 当前上游的 Torch 约束与 Mini-SGLang 相冲突，保留自建训练管线选项。
- 已检查服务器缓存里的 Qwen2.5-14B-Instruct，索引引用的 8 个分片均存在，分片总计 29,540,134,000 字节。首选 Qwen2.5-32B-Instruct 已通过 ModelScope 下载完成。索引引用的 17 个分片均存在，总计 65,527,841,856 字节。下载前检查了缓存盘可用空间。见 [分片清单和索引指纹](../benchmarks/raw/env/phase0-host/model_inventory.json)。
- `ncu` 默认路径指向较早的 2021.3.1。用 `PCIE_NCU=/usr/local/cuda-12.4/bin/ncu` 选择实测存在的 2024.1.1。
- 采集 CPU 可读的环境快照用 `scripts/capture_env.sh`。运行 GPU 工作负载用 `python3 scripts/with_gpus.py --count N -- <命令>`。启动器持有项目锁，选择后立即重查显存、利用率与计算进程，然后向前台任务传入限定的 `CUDA_VISIBLE_DEVICES`。共享机器上的其他账户不受该项目锁约束。

GPU 运行时、依赖验证和首选权重准备状态见 [项目进度](../PROGRESS.md)。
