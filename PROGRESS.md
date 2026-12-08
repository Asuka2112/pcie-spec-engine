# 项目进度

## Phase 0 · 硬件与环境

**已通过。** 已用本地历史实验记录识别共享服务器的 SSH 入口，验证 8 张 RTX 4090 和访问权限，初始化独立远端项目目录。

- 首次采样所有卡均低于空闲阈值。每项任务按需申请 1–4 张卡，使用最新显存、利用率和计算进程快照，并通过 CUDA UUID 屏蔽其他设备。
- 两组 NUMA 各 4 张卡。组内链路标记为 `NODE`，跨组为 `SYS`。读写 P2P 探测返回 `CNS`，后续实测 NCCL 的可用传输路径。
- 已通过 ModelScope 缓存首选 32B 权重，索引引用的 17 个分片齐全。已有 14B 权重保留作备用和低显存对照。下载前检查了磁盘。
- 系统自带 CUDA 12.4。Snap 版 uv 无法在当前账户目录布局下启动，已在项目独立 bootstrap 环境安装 uv。CUDA 12.4 目录另有 Nsight Compute 2024.1.1。
- 单卡验证 BF16 GEMM、Triton 与原生 FP8 GEMM 通过。两卡 NCCL BF16 AllReduce 在关闭 P2P 的配置下通过，CUDA 双向 peer access 为 false。
- Nsight Systems 运行环境检查显示禁止 CPU perf 采样。使用 CUDA API 与 NVTX 时间线提取调度信息。
- PyTorch 下载停在 SymPy wheel 解包阶段。复用已缓存的 CUDA wheels，从服务器已有 PyPI 镜像补齐 SymPy 后安装成功。
- Mini-SGLang 上游 commit 固定为 `9a91cfafe754aa85daee49998176275667eb58f2`。已检查 SpecForge 当前上游与该版本 PyTorch 约束互斥。

- 隔离环境打包解决后，114 个包通过 `uv pip check`。Mini-SGLang 帮助与 FlashInfer、TileLang、Triton 导入验证通过。见 [运行时原始记录](benchmarks/raw/env/phase0-runtime/)。

## Phase 1 · 原生基线与 Nsight

**已通过。** 三种四卡运行布局已完成 36 组正式矩阵。Nsight 2025.4.1 捕获成功并完成 GPU 事件归因。

- 完成 BF16、FP8 与 TP2 + DP2 的基线入口、逐 token 数据采集、汇总和 Nsight 关联代码。
- 已保留冷启动请求取消导致 KV 页账目错误，以及 TP 首次广播 Gloo 超时的实际日志。已为后者加入 ZeroMQ 订阅握手，CPU 测试及四卡服务复测通过。已修复重叠调度早停，正式 BF16 实验验证返回了完整长度的 token 流。见 [基线与 Nsight](docs/02_baseline_profiling.md)。

## Phase 2 · Draft Head 与算法验证

**已通过。** 3 个 Draft Head 实测训练完成，在线提取路径单卡通过。对话、代码与数学完成 180 组消融，60 个 Greedy 用例共 720 个 token 与原始 Target 一致。

## Phase 3 · 引擎集成与 PCIe 调优

**已通过。** 相同排程和卡组的 BF16 实测 252/252 token 一致。128 个正式并发请求、前缀复用与主动取消通过。已测 CUDA Graph 以及 NODE / SYS、SHM / Socket、FP8 压缩通信的收益和代价。见 [Phase 3 集成报告](docs/07_engine_integration.md)。

## Phase 4 · 双融合算子

**已通过。** 两个融合实现均接入 32B 推理引擎，RTX 4090 算子单测 12/12 通过。完成 108 条 Graph 微基准与 108 条 eager 微基准，并保留 PyTorch Profiler 轨迹。TileLang 布局推导失败，使用 CUDA C++ 作为独立对照。

- 512 token 并发 1 的一次四卡对照中，TPOT 降低 13.10%，输出吞吐提升 7.70%。高并发收益有限。按行 FP8 与原生 FP8 的 336 个 token 匹配 275 个。见 [算子报告](docs/03_kernel_optimization.md)。

## Phase 5 · 交错评估与交付

**进行中。**
