# 项目进度

## Phase 0 · 硬件与环境

**进行中。** 已用本地历史实验记录识别共享服务器的 SSH 入口，验证 8 张 RTX 4090 和访问权限，初始化独立远端项目目录。

- 首次采样所有卡均低于空闲阈值。每项任务按需申请 1–4 张卡，使用最新显存、利用率和计算进程快照，并通过 CUDA UUID 屏蔽其他设备。
- 两组 NUMA 各 4 张卡。组内链路标记为 `NODE`，跨组为 `SYS`。读写 P2P 探测返回 `CNS`，后续实测 NCCL 的可用传输路径。
- 复用已有完整的 14B 权重作为备用。32B 首选权重经 ModelScope 写入已有缓存根目录，下载前检查磁盘。
- 系统自带 CUDA 12.4。Snap 版 uv 无法在当前账户目录布局下启动，已在项目独立 bootstrap 环境安装 uv。CUDA 12.4 目录另有 Nsight Compute 2024.1.1。
- 单卡验证 BF16 GEMM、Triton 与原生 FP8 GEMM 通过。两卡 NCCL BF16 AllReduce 在关闭 P2P 的配置下通过，CUDA 双向 peer access 为 false。
- Nsight Systems 运行环境检查显示禁止 CPU perf 采样。使用 CUDA API 与 NVTX 时间线提取调度信息。
- PyTorch 下载停在 SymPy wheel 解包阶段。复用已缓存的 CUDA wheels，从服务器已有 PyPI 镜像补齐 SymPy 后安装成功。
- Mini-SGLang 上游 commit 固定为 `9a91cfafe754aa85daee49998176275667eb58f2`。已检查 SpecForge 当前上游与该版本 PyTorch 约束互斥。

Phase 1–5 依次等待各前置门禁。
