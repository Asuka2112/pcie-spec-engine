# Phase 1 · 基线与 Nsight Systems

**验收已通过。** 32B 的三种正式矩阵模式均已完成，共 36 组、477 个实测请求。Nsight 2025.4.1 的 CUDA/NVTX 追踪已完成归因。

## 实验配置

| 模式 | 计算与权重 | 进程布局 |
| --- | --- | --- |
| TP4 BF16 | 线性层 BF16 GEMM | 单个 TP4 副本 |
| TP4 FP8 | 注意力投影与 MLP 的线性层采用 E4M3 权重和激活，GEMM 输出 BF16 | 单个 TP4 副本 |
| TP2 + DP2 FP8 | 同上 | 两个 TP2 副本，客户端均匀分发 |

FP8 模式逐层在 GPU 上量化 CPU 侧切分后的权重。非线性层、词嵌入、输出头、KV Cache 与 TP AllReduce 保持 BF16。32B BF16 权重总大小约 61 GiB，超过单个双卡副本约 48 GiB 的物理显存。

## 指标与复现

`scripts/run_baseline.sh --suite benchmarks/raw/baseline/matrix` 各自申请最多 4 张空闲卡，依次测量并发 1、4、16、32 与输入长度 512、2048、8192 的组合。不同模式使用同一批种子和固定长度的合成 token 输入。较大的并发会触发请求排队，TTFT 包括该排队时间。

- TTFT 从发起 HTTP 请求计时，到收到首个 token ID 为止。
- TPOT 为从首 token 到末 token 的用时，除以两者之间的 token 数。
- 吞吐为全部实际收到的输出 token 数，除以该组请求首发到末 token 的跨度。
- P95 与 P99 从组内原始请求延迟计算。GPU 显存峰值为 NVML 采样中观测到的峰值。
- Nsight 用 NVTX 的 `minisgl:decode` 阶段、主机线程和 CUDA correlation ID 关联 GPU 核。GPU 各类别时间按核时长累计。CPU 侧分别记录 NVTX 范围时长、CUDA API 用时、发射 API 用时以及标记范围内 CUDA API 之外的时间。后者同时覆盖 Python、C++ 调度和其他 CPU 工作。序列化进程 ID 与关联字段用法见 [Nsight Systems 分析指南](https://docs.nvidia.com/nsight-systems/AnalysisGuide/)。

## BF16 阶段实测

同一组 GPU 0–3，关闭 CUDA Graph，使用原生重叠调度。每个配置完成一轮。以下节选自 [全部 12 组 CSV](../benchmarks/raw/baseline/matrix/tp4-bf16/summary.csv)。[逐请求时间戳](../benchmarks/raw/baseline/matrix/tp4-bf16/requests.jsonl)

| 输入长度 | 并发 | 平均 TTFT（ms） | 平均 TPOT（ms） | 输出吞吐（tokens/s） |
| --- | --- | --- | --- | --- |
| 512 | 1 | 375.20 | 23.04 | 29.38 |
| 512 | 4 | 1126.37 | 26.54 | 65.63 |
| 8192 | 32 | 74733.91 | 513.86 | 7.06 |

## TP4 FP8 阶段实测

与 BF16 使用相同的 GPU 0–3 和输入种子。512 token、并发 1 时，FP8 平均 TTFT 为 319.55 ms，平均 TPOT 为 59.50 ms，吞吐为 14.79 tokens/s。该点的 TPOT 约为 BF16 的 2.58 倍。量化配置保留 BF16 TP 通信，并在每个线性层上动态计算输入缩放。这几组测试尚未对 FP8 的映射和缩放成本单独计时。[FP8 全矩阵 CSV](../benchmarks/raw/baseline/matrix/tp4-fp8/summary.csv) [量化记录](../benchmarks/raw/baseline/matrix/tp4-fp8/quantization.log)

## 三种运行布局对比

表中吞吐包含预填充、排队与解码。每个配置测量一轮，所有模式均使用 GPU 0–3。[完整矩阵 CSV](../benchmarks/raw/baseline/matrix/summary.csv)

| 输入长度 | 并发 | TP4 BF16（tokens/s） | TP4 FP8（tokens/s） | TP2 + DP2 FP8（tokens/s） |
| --- | --- | --- | --- | --- |
| 512 | 1 | 29.38 | 14.79 | 16.45 |
| 512 | 32 | 101.11 | 96.40 | 183.15 |
| 2048 | 32 | 28.20 | 28.14 | 53.70 |
| 8192 | 32 | 7.06 | 7.09 | 13.09 |

## 已记录的异常

- 在第一次冷启动预填充时，45 秒客户端超时触发取消。随后原生调度器报 `free_pages(72475) + cache_pages(6) != num_pages(72475)`。已保留 [原始日志摘录](../benchmarks/raw/baseline/debug/cold-start-abort.log)。正式计时前执行独立 warmup。
- 压测器在就绪接口可用后立即提交请求，TP rank 0 的 Gloo 广播等待超时。已实现 ZeroMQ 订阅握手，并通过了三订阅者首条消息送达的 CPU 测试。复测中四卡服务即时接收了首条请求。[原始错误](../benchmarks/raw/baseline/debug/first-request-gloo.log)
- 四卡复测中，重叠调度在 GPU 预先完成最后一轮时提前结束了主机端流，4 token 请求只返回了 3 个。已按主机确认的 token 长度判定结束，回归测试和正式 BF16 矩阵通过。[服务日志](../benchmarks/raw/baseline/debug/overlap-short-stream.log)
- Nsight Systems 2023.4.4 转换 32B TP4 的 CUDA 追踪时出现事件顺序错误。已在项目目录解包官方 2025.4.1 CLI，限制采集 CUDA 与 NVTX 事件后成功复测。[导入错误日志](../benchmarks/raw/baseline/debug/nsys-import-order.log) [NVIDIA CLI 安装文档](https://docs.nvidia.com/nsight-systems/InstallationGuide/)

## Decode 时间线

在 32B BF16、TP4、禁用 Graph、输入 512 token 的并发 1 与 4 测试中，共关联 164 个 rank 级 decode 范围与 136,576 个 GPU 核事件。归类依据为实际完整核符号，以下比例的分母是四张卡的核时长之和。

| GPU 核类别 | 累计核时长占比 |
| --- | ---: |
| GEMM／GEMV | 59.16% |
| NCCL | 37.47% |
| Attention 与 KV Cache 读写 | 1.82% |
| 其他 | 1.54% |

各 rank 的主机 NVTX 范围合计 5,999.70 ms，CUDA API 区间合计 2,078.03 ms，其中 launch API 合计 1,377.04 ms。主机时间与 GPU 核时长存在重叠，两侧各自计量。[剖析 JSON](../benchmarks/raw/baseline/tp4-bf16-profile-2025/decode_profile.json) [GPU 核明细 CSV](../benchmarks/raw/baseline/tp4-bf16-profile-2025/decode_kernels.csv)
