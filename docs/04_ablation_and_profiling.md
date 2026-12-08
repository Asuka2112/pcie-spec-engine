# 完整性能报告

## 四卡交错实验

所有对照运行 Qwen2.5-32B-Instruct，固定 GPU 0–3、同 NUMA SHM、TP4、同步调度、Greedy 和 16 个输出 token。每轮涵盖输入长度 512、2048、8192 与客户端并发 1、4、16、32 的笛卡尔积。矩阵使用确定性生成的 token ID，领域草稿另用留出真实题目评价。显存比例固定为 0.85。

每轮的五种配置用相同种子生成相同请求，按正序、反序和两轮互为反序的重排执行。每配置独立启动，先执行 4 token 启动预热，再在 512 token 输入长度上预热每个客户端并发。正式采样保留全部 HTTP 客户端请求时间戳、GPU 利用率、温度、SM/显存时钟和功耗。交错次序降低升温和时序漂移的影响。128 个正式请求的稳定性压测另见 Phase 3。 [评估代码](../benchmarks/full_eval.py) [引擎压测](07_engine_integration.md)

| 配置 | 权重与线性激活 | 投机验证 | 验证 Graph | 融合算子 |
| --- | --- | --- | --- | --- |
| BF16 native | BF16 |  |  |  |
| + FP8 | E4M3 |  |  |  |
| + SpecDecode | E4M3 | 深度 5 / Top-K 4 / 12 候选 |  |  |
| + Verify Graph | E4M3 | 同上 | 满预算单请求 |  |
| + Custom Kernels | E4M3 | 同上 | 满预算单请求 | Tree Paged Attention 与逐行 FP8 |

TTFT 用客户端发请求到收首 token 的时间，TPOT 用首尾 token 时间差除以 15。报告按输入长度、并发与配置汇集每个请求的 TTFT/TPOT 后计算均值和 P95/P99。输出吞吐按每个整组测量的输出 token 数除以从首个请求发出至最后 token 抵达的跨度，再汇总各轮。百分位采用线性插值。并发 1 只有 4 个正式请求样本，P99 是小样本尾部描述。P05 用于观测吞吐的低端。配对表逐轮报告绝对变化、比值和 token 一致性。

共完成 20 次配置运行、240 个实测单元、3,180 个正式请求。预热请求独立于统计。GPU 采样的全套件峰值为 24,004 MiB 和 62 °C。GPU 利用率达到 50% 的样本中，各配置的 SM 时钟中位数为 2,685–2,700 MHz。完整 CSV 记录全部上下文、并发和百分位。 [运行计划与代码指纹](../benchmarks/raw/full-eval/plan.json) [完整汇总 CSV](../benchmarks/raw/full-eval/summary.csv) [逐轮配对 CSV](../benchmarks/raw/full-eval/paired.csv) [逐次取卡记录](../benchmarks/raw/full-eval/preflight.jsonl)

| 输入 512 token | 并发 | TTFT 均值 ms | TTFT P95/P99 ms | TPOT 均值 ms | TPOT P95/P99 ms | 吞吐 tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生 BF16 | 1 | 281.46 | 283.14 / 283.23 | 25.52 | 30.91 / 31.80 | 24.26 |
| + FP8 | 1 | 269.85 | 273.20 / 273.75 | 55.24 | 56.66 / 56.84 | 14.57 |
| + SpecDecode | 1 | 266.20 | 268.74 / 269.17 | 61.52 | 71.97 / 73.21 | 13.59 |
| + CUDA Graph | 1 | 266.98 | 268.67 / 268.73 | 41.53 | 48.89 / 49.42 | 18.17 |
| + Custom Kernels | 1 | 263.48 | 266.04 / 266.34 | 37.36 | 43.32 / 44.42 | 19.53 |
| 原生 BF16 | 4 | 885.66 | 1092.78 / 1093.00 | 39.45 | 80.04 / 80.61 | 43.29 |
| + FP8 | 4 | 842.05 | 1039.25 / 1039.48 | 68.56 | 108.53 / 109.21 | 34.20 |
| + SpecDecode | 4 | 841.82 | 1039.64 / 1039.86 | 112.51 | 153.02 / 163.51 | 24.89 |
| + CUDA Graph | 4 | 842.94 | 1038.48 / 1038.71 | 113.41 | 155.99 / 165.70 | 24.81 |
| + Custom Kernels | 4 | 833.19 | 1026.76 / 1026.99 | 117.05 | 166.99 / 171.65 | 24.38 |
| 原生 BF16 | 16 | 4077.77 | 4342.69 / 4343.58 | 51.30 | 262.69 / 305.29 | 52.77 |
| + FP8 | 16 | 4078.25 | 4345.18 / 4346.01 | 74.00 | 285.80 / 328.68 | 49.30 |
| + SpecDecode | 16 | 4080.41 | 4344.26 / 4345.17 | 288.30 | 458.05 / 576.48 | 30.16 |
| + CUDA Graph | 16 | 4077.98 | 4349.26 / 4350.08 | 286.55 | 459.46 / 570.19 | 30.22 |
| + Custom Kernels | 16 | 3967.65 | 4218.96 / 4219.89 | 301.62 | 453.43 / 584.41 | 29.85 |
| 原生 BF16 | 32 | 6365.73 | 8663.96 / 8665.78 | 200.20 | 318.60 / 606.02 | 54.60 |
| + FP8 | 32 | 6371.41 | 8669.37 / 8671.21 | 213.87 | 337.04 / 619.33 | 53.40 |
| + SpecDecode | 32 | 6380.34 | 8691.45 / 8693.26 | 726.34 | 927.95 / 1138.76 | 29.40 |
| + CUDA Graph | 32 | 6380.52 | 8685.60 / 8687.44 | 732.96 | 937.66 / 1148.87 | 29.24 |
| + Custom Kernels | 32 | 6198.89 | 8446.30 / 8448.20 | 732.11 | 906.10 / 1130.23 | 29.51 |

![吞吐与 TPOT 五配置对照](assets/end_to_end.png)

TPOT 加速比取旧配置 TPOT 除以新配置 TPOT，吞吐比取新配置吞吐除以旧配置吞吐。同一 block 内先计算比值，再取各轮中位数。token 一致性是逐位置比较，覆盖两边的全部匹配请求。

| 增量对照 | B1/512 TPOT 加速比中位数 | TPOT 更低的轮数 | B1/512 吞吐比中位数 | 全矩阵相同 token |
| --- | ---: | ---: | ---: | ---: |
| 原生 BF16 → + FP8 | 0.43× | 0/4 | 0.58× | 8,867 / 10,176 |
| + FP8 → + SpecDecode | 0.92× | 1/4 | 0.94× | 9,436 / 10,176 |
| + SpecDecode → + CUDA Graph | 1.50× | 4/4 | 1.35× | 10,176 / 10,176 |
| + CUDA Graph → + Custom Kernels | 1.10× | 3/4 | 1.07× | 9,069 / 10,176 |

512 token、并发 1 时，原生 BF16、FP8 投机 eager、FP8 投机 Graph、FP8 投机 Graph 加自定义核的平均 TPOT 分别为 25.52、61.52、41.53、37.36 ms。最终组合相对原生 BF16 在 12 个测试点中有 0 个 TPOT 更低，0 个吞吐更高。带 Graph 的两组原始计数中共有 8 次捕获、314 次回放和 17,475 次 eager 验证记录，计数包含预热。各记录以请求为单位。FP8 投机 eager 与 Graph 对照的 10,176 个 token 全部一致。排除预热后，带 Graph 的两组 replay 占验证记录的 1.75%。这解释了收益主要来自低并发固定形状。投机 eager 在合成输入上的 τ 为 0.140，单次验证平均只接受少量额外候选。Phase 1 原生矩阵使用了 32 输出 token 及重叠调度，比较时使用本套件内配对样本。

## 领域、拓扑与温度

树扩展优先级由 Draft 累积对数概率决定。更宽的候选预算提高了这批 Greedy 数学和代码样本的候选命中率，收益随 Draft 与温度变化。数学微调的大树 τ 为 0.371，通用头为 0.116。代码微调的 Greedy 大树 τ 为 0.091，通用头为 0.200。温度 0.6 和 1.0 的 CPU 统计检验约束同一 Target logits 的采样分布，GPU 真实链路的完整一致性结果以 Greedy BF16 为准。 [领域汇总](../benchmarks/raw/draft/evaluation/acceptance_summary.json) [训练报告](06_draft_training.md)

![三领域的草稿接受长度](assets/draft_acceptance.png)

## 通信和算子

32B BF16 原生 Decode 的 CUDA 核累计时长中，GEMM/GEMV 占 59.16%，NCCL 占 37.47%，Attention/KV 占 1.82%。CPU NVTX 范围外加 GPU 时间会重复计算重叠区间，分别列出。GPU 0–3 同 NUMA SHM 与跨 NUMA SHM 的 5,120 元素 BF16 AllReduce 中位数分别为 43.82 与 69.60 μs。自研 FP8 ring 的每 rank 软件发送负载为 7,704 字节，BF16 理想 ring 的同口径值为 15,360 字节。实际 FP8 路径耗时 1,049.27 μs，量化、两阶段收发和小消息固定成本抵消了节省的字节。最终套件固定使用原生 NCCL。 [Nsight 原始剖析](../benchmarks/raw/baseline/tp4-bf16-profile-2025/decode_profile.json) [节点内通信数据](../benchmarks/raw/spec/comm-node-shm.jsonl)

![4 卡 PCIe Decode 占比与 TP4 归约](assets/pcie_communication.png)

树掩码 Triton 在 B4、前缀 512、13 节点 Graph 微基准中为 13.82 μs，FlashInfer 为 20.35 μs。相同配置的前缀拉长到 8192 时，Triton 与 FlashInfer 分别为 174.46 和 46.53 μs。按行 FP8 在 B4、128 行／样本、隐藏维 5120 时为 7.17 μs，对照 CUDA C++ 9.98 μs。图中的带宽是逻辑吞吐估计，其分母为 CUDA Event 实测时长。重复输入上的 L2 重用可使其超过 RTX 4090 标称 DRAM 峰值。 [算子矩阵](../benchmarks/raw/kernels/microbench-graph/microbench.jsonl) [Roofline 方法](03_kernel_optimization.md)

![自研算子速度与有效逻辑带宽](assets/fused_kernels.png)

## 三个现场排障复盘

### 1. API 已就绪，四卡首条请求 Gloo 广播仍然超时

最早一次压测连续等到 `Timed out waiting 60000ms for send operation to complete`。就绪检查和 Gloo rank 初始化均已过，说明还需追踪应用层的订阅连接。PUB 发首条调度消息时，SUB 的连接与订阅是异步的。一个 rank 没接到消息就不会进入同一 Gloo 广播。改用 XPUB 并在启动时等待每个订阅者的订阅帧，CPU 回归验证三订阅者收到首条消息，四卡基线完成。 [初次错误](../benchmarks/raw/baseline/debug/first-request-gloo.log) [握手实现](../third_party/mini-sglang/python/minisgl/utils/mp.py) [回归测试](../tests/test_tp_broadcast.py)

### 2. 重叠调度下客户端提前结束和取消后的 KV 页账目错误

一次冷启动超时触发取消后，缓存守恒断言出现 `free_pages(72475) + cache_pages(6) != num_pages(72475)`。另一次流式验证观察到 4 token 只返回 3 个。两种现象共用主机输出与 GPU 在途批次的同步窗口。收到取消时先处理在途批次再回收请求，用主机已提交输出长度判定流结束，并清理 detokenizer 用户状态。对应回归测试覆盖最后一轮输出与页分区。后续四卡的 128 请求压测和主动取消在页池守恒检查下完成。 [取消错误](../benchmarks/raw/baseline/debug/cold-start-abort.log) [提前结束](../benchmarks/raw/baseline/debug/overlap-short-stream.log) [主调度器](../third_party/mini-sglang/python/minisgl/scheduler/scheduler.py) [压测数据](../benchmarks/raw/spec/stress/)

### 3. 树掩码正确时 BF16 Greedy 仍出现 argmax 翻转

留出题目 81 的原生输入形状出现两项 22.25 的 logits。根节点打包后排序变为 22.375 对 22.25。同一打包长度的扩展因果链复跑得到完全一致的该行，排除了这个例子中的掩码问题，指向不同 GEMM 形状下的计算舍入。采用 0.5 的经验性 margin 界限，对近并列候选用原形状复算。算法消融的 720 token 全部精确匹配，同组同步 BF16 引擎验证的 252 个 token 也匹配。 [修复前失败样本](../benchmarks/raw/draft/diagnostics/bf16-packed-before-guard.jsonl) [logits 对比](../benchmarks/raw/draft/greedy-debug.json) [BF16 引擎对照](../benchmarks/raw/spec/matched-bf16-paired.json)

## 工具与实验限制

- 系统自带 Nsight Systems 2023.4.4 导入 32B 的 CUDA 事件失败。隔离解包 2025.4.1 并限定 CUDA/NVTX 采集后得到可解析报告。 [原始导入错误](../benchmarks/raw/baseline/debug/nsys-import-order.log) [Decode 核 CSV](../benchmarks/raw/baseline/tp4-bf16-profile-2025/decode_kernels.csv)
- TileLang 的显式布局候选推导失败，`ncu` 的计数器权限被系统拒绝。使用 Triton、独立 CUDA C++、PyTorch Profiler 和 CUDA Events 完成算子验收。 [TileLang 栈](../benchmarks/raw/kernels/tilelang-check.log) [ncu 日志](../benchmarks/raw/kernels/ncu.log) [Profiler 轨迹](../benchmarks/raw/kernels/microbench/torch_profile_trace.json)
- 常规 BF16／FP8 对照采用合成固定长度输入，反映处理成本和排队行为。业务上的领域命中率与生成质量需按照实际流量的分布另测。32B FP8 可采用张量尺度或行尺度，分别保留 [Phase 4 token 对照](../benchmarks/raw/kernels/engine-paired.json) 和最终评估的逐轮对照。
