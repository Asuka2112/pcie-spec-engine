# 完整性能报告

## 四卡交错实验

所有对照运行 Qwen2.5-32B-Instruct，固定 GPU 0–3、同 NUMA SHM、TP4、同步调度、Greedy 和 16 个输出 token。每轮涵盖输入长度 512、2048、8192 与客户端并发 1、4、16、32 的笛卡尔积。矩阵使用确定性生成的 token ID，领域草稿另用留出真实题目评价。显存比例固定为 0.85。

每轮的五种配置用相同种子生成相同请求，按正序、反序和两轮互为反序的重排执行。每配置独立启动，先执行 4 token 启动预热，再在 512 token 输入长度上预热每个客户端并发。正式采样保留全部 HTTP 客户端请求时间戳、GPU 利用率、温度、SM/显存时钟和功耗。交错次序降低升温和时序漂移的影响。128 个正式请求的稳定性压测另见 Phase 3。 [评估代码](../benchmarks/full_eval.py) [引擎压测](07_engine_integration.md)

| 配置 | 权重与线性激活 | 投机验证 | 验证 Graph | 融合算子 |
| --- | --- | --- | --- | --- |
| BF16 native | BF16 |  |  |  |
| + FP8 | E4M3 |  |  |  |
| + SpecDecode | E4M3 | 5 深度 / 4 Top-K / 12 候选 |  |  |
| + Verify Graph | E4M3 | 同上 | 满预算单请求 |  |
| + Custom Kernels | E4M3 | 同上 | 满预算单请求 | Tree Paged Attention 与逐行 FP8 |

TTFT 用客户端发请求到收首 token 的时间，TPOT 用首尾 token 时间差除以 15。报告按输入长度、并发与配置汇集每个请求的 TTFT/TPOT 后计算均值和 P95/P99。输出吞吐按每个整组测量的输出 token 数除以从首个请求发出至最后 token 抵达的跨度，再汇总各轮。百分位采用线性插值。并发 1 只有 4 个正式请求样本，P99 是小样本尾部描述。P05 用于观测吞吐的低端。配对表逐轮报告绝对变化、比值和 token 一致性。

<!-- FULL_EVAL_RESULTS -->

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
