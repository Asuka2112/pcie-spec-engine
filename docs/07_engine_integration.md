# Phase 3 · Mini-SGLang 集成与 PCIe 调优

## 树验证和缓存正确性

草稿头在 TP rank 0 批量推演各请求的优先队列，各 rank 接收同一批树结构。验证批次将候选树映射到临时 KV 页。查询只能看见已提交前缀和自身的祖先，树深决定 RoPE 位置。接收路径按逻辑顺序写入目标请求的页表，拒绝页立即回到空闲队列。完成或取消时由原生 Radix 缓存接管或释放已提交页。默认启用 BF16 Greedy 小间隔复算。

相同 GPU 0–3 与同步调度的 BF16 对照在并发 1、4、16 下完成 21 个请求，252 个 token 逐一相同。早期拓扑不匹配的 BF16 对照得到 241/252，FP8 早期与原生对照得到 244/252。FP8 的一批激活动态缩放会随批次形状变化。FP8 的 eager 与 Graph 自身对照为 252/252。各结果仅描述该次采样。 [BF16 匹配对照](../benchmarks/raw/spec/matched-bf16-paired.json) [FP8 对照](../benchmarks/raw/spec/tp4-fp8-eager-paired.json) [Graph 对照](../benchmarks/raw/spec/fp8-eager-graph-paired.json)

四卡连续压测发送 128 个正式请求和一个主动断开请求。16 并发请求共享 96 token 前缀，127 次命中，最高复用 96 token。统计到 1,929 个提交页和 18,628 个拒绝页。请求流完整返回，服务通过空闲时的页池守恒检查，采样峰值为 21,676 MiB，压测期间没有 OOM。 [请求日志](../benchmarks/raw/spec/stress/requests.jsonl) [回收与命中日志](../benchmarks/raw/spec/stress-stats.jsonl) [取消记录](../benchmarks/raw/spec/stress/cancelled.json)

## 通信与 CUDA Graph

驱动矩阵未发现 `PIX` 或 GPU P2P 可达组合。优先使用同 NUMA 的 `NODE` 组并保留 NCCL SHM。相同 GPU 0–3 上，5,120 元素的 BF16 AllReduce 跨 rank 中位数为 43.82 μs，强制 Socket 时为 490.84 μs。跨 NUMA 的 0、1、4、5 组使用 SHM 时为 69.60 μs。

自研 FP8 环形算法用缩放后的 E4M3 字节包做 reduce-scatter 和 all-gather。每个分块附 4 字节缩放值。5,120 元素、TP4 时每 rank 软件发送负载为 7,704 字节，BF16 理想同形状 ring 的计算参考为 15,360 字节。FP8 环形同 NUMA 测得 1,049.27 μs，累积归约的相对 L2 误差约 3.02%。发送负载来自编码张量大小，时延来自 CUDA Events。默认保留 BF16 NCCL，使用 `MINISGL_FP8_COMM=1` 单独打开该实验路径。 [NODE SHM](../benchmarks/raw/spec/comm-node-shm.jsonl) [NODE Socket](../benchmarks/raw/spec/comm-node-socket.jsonl) [跨 NUMA SHM](../benchmarks/raw/spec/comm-cross-shm.jsonl)

固定形状 Graph 为单一请求的完整候选预算分配 FlashInfer 静态 mask、索引与 KV 写入位置缓冲区。Graph 捕获后只在形状匹配时回放，部分树和并发树走 eager。32B FP8 TP4 实测记录 1 次捕获、9 次回放。输入 512 token、并发 1 下的 TPOT 从 74.04 ms 降至 53.96 ms。 [逐轮 Graph 记录](../benchmarks/raw/spec/tp4-fp8-graph-stats.jsonl)

## 阶段性能

以下均使用 32B 及 GPU 0–3。Eager 与 Graph 使用 12 个输出 token。原生 FP8 基线来自 Phase 1 的 32 token 单轮实测，最终同条件配对留到 Phase 5。

| 增量 | 512 token、并发 1 的平均 TPOT | 输出吞吐 |
| --- | ---: | ---: |
| 同步 BF16 原生 | 23.51 ms | 22.18 tokens/s |
| 同步 BF16 + 树验证 | 35.58 ms | 12.40 tokens/s |
| FP8 原生 | 59.50 ms | 14.79 tokens/s |
| FP8 + 树验证 | 74.04 ms | 8.74 tokens/s |
| FP8 + 树验证 + CUDA Graph | 53.96 ms | 11.31 tokens/s |

当前草稿接收长度不足以摊薄所有验证成本。Graph 降低了固定单请求形状的开销，常规多请求路径仍有较高的注意力、CPU 排程和 FP8 量化开销。

## 复现通信与 KV 压测

以下调用使用实际测试的卡组和消息大小，启动器逐次检查卡组是否空闲。保持 `NCCL_P2P_DISABLE=1`，分别测同 NUMA SHM、同 NUMA Socket 与跨 NUMA SHM。

```bash
source scripts/runtime_env.sh
mkdir -p benchmarks/raw/repro-spec
NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=0 NCCL_IB_DISABLE=1 \
  python scripts/with_gpus.py --count 4 --devices 0,1,2,3 --wait-seconds 1800 -- \
  python benchmarks/probe_fp8_ring.py --repeats 20 > benchmarks/raw/repro-spec/node-shm.jsonl
NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 \
  python scripts/with_gpus.py --count 4 --devices 0,1,2,3 --wait-seconds 1800 -- \
  python benchmarks/probe_fp8_ring.py --repeats 20 > benchmarks/raw/repro-spec/node-socket.jsonl
NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=0 NCCL_IB_DISABLE=1 \
  python scripts/with_gpus.py --count 4 --devices 0,1,4,5 --wait-seconds 1800 -- \
  python benchmarks/probe_fp8_ring.py --repeats 20 > benchmarks/raw/repro-spec/cross-shm.jsonl
```

用 README 中准备好的 `target` 和 `draft` 路径启动 BF16 投机压测。请求使用 96 token 公共前缀和 32 token 独立后缀。输出包括前缀复用和页回收明细。

```bash
MINISGL_SPEC_CHECKPOINT="$draft" MINISGL_SPEC_GRAPH=0 \
  MINISGL_SPEC_STATS=benchmarks/raw/repro-spec/stress-stats.jsonl \
  scripts/run_baseline.sh --model "$target" --output benchmarks/raw/repro-spec/stress \
  --tp 4 --devices 0,1,2,3 --precision bf16 --batches 16 --contexts 128 --repeats 8 \
  --shared-prefix-tokens 96 --output-tokens 16 --abort-smoke --port 32142 --wait-seconds 1800
```
