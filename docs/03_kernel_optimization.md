# Phase 4 · 双融合算子与 Roofline 分析

在 RTX 4090 上验证了 Triton 树掩码 Paged Attention 与 Residual + RMSNorm + FP8 两个算子。32B TP4、512 token、并发 1 的算子集成对照中，平均 TPOT 从 47.70 ms 降到 41.45 ms，输出吞吐从 12.57 增至 13.54 tokens/s。并发 4 和 16 的延迟及吞吐变化在 1.5% 内。融合 FP8 路径用独立开关控制。

## 实现与正确性

- 树掩码 Paged Attention 直接通过页表索引 K/V。每个查询使用一个 32 位祖先掩码，结合隐式连续前缀判断可见性。每个查询块重用 K/V tile，由 online softmax 在 FP32 中更新最大值、归一化和累加状态。内核支持 GQA 及不同请求长度。验证树超过 32 个节点时，集成路径使用 FlashInfer。见 [Triton 内核](../kernels/tree_attention.py) 和 [Attention 接入](../third_party/mini-sglang/python/minisgl/attention/fi.py)。
- 按行融合残差加法、FP32 RMS 累积和 E4M3 量化，返回 BF16 残差、FP8 激活和 FP32 行尺度。Qwen2 的 gate/up GEMM 使用单位激活尺度，再用单个 Triton epilogue 将行尺度应用至两路结果并执行 SwiGLU。另有 CUDA C++ 实现，分别用线程块归约和原生 E4M3 转换与 Triton 对比。见 [Triton 内核](../kernels/rmsnorm_fp8.py) 和 [CUDA C++ 对照](../kernels/rmsnorm_fp8_cuda.cu)。
- `torch.testing.assert_close` 校验 PyTorch 参考。覆盖 FP16/BF16、ragged batch、零前缀、32 节点、非对齐头宽 37、非对齐隐藏维 133、隐藏维 5120、空张量及全零激活行。硬件运行 **12/12 通过**。TileLang 0.1.9 在测试形状的布局推导阶段返回 `no available layout found`，转用 Triton 与 CUDA C++。见 [测试](../tests/test_kernels.py)、[pytest 日志](../benchmarks/raw/kernels/pytest.log) 和 [编译失败栈](../benchmarks/raw/kernels/tilelang-check.log)。

## 微基准和带宽模型

树注意力矩阵为 B ∈ {1, 4}、前缀 ∈ {128, 512, 2048, 8192}、树大小 ∈ {1, 7, 13}，对比 PyTorch、FlashInfer FA2、Triton。RMSNorm/FP8 矩阵为 B ∈ {1, 4}、每样本行数 ∈ {1, 128, 512}、隐藏维 ∈ {1024, 5120}，对比 PyTorch、CUDA C++、Triton。每种方法预热 4 次，使用 25 个 CUDA Event 样本，在每次 Graph 回放中执行连续 16 次调用，取折算单次中位数。还保存了 eager 入口的同形状记录。见 [Graph 原始样本](../benchmarks/raw/kernels/microbench-graph/microbench.jsonl) 和 [eager 原始样本](../benchmarks/raw/kernels/microbench/microbench.jsonl)。

| 算子和形状 | PyTorch μs | 优化对照 μs | Triton μs | Triton 相对 PyTorch | Triton 有效逻辑 GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tree B1 · 前缀 512 · 13 节点 | 46.72 | FlashInfer 20.99 | 14.27 | 3.27× | 42.48 |
| Tree B4 · 前缀 512 · 13 节点 | 164.35 | FlashInfer 20.35 | 13.82 | 11.89× | 175.44 |
| Tree B4 · 前缀 2048 · 13 节点 | 351.30 | FlashInfer 25.15 | 45.82 | 7.67× | 190.76 |
| Tree B4 · 前缀 8192 · 13 节点 | 1431.17 | FlashInfer 46.53 | 174.46 | 8.20× | 194.91 |
| Norm B4 · 1 行/样本 · H5120 | 26.30 | CUDA C++ 5.76 | 2.30 | 11.42× | 66.67 |
| Norm B4 · 128 行/样本 · H5120 | 97.66 | CUDA C++ 9.98 | 7.17 | 13.63× | 2561.71 |
| Norm B4 · 512 行/样本 · H5120 | 697.34 | CUDA C++ 38.34 | 21.82 | 31.95× | 3364.13 |

`ncu` 返回 `ERR_NVGPUCTRPERM`。使用 CUDA Event 计时和 PyTorch Profiler 的 CUDA Activity 检查 launch 序列，未改共享机器权限。Profiler 的 CPU 和 Device 区间包含单独的 eager 样本，表格采用独立 Graph 中位数。见 [ncu 日志](../benchmarks/raw/kernels/ncu.log)、[Profiler 统计](../benchmarks/raw/kernels/microbench/torch_profile_summary.json)、[Profiler 时间线](../benchmarks/raw/kernels/microbench/torch_profile_trace.json)。

Roofline 用最少逻辑字节数除以实测耗时。Attention 的工作量以有效 QK/PV 的 FMA 数计，B4/512/13 的算术强度约 56.6 FLOP/B，低于 4090 的 BF16 稠密 Tensor Core 理论折点 328 FLOP/B（330.3 TFLOP/s ÷ 1008 GB/s）。该形状的逻辑速率约为显存标称峰值的 17.4%。真实 DRAM 流量还受 GQA 重用、L2、掩码填充和实际内核指令影响。长前缀依次遍历 K/V tile 的时间增长明显，FlashInfer 在 8192 token 样本更快。归一化的近似强度是 1 FLOP/B，重复访问同一输入能从 L2 获益，逻辑字节速率可超过显存理论峰值。表中的 GB/s 和比值均以逻辑字节计算。 [NVIDIA Ada 白皮书](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30)

## 端到端对照

32B FP8 TP4、相同 GPU 0–3、同步调度、树验证加 Graph、512 token 输入、16 token 输出。每个配置一次，最终配对重复实验见 Phase 5。

| 并发 | FlashInfer + 原 FP8 TPOT | 双融合 TPOT | 原输出 tokens/s | 双融合输出 tokens/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 47.70 ms | 41.45 ms | 12.57 | 13.54 |
| 4 | 112.37 ms | 113.86 ms | 24.36 | 24.00 |
| 16 | 304.99 ms | 305.24 ms | 29.13 | 29.43 |

两条 FP8 路径使用不同的激活尺度粒度。21 个配对请求的 336 个 token 中匹配 275 个，精确一致门禁依据 Phase 2/3 的原生 BF16 对照。可用 `MINISGL_TRITON_TREE=1 MINISGL_TRITON_FP8_NORM=1` 启用两项优化。见 [对照原始结果](../benchmarks/raw/kernels/engine-control/requests.jsonl)、[融合原始结果](../benchmarks/raw/kernels/engine-fused/requests.jsonl) 和 [逐 token 比较](../benchmarks/raw/kernels/engine-paired.json)。

## 复现

```bash
source scripts/runtime_env.sh
python scripts/with_gpus.py --count 1 --wait-seconds 900 -- python -m pytest -q tests/test_kernels.py
python scripts/with_gpus.py --count 1 --wait-seconds 900 -- python benchmarks/benchmark_kernels.py --output benchmarks/raw/repro-kernels --profile
```
