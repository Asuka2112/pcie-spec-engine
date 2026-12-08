# 面向 PCIe 多卡的训练–推理一体化投机解码引擎

面向无 NVLink 的 RTX 4090 集群，在 Qwen2.5-32B-Instruct 上实现三层隐藏态训练、动态候选树、Mini-SGLang 源码级验证与缓存提交，以及两种融合 GPU 算子。实验包含对话、代码与数学的 Draft 消融，4 卡端到端、NCCL 链路和 CUDA 核的原始记录。

## 架构

```mermaid
flowchart LR
  subgraph Offline["Draft 训练"]
    DATA["UltraChat / MBPP / GSM8K"] --> FEAT["32B Target 特征抽取<br/>第 10、32、53 层"]
    FEAT --> TRAIN["三步 GRU Draft Head<br/>通用 / 代码 / 数学"]
  end
  subgraph Online["Mini-SGLang · PCIe TP4"]
    API["客户端请求"] --> SCHED["连续批处理 / 前缀匹配"]
    SCHED --> DRAFT["Rank 0 构建候选树"]
    TRAIN --> DRAFT
    DRAFT --> PACK["祖先掩码 / RoPE 深度 / 临时 KV 页"]
    PACK --> VERIFY["Target 验证<br/>Eager 或固定形状 CUDA Graph"]
    KERNEL["Triton Tree Paged Attention<br/>Triton Residual + RMSNorm + FP8"] -. 可选 .-> VERIFY
    VERIFY --> ACCEPT["按 Target 取样 / Greedy 复核"]
    ACCEPT --> KV["提交接受路径 / 释放拒绝页"]
    KV --> SCHED
    ACCEPT --> STREAM["输出 token 流"]
  end
```

## 实测结果

- **精度与缓存**方面，同卡组同步 BF16 引擎的 252 个 token 全部一致。领域消融另有 720/720 Greedy token 一致。128 请求压测含前缀复用与主动取消，记录 127 次前缀命中、18,628 个拒绝页回收。 [引擎报告](docs/07_engine_integration.md) [训练报告](docs/06_draft_training.md)
- **通信**方面，原生 BF16 TP4 短上下文 Decode 的 NCCL 核占累计 GPU 核时长 37.47%。同 NUMA SHM 的 5,120 元素归约中位数 43.82 μs，强制 Socket 为 490.84 μs。 [基线剖析](docs/02_baseline_profiling.md) [通信原始记录](benchmarks/raw/spec/)
- 在**融合算子** Graph 微基准中，B4、前缀 512、13 节点的 Triton 树注意力为 13.82 μs，FlashInfer FA2 为 20.35 μs。前缀增长至 8192 后，FlashInfer 更快。RMSNorm/FP8 在 B4、每样本 128 行、隐藏维 5120 上为 7.17 μs，CUDA C++ 对照为 9.98 μs。 [算子报告](docs/03_kernel_optimization.md)

### 四卡终测

4 轮交错配对、3,180 个正式请求、50,880 个输出 token。下表为平均 TPOT（ms/token）和端到端吞吐（tokens/s）。全矩阵包含 512、2048、8192 输入长度及 1、4、16、32 并发。 512 token、并发 1 时，验证 Graph 与融合算子将 FP8 投机平均 TPOT 从 61.52 ms 降至 37.36 ms，原生 BF16 为 25.52 ms。完整组合在本次 12 个测试点的 TPOT 与吞吐均落后于原生 BF16。 [均值/P95/P99](benchmarks/raw/full-eval/summary.csv) [逐轮配对](benchmarks/raw/full-eval/paired.csv)

| 输入 512 token 的指标 | 并发 1 | 并发 4 | 并发 16 | 并发 32 |
| --- | ---: | ---: | ---: | ---: |
| 原生 BF16 | 25.52 / 24.26 | 39.45 / 43.29 | 51.30 / 52.77 | 200.20 / 54.60 |
| + FP8 | 55.24 / 14.57 | 68.56 / 34.20 | 74.00 / 49.30 | 213.87 / 53.40 |
| + SpecDecode | 61.52 / 13.59 | 112.51 / 24.89 | 288.30 / 30.16 | 726.34 / 29.40 |
| + CUDA Graph | 41.53 / 18.17 | 113.41 / 24.81 | 286.55 / 30.22 | 732.96 / 29.24 |
| + Custom Kernels | 37.36 / 19.53 | 117.05 / 24.38 | 301.62 / 29.85 | 732.11 / 29.51 |

![五种推理配置的端到端吞吐与 TPOT](docs/assets/end_to_end.png)

## 在 Linux CUDA 服务器复现

实测运行时为 Python 3.10、CUDA Toolkit 12.4、PyTorch 2.8.0+cu126、4090 sm_89。安装到独立 `.venv`。需要 CUDA、支持 C++20 的编译器和 Python venv 模块。运行时在 `.cache` 存放 JIT 产物，模型优先使用已有 ModelScope 缓存。

```bash
scripts/setup_env.sh
scripts/run_phase0_probe.sh benchmarks/raw/repro-hardware
target=$(scripts/get_model.sh Qwen2.5-32B-Instruct)
scripts/run_baseline.sh --suite benchmarks/raw/repro-baseline --model "$target" --wait-seconds 1800
```

发布的实验归档含 SHA-256 清单。下列命令根据源数据清单拉取相同的公开数据，训练检查点默认写在 `.cache/draft-runs/repro/checkpoints/`。服务器或不同的训练运行如产生不同权重哈希，应保留新的实验清单。

```bash
source scripts/runtime_env.sh
python training/fetch_public_data.py .cache/datasets --manifest benchmarks/raw/draft/dataset_manifest.json
python training/prepare_data.py .cache/datasets .cache/datasets-normalized
scripts/run_draft.sh "$target" .cache/datasets-normalized/prompts.jsonl repro
draft=.cache/draft-runs/repro/checkpoints/general.pt
scripts/run_full_eval.sh --model "$target" --checkpoint "$draft" \
  --devices 0,1,2,3 --output benchmarks/raw/repro-full-eval
```

同一个评估目录可以用原参数续跑，已完成的配置保留，未完成尝试移动至 `attempts/`。用 `--summarize-only` 从原始 JSONL 重新生成总表和配对 CSV。更换卡组或运行源代码时请使用新目录。

```bash
python -m pytest -q tests/test_spec_correctness.py
python scripts/with_gpus.py --count 1 --wait-seconds 900 -- python -m pytest -q tests/test_kernels.py
python scripts/with_gpus.py --count 1 --wait-seconds 900 -- python benchmarks/benchmark_kernels.py \
  --output benchmarks/raw/repro-kernels --profile
python -m venv .venv-plots
.venv-plots/bin/python -m pip install matplotlib==3.9.4
.venv-plots/bin/python benchmarks/plot_full_eval.py
```

所有实测通过 `scripts/with_gpus.py` 申请 1–4 张符合显存、GPU 利用率、活动计算进程条件的空闲卡。四卡配对实验使用同一组卡，条件不足时等待，超时返回 75。Graph 仅用于满预算的单请求验证。FP8 和自定义算子走显式开关。

## 文档与代码入口

| 内容 | 入口 |
| --- | --- |
| 阶段验收和排障状态 | [PROGRESS.md](PROGRESS.md) |
| 主机拓扑、运行时、显存与模型库存 | [硬件报告](docs/01_hardware_profile.md) |
| 原生 BF16／FP8／TP+DP 数据与 Nsight Systems | [基线报告](docs/02_baseline_profiling.md) |
| PyTorch 参考、Roofline 和端到端核对照 | [算子报告](docs/03_kernel_optimization.md) |
| 交错 A/B、尾延迟与排障复盘 | [完整性能报告](docs/04_ablation_and_profiling.md) |
| 两版真实项目经历与 15 道面试题 | [简历与面试包](docs/05_resume_and_interview_pack.md) |
| Draft 训练、接受长度、精度 | [Draft 报告](docs/06_draft_training.md) |
| 树验证、前缀缓存、CUDA Graph 和 PCIe 通信 | [引擎报告](docs/07_engine_integration.md) |
| 客户端逐 token 流及 GPU 遥测 | [原始基准数据](benchmarks/raw/) |

## 许可证和参考

项目新增源码使用 MIT，内嵌 Mini-SGLang 保留上游 MIT 许可和固定提交。Qwen 权重、依赖和公开数据遵循各自许可。 [项目许可证](LICENSE) [Mini-SGLang 上游版本](third_party/mini-sglang.UPSTREAM) [EAGLE-2](https://arxiv.org/abs/2406.16858) [EAGLE-3](https://arxiv.org/abs/2503.01840)
