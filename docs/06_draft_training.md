# Phase 2 · Draft Head 训练与树形解码

## 数据和训练

Target 为 Qwen2.5-32B-Instruct BF16。特征提取在四张 RTX 4090 上加载冻结权重，读取第 10、32、53 层的输出，层号从 0 开始。实际收集 11,617 行训练特征、1,665 行验证特征，每行监督三个连续的前向位置。小型 Draft Head 用单卡训练，通用模型训练 300 步，代码与数学模型分别从通用检查点微调 160 步。

- 对话用 UltraChat 训练和验证，MT-Bench 的首轮问题用于最终验证。 [UltraChat](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) [MT-Bench](https://github.com/lm-sys/FastChat/blob/main/fastchat/llm_judge/data/mt_bench/question.jsonl)
- 代码训练和验证使用 MBPP 的不同公开划分，HumanEval 的题干用于最终验证。 [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) [HumanEval](https://github.com/openai/human-eval)
- 数学使用 GSM8K 官方训练集，验证与最终解码样本分别取自测试集的不同区间。 [GSM8K](https://github.com/openai/grade-school-math)

LayerNorm 与投影融合三层特征，GRUCell 在输入已知父 token 后更新 Draft 状态。输出词表根据训练标签频次选取，三组模型共享映射。交叉熵在覆盖的标签上计算，Top-1 和 Top-5 用全部验证标签作分母。 [数据源哈希和样本数](../benchmarks/raw/draft/dataset_manifest.json) [特征元数据](../benchmarks/raw/draft/features.json)

| 模型 | 初始验证 loss | 最终验证 loss | 初始 Top-5 | 最终 Top-5 |
| --- | ---: | ---: | ---: | ---: |
| 通用模型 | 8.499 | 4.750 | 0.05% | 41.07% |
| 代码微调 | 6.453 | 2.647 | 32.82% | 64.89% |
| 数学微调 | 5.739 | 3.041 | 35.56% | 62.60% |

![Draft Head 验证曲线](assets/draft_training.png)

[原始训练 JSONL](../benchmarks/raw/draft/training.jsonl) [检查点指纹](../benchmarks/raw/draft/checkpoints.sha256)

## 动态树与一致性

Draft 以累计对数概率排序，按树深、每节点分支数和总候选预算展开。验证使用块状掩码，候选节点可以看见提交的整个前缀和自身的祖先。不同分支的同深节点使用相同 RoPE 位置。目标模型逐节点作出采样决策，只有匹配有效子节点时才延长接受路径。

真实 BF16 复测发现，打包改变 GEMM 输入形状时，原始前向中并列的 22.25 logits 变为 22.375 与 22.25。对同一条链使用原始因果掩码和树掩码时，该行 logits 完全相同。当前 Greedy 使用间隔阈值 0.5，对更接近的前两项计算原形状前向后再选 token。  [原始数值对照](../benchmarks/raw/draft/greedy-debug.json)

已完成的消融覆盖链式和两种树形配置，温度 0.0、0.6、1.0。平均接受长度按每次验证中接受的额外候选 token 数计算，已知根 token 不计入。

## 验收结果

12 个留出题目、180 组运行覆盖 3 个拓扑和 3 个温度。60 个 Greedy 用例共 720 个 token，与原形状 BF16 Target 完全一致。其中 94 个路径决策触发原形状复核。概率一致性另用 CPU 测试覆盖温度 0.6 和 1.0。 [完整消融 JSONL](../benchmarks/raw/draft/evaluation/acceptance.jsonl) [汇总](../benchmarks/raw/draft/evaluation/acceptance_summary.json)

| 领域与 Draft | Greedy 链式 τ | 深度 3、Top-K 2、预算 6 | 深度 5、Top-K 4、预算 12 |
| --- | ---: | ---: | ---: |
| 对话、通用 | 0.067 | 0.116 | 0.171 |
| 代码、通用 | 0.067 | 0.143 | 0.200 |
| 代码、微调 | 0.043 | 0.043 | 0.091 |
| 数学、通用 | 0.043 | 0.091 | 0.116 |
| 数学、微调 | 0.263 | 0.333 | 0.371 |

在这批留出题目上，数学微调提高了接受长度，代码微调头在验证标签上的 Top-5 提升未转化为更长的实际接受路径。单卡 Qwen2.5-0.5B 冒烟测试验证了同一进程内在线提取、直接训练并写出检查点的入口。 [在线冒烟日志](../benchmarks/raw/draft/online-smoke.jsonl)
