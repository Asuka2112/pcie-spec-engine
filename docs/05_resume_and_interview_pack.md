# 简历与面试材料

## 简历版本一 · AI Infra／推理引擎

**PCIe 多卡投机解码引擎｜Mini-SGLang、PyTorch、CUDA、Triton**

- 在无 NVLink 的 4× RTX 4090 上改造 Mini-SGLang 运行 Qwen2.5-32B，接入单次树验证、Paged/Radix KV 接收与回滚、前缀复用和固定形状 CUDA Graph。相同卡组、同步 BF16 对照下 **252/252 token** 精确一致，完成 **128 个压测请求、127 次前缀命中、18,628 个拒绝页回收**。 [BF16 配对](../benchmarks/raw/spec/matched-bf16-paired.json) [并发压测](../benchmarks/raw/spec/stress-stats.jsonl)
- 用 Nsight Systems 定位 32B TP4 Decode 的 NCCL 核占累计 GPU 核时间 **37.47%**。实测同 NUMA SHM 的 BF16 归约中位数 **43.82 μs**，同组 Socket 为 **490.84 μs**。自行实现树掩码 Paged Attention 和动态 FP8 融合算子，在 512 token、并发 1 的四轮交错对照中，验证 Graph 与融合算子将 FP8 投机平均 TPOT 从 **61.52 ms 降至 37.36 ms**。 [Nsight 原始统计](../benchmarks/raw/baseline/tp4-bf16-profile-2025/decode_profile.json) [完整配对报告](04_ablation_and_profiling.md)

**STAR 口述。** 场景是32B 在消费级卡跑 TP4，频繁的小归约和短步调度成本高。任务是接入投机验证并维持多并发下的页池一致性。行动上，从 NVTX 定位计算与通信，按请求维护简洁的验证树和 KV 写入计划，再通过图回放和融合 kernel 降低固定小负载的成本。结果是同一同步 BF16 参考下逐 token 通过，主动取消与前缀复用均经过压测。优化收益随并发和上下文变化，汇报时给出测得收益的负载。 [端到端与并发](07_engine_integration.md)

## 简历版本二 · 推理加速算法

**多层特征 Draft Head 与动态树投机解码｜Qwen2.5-32B、EAGLE-2/3、BF16**

- 从冻结的 32B Target 第 **10、32、53** 层抽取并融合 **13,282 个位置**的隐藏态特征，训练通用、代码、数学三类多步 Draft Head。数学域验证 Top-5 从 **35.56% 提升到 62.60%**，留出题目上的 Greedy 树接受长度由通用头的 **0.116 增至 0.371**。 [训练明细](../benchmarks/raw/draft/training.jsonl) [接受率汇总](../benchmarks/raw/draft/evaluation/acceptance_summary.json)
- 实现累积对数概率的最佳优先树搜索、祖先掩码和只由 Target 取样的路径接受。完成 **180 次领域／拓扑／温度消融**。定位 BF16 打包导致的近并列 logits 次序翻转，添加原形状复核后 **60 个 Greedy 用例的 720/720 token** 复现原生输出。 [消融原始数据](../benchmarks/raw/draft/evaluation/acceptance.jsonl) [数值复核](../benchmarks/raw/draft/greedy-debug.json)

**STAR 口述。** 场景是通用草稿在不同领域覆盖的候选路径不均，低接受率抵消单次验证收益。任务是测出领域微调和树预算对真实接受长度的作用，验证 Greedy 一致性。行动上，分离训练、验证和评测样本，固化隐藏态抽取流程并训练域适配头，用链、两种树和三档温度对照数值正确性与接受长度。结果是数学适配有效，代码验证 Top-5 的提升未转化为同等解码收益。确认 BF16 打包误差并复现修复。 [完整训练与消融](06_draft_training.md)

## 15 道面试深挖题

### 1. 这个 Draft Head 与 EAGLE-3 的关系是什么？

借鉴多层特征融合与直接预测 token，在冻结 Qwen Target 上抽取三层同位置状态，拼接经 LayerNorm 和线性投影初始化单层 GRUCell。GRU 每次消费父 token，使用频次筛选的输出词表预测子 token。训练展开三个真实父 token，有 teacher forcing 偏差。论文中的 Training-Time Test 对推演时遇到的预测状态作了专门设计。 [Draft 源码](../src/spec_engine/draft.py) [EAGLE-3](https://arxiv.org/abs/2503.01840)

### 2. 训练样本如何对齐，怎样避免跨域验证泄漏？

在目标文本中选取预测位置，使用同一个位置上的三层向量以及其后连续父 token 构造展开输入，预测对应下一 token。数据源按公开划分或不相交区间拆开，推理消融使用 MT-Bench、HumanEval 与另外一段 GSM8K 测试样本。交叉熵只统计 Draft 词表内标签，Top-k 的分母包括所有标签。 [特征提取](../training/extract_features.py) [数据划分](../training/prepare_data.py)

### 3. 为什么代码 Draft 的 Top-5 提高，接受长度却下降？

离线 Top-5 是给定真实父 token 的独立标签覆盖率。线上要匹配同一请求的每一层连续 Target 决策。词表裁剪、任务分布改变、优先级和全树候选预算都可能让早期分叉占用额度。实验中代码微调 Top-5 从 32.82% 到 64.89%，但 Greedy 大树的 τ 为 0.091，低于通用头的 0.200。针对原因可逐深度测量 proposal recall 与预算分配。 [训练与消融](06_draft_training.md)

### 4. 动态树怎么选节点，为什么不把每个分支展开到底？

给候选路径的权重取累积对数概率。每个请求将候选放入最大优先队列，每次弹出一个候选并在深度允许时插入子候选，直到全局节点数达到预算。由于增量对数概率非正，祖先先于后代进入序列，便于一次生成验证掩码。批量实现每轮为多个请求同时运行 GRU，减少 rank 0 的重复发射。 [树搜索](../src/spec_engine/tree.py) [EAGLE-2](https://arxiv.org/abs/2406.16858)

### 5. 温度大于 0 时怎样保持目标采样分布？

当前树验证从该已提交前缀对应的 Target logits 直接取样。若抽中某个子节点，就沿该分支读取 Target 的下一行。抽中的 token 不在树上时，仍提交抽到的 token，下一轮继续。按此前缀条件重复这个过程，树只决定这轮可推进多远。经典链式 speculative sampling 从 Draft 取样，另需 `min(1, p/q)` 接受和归一化的 `(p-q)+` 回补。 [采样源码和检验](../tests/test_spec_correctness.py) [Speculative Decoding 论文](https://proceedings.mlr.press/v202/leviathan23a.html)

### 6. RoPE 的位置为什么取树深，掩码应该屏蔽哪些 token？

验证布局中的物理行号可能把两个兄弟节点放在相邻行，两节点的实际文本位置相同。RoPE 位置使用前缀长度加深度。每个查询能看见整个已提交前缀和从根到自身的祖先。屏蔽兄弟、其他分叉、后代和批内其他请求，否则 Target logits 会条件化在未提交 token 上。 [布局与接受](../src/spec_engine/tree.py)

### 7. BF16 Greedy 为什么存在浮点不一致，0.5 阈值有什么限制？

不同 GEMM 形状可选择不同 kernel 或分块，有限精度下归约次序改变。实测两个 22.25 的 logits 在打包后变为 22.375 与 22.25，同形状因果链与树掩码的该行完全一致。对 Top-2 margin 小于阈值的决策执行原形状复核。阈值是经验值，严格的普适保证需要可证明误差界或执行原形状验证。 [现场 logits](../benchmarks/raw/draft/greedy-debug.json)

### 8. KV 页的提交、回滚和取消如何保持一致？

树验证先为新根和候选申请临时页，确定接受路径后把这些页映射到请求的逻辑位置，释放所有拒绝页。完成或取消时由原生缓存管理器处理已提交页。输出同步点必须保证当前正在写的页完成后再回收。空闲检查用空闲页数加缓存占用页数等于总页数验证守恒。 [调度器](../third_party/mini-sglang/python/minisgl/scheduler/spec_decode.py) [页生命周期测试](../tests/test_verification_pages.py)

### 9. Continuous Batching 与 Prefix Caching 如何协作？

各请求可以持有不同前缀长度、树大小和剩余输出预算。用 Q 和 KV 页索引的两套 CSR 指针表示每段范围。Radix 匹配已有逻辑前缀，使多个请求共用已提交物理页。候选临时页一直保持私有，最终保留的单路径才延伸该请求。 [集成和压测](07_engine_integration.md)

### 10. TP4 BF16、TP4 FP8 与 TP2+DP2 的取舍是什么？

TP4 分摊一份权重，每次张量并行归约涉及更多 rank。FP8 减少矩阵权重与激活存储，但动态缩放、形状对齐和 BF16 通信仍有成本。TP2+DP2 份额各自处理一部分请求，FP8 使 32B 双份实例可以驻留。Phase 1 在 512 token、并发 32 下实测 TP2+DP2 FP8 183.15 tokens/s，TP4 FP8 96.40 tokens/s。 [基线矩阵](02_baseline_profiling.md)

### 11. P2P 不通时怎么做 NCCL 选型，为什么 FP8 ring 更慢？

用拓扑矩阵找同 NUMA 组，再查 CUDA peer access 实际可达性，最后测指定消息大小下的 SHM 和 Socket。当前组间是 SYS，组内是 NODE，驱动拒绝 GPU P2P。FP8 应用层软件负载为每 rank 7,704 字节，BF16 理想 ring 为 15,360 字节。实测 FP8 多次收发、缩放、反量化和分阶段归约的固定成本主导，因此生产默认保留同 NUMA SHM 的原生 NCCL 路径。 [集成报告](07_engine_integration.md)

### 12. 如何在动态批次中应用 CUDA Graph？

对“一请求、候选填满预算”的验证形状捕获，预先分配 token、位置、写页、页索引与掩码的长生命周期缓冲区。回放前原位更新数据和参数，保持捕获的地址不变。其余形状进入 eager。固定形状的 Graph 避免许多 launch，多请求收益取决于低成本 bucket 和满足条件的比例。 [调度器](../third_party/mini-sglang/python/minisgl/scheduler/spec_decode.py) [NVIDIA Graph 指南](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/handling-dynamic-patterns.html)

### 13. 树掩码 Paged Attention 的 online softmax 如何工作？

每段页表直接定位 K/V。一个 tile 读取一段 K/V，祖先 bitmap 屏蔽无效 logit。维护当前最大值 `m`、指数和 `l` 和输出分子 `o`。遇到更大的 tile 最大值时，把旧 `l/o` 乘 `exp(m_old - m_new)` 再累计新 tile，最后返回 `o/l`。短前缀可从紧凑掩码与 K/V 重用获益，长前缀的顺序 tile 循环会压低并行度。 [Triton 树注意力](../kernels/tree_attention.py) [微基准](03_kernel_optimization.md)

### 14. 按行 FP8 如何处理 scale，精度边界在哪里？

计算 `s = max(abs(x)) / 448` 并对全零行设置正下界，把 `x/s` 限幅转换为 E4M3，再将行尺度应用到 gate/up 两路投影后计算 SwiGLU。融合减少中间 BF16 往返，逐行与原生张量级缩放可以选择不同舍入。报告保留逐 token 对照结果。CUDA C++ 参考用独立归约和原生转换复查。 [归一化和 epilogue](../kernels/rmsnorm_fp8.py) [数值与端到端](03_kernel_optimization.md)

### 15. 如何证明优化来自 kernel 而非热机、缓存或测量口径？

隔离核测试用预热、CUDA Events 与 Graph 摊薄 Python 发射，另留 eager 和 Profiler 原始记录。端到端固定卡组和采样配置，按 block 使用同一输入种子，切换配对执行顺序，记录显存、温度、时钟与功耗。TTFT 包括排队和预填充，TPOT 只从首 token 到末 token 计算。GPU counter 无法读取时，应把最小逻辑字节数和实测时间得到的带宽与硬件 DRAM 峰值清楚区分，重复地址的 L2 重用可以让有效带宽超过显存峰值。 [实验入口](../scripts/run_full_eval.sh) [Nsight 权限说明](https://developer.nvidia.com/ERR_NVGPUCTRPERM)
