# 面向 PCIe 多卡的投机解码加速引擎

项目以 Qwen2.5-Instruct 和 Mini-SGLang 为起点，目标是在无 NVLink 的 RTX 4090 服务器上连接 Draft Head 训练、树形验证与融合算子，并保留可复现的原始实验数据。

Phase 0–3 已通过，当前处于 Phase 4。[项目进度](PROGRESS.md)记录各阶段验收状态。[硬件报告](docs/01_hardware_profile.md)包含服务器拓扑和原始采集记录。

以下命令在目标 Linux 服务器复现环境验证。

```bash
scripts/setup_env.sh
scripts/run_phase0_probe.sh
```

GPU 启动器按任务请求取用 1–4 张空闲卡。卡不够时退出，退出码为 75。

Phase 1 的基线命令、指标口径和运行状态见 [基线与 Nsight](docs/02_baseline_profiling.md)。

Phase 2 的数据、训练曲线和 BF16 数值复核见 [Draft Head 训练与验证](docs/06_draft_training.md)。
