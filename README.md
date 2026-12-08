# 面向 PCIe 多卡的投机解码加速引擎

项目以 Qwen2.5-Instruct 和 Mini-SGLang 为起点，目标是在无 NVLink 的 RTX 4090 服务器上连接 Draft Head 训练、树形验证与融合算子，并保留可复现的原始实验数据。

当前处于 Phase 0。[项目进度](PROGRESS.md)记录各阶段验收状态。[硬件报告](docs/01_hardware_profile.md)包含服务器拓扑和原始采集记录。

在目标 Linux 服务器运行：

```bash
scripts/setup_env.sh
scripts/capture_env.sh
python3 scripts/with_gpus.py --count 1 -- .venv/bin/python scripts/probe_cuda.py
```

GPU 启动器按任务请求取用 1–4 张空闲卡。卡不够时退出，退出码为 75。
