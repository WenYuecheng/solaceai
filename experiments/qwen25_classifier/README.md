# Qwen2.5-7B 四分类 QLoRA

这是早期分类实验的 NVIDIA CUDA 训练记录。基座为 Qwen2.5-7B-Instruct，使用 Unsloth 和 PEFT 做 4-bit QLoRA。2,400 条合成样本按随机种子 3407 切分为 2,160 条训练样本和 240 条验证样本，训练 3 轮、810 步。

使用 [训练依赖](requirements-final.txt) 安装原实验环境，在 [训练脚本](train.py) 内配置 BASE_MODEL、DATA_PATH 和 OUTPUT_DIR。基座模型需单独准备。训练数据使用 [2,400 条合成样本](data/psychqa_synthetic.jsonl.gz)，解压后每行包含 instruction、input、output 三个字段。训练后可用 [适配器冒烟脚本](test_adapter.py) 验证本地推理。

[训练参数和汇总](training-summary.json) · [原始训练曲线](evidence/output/charts/training_metrics.csv) · [训练仪表盘](../../docs/assets/finetuning/training-dashboard.webp) · [后续同底座分类对照](../solace_v3/REPORT_CLASSIFIER.md)
