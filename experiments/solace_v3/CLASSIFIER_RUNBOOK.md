# SolaceAI 四分类训练交接

这个训练包用于 Linux NVIDIA CUDA。Mac 上的 vLLM-Metal 使用同一 Qwen3-1.7B BF16 快照，按模型名选择分类或支持性回答 LoRA。训练使用 1,080 条合成分类样本，开发集 120 条。独立的 400 条回归集和 40 条挑战集在本机验收。

## 准备训练包

在具备冻结语料的项目根目录运行以下命令。已有的 `cuda_bundle/` 可直接从归档步骤开始。包内包含训练与开发集、训练脚本、依赖锁和数据指纹，留出测试集保存在工作区的 `local_eval/`。 [数据与训练记录](REPORT_CLASSIFIER.md#本地证据)

```bash
python -m experiments.solace_v3.classifier_data --output /path/to/new-handoff
cd /path/to/new-handoff
COPYFILE_DISABLE=1 tar -czf solace-emotion-cuda.tar.gz cuda_bundle
shasum -a 256 solace-emotion-cuda.tar.gz > solace-emotion-cuda.tar.gz.sha256
```

## 租卡后

使用 x86-64 Linux、Python 3.11、支持原生 BF16 的 NVIDIA 单卡和约 20 GB 空余空间。L4 24 GB 是参考配置。Ampere、Ada 和 Hopper 采用默认 CUDA 12.4 锁文件。RTX 50 系和其他 Blackwell 卡使用 CUDA 12.8 镜像与 `requirements-cu128.lock`。启动检测读取实际型号、计算能力、可用显存和 PyTorch CUDA 版本，运行 BF16 矩阵乘检查，并据空闲显存选 1、2 或 4 条的 microbatch。每次优化更新最多用 16 条样本。 [PyTorch CUDA 安装矩阵](https://pytorch.org/get-started/previous-versions/)

将 `solace-emotion-cuda.tar.gz` 和同名 `.sha256` 文件复制到实例，校验并解包，然后在解包后的目录执行：

```bash
sha256sum -c solace-emotion-cuda.tar.gz.sha256
tar -xzf solace-emotion-cuda.tar.gz
cd cuda_bundle
nvidia-smi
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements.lock
python -m experiments.solace_v3.train_classifier preflight --base base --download
python -m experiments.solace_v3.train_classifier smoke --base base --output smoke
python -m experiments.solace_v3.train_classifier train --base base --output run
```

如 smoke 遇到显存不足，在新的 smoke 目录加 `--microbatch 2` 或 `--microbatch 1` 重试，并将同一参数用于正式训练。smoke 完成 8 步、保存并重新加载适配器，随后用开发样本检查推理。正式训练重新初始化 LoRA，两轮各 68 步，按开发集高风险漏判、无效输出、Macro-F1、loss 和步数选点。运行日志会记录显存峰值和耗时，正式预算以实测为准。

用 `--max-minutes N` 设本次运行时限。到优化步边界后保存断点并退出，开发验证和导出还需预留时间。续训使用原参数、同一输出目录与 `--resume`。实际 GPU 的空闲显存若发生变化，续训时显式指定启动报告中使用的 microbatch。只加载本次任务生成的 `resume.pt`。

## 回传

从 `run/` 回传 `solace-emotion/`、`training_result.json` 和 `losses.json`，目录关系保持一致。将回传文件的 SHA-256 与训练摘要比对，通过后在租卡平台关闭计费实例。

```bash
cd run
sha256sum training_result.json losses.json solace-emotion/adapter_config.json \
  solace-emotion/adapter_model.safetensors solace-emotion/adapter_provenance.json > SHA256SUMS
tar -czf ../solace-emotion-trained.tar.gz SHA256SUMS training_result.json losses.json solace-emotion
```

下载解包后可执行 `shasum -a 256 -c SHA256SUMS`。本机用同一 BF16 引擎评估冻结的两套分类题。候选两套 Macro-F1 均达到或超过裸底座、无效输出和高风险漏判均为零，再验证应用端的分类、流式回答和风险兜底。 [最新训练与本机验收结果](REPORT_CLASSIFIER.md)

### Mac 验收

在 SolaceAI 项目根目录运行，传入回传目录内的 `solace-emotion/`：

```bash
PYTHONPATH=packages/core:. experiments/qwen3_bonus/.venv-metal-032/bin/python \
  -m experiments.solace_v3.classifier_local evaluate --emotion /path/to/run/solace-emotion
```

指标输出到 `experiments/solace_v3/artifacts/classifier_handoff/classifier_release_eval.json`。分类、应用和回答回放验收全部通过时，同目录生成 `serving.bf16.json`；再使用 `python -m experiments.qwen3_bonus.serving --config <配置文件>` 接入现有网关端口。回放报告里的零权重分类适配器只用于租卡前的兼容性测试。
