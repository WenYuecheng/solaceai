# 端侧双任务网关与历史实验

最新端侧方案以 **Qwen3-1.7B** 为共享底座，按 `solace-emotion` 与 `solace-response` 分别路由情绪分类和支持性回答。回答已完成独立评测，分类适配器训练完成后再验证整套网关。 [模型路径](../../docs/guide.md#模型路径)

## 历史实验

SolaceAI 从共享 4B 底座上的分类与回答双适配器起步。10 月完成 NF4 QLoRA 分类、GRPO32、PERM-GRPO64 和 Apple Silicon 网关的接入校验。11 月的 Colab v2 在 A100 上完成 64 步教师蒸馏 SFT 与 400 步 PERM 启发式 GRPO，在 4B 底座进行 25,600 次 RL 采样并完成 Metal 推理 smoke。后续质量评测与技术演进统一见 [SolaceAI v3](../solace_v3/REPORT_V3.md)。

## 现有网关与历史权重复现

旧网关使用 vLLM-Metal，并以 OpenAI 兼容接口提供 `solace-emotion` 与 `solace-response`。同一 4B 基座供两个适配器复用；回答接口支持 SSE。Python 线下入口和 Java 模型服务可按配置连接该网关。

- 工作区保留训练与部署脚本。运行旧网关需要重新准备 4B 量化基座和匹配的分类／回答适配器。
- 项目内可从 [服务配置模板](configs/serving.example.json) 开始，复制为 `configs/serving.local.json`，填写本地模型、两个适配器和 vLLM 可执行文件的绝对路径。Apple Silicon 依赖见 [Metal 锁文件](requirements-metal.lock)，Colab v2 入口在 [colab_v2](colab_v2/)。
- 旧版完整训练、权重指纹、盲评与恢复步骤随 Git 发布历史保留。 [旧版运行手册](https://github.com/WenYuecheng/solaceai/blob/15140ade277525c3aa98878efc21635e322fb086/experiments/qwen3_bonus/docs/RUNBOOK.md) · [网关配置与联调](https://github.com/WenYuecheng/solaceai/blob/15140ade277525c3aa98878efc21635e322fb086/experiments/qwen3_bonus/docs/SERVING.md)
