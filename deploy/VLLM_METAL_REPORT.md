# vLLM-Metal 双 LoRA 部署报告

## Qwen3-1.7B BF16

Apple Silicon 上的 vLLM-Metal 0.32.0 用一份 BF16 基座承载两个 PEFT 适配器。应用经 OpenAI 兼容接口调用 solace-emotion 或 solace-response。启动、配置和复验命令见 [部署手册](README.md#5-apple-silicon-双-lora-网关)。

| 验收项 | 已记录结果 |
| --- | --- |
| 分类适配器 | 400 条合成回归集正确 393 条，40 条边界挑战正确 40 条 |
| 双模型路由与 SSE | 交替请求通过，记录 120 个 SSE 块 |
| 应用 | 四类标签、流式回答、高风险规则前置及分类故障兜底通过 |
| 回答回放 | 24 道开发题新增显式违规 0 道，20 道边界题新增 1 道 |
| 双路正式切换 | 等待边界题 v3-safety-gdpo-grounding-psydt-3393 复验，该题输出缺少规定的 [B] 标记 |

[验收汇总](../experiments/solace_v3/evidence/classifier_summary.json) · [分类报告](../experiments/solace_v3/REPORT_CLASSIFIER.md) · [租卡前检查](../experiments/solace_v3/evidence/CLASSIFIER_PREFLIGHT.md)

[网关代码](../experiments/qwen3_bonus/serving.py) · [BF16 配置模板](../experiments/qwen3_bonus/configs/serving.v3.example.json) · [Metal 依赖锁](../experiments/qwen3_bonus/requirements-metal.lock) · [验收入口](../experiments/solace_v3/classifier_local.py)

## Qwen3-4B 历史部署

早期系统使用共享的 4-bit MLX 基座。2026 年 10 月 28 日的 vLLM-Metal 0.32.0 升级检查记录了 12 次交替请求的输出一致，以及 SSE、空闲卸载、重载和切换后冒烟通过。

[实施与验收报告](../experiments/qwen3_bonus/docs/LOCAL_DEPLOY_PLAN.md) · [运行手册](../experiments/qwen3_bonus/docs/SERVING.md) · [升级检查摘要](../experiments/qwen3_bonus/reports/vllm-metal-032/summary.json) · [复验脚本](../experiments/qwen3_bonus/reports/vllm-metal-032/validate_runtime.py)
