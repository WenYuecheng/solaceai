# 评测入口与资产

| 任务 | 入口 | 结果 |
| --- | --- | --- |
| RAG 与系统运行 | [suites](suites/) · [configs](configs/) | [系统评测](../docs/evaluation.md) |
| 历史检索标注 | [标注指南](annotations/标注指南.md) | 按候选覆盖率和检索配置汇总 |
| v3 支持性回答 | [采集、匿名表与结果汇总](../experiments/solace_v3/export_and_eval_v3.py) | [v3 正式汇总](../experiments/solace_v3/evidence/evaluation.json) · [解释与图表](../experiments/solace_v3/REPORT_V3.md) |

系统评测命令在 `evaluation/suites/`，数据与产物放在 `evaluation/data/` 和 `evaluation/results/`。v3 实验的留出集由独立数据构建脚本生成，使用独立的权重和运行目录。
