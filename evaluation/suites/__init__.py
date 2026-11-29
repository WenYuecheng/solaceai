"""SolaceAI 评估与基准测试套件 (Evaluation & Benchmark Suite)

本包提供了面向心理健康垂直领域多智能体系统的高标准自动化与离线基准测试框架：
1. 质量与安全评测套件 (Quality & Safety Evaluation):
   - `quality_suite.py`: 综合质量与安全基准测试运行器。
   - `independent_judge.py`: 基于大模型裁判的无偏双盲评估与共情/安全打分器。
   - `ragas_suite.py`: 基于 Ragas 框架的 RAG 忠实度与答案相关性评测。
2. 数据集与领域场景 (Datasets & Scenarios):
   - `datasets.py`: 涵盖高危危机拦截、日常闲聊、情绪困扰咨询及长文多轮对话的黄金基准数据集。
3. 统计度量与指标聚合 (Metrics & Groups):
   - `metrics.py`: 单项评估指标算子与复合指标分组聚合。
4. 模型分类与本地微调评估 (Classification & Fine-Tuning):
   - `classify.py` / `local_classification.py`: 情绪与危机四分类标签准确率评测。
   - `local_rag.py`: 本地 BGE-M3 与微调模型的离线 RAG 性能评测。
   - `training_audit.py` / `development.py`: 微调训练数据分布审计与研发基线追踪。
5. 运行调度与人工复核 (Runner & Human Review):
   - `runner.py` / `cli.py`: CLI 评测启动器与批处理执行引擎。
   - `rerun.py` / `retry.py`: 评测断点重跑与失败重试管道。
   - `live_suite.py` / `live_smoke.py` / `live_report.py`: 线上探活、实时冒烟与 HTML 报表渲染。
   - `reviewed_run.py` / `reviewed_score.py` / `reviewed_publication.py`: 心理专家人工双盲复核与版本发布归档。
"""
