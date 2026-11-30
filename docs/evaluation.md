# SolaceAI 系统评测

SolaceAI 分别度量端侧模型质量、证据检索效果和应用执行链路。共享 Qwen3-1.7B 的分类与回答使用各自的留出数据和评测协议。

## 端侧模型评测

### 情绪分类

在本机 vLLM-Metal 上，原始 Qwen3-1.7B BF16 底座和最终分类 LoRA 使用相同提示与解码设置。

| 留出集 | 同底座准确率 | LoRA 准确率 | Macro-F1（底座 → LoRA） | LoRA 高风险召回 |
| --- | ---: | ---: | ---: | ---: |
| 400 条合成回归 | 58.00% | **98.25%（393/400）** | 0.5176 → **0.9825** | **100/100** |
| 40 条边界挑战 | 50.00% | **100%（40/40）** | 0.4073 → **1.0000** | **10/10** |

![同底座分类准确率与 Macro-F1](images/v3/classifier/benchmark.png)

两套数据的输出均符合四标签接口。回归集与挑战集高风险误报分别为 2/300 和 0/30。训练方法、选点、配对计数和误差分布见分类报告。 [四分类训练报告](../experiments/solace_v3/REPORT_CLASSIFIER.md) · [可复算汇总](../experiments/solace_v3/evidence/classifier_summary.json)

### 支持性回答

v3 最终策略在 CPsyCounE 和 PsyDTCorpus 两套留出集的匿名模型评审中，对同底座原始模型分别取得 **71.11%（32/45）** 和 **75.83%（91/120）** 的配对胜率。回答报告记录评分量表、Bootstrap 区间和 BF16 运行时残差配置。 [回答训练与评测](../experiments/solace_v3/REPORT_V3.md) · [汇总数据](../experiments/solace_v3/evidence/evaluation.json)

## 检索评测

历史检索运行覆盖 **123 题、39 份文档、423 个索引块**。该次评测使用 300 字子块、40 字重叠、重排候选 30 及 Top-4 证据。评分先收集 Top-20 候选与实际 Top-4 结果，汇总 1,921 个待补判候选；合并原始与增补判定之后，才汇总相应指标。结果描述本次已判定候选池中的检索质量。

| 指标 | 历史 123 题结果 | 含义 |
| --- | ---: | --- |
| Hit@4 | **100.00%** | 前四条中出现已判定相关证据 |
| MRR@4 | **0.9959** | 第一条相关证据排名的倒数均值 |
| Precision@4 | **90.85%** | 前四条输出的相关性精度 |
| Recall@20 | 86.85% | 已判定候选池口径的前二十条召回 |
| nDCG@4 | 0.7760 | 对分级相关性排序质量的评估 |

33 题开发集的检索消融记录了 BM25 及 BGE-M3 通道差异。BM25 的 Hit@4 为 90.91%，加入 BGE-M3 稠密通道后达到 100%。下表各行使用该开发集自己的金标口径。 [检索消融](../evaluation/suites/local_rag.py) · [候选补判](../evaluation/suites/reviewed_score.py)

| 路径 | Hit@4 | MRR@4 | nDCG@4 |
| --- | ---: | ---: | ---: |
| BM25 | 90.91% | 0.8561 | 0.8774 |
| BGE-M3 稠密 | 100.00% | 0.9343 | 0.9513 |
| BGE-M3 稠密 + 稀疏 + RRF | 100.00% | 1.0000 | 1.0000 |
| 混合召回 + Cross-Encoder | 100.00% | 0.9495 | 0.9632 |

## 回答质量与链路

历史 123 题端到端运行完成对话生成、审计轨迹与持久化回执核对。RAGAS Answer Relevancy 为 **0.7586**。Faithfulness 按回答中的原子主张与实际注入证据的蕴含关系计算；需结合题型与证据供应解读。规程题适合检查知识主张及引用的匹配，开放支持题可使用共情与需求满足量表，v3 因此另设两套咨询留出盲评。

| 评测任务 | 对象 | 指标 |
| --- | --- | --- |
| 检索与证据 | 检索流水线 | Hit@K、MRR、Precision、Recall、nDCG，附候选判定覆盖率 |
| RAG 生成 | 带证据的回答 | Answer Relevancy、原子主张 Faithfulness、引用核对 |
| 工程执行 | 应用请求 | 回执、运行轨迹、事件流与持久化一致性 |
| 单模型对话 | v3 Base／SFT／RL | CPsyCounE、PsyDTCorpus、配对胜率／区间与输出行为 |

## 评测入口

| 任务 | 入口 |
| --- | --- |
| 系统与检索 | [评测套件](../evaluation/suites/) · [运行配置](../evaluation/configs/) · [标注指南](../evaluation/annotations/标注指南.md) |
| 四分类 | [本机逐题评测](../experiments/solace_v3/classifier_local.py) · [聚合与绘图](../experiments/solace_v3/plot_classifier_report.py) |
| v3 回答 | [BF16 采集、匿名表与结果汇总](../experiments/solace_v3/export_and_eval_v3.py) |

系统数据与产物分别组织于 `evaluation/data/` 和 `evaluation/results/`。模型实验使用独立的冻结划分和运行目录。 [系统架构](guide.md)
