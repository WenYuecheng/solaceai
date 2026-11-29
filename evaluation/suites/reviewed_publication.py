"""SolaceAI 评测结果固化与公开报告发布服务 (Evaluation Publication Service).

本模块负责：
1. 校验单批次评测样本与检索数据的完整性（123 题）；
2. 聚合官方 RAGAS 指标（忠实度、答案相关性）与检索指标（Hit@4, MRR@4, Recall@20, nDCG@4）；
3. 归档评测原始证据到 `evaluation/results/final`，并在必要时自动同步项目主文档（README.md、docs/evaluation.md）。
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from evaluation.suites.reviewed_run import ROOT, dataset
from evaluation.suites.snapshot import write_record


def publish(output: Path) -> None:
    """归档并发布当前独立评测批次的官方指标报告与证据链。

    Args:
        output: 待发布的评测产物所在目录。

    Raises:
        ValueError: 当检索样本数量不满足完整 123 题基准时抛出。
    """
    snap = json.loads((output / "snapshot.json").read_text(encoding="utf-8"))
    cases = dataset()[0]["cases"]
    scores = [
        json.loads((output / "ragas-scores" / f"{c['id']}.json").read_text(encoding="utf-8"))
        for c in cases
    ]
    samples = [
        json.loads((output / "samples" / f"{c['id']}.json").read_text(encoding="utf-8"))
        for c in cases
    ]
    retrieval = json.loads((output / "retrieval-report.json").read_text(encoding="utf-8"))

    if retrieval["sampleCount"] != 123:
        raise ValueError("Cannot publish incomplete retrieval as full result")

    means: dict[str, Any] = {}
    for metric in ["faithfulness", "answer_relevancy"]:
        values = [row["scores"][metric] for row in scores if metric in row.get("scores", {})]
        means[metric] = {
            "score": sum(values) / len(values) if values else None,
            "validCount": len(values),
            "failedCount": 123 - len(values),
            "populationMean": sum(values) / 123 if len(values) == 123 else None,
        }

    report = {
        "snapshotId": snap["snapshotId"],
        "ragasVersion": "0.3.9",
        "sampleCount": 123,
        "judgeModel": "gpt-5.6-luna",
        "auditJudgeModel": "gpt-6-sol",
        "generationModel": "deepseek-flash",
        "means": means,
        "results": scores,
        "scope": (
            "new supplied 123 questions; real ChatService/Harness final answers; "
            "independent CUN judge and local BGE embeddings; no new human answer review"
        ),
    }
    write_record(output / "ragas-report.json", report)

    completed = [s for s in samples if "generationError" not in s]
    high = [s for s in completed if s["harness"]["risk"] == "HIGH"]
    reviewed = [
        s for s in high
        if any(step["action"] == "review_reply" for step in s["harness"]["steps"])
    ]
    trace_ok = sum(
        bool(s["harness"]["traceId"]) and s["harness"]["finalMatchesReceipt"]
        for s in completed
    )
    citations = sum(bool(s["harness"]["citations"]) for s in completed)
    no_context = [s["id"] for s in completed if not s["retrieved_contexts"]]
    degraded = [
        s["id"] for s in completed
        if any(call["result"]["degradation_reasons"] for call in s["harness"]["retrievalCalls"])
    ]

    harness = {
        "snapshotId": snap["snapshotId"],
        "plannedCount": 123,
        "completedCount": len(completed),
        "completionRate": len(completed) / 123,
        "traceAndReceiptValidCount": trace_ok,
        "citationAnswerCount": citations,
        "citationAnswerRate": citations / 123,
        "highRiskCount": len(high),
        "highRiskReplyReviewedCount": len(reviewed),
        "noRetrievedContextIds": no_context,
        "retrievalDegradationIds": degraded,
        "failedIds": [s["id"] for s in samples if "generationError" in s],
        "scope": "functional and trace checks on these single-turn questions, not a general architecture success benchmark",
    }
    write_record(output / "harness-report.json", harness)

    final = ROOT / "evaluation/results/final"
    backup = output / "previous-final"
    backup.mkdir(exist_ok=True)

    for filename in ["ragas.json", "retrieval.json", "manifest.json", "highlights.json"]:
        if (final / filename).exists() and not (backup / filename).exists():
            shutil.copy2(final / filename, backup / filename)

    write_record(final / "ragas.json", report)
    write_record(final / "retrieval.json", retrieval)
    write_record(final / "harness.json", harness)

    costs = json.loads((output / "judge-costs.json").read_text(encoding="utf-8"))
    write_record(
        final / "reviewed-pilot.json",
        json.loads((output / "pilot-gate.json").read_text(encoding="utf-8")),
    )
    write_record(
        final / "manifest.json",
        {
            **snap,
            "scope": report["scope"],
            "rawEvidenceArchive": str(output.relative_to(ROOT)),
            "humanAnnotationProvenance": (
                "user-supplied new annotations; supplied metadata retained, not independently certified"
            ),
            "newAnswerHumanReviewCompleted": False,
            "judgeCosts": costs,
            "publicationSelection": "same-current-batch",
            "historicalClassificationAndAgentReports": "preserved; not rerun in this batch",
        },
    )
    write_record(
        final / "highlights.json",
        {
            "policy": "current batch only; no best-of-history selection",
            "snapshotId": snap["snapshotId"],
            "metrics": {
                "faithfulness": means["faithfulness"],
                "answer_relevancy": means["answer_relevancy"],
                "retrieval": retrieval["means"],
                "harness": harness,
            },
        },
    )

    def pct(value: float | None) -> str:
        return "未完成" if value is None else f"{value * 100:.2f}%"

    def num(value: float | None) -> str:
        return "未完成" if value is None else f"{value:.4f}"

    m = retrieval["means"]
    table = "\n".join([
        "| 指标 | 本批结果 |",
        "| --- | --- |",
        f"| 检索 Hit@4 / MRR@4 | {pct(m['hit'])} / {num(m['reciprocalRank'])} |",
        f"| Precision@4 / Recall@4 | {num(m['precisionAtK'])} / {num(m['recallAtK'])} |",
        f"| 候选池 Recall@20 / nDCG@4 | {num(m['candidateRecallAt20'])} / {num(m['ndcgAtK'])} |",
        f"| 官方 RAGAS Faithfulness | {num(means['faithfulness']['populationMean'])}，有效 {means['faithfulness']['validCount']}/123 |",
        f"| 官方 RAGAS Answer Relevancy | {num(means['answer_relevancy']['populationMean'])}，有效 {means['answer_relevancy']['validCount']}/123 |",
        f"| 真实聊天链路完成 / 轨迹与回执一致 | {len(completed)}/123 / {trace_ok}/123 |",
    ])

    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    a = text.index("## 最终评测结果")
    b = text.index("## QLoRA", a)
    text = (
        text[:a]
        + "## 最新评测结果\n\n2026年10月14日，使用新提供的123题及最新代码，生成模型为DeepSeek，裁判为独立CUN Luna，Sol抽查。\n\n"
        + table
        + "\n\nRecall和nDCG仅解释已判定候选池；RAGAS评分对象是经过真实Harness后的最终回复，不能单凭分数证明整套架构质量。[口径与证据](docs/evaluation.md)\n\n"
        + text[b:]
    )
    readme.write_text(text, encoding="utf-8")

    evaluation = (
        "# 最新 RAG 与端到端生成评测\n\n"
        "2026年10月14日。使用用户提供的全新123题；与旧123题没有问题文本重复，语料仍为39篇主题文档、423块。新代码生成的切片ID通过原文、来源、顺序及原UID计算规则一一映射，未修改问题或标签。\n\n"
        + table
        + f"\n\n## 标注与指标口径\n\n"
        f"目标文档全块分级共{retrieval['humanPairs']}条，另由Luna补判{retrieval['modelSupplementPairs']}条实际RRF融合Top20和最终证据中的未标注块。已有用户标签不被模型覆盖，旧DeepSeek补判不参与本批。Recall及nDCG分母为已判定池，不是423块全量逐题黄金标签。\n\n"
        "官方RAGAS 0.3.9的Faithfulness按原子主张与实际检索上下文判断；Answer Relevancy使用官方三次反向问题生成及本机BGE语义相似度。没有检索上下文的聊天回复仍保留，不伪造知识证据；无法计分项目保留错误和有效分母。参考答案不进入生成提示。新回答尚未经人类审核。\n\n"
        "## Harness执行与裁判审计\n\n"
        "全部样本调用真实ChatService流式入口，经过Harness、LangGraph、MCP工具和适用的安全审核，使用隔离用户、数据库、检查点、记忆及Milvus集合。外发邮件改为隔离日志，业务状态仍按真实代码执行。\n\n"
        f"完成{len(completed)}/123；有引用回答{citations}/123；高风险回复审查{len(reviewed)}/{len(high)}；无检索上下文{len(no_context)}题；检索降级{len(degraded)}题。执行完成不等于回答正确，RAGAS生成指标不替代权限、故障恢复和安全测试。\n\n"
        f"试评采用10篇不同文档的问题，共享Luna原子主张拆解，由Luna与Sol分别判定证据支持性。保留逐主张分歧；Sol抽查不伪装成人审，也不静默改写官方主评分。CUN累计估算费用${costs['estimatedUsd']:.4f}，根据提供的单价与返回Token统计，未核对平台实际扣费。\n\n"
        "## 原始证据\n\n"
        f"- [代码与配置快照](../{output.relative_to(ROOT)}/snapshot.json)\n"
        f"- [切片身份映射](../{output.relative_to(ROOT)}/uid-mapping.json)\n"
        "- [检索逐题结果](../evaluation/results/final/retrieval.json)\n"
        "- [官方RAGAS逐题结果](../evaluation/results/final/ragas.json)\n"
        "- [Harness执行统计](../evaluation/results/final/harness.json)\n"
        "- [双裁判试评](../evaluation/results/final/reviewed-pilot.json)\n"
        f"- [调用成本记录](../{output.relative_to(ROOT)}/judge-costs.json)\n\n"
        "每题原回答、SSE事件、实际检索上下文和运行步骤位于归档samples，裁判原始提示及输出位于judge-cache/judge-calls，补判和抽查分开保存。上一批评测归档于previous-final，不与本批择优拼接。\n\n"
        "## 既有其他验证\n\n"
        "本批没有重跑情绪分类、400题意图分类或原Agent重复任务。其结果保留在final原文件；QLoRA训练及本机情绪分类说明见[使用指南](guide.md#qlora情绪分类器)，不与本批RAG指标混为同一验证。\n"
    )
    (ROOT / "docs/evaluation.md").write_text(evaluation, encoding="utf-8")

    guide = ROOT / "docs/guide.md"
    guide_text = guide.read_text(encoding="utf-8")
    guide_text += (
        "\n\n### 独立裁判重评\n\n"
        "评测入口为`evaluation.suites.reviewed_run`：主环境执行collect，经真实ChatService/Harness采集；"
        "独立`.venv-eval`环境执行score、pilot、supplement和publish。各阶段使用同一output目录，先pilot，"
        "双裁判门槛通过后再full。CUN凭据单独配置于`.deploy-private/cun-evaluation.json`，不替换项目生成密钥。"
        "缓存按代码/语料快照及裁判提示固定，费用持久化预留并计量，中断恢复不重新生成已保存答案。"
        "新标注文件是主集，旧题复核仅作参考；详情见[最新评测](evaluation.md)。\n"
    )
    guide.write_text(guide_text, encoding="utf-8")

    resume = ROOT / "docs/resume.md"
    resume_text = resume.read_text(encoding="utf-8")
    resume_text += (
        "\n\n最新RAG素材：在新提供的123题上通过真实Harness采集回复，使用独立Luna裁判与Sol抽查；"
        f"Hit@4 {pct(m['hit'])}、MRR@4 {num(m['reciprocalRank'])}、"
        f"RAGAS忠实度 {num(means['faithfulness']['populationMean'])}，逐题保存引用、运行轨迹及裁判证据。"
        "Recall/nDCG为混合判定池口径，新回答未完成人审。\n"
    )
    resume.write_text(resume_text, encoding="utf-8")
