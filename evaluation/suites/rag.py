"""SolaceAI 心理健康知识检索增强 (RAG) 离线评测运行器 (RAG Evaluation Runner)。"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from app.services.knowledge import KnowledgeService



def offline_settings(settings):
    """为默认命令行评测构建纯离线配置对象，禁用所有外部向量、重排及付费大模型 API。"""
    return settings.model_copy(update={"knowledge_backend":"chroma_bm25","knowledge_vector_enabled":False,"embedding_api_key":"",

        "knowledge_rewrite_enabled":False,"reranker_enabled":False,"paid_api_enabled":False})


def evaluate() -> dict:
    """运行全量 RAG 评测数据集，计算综合检索排序指标并输出结构化评测报告。"""
    from app.core.bootstrap import create_schema
    from app.core.config import get_settings
    from app.core.database import SessionLocal
    from app.services.knowledge import KnowledgeService

    settings = offline_settings(get_settings())
    create_schema()
    db = SessionLocal()
    try:
        service = KnowledgeService(db, settings)
        for file in sorted((Path(__file__).resolve().parents[2] / "packages/core/app/knowledge").glob("*.md")):
            service.ensure_source(file.name, file.read_text(encoding="utf-8"))
        dataset_path = Path(settings.rag_eval_dataset)
        cases = json.loads(dataset_path.read_text(encoding="utf-8"))
        results = [evaluate_case(service, case, settings.knowledge_top_k) for case in cases]
        scored = [item for item in results if item["recallAtK"] is not None]
        hits = [item for item in results if item["hit"]]
        from evaluation.suites.metrics import aggregate_retrieval_metrics
        aggregate = aggregate_retrieval_metrics(results, ['recallAtK', 'precisionAtK', 'reciprocalRank', 'ndcgAtK', 'hit'])
        report = {
            "createdAt": datetime.utcnow().isoformat(),
            "dataset": settings.rag_eval_dataset,
            "topK": settings.knowledge_top_k,
            "totalCases": len(results),
            "scoredCases": len(scored),
            "metricProtocol": "chunk_qrels_v1",
            "executionMode": "offline_bm25",
            "costCny": 0,
            "legacyReportsComparable": False,
            "recallAtK": aggregate['means']['recallAtK'],
            "precisionAtK": aggregate['means']['precisionAtK'],
            "mrr": aggregate['means']['reciprocalRank'],
            "ndcgAtK": aggregate['means']['ndcgAtK'],
            "hitRate": aggregate['means']['hit'],
            "validJudgmentCounts": aggregate['validCounts'],
            "qualityClaimsAllowed": len(scored) == len(results) and bool(results),
            "averageFirstRelevantRank": (sum(item["firstRelevantRank"] for item in hits) / max(1, len(hits))) if len(scored)==len(results) else None,
            "results": results,
        }
        output = Path(settings.rag_eval_output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    finally:
        db.close()


def evaluate_case(service: KnowledgeService, case: dict, top_k: int, *, retrieved=None) -> dict:
    """针对单个评测测试用例计算检索命中指标与排名质量。"""
    if retrieved is None:
        retrieved = service.retrieve(case["question"], top_k)
    from evaluation.suites.metrics import retrieval_metrics
    qrels = case.get("qrels")
    annotated = isinstance(qrels, dict) and case.get("qrelsStatus") != "pending_chunk_annotation"
    identifiers = []
    for item in retrieved:
        metadata = getattr(item, "metadata", {})
        if not metadata and hasattr(service, "_evidence_metadata"):
            metadata = service._evidence_metadata(item)
        identifiers.append(str(metadata.get("chunk_uid") or item.chunk_id))
    partial = bool(case.get('targetSource')) or 'partial' in case.get('annotationStatus', '')
    metrics = retrieval_metrics(identifiers, qrels, top_k,
                                judgment_scope='partial' if partial else 'closed_world') if annotated else {
        "recallAtK": None, "precisionAtK": None, "reciprocalRank": None,
        "ndcgAtK": None, "hit": False, "firstRelevantRank": 0,
        "scoringStatus": "unannotated",
    }
    items = [{"rank":rank,"chunkId":item.chunk_id,"qrelId":identifiers[rank-1],"source":item.source,"score":item.score,
              "relevant": (float(qrels[identifiers[rank-1]]) > 0 if identifiers[rank-1] in qrels
                           else None if partial else False) if annotated else None,
              "preview":" ".join(item.content.split())[:160]}
             for rank,item in enumerate(retrieved[:top_k],1)]
    return {"id":case["id"],"question":case["question"],"retrieved":items,
            "annotationStatus":case.get("annotationStatus", "qrels_annotated") if annotated else "legacy_unannotated",
            **metrics}



if __name__ == "__main__":
    report = evaluate()
    print("RAG evaluation completed.")
    for key in ["totalCases", "topK", "recallAtK", "precisionAtK", "mrr", "ndcgAtK", "hitRate", "averageFirstRelevantRank"]:
        print(f"{key}={report[key]}")
