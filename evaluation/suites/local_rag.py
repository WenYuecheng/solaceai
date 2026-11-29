"""SolaceAI 本地 BGE/Milvus/CrossEncoder 全链路消融评测套件 (Local BGE & Milvus Benchmark Pipeline)"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from statistics import mean

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import Base
from evaluation.suites.development import ROOT, load_cases, resolve_evidence
from evaluation.suites.metrics import retrieval_metrics
from app.services.knowledge import KnowledgeService
from app.services.retrieval import RetrievalRequest


def run_local_rag(limit: int = 33, parent_child: bool = False) -> dict:
    """运行本地神经检索流水线全量对比与消融评测"""
    cases = load_cases()
    base = get_settings()
    size, overlap, parent = (300, 40, 1200) if parent_child else (700, 80, 0)
    settings = base.model_copy(update={
        'ai_provider': 'mock',
        'paid_api_enabled': False,
        'knowledge_backend': 'milvus_bge',
        'knowledge_vector_enabled': True,
        'knowledge_retrieval_mode': 'upgraded',
        'knowledge_chunk_size': size,
        'knowledge_chunk_overlap': overlap,
        'knowledge_parent_chunk_size': parent,
        'knowledge_rewrite_enabled': False,
        'knowledge_contextual_enabled': False,
        'reranker_enabled': True,
        'reranker_provider': 'local_cross_encoder',
        'knowledge_evidence_token_budget': 20000,
        'milvus_collection': 'solaceai_bge_eval',
    })

    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        service = KnowledgeService(db, settings)
        corpus = {}
        for path in sorted((ROOT / 'packages/core/app/knowledge').glob('*.md')):
            text = path.read_text(encoding='utf-8')
            corpus[path.name] = hashlib.sha256(text.encode()).hexdigest()
            service.ingest(path.name, text)

        chunks = service._all_chunks()
        metadata = {c.id: service._chunk_metadata(c) for c in chunks}
        gold = {}
        if not parent_child:
            gold = resolve_evidence(cases, chunks, service)
        else:
            # 父子模式下，以父块 parent_id 作为相关性命中的黄金基准单位
            for case in cases['retrieval']:
                related = {}
                for e in case['expectedEvidence']:
                    source = ROOT / 'packages/core/app/knowledge' / e['source']
                    if source.resolve().parent != (ROOT / 'packages/core/app/knowledge').resolve() or source.read_text(encoding='utf-8').count(e['quote']) != 1:
                        raise ValueError('Source evidence ambiguous')
                    parents = {
                        metadata[c.id]['parent_id']
                        for c in chunks
                        if c.source == e['source'] and e['quote'] in metadata[c.id]['parent_content']
                    }
                    if len(parents) != 1:
                        raise ValueError('Evidence must resolve to one parent')
                    related.update({p: 1 for p in parents})
                gold[case['id']] = related

        id_key = 'parent_id' if parent_child else 'chunk_uid'

        def ranking(results: list) -> list[str]:
            """从候选检索结果中按排序先后提取前 5 个不重复的目标单位 ID"""
            ids = []
            for item in results:
                key = metadata[item.chunk_id][id_key]
                if key not in ids:
                    ids.append(key)
                if len(ids) == 5:
                    break
            return ids

        rows = []
        all_started = time.perf_counter()
        recall = service._retrieve_bge

        for case in cases['retrieval'][:limit]:
            started = time.perf_counter()
            lanes = recall(case['query'], 20, chunks)
            if not lanes['dense'] or not lanes['sparse'] or not lanes['milvus_fused']:
                raise RuntimeError('Actual dense/sparse lanes required')

            # 复用已计算的多路候选结果，避免对相同 query 二次重复调用耗时的 Embedding 模型
            service._retrieve_bge = lambda *args: lanes
            result = service.retrieve_request(RetrievalRequest(case['query'], top_k=5, rewrite=False))
            if result.rerank_method != 'semantic_local_cross_encoder' or any('failed' in reason for reason in result.degradation_reasons):
                raise RuntimeError('Semantic experiment unexpectedly degraded')

            predictions = {
                'bm25': ranking(service._retrieve_bm25(case['query'], 20, chunks)),
                'bge_dense': ranking(lanes['dense']),
                'bge_dense_sparse_milvus': ranking(lanes['milvus_fused']),
                'bge_hybrid_cross_encoder': ranking(result.evidence),
            }
            scores = {name: retrieval_metrics(ids, gold[case['id']], 5) for name, ids in predictions.items()}
            rows.append({
                'id': case['id'],
                'query': case['query'],
                'qrels': gold[case['id']],
                'rankings': predictions,
                'metrics': scores,
                'rerankMethod': result.rerank_method,
                'degradationReasons': result.degradation_reasons,
                'elapsedMs': (time.perf_counter() - started) * 1000,
            })
            print(json.dumps({'completed': len(rows), 'total': min(limit, len(cases['retrieval']))}, ensure_ascii=False), flush=True)

        service._retrieve_bge = recall

        # 压力测试：无答案查询的表现
        no_answer = []
        for case in cases.get('noAnswer', [])[:3]:
            result = service.retrieve_request(RetrievalRequest(case['query'], top_k=5, rewrite=False))
            no_answer.append({
                'query': case['query'],
                'evidenceCount': len(result.evidence),
                'answerAbstentionEvaluated': False,
            })

        names = list(rows[0]['metrics'])
        aggregate = {
            name: {
                key: mean(row['metrics'][name][key] for row in rows)
                for key in ('recallAtK', 'precisionAtK', 'reciprocalRank', 'ndcgAtK')
            }
            for name in names
        }

        return {
            'mode': 'actual_local_bge_milvus_cross_encoder',
            'externalApiRequests': 0,
            'layout': 'parent_child' if parent_child else 'fixed_chunks_controlled',
            'chunkSize': size,
            'overlap': overlap,
            'parentSize': parent,
            'chunkCount': len(chunks),
            'annotationUnit': id_key,
            'topK': 5,
            'answerableCount': len(rows),
            'corpusSha256': corpus,
            'embedding': 'BGE-M3 dense + learned sparse',
            'reranker': 'bge-reranker-large CrossEncoder',
            'expertReviewed': False,
            'systems': aggregate,
            'queries': rows,
            'noAnswer': no_answer,
            'elapsedSeconds': time.perf_counter() - all_started,
            'limitations': [
                '开发集原文证据标注，未专家复核；不代表临床有效性。',
                '同片段模式用于排序消融；父子模式以父块作为相关性单位，不能直接与旧chunk指标比较。',
                '不生成最终答案，因此不包括答案忠实度、风险识别或自主Agent成功率。',
                '首次耗时包含模型及索引预热；不同阶段成本未单独拆分。',
            ],
        }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=33, help='测试查询样本上限 (1..33)')
    parser.add_argument('--parent-child', action='store_true', help='开启父子分块检索模式')
    args = parser.parse_args()
    if not 1 <= args.limit <= 33:
        parser.error('limit must be 1..33')

    report = run_local_rag(args.limit, args.parent_child)
    name = 'bge-parent-child-report.json' if args.parent_child else 'bge-controlled-report.json'
    results_dir = ROOT / 'evaluation/results'
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / name
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'report': str(path), 'systems': report['systems']}, ensure_ascii=False))
