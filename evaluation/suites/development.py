"""SolaceAI 开发集检索能力离线比对评测工具 (Development Retrieval Benchmark & Qrels Verification)"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import Base
from evaluation.suites.metrics import retrieval_metrics
from app.services.knowledge import KnowledgeService
from app.services.retrieval import RetrievalRequest

ROOT = Path(__file__).resolve().parents[2]
CASES = ROOT / 'evaluation/data/development-cases.json'
QRELS = ROOT / 'evaluation/data/development-qrels.json'
# 固定旧基准仅用于历史实验复现；当前语料评测使用 rag 模块。
CORPUS = ROOT / 'archive/quality-upgrade/app/knowledge'
CHUNK_SIZE = 700
CHUNK_OVERLAP = 80
TOP_K = 5


def load_cases() -> dict:
    """加载开发集评测用例定义文件"""
    return json.loads(CASES.read_text(encoding='utf-8'))


def historical_chunk_uid(chunk) -> str:
    """计算历史切片唯一指纹标识 (Historical Chunk UID)。

    保持历史 Qrels 判定独立于运行时的动态文档 UUID，
    基于切片来源文件名、快照二进制哈希及切片索引生成确定性指纹，仅用于归档基准比对。

    Args:
        chunk: KnowledgeChunk 切片实体对象。

    Returns:
        str: 64 位 SHA-256 哈希字符串。
    """
    document = hashlib.sha256(chunk.source.encode()).hexdigest()
    version = hashlib.sha256((CORPUS / chunk.source).read_bytes()).hexdigest()
    return hashlib.sha256(f'{document}:{version}:{chunk.source_index}'.encode()).hexdigest()


def resolve_evidence(cases: dict, chunks: list, service: KnowledgeService) -> dict[str, dict[str, int]]:
    """将人工标注的精确引用文本片段解析为全局稳定的切片 UID (Qrels)"""
    resolved = {}
    for case in cases['retrieval']:
        qrels = {}
        for evidence in case['expectedEvidence']:
            source = CORPUS / evidence['source']
            # 防御路径穿越：确保文件位于合法的知识库语料目录下
            if source.resolve().parent != (CORPUS).resolve():
                raise ValueError('Evidence source must be a corpus filename')
            text = source.read_text(encoding='utf-8')
            quote = evidence['quote']
            if not quote or text.count(quote) != 1:
                raise ValueError(f"Evidence span missing or ambiguous: {case['id']}")
            matches = [c for c in chunks if c.source == evidence['source'] and quote in c.content]
            if len(matches) != 1:
                raise ValueError(f"Evidence must resolve to exactly one chunk: {case['id']}")
            qrels[historical_chunk_uid(matches[0])] = 1
        if case['id'] in resolved or not qrels:
            raise ValueError('Evidence cases require unique IDs and positive qrels')
        resolved[case['id']] = qrels
    return resolved


def run_development(cases: dict | None = None, *, frozen_qrels: dict | None = None, freeze: bool = False) -> dict:
    """执行开发集离线检索基准评测流水线"""
    cases = cases if cases is not None else load_cases()
    settings = Settings(
        _env_file=None,
        knowledge_vector_enabled=False,
        paid_api_enabled=False,
        knowledge_retrieval_mode='upgraded',
        knowledge_rewrite_enabled=False,
        reranker_enabled=False,
        knowledge_contextual_enabled=False,
        knowledge_parent_chunk_size=0,
        knowledge_chunk_size=CHUNK_SIZE,
        knowledge_chunk_overlap=CHUNK_OVERLAP,
        knowledge_recall_k=20,
        knowledge_rrf_k=60,
        knowledge_rerank_candidate_k=30,
        knowledge_evidence_token_budget=20000,
    )
    # 创建纯内存 SQLite 实例，确保绝不污染本地持久化数据库或向量索引
    engine = create_engine('sqlite:///:memory:')
    Base.metadata.create_all(engine)
    try:
        with Session(engine) as db:
            service = KnowledgeService(db, settings)
            corpus = {}
            for path in sorted((CORPUS).glob('*.md')):
                text = path.read_text(encoding='utf-8')
                corpus[path.name] = hashlib.sha256(text.encode()).hexdigest()
                service.ingest(path.name, text)
            chunks = service._all_chunks()
            resolved = resolve_evidence(cases, chunks, service)
            case_hash = hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
            snapshot = {
                'casesSha256': case_hash,
                'corpusSha256': corpus,
                'chunkSize': CHUNK_SIZE,
                'chunkOverlap': CHUNK_OVERLAP,
                'qrels': resolved,
            }
            if freeze:
                QRELS.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            frozen = frozen_qrels if frozen_qrels is not None else json.loads(QRELS.read_text(encoding='utf-8'))
            if frozen != snapshot:
                raise ValueError('Frozen qrels or corpus identity drift; review source annotations before refreezing')
            uid = {c.id: historical_chunk_uid(c) for c in chunks}
            rows = []
            for case in cases['retrieval']:
                bm25 = service._retrieve_bm25(case['query'], TOP_K, chunks)
                upgraded = service.retrieve_request(RetrievalRequest(case['query'], top_k=TOP_K, rewrite=False))
                rankings = {
                    'bm25': [uid[c.chunk_id] for c in bm25],
                    'rrf_lexical_fallback': [uid[c.chunk_id] for c in upgraded.evidence],
                }
                rows.append({
                    'id': case['id'],
                    'query': case['query'],
                    'qrels': resolved[case['id']],
                    'retrieved': rankings,
                    'metrics': {
                        name: retrieval_metrics(ids, resolved[case['id']], TOP_K)
                        for name, ids in rankings.items()
                    },
                    'degradationReasons': upgraded.degradation_reasons,
                })
            no_answer = []
            for case in cases['noAnswer']:
                bm25 = service._retrieve_bm25(case['query'], TOP_K, chunks)
                upgraded = service.retrieve_request(RetrievalRequest(case['query'], top_k=TOP_K, rewrite=False))
                no_answer.append({
                    **case,
                    'returnedEvidenceCount': {
                        'bm25': len(bm25),
                        'rrf_lexical_fallback': len(upgraded.evidence),
                    },
                })
            systems = {}
            for name in ('bm25', 'rrf_lexical_fallback'):
                systems[name] = {
                    metric: mean(row['metrics'][name][metric] for row in rows)
                    for metric in ('recallAtK', 'precisionAtK', 'reciprocalRank', 'ndcgAtK')
                }
                systems[name]['hitRate'] = mean(row['metrics'][name]['hit'] for row in rows)
            return {
                'schemaVersion': 1,
                'provenance': cases['provenance'],
                'apiCalls': 0,
                'comparison': 'BM25 versus single-query RRF + lexical rerank + parent dedup; dense disabled',
                'topK': TOP_K,
                'answerableCount': len(rows),
                'corpusDocuments': len(corpus),
                'chunkCount': len(chunks),
                'frozenQrelsFile': 'evaluation/data/development-qrels.json',
                'corpusSha256': corpus,
                'casesSha256': case_hash,
                'rankingSettings': {'recallK': 20, 'rrfK': 60, 'rerankCandidateK': 30, 'evidenceByteBudget': 20000},
                'systems': systems,
                'queries': rows,
                'noAnswer': {
                    'count': len(no_answer),
                    'cases': no_answer,
                    'retrievalEmptyRate': {
                        name: mean(c['returnedEvidenceCount'][name] == 0 for c in no_answer)
                        for name in systems
                    },
                    'interpretation': 'Retrieval-only stress cases. Nonempty evidence does not establish answerability; no answer-generation or abstention correctness measured.',
                },
                'classifierDevelopment': {
                    'count': len(cases['classifierDevelopment']),
                    'executed': False,
                    'purpose': 'Author-labeled examples for future classifier smoke verification, no classifier quality claim.',
                },
                'limitations': [
                    'Author-authored and author-reviewed development cases; no external expert review, blind test, or clinical validity.',
                    'Exact spans nominate one relevant structural chunk per question; other valid evidence may be unjudged.',
                    'Same corpus and structural chunks isolate ranking behavior, not chunking superiority.',
                    'Dense embeddings, semantic reranking and query rewrite are disabled; this does not prove hybrid semantic retrieval gains.',
                    'RRF evidence expands parent text but metrics use nominated child chunk identities; returned sibling evidence can be valid yet unjudged.',
                    'Small selected development sample, no statistical significance or generalization claim.',
                ],
            }
    finally:
        engine.dispose()


def main() -> None:
    """开发集评测命令行主函数"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--freeze-qrels',
        action='store_true',
        help='在语料或标注变更后，显式重新冻结人工审核的证据切片 Qrels 快照',
    )
    args = parser.parse_args()
    report = run_development(freeze=args.freeze_qrels)
    output = ROOT / 'evaluation/results/development-report.json'
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(
        {
            'report': str(output),
            'answerableCount': report['answerableCount'],
            'systems': report['systems'],
        },
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == '__main__':
    main()
