"""基于最新代码与冻结语料的检索 + 真实 ChatService/Harness 端到端评测流水线。

本模块驱动真实多智能体对话与 RAG 检索在 123 题专家标注评测集上的全量执行：
1. `collect`: 使用主虚拟环境运行真实的 ChatService 与 AgentHarness，采集生成回复与证据链，禁止外部数据库写污染；
2. `pilot`: 针对 10 个代表性主题用例进行小规模验证；
3. `freeze`: 计算全量代码指纹与语料哈希快照，确保可复现性；
4. `uid_mapping`: 对齐切片物理 ID 与标注指纹，保障评测得分的无偏可追溯性。
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.suites.snapshot import evaluation_snapshot, write_record, file_hash

ANNOTATION = ROOT / 'evaluation/annotations/标注结果/标注完成-全新123题评测集-reviewed-rag.json'
CORPUS = ROOT / 'evaluation/annotations/标注模板/语料块清单-corpus.json'


def dataset() -> tuple[dict, list[dict]]:
    """加载并严格校验冻结标注数据集与切片清单的语料哈希一致性。

    Returns:
        tuple[dict, list[dict]]: 包含完整标注用例对象与 423 个切片元数据列表。
    """
    labels = json.loads(ANNOTATION.read_text())
    corpus = json.loads(CORPUS.read_text())
    if labels['corpusHash'] != corpus['corpusHash'] or len(labels['cases']) != 123:
        raise ValueError('Annotation/corpus mismatch')
    return labels, corpus['chunks']


def pilot_cases(cases: list[dict]) -> list[dict]:
    """从全量用例中抽取覆盖 10 个不同知识来源的先行探针用例集 (Pilot Set)。

    Args:
        cases: 完整的评测用例列表。

    Returns:
        list[dict]: 覆盖 10 个独立来源的代表性用例集合。
    """
    result, sources = [], set()
    for case in sorted(cases, key=lambda c: c['id']):
        if case['targetSource'] not in sources:
            result.append(case); sources.add(case['targetSource'])
        if len(result) == 10:
            break
    if len(result) != 10:
        raise ValueError('Pilot needs ten distinct sources')
    return result


def load_settings(output: Path):
    """构建评测专用的隔离运行时配置实例（重定向数据库与持久化路径）。"""
    from app.core.config import Settings
    return Settings().model_copy(update={
        'database_url': f'sqlite:///{output / "runtime.sqlite"}',
        'agent_checkpoint_path': str(output/'checkpoints.sqlite'),
        'agent_memory_path': str(output/'memory.sqlite'),
        'api_budget_path': str(output/'generation-budget.sqlite'),
        'alert_email_delivery_mode': 'log', 'alert_email_to': '',
        'local_rag_autostart': False,
        'milvus_collection': 'solaceai_review_20261014',
    })


def freeze(output):
    """计算并冻结当前评测运行的代码基线与配置快照。

    Args:
        output (Path): 评测结果输出目录。

    Returns:
        tuple[Settings, dict]: 返回评测专用 Settings 实例与生成的快照字典。

    Raises:
        ValueError: 当输出目录下已存在的快照与当前计算指纹不匹配时抛出，防止污染历史记录。
    """
    s = load_settings(output)
    from evaluation.suites.snapshot import runtime_sources
    paths = sorted({*runtime_sources(ROOT), CORPUS,
        ROOT/'deploy/requirements/requirements-evaluation.txt',
        ROOT/'deploy/requirements/requirements-rag-worker.txt'})
    snap = evaluation_snapshot(s, ANNOTATION, paths, extra={'protocol': 'real-chat-harness-cun-ragas-v1',
        'judge': 'gpt-5.6-luna', 'auditJudge': 'gpt-6-sol', 'ragas': '0.3.9',
        'corpusFileSha256': file_hash(CORPUS), 'pilotIds': [c['id'] for c in pilot_cases(dataset()[0]['cases'])],
        'candidatePool': 'RRF fused Top20 union final evidence', 'outboundAlerts': 'isolated log only'})
    path = output/'snapshot.json'
    if path.exists() and json.loads(path.read_text())['snapshotId'] != snap['snapshotId']:
        raise ValueError('Frozen code/configuration changed; new output directory required')
    write_record(path, snap)
    return s, snap


def uid_mapping(rows, corpus):
    """构建数据库切片自增 ID 到评测语料全局稳定 UID 的双射映射。

    Args:
        rows (list[KnowledgeChunk]): 数据库加载的切片实体列表。
        corpus (list[dict]): 标注语料清单中的分块列表。

    Returns:
        dict[int, str]: 映射字典 {数据库chunk_id: 全局稳定uid}。

    Raises:
        ValueError: 当切片数量不一致、文本顺序漂移或无法建立双射关系时抛出。
    """
    # 新生命周期下的 UID 变化并非语义标签变动：通过比对未变更的文本正文、来源文档与块索引建立双射映射
    by_source = {}
    for item in corpus:
        by_source.setdefault(item['source'], []).append(item)
    result = {}
    for source, items in by_source.items():
        actual = sorted([row for row in rows if row.source == source], key=lambda row: row.source_index)
        if len(actual) != len(items):
            raise ValueError('Frozen chunk count changed: ' + source)
        for row, item in zip(actual, items, strict=True):
            legacy_id = hashlib.sha256(source.encode()).hexdigest()
            version = hashlib.sha256((ROOT/'packages/core/app/knowledge'/source).read_bytes()).hexdigest()
            expected_uid = hashlib.sha256(f'{legacy_id}:{version}:{row.source_index}'.encode()).hexdigest()
            if row.content != item['text'] or item['uid'] != expected_uid:
                raise ValueError('Frozen chunk text/order changed: ' + source)
            result[row.id] = item['uid']
    if len(result) != len(rows) or len(rows) != 423:
        raise ValueError('Non-bijective chunk identity mapping')
    return result


def evidence_ids(result, mapping):
    """提取检索结果中最终进入证据集的知识切片稳定 UID 列表。

    Args:
        result (dict): 单次检索响应字典。
        mapping (dict[int, str]): 数据库 ID 至稳定 UID 映射。

    Returns:
        list[str]: 稳定 UID 列表。
    """
    return [mapping[item['chunk_id']] for item in result['evidence']]


def candidate_ids(result, mapping):
    """提取 RRF 融合分数前 20 名候选切片的稳定 UID 列表。

    Args:
        result (dict): 单次检索响应字典。
        mapping (dict[int, str]): 数据库 ID 至稳定 UID 映射。

    Returns:
        list[str]: 前 20 名候选块稳定 UID 列表。
    """
    ranks = sorted(result['fused_scores'], key=lambda k: (-result['fused_scores'][k], k))[:20]
    return [mapping[int(value)] for value in ranks]


def collect(output, phase):
    """执行真实对话链路线下采集，记录多阶段检索与大模型问答全链路运行轨迹。

    Args:
        output (Path): 评测结果输出目录。
        phase (str): 评测阶段，'pilot'（先导 10 例）或 'full'（全量 123 例）。
    """
    from sqlalchemy import create_engine, event
    from sqlalchemy.orm import Session
    from app.core.database import Base, apply_sqlite_pragmas
    from app.models.entities import UserAccount, AgentRunTrace, AgentTurnReceipt
    from app.services.knowledge import KnowledgeService
    from app.services.retrieval import RetrievalRequest
    from app.services.chat import ChatService
    from app.schemas.dtos import ChatRequest
    from app.services.api_budget import ApiBudget
    s, snap = freeze(output)
    labels, corpus = dataset()
    cases = pilot_cases(labels['cases']) if phase == 'pilot' else labels['cases']
    engine = create_engine(s.database_url, connect_args={'check_same_thread': False})
    event.listen(engine, 'connect', apply_sqlite_pragmas)
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        knowledge = KnowledgeService(db, s.model_copy(update={'knowledge_vector_enabled': False, 'knowledge_contextual_enabled': False}))
        for path in sorted((ROOT/'packages/core/app/knowledge').glob('*.md')):
            knowledge.ensure_source(path.name, path.read_text())
        mapping = uid_mapping(knowledge._all_chunks(), corpus)
    write_record(output/'uid-mapping.json', {'snapshotId': snap['snapshotId'], 'mapping': mapping})
    local = threading.local()
    original = KnowledgeService.retrieve_request
    def capture(service, request):
        result = original(service, request)
        if hasattr(local, 'calls'):
            local.calls.append({'query': request.query, 'result': result.to_dict()})
        return result
    KnowledgeService.retrieve_request = capture

    class RecordedChat(ChatService):
        def _run_in_worker(self, *args, **kwargs):
            local.calls = []
            try:
                self.outcome = super()._run_in_worker(*args, **kwargs)
                self.retrieval_calls = list(local.calls)
                return self.outcome
            finally:
                del local.calls

    async def one(case):
        path = output/'samples'/(case['id']+'.json')
        if path.exists():
            if json.loads(path.read_text())['snapshotId'] != snap['snapshotId']:
                raise ValueError('Sample snapshot mismatch')
            return
        started = time.monotonic()
        row = {'snapshotId': snap['snapshotId'], 'id': case['id'], 'user_input': case['question'],
            'reference': case['reference'], 'scope': 'real ChatService stream through production Harness/Graph; isolated single-turn session'}
        with Session(engine, expire_on_commit=False) as db:
            username = 'eval-' + case['id']
            user = db.query(UserAccount).filter_by(username=username).first()
            if user is None:
                user = UserAccount(username=username, display_name='评测同学', password_hash='not-a-login-account')
                user.roles = {'ROLE_USER'}; db.add(user); db.commit()
            service = KnowledgeService(db, s)
            result = await asyncio.to_thread(service.retrieve_request, RetrievalRequest(case['question'], top_k=4))
            row['retrieval'] = result.to_dict()
            row['retrievedIds'] = evidence_ids(row['retrieval'], mapping)
            row['candidateIds'] = candidate_ids(row['retrieval'], mapping)
            if result.degradation_reasons or result.rerank_method != 'semantic_local_cross_encoder':
                raise RuntimeError('Standalone retrieval degraded: '+','.join(result.degradation_reasons))
            chat = RecordedChat(db, s)
            run_id = hashlib.sha256((snap['snapshotId']+case['id']).encode()).hexdigest()[:32]
            events, tokens = [], []
            try:
                async for event_text in chat.stream_chat(user, ChatRequest(message=case['question'], runId=run_id)):
                    for line in event_text.splitlines():
                        if line.startswith('data: '):
                            value = json.loads(line[6:]); events.append(value)
                            if value.get('type') == 'token': tokens.append(value.get('content', ''))
                            elif value.get('type') == 'replace': tokens = [value['content']]
                row['response'] = ''.join(tokens)
                if not row['response'].strip() or not any(e.get('type') == 'done' for e in events):
                    raise ValueError('Chat stream did not finish')
                outcome = chat.outcome
                projections = [json.loads(step.observation) for step in outcome.agent_steps if step.action == 'context_projection']
                visible = (projections[-1]['evidence'] if projections[-1].get('sentToModel',True) else []) if projections else None
                row['modelVisibleEvidence'] = visible
                row['retrieved_contexts'] = ([item.get('content', item.get('excerpt','')) for item in visible] if visible is not None else [item.content for item in outcome.retrieved_knowledge])
                row['harness'] = {'runId': run_id, 'intent': outcome.intent.value, 'risk': outcome.risk_level,
                    'traceId': outcome.trace_id, 'steps': [asdict(step) for step in outcome.agent_steps],
                    'citations': outcome.citations, 'retrievalCalls': chat.retrieval_calls,
                    'finalMatchesReceipt': row['response'] == db.get(AgentTurnReceipt, run_id).final_response}
                trace = db.get(AgentRunTrace, outcome.trace_id)
                row['harness']['savedTraceSteps'] = json.loads(trace.agent_steps_json)
                row['generationBudget'] = ApiBudget(s).totals() if hasattr(ApiBudget, 'totals') else ApiBudget(s).status()
            except Exception as exc:
                row['generationError'] = type(exc).__name__ + ': ' + str(exc)[:200]
            row['events'] = events
            row['elapsedSeconds'] = time.monotonic()-started
            write_record(path, row)
            print(f'{case["id"]}: collected response={len(row.get("response", ""))} error={row.get("generationError", "")}', flush=True)
    async def run():
        semaphore = asyncio.Semaphore(2)
        async def bounded(case):
            async with semaphore:
                await one(case)
        await asyncio.gather(*(bounded(case) for case in cases))
    try:
        asyncio.run(run())
    finally:
        KnowledgeService.retrieve_request = original
        engine.dispose()


def main():
    """复评运行评测套件统一命令行入口。

    支持对先导或全量评测数据集执行 `collect`（链路采集）、`score`（指标打分）、
    `pilot`（先导测试）、`supplement`（增补执行）与 `publish`（生成复评结果报告）。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['collect', 'score', 'pilot', 'supplement', 'publish'])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=['pilot', 'full'], default='pilot')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if args.command == 'collect': collect(args.output, args.phase)
    else:
        from evaluation.suites.reviewed_score import dispatch
        dispatch(args.command, args.output, args.phase)


if __name__ == '__main__':
    main()
