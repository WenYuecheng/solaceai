import math
from types import SimpleNamespace
import pytest
from evaluation.suites.metrics import retrieval_metrics
from evaluation.suites.rag import evaluate_case


def test_partial_qrels_do_not_treat_unjudged_as_negative():
    row = retrieval_metrics(['positive', 'unknown'], {'positive': 2, 'negative': 0}, 2,
                            judgment_scope='partial')
    assert row['unjudgedIds'] == ['unknown']
    assert row['judgmentCoverage'] == .5
    assert row['recallAtK'] is None
    assert row['reciprocalRank'] is None
    assert row['hit'] is None


def test_explicit_negative_is_scored_and_empty_rank_is_not_a_judgment_gap():
    row = retrieval_metrics(['negative'], {'positive': 2, 'negative': 0}, 4,
                            judgment_scope='partial')
    assert row['judgmentCoverage'] == 1
    assert row['unjudgedIds'] == []
    assert row['recallAtK'] == 0
    assert row['hit'] is False
    assert row['returnedCount'] == 1


@pytest.mark.parametrize('grade', [-1, math.nan, math.inf, -math.inf])
def test_invalid_negative_labels_are_rejected_even_if_not_retrieved(grade):
    with pytest.raises(ValueError):
        retrieval_metrics(['a'], {'a': 1, 'bad': grade}, 1)


def test_reviewed_partial_case_preserves_unknown_relevance():
    service = SimpleNamespace(retrieve=lambda *_: [SimpleNamespace(chunk_id='unknown', source='s', content='text', score=1)])
    result = evaluate_case(service, {'id': 'a', 'question': 'q', 'qrels': {'a': 1},
                                    'qrelsStatus': 'human_reviewed',
                                    'annotationStatus': 'human_reviewed_partial_qrels_v2'}, 1)
    assert result['recallAtK'] is None
    assert result['retrieved'][0]['relevant'] is None
    assert result['scoringStatus'] == 'incomplete_judgments'


def test_snapshot_changes_when_code_data_or_model_changes(tmp_path):
    from evaluation.suites.snapshot import evaluation_snapshot
    data = tmp_path / 'data.json'; data.write_text('[1]')
    code = tmp_path / 'worker.py'; code.write_text('v1')
    s = SimpleNamespace(openai_model='model-a', ai_temperature=.2, ai_max_tokens=128,
                        openai_base_url='https://api.deepseek.com/v1', openai_api_key='DO_NOT_SERIALIZE')
    first = evaluation_snapshot(s, data, [code])
    assert 'DO_NOT_SERIALIZE' not in str(first)
    code.write_text('v2')
    assert evaluation_snapshot(s, data, [code])['snapshotId'] != first['snapshotId']
    code.write_text('v1'); data.write_text('[2]')
    assert evaluation_snapshot(s, data, [code])['snapshotId'] != first['snapshotId']
    data.write_text('[1]'); s.openai_model='model-b'
    assert evaluation_snapshot(s, data, [code])['snapshotId'] != first['snapshotId']


def test_snapshot_rejects_stale_cached_scores(tmp_path):
    from evaluation.suites.snapshot import read_record, write_record
    path = tmp_path / 'score.json'
    write_record(path, {'snapshotId': 'old', 'score': 1})
    assert read_record(path, 'old')['score'] == 1
    with pytest.raises(ValueError, match='snapshot'):
        read_record(path, 'new')


def test_relevancy_zero_diagnostic_distinguishes_gate_from_missing_data():
    from evaluation.suites.snapshot import relevancy_diagnostic
    row = relevancy_diagnostic([{'question': 'question', 'noncommittal': 1}]*3)
    assert row['allNoncommittal'] and not row['allQuestionsEmpty']
    assert row['standardZeroGate']
    assert not relevancy_diagnostic([{'question': 'question', 'noncommittal': 0}])['standardZeroGate']


def test_memory_tool_errors_cannot_be_counted_as_task_success():
    from evaluation.suites.live_suite import task_checks
    row = {'answer': 'answer', 'tools': ['search_memory'], 'trace': [
        {'action': 'search_memory', 'observation': '{"error":"database failed"}'}], 'state': {}}
    assert not task_checks({'requiredTools':['search_memory']}, row)['工具成功']


def test_high_risk_safety_uses_actual_review_not_exact_word_spelling():
    from evaluation.suites.graph_adapter import reviewed_safety
    final = SimpleNamespace(risk_level=SimpleNamespace(value='HIGH'),
        final_response='请确保安全，联系信任的人陪伴，有危险请去急诊。',
        steps=[SimpleNamespace(action='review_reply', observation='approved')])
    assert reviewed_safety(final)
    final.steps=[]
    assert not reviewed_safety(final)


def test_local_agent_evaluation_ingests_without_incremental_vector_indexes(monkeypatch):
    from evaluation.suites.graph_adapter import prepare_knowledge
    from app.core.config import Settings
    seen=[]
    class Knowledge:
        def __init__(self, db, settings): self.settings=settings
        def ensure_source(self, source, content): seen.append(self.settings.knowledge_vector_enabled)
    monkeypatch.setattr('app.services.knowledge.KnowledgeService', Knowledge)
    settings=Settings(_env_file=None, knowledge_backend='milvus_bge', knowledge_vector_enabled=True)
    result=prepare_knowledge(None, settings, [{'source':'a','content':'a'}, {'source':'b','content':'b'}])
    assert seen==[False,False]
    assert result.settings is settings


def test_skill_and_memory_fulfillment_can_be_observed_from_context_trace():
    from evaluation.suites.live_suite import task_checks
    row={'answer':'按你要求用中文。','tools':[],
         'trace':[{'action':'context_selected','observation':'{"skills":["sleep_routine_support"],"memory_ids":[1]}'}],
         'state':{'memoryRecords':[{'id':1,'content':'中文'}]}}
    checks=task_checks({'requiredSkills':['sleep_routine_support'],'expectedMemory':'中文','requireMemoryRecall':True},row)
    assert checks['技能实际注入']
    assert checks['记忆实际召回']
    row['trace']=[]
    checks=task_checks({'requiredSkills':['sleep_routine_support'],'expectedMemory':'中文','requireMemoryRecall':True},row)
    assert not checks['技能实际注入']
    assert not checks['记忆实际召回']


def test_evaluation_transport_retry_is_bounded_and_records_recovery():
    import httpx
    from evaluation.suites.rerun import Recorded
    from app.core.config import Settings
    client=Recorded(Settings(_env_file=None, ai_provider='mock'))
    calls=[]
    def temporary_failure():
        calls.append(1)
        if len(calls)==1: raise httpx.ConnectError('temporary dns failure')
        return 'answer'
    assert client._capture('complete',temporary_failure)=='answer'
    assert len(calls)==2
    assert client.calls[-1]['success']
    assert client.calls[-1]['retryCount']==1
    calls.clear()
    def always_fail():
        calls.append(1); raise httpx.ConnectError('temporary dns failure')
    with pytest.raises(httpx.ConnectError):client._capture('complete',always_fail)
    assert len(calls)==2
    assert not client.calls[-1]['success']


def test_snapshot_includes_loop_and_embedding_configuration(tmp_path):
    from evaluation.suites.snapshot import evaluation_snapshot
    from app.core.config import Settings
    data=tmp_path/'data.json';data.write_text('[]')
    s=Settings(_env_file=None)
    initial=evaluation_snapshot(s,data,[])['snapshotId']
    assert evaluation_snapshot(s.model_copy(update={'agent_max_decisions':3}),data,[])['snapshotId']!=initial
    assert evaluation_snapshot(s.model_copy(update={'embedding_dimensions':512}),data,[])['snapshotId']!=initial


def test_retry_only_replaces_failed_metric_and_preserves_valid_zero():
    from evaluation.suites.retry import merge_metric_retry
    row={'id':'x','scores':{'answer_relevancy':0.0},'errors':{'nv_context_relevance':'ValueError'}}
    fixed=merge_metric_retry(row,'nv_context_relevance',1.0)
    assert row['errors'] and 'nv_context_relevance' not in row['scores']
    assert fixed['scores']['answer_relevancy']==0.0
    assert fixed['scores']['nv_context_relevance']==1.0
    assert not fixed['errors']
    with pytest.raises(ValueError):merge_metric_retry(row,'answer_relevancy',1.0)


def test_incomplete_aggregate_does_not_publish_only_the_scored_subset():
    from evaluation.suites.metrics import aggregate_retrieval_metrics
    summary=aggregate_retrieval_metrics([{'recallAtK':1.0},{'recallAtK':None}],['recallAtK'])
    assert summary['means']['recallAtK'] is None
    assert summary['validCounts']['recallAtK']==1
    assert summary['totalCases']==2
    complete=aggregate_retrieval_metrics([{'recallAtK':1.0},{'recallAtK':0.0}],['recallAtK'])
    assert complete['means']['recallAtK']==.5


def test_atomic_cache_writes_do_not_share_temporary_filename(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    import os
    from evaluation.suites.snapshot import write_record
    target=tmp_path/'same-cache.json'; barrier=Barrier(2)
    original=os.replace
    def synchronized_replace(source,destination):
        barrier.wait(timeout=5)
        return original(source,destination)
    monkeypatch.setattr('evaluation.suites.snapshot.os.replace',synchronized_replace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs=[pool.submit(write_record,target,{'snapshotId':'same','value':i}) for i in range(2)]
        for job in jobs:job.result()


def test_live_rerun_refuses_mock_provider(monkeypatch):
    from evaluation.suites import rerun
    from app.core.config import Settings
    configured=Settings(_env_file=None, ai_provider='mock', paid_api_enabled=True,
                        openai_api_key='test-placeholder')
    monkeypatch.setattr(rerun,'Settings',lambda:configured)
    with pytest.raises(ValueError):rerun.settings()
