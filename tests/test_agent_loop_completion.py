import json
from types import SimpleNamespace
from unittest.mock import Mock

from app.core.config import Settings
from app.services.skills import ProgressiveSkills


def runtime(tmp_path):
    from app.agents.graph_runtime import GraphAgentRuntime
    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None, agent_context_tokens=8192)
    r.skills = ProgressiveSkills()
    r.memory_brief = ''
    r.history = []
    r.user_id = 1
    r.retrieved = []
    r.client = SimpleNamespace(decide=Mock(), complete=Mock(return_value='可以把任务分为今天和本周处理的小步骤。[chunk:1]'))
    return r


def state(**kw):
    return dict(input='事情太多，怎样安排？', decisions=0, searches=0, observations=[],
                high_risk=False, trace=[], skills={}, evidence=[], **kw)


def test_last_slot_generates_answer_without_another_tool(tmp_path):
    r = runtime(tmp_path)
    s = state();s['decisions'] = 5
    s['evidence'] = [{'chunk_id': 1, 'source': 'a.md', 'content': '划分今天与本周任务'}]
    out = r._decision(s)
    assert out.get('answer')
    r.client.decide.assert_not_called()
    assert '[chunk:1]' in json.dumps(r.client.complete.call_args.args[0][-1].content, ensure_ascii=False) or 'chunk_id' in r.client.complete.call_args.args[0][-1].content


def test_successful_repeated_search_reuses_result_and_finishes(tmp_path):
    from app.services.retrieval import Evidence, RetrievalResult
    r = runtime(tmp_path)
    r.knowledge = SimpleNamespace(retrieve_result=Mock(return_value=RetrievalResult(
        [Evidence(1, 'a.md', '划分今天任务', 1)], ['压力'], {}, {}, {}, 'test', [], 0)))
    s = state();s.update(tool='search_knowledge', arguments={'query': ' 压力 '})
    first = r._tools(s)
    second = r._tools({**s, **first, 'arguments': {'query': '压力'}})
    assert r.knowledge.retrieve_result.call_count == 1
    assert second['searches'] == 1
    assert second['force_final']


def test_uncompressible_loaded_rules_fail_without_silent_truncation(tmp_path):
    r = runtime(tmp_path)
    r.skills.loaded = {f'skill-{i}': '# Workflow\n- 支持用户并给出可执行建议。\n' + '长篇示例' * 1000 for i in range(3)}
    r.client.decide.return_value = {'answer': '我们先从今天的一小步开始。'}
    s = state();s['skills'] = dict(r.skills.loaded)
    out = r._decision(s)
    assert out['trace'][-1]['action']=='context_limit'
    r.client.decide.assert_not_called()
    assert all(len(x) > 1000 for x in r.skills.loaded.values())


def test_final_answer_keeps_mandatory_safety_rules(tmp_path):
    r = runtime(tmp_path)
    r.skills.load('high_risk_safety_plan', mandatory=True)
    s = state();s.update(high_risk=True, decisions=5)
    r._decision(s)
    prompt = '\n'.join(x.content for x in r.client.complete.call_args.args[0])
    assert '紧急' in prompt and '伤害方法' in prompt and '可信任' in prompt


def test_finalization_never_leaks_malformed_tool_envelope(tmp_path):
    r = runtime(tmp_path)
    r.client.complete.return_value = '{"tool":"search_knowledge","arguments":'
    s = state();s['decisions'] = 5
    out = r._decision(s)
    assert not out['answer'].startswith('{')
    assert any(x['action'] == 'degraded' for x in out['trace'])


def test_oversized_native_batch_finalizes_without_executing_it(tmp_path):
    r = runtime(tmp_path)
    r.client.decide.side_effect = ValueError('Tool batch exceeds decision budget')
    s = state();s['evidence'] = [{'chunk_id': 1, 'source': 'a.md', 'content': '划分今天任务'}]
    out = r._decision(s)
    assert out['answer'].startswith('可以')
    r.client.complete.assert_called_once()
    assert out['decisions'] == 2


def test_citation_alias_is_normalized_only_for_observed_evidence(tmp_path):
    r = runtime(tmp_path)
    s = state();s.update(answer='建议[citation:1]，其他[citation:999]',
                        evidence=[{'chunk_id': 1, 'source': 'a.md', 'content': '建议'}])
    out = r._review(s)
    assert '[chunk:1]' in out['answer']
    assert '[citation:999]' not in out['answer']
    assert json.loads(next(t['observation'] for t in out['trace'] if t['action']=='citation_audit'))['unknown_count']==1
    assert '[citation:999]' in out['raw_answer']


def test_finalization_keeps_verified_hospital_lookup(tmp_path):
    r = runtime(tmp_path)
    s = state(); s['decisions'] = 5
    s['observations'] = [{'tool': 'search_hospital', 'result': {'status': 'ok', 'hospitals': [{'name': '测试医院', 'address': '测试路1号'}]}}]
    r._decision(s)
    prompt = r.client.complete.call_args.args[0][-1].content
    assert '测试医院' in prompt
