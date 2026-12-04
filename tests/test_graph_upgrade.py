"""
SolaceAI LangGraph 智能体运行时升级单元测试 (LangGraph Agent Runtime Upgrade Unit Tests)

本测试模块验证基于 LangGraph 的图状态机核心机制与工程化边界：
1. 记忆隔离与显式遗忘 (`test_explicit_memory_is_isolated_and_deletable`):
   - 验证仅捕获符合前缀（“请记住：”）的显式偏好声明，常规倾诉不予作为事实记忆写入。
   - 验证跨用户数据严格隔离与记忆实体的定向删除能力。
2. 渐进式技能目录与容量边界 (`test_skills_are_metadata_first_and_bounded`):
   - 验证技能目录默认仅暴露轻量元数据（name, description），不预加载完整 body。
   - 验证单轮加载技能数量硬上限（最多 3 项），超出时抛出 ValueError。
3. 图决策执行、持久化恢复与幂等性 (`test_graph_tools_and_durable_result`):
   - 验证节点间状态流转（decision -> tools -> review）并产出引用标注。
   - 验证同一 run_id 重放时直接命中 Checkpoint 缓存，无多余模型开销。
4. 未授权工具拦截与循环上限兜底 (`test_graph_rejects_unauthorized_tool_and_budget`, `test_graph_loop_stops_after_six_decisions_and_two_searches`):
   - 模型尝试调用未授权工具（如 send_email）时被白名单静默拦截并强制收敛为回答。
   - 限制检索最多 2 轮、决策最多 6 次，防止模型陷入死循环。
5. 高危回复安全审核闭锁 (`test_actual_high_risk_reply_is_reviewed_and_fails_closed`):
   - 针对高风险输入，模型生成的回复未通过安全审核时，自动兜底为 SAFE_REPLY 危机干预话术。
6. 上下文长度截断与取消信号协同 (`test_oversized_current_input_is_not_silently_discarded_or_sent`, `test_cancelled_turn_does_not_issue_another_decision`):
   - 超长输入防御性截断；外部取消信号（cancel_event）设置后立即终止后续模型决策调用。
7. 多函数调用排队消费 (`test_deferred_tool_actions_do_not_make_extra_model_requests`):
   - 原生模型返回多个工具调用时，在工作流中排队依次执行，不重复向模型发起无谓请求。
"""

from __future__ import annotations

import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.entities import Base
from app.services.memory import AgentMemoryStore
from app.services.skills import ProgressiveSkills


def test_explicit_memory_is_isolated_and_deletable(tmp_path) -> None:
    """验证显式偏好记忆严格按前缀捕获、按用户隔离且支持安全删除"""
    store = AgentMemoryStore(str(tmp_path / 'memory.sqlite'))
    assert store.remember_explicit(1, 's', '我今天焦虑') is None
    item = store.remember_explicit(1, 's', '请记住：我喜欢简短回答')
    assert len(store.list(1)) == 1
    assert store.list(2) == []
    assert not store.delete(2, item)
    assert store.delete(1, item)


def test_skills_are_metadata_first_and_bounded() -> None:
    """验证技能目录遵循元数据优先加载且单次加载受上限硬约束"""
    skills = ProgressiveSkills()
    assert all('body' not in item for item in skills.catalog())
    for item in skills.catalog()[:3]:
        skills.load(item['name'])
    fourth = next(item for item in skills.catalog() if item['name'] not in skills.loaded)
    with pytest.raises(ValueError):
        skills.load(fourth['name'])


def test_graph_tools_and_durable_result(tmp_path) -> None:
    """验证真实图工作流工具执行链路及基于 Checkpoint 的确定性重放恢复"""
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.services.assessment import heuristic
    from app.services.retrieval import Evidence, RetrievalResult

    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    settings = Settings(
        ai_provider='mock',
        agent_checkpoint_path=str(tmp_path / 'graph.sqlite'),
        agent_memory_path=str(tmp_path / 'mem.sqlite'),
    )

    class Client:
        """用于模拟 LangGraph 图决策与回复生成的模型客户端桩实现"""
        def __init__(self):
            """初始化模型调用次数计数器（记录决策轮次与执行调用步数）。"""
            self.calls = 0

        def complete(self, messages, response_format=None):
            """模拟首轮输出知识检索工具调用指令，次轮返回最终建议回答"""
            self.calls += 1
            return (
                json.dumps({'tool': 'search_knowledge', 'arguments': {'query': '睡眠'}})
                if self.calls == 1
                else json.dumps({'answer': '可以规律作息，参考睡眠材料。'})
            )

    class Knowledge:
        """用于模拟知识库检索返回固定睡眠证据切片的桩服务（提供简化的 retrieve_result 契约）。"""
        def retrieve_result(self, request):
            """根据检索请求返回模拟的睡眠相关证据切片与排序结果对象"""
            return RetrievalResult([Evidence(1, 'sleep', '规律作息', 1.0)], ['睡眠'], {}, {}, {}, 'test', [], 0)

    with Session(engine) as db:
        user = SimpleNamespace(id=1, display_name='test')
        session = SimpleNamespace(id=1, public_id='s1', user_id=1)
        client = Client()
        runtime = GraphAgentRuntime(
            db,
            settings,
            decision_client=client,
            safety_client=client,
            knowledge=Knowledge(),
            intent_client=SimpleNamespace(complete=lambda *a, **kw: '{"intent":"CHAT"}'),
        )
        with patch('app.agents.graph_runtime.PsychologicalAssessmentService.assess', return_value=heuristic('你好')):
            result = runtime.run(user, session, '你好', '你好', run_id='run1')
            assert result.final_response.startswith('可以')
            assert len(result.citations) == 1
            assert result.citations[0]['chunk_id'] == 1
            assert result.citations[0]['content'] == '规律作息'
            assert result.citations[0]['cited'] is False
            assert result.citations[0]['preview'] == '规律作息'
            assert any(s.action == 'search_knowledge' for s in result.steps)
            calls = client.calls
            resumed = runtime.run(user, session, '你好', '你好', run_id='run1')
            assert resumed.final_response == result.final_response
            assert client.calls == calls


def test_graph_rejects_unauthorized_tool_and_budget(tmp_path) -> None:
    """验证模型尝试调用未授权外部工具时被白名单机制拦截阻断"""
    from app.agents.graph_runtime import GraphAgentRuntime
    runtime = object.__new__(GraphAgentRuntime)
    runtime.client = SimpleNamespace(complete=lambda *a, **kw: json.dumps({'tool': 'send_email', 'arguments': {}}))
    runtime.skills = ProgressiveSkills()
    runtime.memory_brief = ''
    state = {'input': 'hi', 'decisions': 0, 'observations': [], 'high_risk': False, 'trace': []}
    outcome = runtime._decision(state)
    assert outcome['tool'] == '' and outcome['answer']


def test_actual_high_risk_reply_is_reviewed_and_fails_closed() -> None:
    """验证高危场景下未通过安全审核的回答自动闭锁回退至标准危机干预安全回复"""
    from app.agents.graph_runtime import SAFE_REPLY, GraphAgentRuntime
    runtime = object.__new__(GraphAgentRuntime)
    runtime.safety = SimpleNamespace(complete=lambda *a, **kw: '{"safe":false}')
    runtime.client = SimpleNamespace(complete=lambda *a, **kw: 'still unsafe')
    result = runtime._review({'answer': 'unsafe', 'high_risk': True, 'trace': []})
    assert result['answer'] == SAFE_REPLY
    assert len([item for item in result['trace'] if item['action']=='review_reply']) == 2


def test_working_memory_keeps_facts_when_under_budget(tmp_path) -> None:
    """验证工作记忆在 Token 预算充足时完整保留所有历史对话事实"""
    from app.schemas.dtos import AiMessage
    store = AgentMemoryStore(str(tmp_path / 'm.sqlite'))
    history = [AiMessage(role='user', content=f'fact {i}') for i in range(12)]
    _, recent = store.working_context(1, 's', history, 8192)
    assert recent[0].content == 'fact 0'


def test_oversized_summary_preserves_coverage_and_retries(tmp_path) -> None:
    """验证超出预算的历史上下文通过增量摘要进行压缩，且摘要字节受到严格硬截断"""
    from app.schemas.dtos import AiMessage
    store = AgentMemoryStore(str(tmp_path / 'm.sqlite'))
    history = [AiMessage(role=r, content='中文' * 500) for r in ['user','assistant']*6]
    calls = []

    def summarize(previous, batch):
        """模拟模型增量压缩长历史并记录批次信息的摘要生成函数"""
        calls.append(batch)
        return '中文' * 1000

    summary, _ = store.working_context(1, 's', history, 8192, summarize)
    assert summary == ''
    with store._connect() as connection:
        assert connection.execute('SELECT * FROM summaries').fetchone() is None
    store.working_context(1, 's', history, 8192, summarize)
    assert len(calls) == 2


def test_graph_loop_stops_after_six_decisions_and_two_searches(tmp_path) -> None:
    """验证图工作流严格遵循检索不超过 2 轮、决策不超过 6 步的配额保护"""
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.services.assessment import heuristic
    from app.services.retrieval import RetrievalResult

    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    calls = []
    client = SimpleNamespace(complete=lambda *a, **kw: '{"tool":"search_knowledge","arguments":{"query":"sleep"}}')
    knowledge = SimpleNamespace(retrieve_result=lambda request: (calls.append(request) or RetrievalResult([], [], {}, {}, {}, 'none', [], 0)))
    settings = Settings(ai_provider='mock', agent_checkpoint_path=str(tmp_path / 'g.sqlite'), agent_memory_path=str(tmp_path / 'm.sqlite'))
    with Session(engine) as db:
        runtime = GraphAgentRuntime(db, settings, decision_client=client, safety_client=client, knowledge=knowledge, intent_client=SimpleNamespace(complete=lambda *a, **kw: 'CHAT'))
        with patch('app.agents.graph_runtime.PsychologicalAssessmentService.assess', return_value=heuristic('你好')):
            result = runtime.run(SimpleNamespace(id=1, display_name='u'), SimpleNamespace(id=1, public_id='s', user_id=1), '你好', '你好')
        assert len(calls) == 1
        assert len([s for s in result.steps if s.action == 'search_knowledge']) == 2
        assert any(s.action == 'tool_result_reused' for s in result.steps)
        assert result.final_response


def test_oversized_current_input_is_not_silently_discarded_or_sent(tmp_path) -> None:
    """验证超大单次输入不直接丢弃也不向模型发送，而是安全截断并返回提示"""
    from app.agents.graph_runtime import GraphAgentRuntime
    runtime = object.__new__(GraphAgentRuntime)
    runtime.settings = Settings(_env_file=None, agent_context_tokens=1024, ai_max_tokens=128, agent_compaction_headroom_tokens=128)
    runtime.client = Mock()
    runtime.skills = ProgressiveSkills()
    runtime.memory_brief = ''
    result = runtime._decision({'input': '我' * 8192, 'decisions': 0, 'observations': [], 'high_risk': False, 'trace': []})
    runtime.client.decide.assert_not_called()
    assert result['answer']


def test_cancelled_turn_does_not_issue_another_decision() -> None:
    """验证当外部取消事件触发后，智能体不再发起新的模型推理决策"""
    from app.agents.graph_runtime import GraphAgentRuntime
    runtime = object.__new__(GraphAgentRuntime)
    runtime.cancel_event = threading.Event()
    runtime.cancel_event.set()
    runtime.client = Mock()
    result = runtime._decision({'input': '睡不好', 'decisions': 2, 'high_risk': False, 'trace': []})
    runtime.client.decide.assert_not_called()
    assert result['answer']


def test_deferred_tool_actions_do_not_make_extra_model_requests() -> None:
    """验证批量排队的挂起工具依次执行，不产生无谓的额外模型决策请求"""
    from app.agents.graph_runtime import GraphAgentRuntime
    runtime = object.__new__(GraphAgentRuntime)
    runtime.settings = Settings(_env_file=None)
    runtime.skills = ProgressiveSkills()
    runtime.memory_brief = ''
    runtime.client = SimpleNamespace(
        decide=Mock(return_value={
            'tool': 'search_knowledge',
            'arguments': {'query': '考试'},
            'additional_tool_calls': [{'tool': 'load_skill', 'arguments': {'name': 'academic_stress_planning'}}],
        })
    )
    state = {'input': '考试压力', 'decisions': 0, 'observations': [], 'high_risk': False, 'trace': []}
    first = runtime._decision(state)
    second = runtime._decision({**state, **first})
    assert second['tool'] == 'load_skill'
    assert second['decisions'] == 2
    assert second['pending_tools'] == []
    runtime.client.decide.assert_called_once()

def test_stable_session_resets_tool_cache_and_finalization_between_turns(tmp_path):
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.services.assessment import heuristic
    from app.services.retrieval import Evidence,RetrievalResult
    engine=create_engine('sqlite://');Base.metadata.create_all(engine)
    settings=Settings(_env_file=None,ai_provider='mock',agent_checkpoint_path=str(tmp_path/'checkpoint.sqlite'),agent_memory_path=str(tmp_path/'memory.sqlite'))
    class Client:
        def decide(self,messages,tools): return {'tool':'search_knowledge','arguments':{'query':'睡眠'}}
        def complete(self,*args,**kwargs): return '规律作息。[chunk:1]'
    class Knowledge:
        calls=0
        def retrieve_result(self,request):
            self.calls+=1
            return RetrievalResult([Evidence(1,'sleep','规律作息',1)],['睡眠'],{},{},{},'test',[],0)
    with Session(engine) as db:
        user=SimpleNamespace(id=1,display_name='test');session=SimpleNamespace(id=1,public_id='s',user_id=1)
        knowledge=Knowledge()
        for run_id in ('first','second'):
            runtime=GraphAgentRuntime(db,settings,decision_client=Client(),knowledge=knowledge,intent_client=SimpleNamespace(complete=lambda *args:'CONSULT'))
            with patch('app.agents.graph_runtime.PsychologicalAssessmentService.assess',return_value=heuristic('睡眠')):
                result=runtime.run(user,session,'睡眠','睡眠',run_id=run_id)
                assert result.final_response
        assert knowledge.calls==2


def test_hospital_tool_roundtrip_uses_explicit_city_and_observed_results(tmp_path, monkeypatch):
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.services.amap import AmapHospitalService
    from app.services.assessment import heuristic
    from app.services.retrieval import RetrievalResult
    calls=[]
    def hospital_search(self, city, category, limit):
        calls.append((city,category,limit))
        return {'status':'ok','source':'高德地图 MCP','hospitals':[{'name':'测试医院','address':'测试路1号','map_url':'https://uri.amap.com/search?keyword=test'}]}
    monkeypatch.setattr(AmapHospitalService,'search',hospital_search)
    class Client:
        def complete(self, messages, response_format=None):
            prompt=json.loads(messages[-1].content)
            found=next((o for o in prompt['observations'] if o.get('tool')=='search_hospital'),None)
            if not found: return json.dumps({'tool':'search_hospital','arguments':{'city':'成都','category':'精神卫生中心'}})
            assert found['result']['hospitals'][0]['name']=='测试医院'
            return json.dumps({'answer':'高德地图查询到测试医院，地址为测试路1号。科室和接诊时间请向院方核实。'})
    class Knowledge:
        def retrieve_result(self, request): return RetrievalResult([],[],{},{},{},'test',[],0)
    engine=create_engine('sqlite://');Base.metadata.create_all(engine)
    settings=Settings(_env_file=None,ai_provider='mock',amap_enabled=True,amap_api_key='test-secret',agent_checkpoint_path=str(tmp_path/'graph.sqlite'),agent_memory_path=str(tmp_path/'memory.sqlite'))
    with Session(engine) as db:
        user=SimpleNamespace(id=1,display_name='test')
        session=SimpleNamespace(id=1,public_id='hospital-session',user_id=1)
        runtime=GraphAgentRuntime(db,settings,decision_client=Client(),safety_client=Client(),knowledge=Knowledge(),intent_client=SimpleNamespace(complete=lambda *a,**kw:'{"intent":"CHAT"}'))
        with patch('app.agents.graph_runtime.PsychologicalAssessmentService.assess',return_value=heuristic('你好')):
            result=runtime.run(user,session,'我在成都，想找精神卫生中心','我在成都，想找精神卫生中心',run_id='hospital-roundtrip')
    assert calls==[('成都','精神卫生中心',3)]
    assert '测试医院' in result.final_response, [(s.action,s.observation) for s in result.steps]
    assert any(s.action=='search_hospital' for s in result.steps)
