"""Public execution details must contain only trusted summaries, owned by the turn."""
import json
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.core.database import Base
from app.models.entities import UserAccount, ChatSession, ChatMessage, ChatMessageRun
from app.services.conversations import ConversationService


def test_trace_recorder_is_allowlisted_and_persists_terminal_steps():
    from app.services.answer_trace import TraceRecorder, load_answer_trace
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(UserAccount(id=1, username='trace-user', password_hash='x', display_name='User'))
        db.flush()
        db.add(ChatSession(id=1, public_id='s', user_id=1, title='test'))
        db.commit()
        recorder = TraceRecorder(db, 1, 1, 's', 'r', lambda event: events.append(event))
        events = []
        with recorder.stage('retrieval') as step:
            step.update(count=3, secret='private prompt a@example.com', query='raw input')
        with pytest.raises(RuntimeError):
            with recorder.stage('answer'):
                raise RuntimeError('sk-secret private payload')
        recorder.finish('failed')
        trace = load_answer_trace(db, 1, 1, 'r')
        assert trace['status'] == 'failed'
        assert trace['steps'][0]['count'] == 3
        assert trace['steps'][1]['status'] == 'failed'
        assert trace['steps'][1]['durationMs'] >= 0
        assert events[0]['step']['status'] == 'running'
        assert 'sk-secret' not in json.dumps(trace)
        assert 'private prompt' not in json.dumps(events)
        assert load_answer_trace(db, 2, 1, 'r') is None


def test_history_binds_public_trace_only_to_owned_assistant_message():
    from app.services.answer_trace import TraceRecorder
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(UserAccount(id=1, username='trace-user', password_hash='x', display_name='User'))
        db.flush()
        db.add(ChatSession(id=1, public_id='s', user_id=1, title='test'))
        db.flush()
        old = ChatMessage(id=1, user_id=1, session_id=1, role='ASSISTANT', content='old')
        new = ChatMessage(id=2, user_id=1, session_id=1, role='ASSISTANT', content='new')
        db.add_all([old, new]); db.flush()
        db.add(ChatMessageRun(message_id=2, user_id=1, run_id='r')); db.commit()
        trace = TraceRecorder(db, 1, 1, 's', 'r')
        with trace.stage('review'):
            pass
        trace.finish('completed')
        messages = ConversationService(db).detail(1, 's')['messages']
        assert messages[0]['answerTrace'] is None
        assert messages[1]['answerTrace']['messageId'] == 2
        assert messages[1]['answerTrace']['steps'][0]['stage'] == 'review'


def test_graph_public_stages_never_project_private_observations():
    from app.services.answer_trace import public_stage
    class Recorder:
        def __init__(self): self.events = []
        from contextlib import contextmanager
        @contextmanager
        def stage(self, name):
            info = {}; yield info
            self.events.append((name, info))
    class Runtime:
        public_trace = Recorder()
        @public_stage('agent')
        def decision(self, state):
            return {'answer': 'private answer', 'trace': [{'action': 'degraded', 'observation': 'sk-private'}]}
    runtime = Runtime()
    runtime.decision({})
    assert runtime.public_trace.events == [('agent', {'status': 'degraded'})]


def test_optional_failure_marks_whole_trace_degraded_and_tools_have_safe_names():
    from app.services.answer_trace import TraceRecorder, load_answer_trace, public_stage
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    with Session(engine) as db:
        recorder = TraceRecorder(db, 1, 1, 's', 'tools')
        class Runtime:
            public_trace = recorder
            @public_stage('tool')
            def tools(self, state):
                return {'observations': [{'error': 'private database host'}], 'trace': []}
        Runtime().tools({'tool': 'search_memory'})
        recorder.finish()
        trace = load_answer_trace(db, 1, 1, 'tools')
        assert trace['status'] == 'degraded'
        assert trace['steps'][0]['title'] == '查找授权记忆'
        assert 'private database host' not in json.dumps(trace)


@pytest.mark.parametrize('cancelled', [False, True])
def test_interrupted_run_is_retryable_and_replaces_one_placeholder(tmp_path, cancelled):
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock, patch
    from app.agents.harness import SolaceAIAgentHarness
    from app.core.config import Settings
    from app.models.entities import AgentTurnReceipt
    from app.schemas.dtos import ChatRequest
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    settings = Settings(_env_file=None, ai_provider='mock', redis_url='', agent_checkpoint_path=str(tmp_path / 'graph.sqlite'), agent_memory_path=str(tmp_path / 'mem.sqlite'))
    with Session(engine) as db:
        user = UserAccount(id=1, username='retry-user', password_hash='x', display_name='User')
        db.add(user); db.commit()
        harness = SolaceAIAgentHarness(db, settings)
        harness.cancel_event = threading.Event()
        if cancelled:
            harness.cancel_event.set()
        request = ChatRequest(message='问题', runId='a' * 32)
        with patch.object(harness, '_execute_run', side_effect=RuntimeError('private internal exception')):
            with pytest.raises(RuntimeError):
                harness.run(user, request)
        receipt = db.get(AgentTurnReceipt, 'a' * 32)
        assert receipt.final_response is None
        assert receipt.assistant_saved is False
        detail = ConversationService(db).detail(user.id, db.get(ChatSession, receipt.session_id).public_id)
        placeholder_id = detail['messages'][-1]['messageId']
        assert detail['messages'][-1]['answerTrace']['status'] == ('cancelled' if cancelled else 'failed')
        harness.cancel_event.clear()
        outcome = SimpleNamespace(trace_status='completed')
        with patch.object(harness, '_execute_run', return_value=outcome) as execute:
            harness.run(user, request)
            execute.assert_called_once()
        session = db.get(ChatSession, receipt.session_id)
        harness.save_assistant_message(user, session, '成功的回复', run_id='a' * 32)
        detail = ConversationService(db).detail(user.id, session.public_id)
        assert len(detail['messages']) == 2
        assert detail['messages'][-1]['messageId'] == placeholder_id
        assert detail['messages'][-1]['content'] == '成功的回复'
        assert db.get(AgentTurnReceipt, 'a' * 32).assistant_saved is True


def test_retry_marks_trace_running_and_does_not_relabel_completed_side_effects():
    import threading
    from app.services.answer_trace import TraceRecorder, load_answer_trace
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    with Session(engine) as db:
        cancel = threading.Event()
        recorder = TraceRecorder(db, 1, 1, 's', 'r', cancel_event=cancel)
        with recorder.stage('email'):
            cancel.set()  # SMTP accepted before cancellation was observed.
        recorder.finish('cancelled')
        trace = load_answer_trace(db, 1, 1, 'r')
        assert trace['steps'][0]['status'] == 'completed'
        assert trace['status'] == 'cancelled'
        resumed = TraceRecorder(db, 1, 1, 's', 'r')
        assert load_answer_trace(db, 1, 1, 'r')['status'] == 'running'
        assert resumed.previous_status == 'cancelled'


def test_runtime_failure_then_success_reuses_run_and_binding(tmp_path):
    from unittest.mock import Mock, patch
    from app.agents.harness import SolaceAIAgentHarness
    from app.agents.result import AgentRunResult
    from app.core.config import Settings
    from app.core.enums import IntentType, RiskLevel
    from app.models.entities import AgentTurnReceipt
    from app.schemas.dtos import ChatRequest
    from app.services.ai import default_response_route
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    settings = Settings(_env_file=None, ai_provider='mock', redis_url='', agent_checkpoint_path=str(tmp_path / 'graph.sqlite'), agent_memory_path=str(tmp_path / 'mem.sqlite'))
    with Session(engine) as db:
        user = UserAccount(id=1, username='run-retry', password_hash='x', display_name='User')
        db.add(user); db.commit()
        harness = SolaceAIAgentHarness(db, settings)
        runtime = Mock(framework_name='langgraph')
        run = AgentRunResult(IntentType.CHAT, RiskLevel.LOW, None, [], [], default_response_route(settings), [], '', final_response='成功回复')
        runtime.run.side_effect = [RuntimeError('private runtime detail'), run]
        request = ChatRequest(message='问题', runId='b' * 32)
        with patch('app.agents.harness.create_agent_runtime', return_value=runtime):
            with pytest.raises(RuntimeError): harness.run(user, request)
            first = ConversationService(db).list(user.id)['items'][0]
            before = ConversationService(db).detail(user.id, first['sessionId'])['messages'][-1]
            outcome = harness.run(user, request)
            assert runtime.run.call_count == 2
            assert runtime.restart_interrupted is True
            harness.save_assistant_message(user, outcome.session, outcome.final_response, outcome.run_id)
        messages = ConversationService(db).detail(user.id, outcome.session.public_id)['messages']
        assert len(messages) == 2
        assert messages[-1]['messageId'] == before['messageId']
        assert messages[-1]['content'] == '成功回复'
        assert db.get(AgentTurnReceipt, request.runId).assistant_saved is True


def test_worker_replay_returns_exact_older_answer_id(tmp_path):
    from types import SimpleNamespace
    from app.agents.harness import SolaceAIAgentHarness
    from app.core.config import Settings
    from app.models.entities import AgentTurnReceipt
    from app.services.chat import ChatService
    engine = create_engine(f'sqlite:///{tmp_path}/worker.sqlite'); Base.metadata.create_all(engine)
    settings = Settings(_env_file=None, ai_provider='mock', redis_url='', agent_memory_path=str(tmp_path / 'mem.sqlite'))
    with Session(engine) as db:
        user = UserAccount(id=1, username='run-replay', password_hash='x', display_name='User')
        session = ChatSession(id=1, public_id='s', user_id=1, title='test')
        db.add(user); db.flush(); db.add(session); db.flush()
        for run_id in ('a' * 32, 'b' * 32):
            db.add(AgentTurnReceipt(run_id=run_id, user_id=1, session_id=1, input_hash='x', intent='CHAT'))
        db.commit()
        harness = SolaceAIAgentHarness(db, settings)
        harness.save_assistant_message(user, session, 'first', 'a' * 32)
        first_id = db.query(ChatMessageRun).filter_by(run_id='a' * 32).one().message_id
        harness.save_assistant_message(user, session, 'second', 'b' * 32)
        service = ChatService.__new__(ChatService); service.db = db; service.settings = settings
        assert service._save_in_worker(user, SimpleNamespace(session=session, run_id='a' * 32), 'first') == first_id
        assert db.query(ChatMessage).count() == 2


def test_real_graph_stream_persists_same_public_steps_for_history(tmp_path):
    from app.core.config import Settings
    from app.schemas.dtos import ChatRequest
    from app.services.chat import ChatService
    engine = create_engine(f'sqlite:///{tmp_path}/stream.sqlite', connect_args={'check_same_thread': False})
    Base.metadata.create_all(engine)
    settings = Settings(_env_file=None, ai_provider='mock', redis_url='', tool_queue_enabled=False,
                        agent_checkpoint_path=str(tmp_path / 'graph.sqlite'), agent_memory_path=str(tmp_path / 'mem.sqlite'),
                        knowledge_vector_enabled=False, knowledge_rewrite_enabled=False, reranker_enabled=False)
    with Session(engine, expire_on_commit=False) as db:
        user = UserAccount(username='stream-trace', display_name='Student', password_hash='x')
        db.add(user); db.commit()
        import asyncio
        async def collect():
            return [frame async for frame in ChatService(db, settings).stream_chat(user, ChatRequest(message='最近考试压力很大，睡不好，想找办法缓解。', runId='c' * 32))]
        frames = asyncio.run(collect())
        events = [json.loads(frame.split('data: ', 1)[1]) for frame in frames]
        assert not [e for e in events if e['type'] == 'error']
        done = next(e for e in events if e['type'] == 'done')
        steps = [e['step'] for e in events if e['type'] == 'step']
        assert {'sanitize', 'context', 'risk', 'selection', 'agent', 'retrieval', 'rerank', 'review', 'report', 'observation'} <= {s['stage'] for s in steps}
        assert {'prepare', 'reason', 'act', 'observe', 'answer', 'review', 'deliver'} <= {s['phase'] for s in steps}
        assert all(step['actor'] in {'MainAgent', 'Runtime', 'RetrievalAgent', 'SafetyAgent', 'ReportService'} for step in steps)
        assert next(step for step in steps if step['stage'] == 'retrieval_policy')['actor'] == 'Runtime'
        history = ConversationService(db).detail(user.id, done['sessionId'])['messages'][-1]
        assert history['messageId'] == done['messageId']
        latest = {step['id']: step for step in steps}
        assert history['answerTrace']['steps'] == list(latest.values())
        assert all(step['status'] != 'running' and step['durationMs'] >= 0 for step in history['answerTrace']['steps'])


def test_react_rounds_have_reason_act_observe_and_safe_decisions():
    from app.services.answer_trace import TraceRecorder, load_answer_trace, public_stage
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    with Session(engine) as db:
        recorder = TraceRecorder(db, 1, 1, 's', 'react')
        class Runtime:
            public_trace = recorder
            @public_stage('agent')
            def decide(self, state):
                return {'tool': 'search_knowledge', 'trace': [], 'evidence': [], 'reason': 'private model thinking'} if not state.get('answer') else {'answer': 'private response', 'trace': []}
            @public_stage('tool')
            def tools(self, state):
                return {'evidence': [{}, {}], 'observations': [{'result': 'private payload', 'arguments': 'secret'}], 'trace': []}
        runtime = Runtime()
        runtime.decide({})
        runtime.tools({'tool': 'search_knowledge'})
        runtime.decide({'answer': True})
        recorder.finish()
        trace = load_answer_trace(db, 1, 1, 'react')
        steps = trace['steps']
        assert [step['phase'] for step in steps] == ['reason', 'act', 'observe', 'reason', 'answer']
        assert [step['round'] for step in steps] == [1, 1, 1, 2, 2]
        assert steps[0]['actor'] == 'MainAgent'
        assert steps[0]['nextAction'] == 'search_knowledge'
        assert steps[1]['tool'] == steps[2]['tool'] == 'search_knowledge'
        assert steps[2]['count'] == 2
        assert 'search_knowledge' in steps[0]['result']
        assert 'private' not in json.dumps(trace)
        assert 'secret' not in json.dumps(trace)


def test_tool_failure_has_a_separate_observation_with_sanitized_outcome():
    from app.services.answer_trace import TraceRecorder, load_answer_trace, public_stage
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    with Session(engine) as db:
        recorder = TraceRecorder(db, 1, 1, 's', 'react-failure')
        class Runtime:
            public_trace = recorder
            @public_stage('tool')
            def tools(self, state):
                raise RuntimeError('private secret SMTP credentials')
        with pytest.raises(RuntimeError):
            Runtime().tools({'tool': 'search_memory'})
        recorder.finish('failed')
        steps = load_answer_trace(db, 1, 1, 'react-failure')['steps']
        assert [step['phase'] for step in steps] == ['act', 'observe']
        assert all(step['status'] == 'failed' for step in steps)
        assert 'private' not in json.dumps(steps)


def test_legacy_step_gets_stage_labels_without_fabricating_rounds_or_thoughts():
    from app.services.answer_trace import project_step
    step = project_step({'id': 'old', 'sequence': 1, 'stage': 'agent', 'status': 'completed', 'phase': 'private', 'actor': 'private', 'round': -1, 'tool': 'private', 'nextAction': 'private', 'reason': 'private'})
    assert step['phase'] == 'reason'
    assert step['actor'] == 'MainAgent'
    assert 'round' not in step
    assert 'private' not in json.dumps(step)
