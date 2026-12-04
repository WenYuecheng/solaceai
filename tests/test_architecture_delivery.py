from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.core.database import Base


def test_tool_execution_key_is_unique():
    from app.models.entities import ToolExecution
    from sqlalchemy.exc import IntegrityError
    import pytest
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(ToolExecution(execution_key='one', run_id='r', user_id=1,
                             session_id='s', tool_name='save_memory', status='SUCCESS'))
        db.commit()
        db.add(ToolExecution(execution_key='one', run_id='r', user_id=1,
                             session_id='s', tool_name='save_memory', status='SUCCESS'))
        with pytest.raises(IntegrityError):
            db.commit()


def test_application_does_not_start_legacy_queue():
    import inspect
    from app import application as main
    assert 'get_tool_queue_worker' not in inspect.getsource(main.create_app)


def test_worker_events_arrive_before_run_finishes():
    import asyncio
    import threading
    from types import SimpleNamespace
    from unittest.mock import Mock, AsyncMock
    from app.services.chat import ChatService
    async def scenario():
        service = ChatService.__new__(ChatService)
        service.db = Mock()
        service.settings = SimpleNamespace()
        service.agent_harness = Mock()
        release = threading.Event()
        def run(user, request):
            service.agent_harness.event_sink({'type':'token', 'content':'实时'})
            assert release.wait(2)
            return SimpleNamespace(session=SimpleNamespace(public_id='s'), run_id='r',
                final_response='实时', citations=[], tool_plan=SimpleNamespace())
        service.agent_harness.run.side_effect = run
        service.agent_harness.dispatch_tools = AsyncMock()
        stream = service.stream_chat(SimpleNamespace(id=1), SimpleNamespace(sessionId='s'))
        await anext(stream)
        try:
            token = await asyncio.wait_for(anext(stream), timeout=.5)
            assert '实时' in token
        finally:
            release.set()
        rest = [event async for event in stream]
        assert not any('event: token' in event for event in rest)
    asyncio.run(scenario())


def test_session_lock_covers_different_runs(tmp_path):
    import threading
    import pytest
    from types import SimpleNamespace
    from app.agents.harness import SolaceAIAgentHarness
    harness = object.__new__(SolaceAIAgentHarness)
    harness.settings = SimpleNamespace(agent_checkpoint_path=str(tmp_path/'checkpoint.sqlite'))
    entered, release = threading.Event(), threading.Event()
    def run(user, request):
        entered.set()
        assert release.wait(2)
        return None
    harness._run = run
    user = SimpleNamespace(id=1)
    worker = threading.Thread(target=lambda: harness.run(user, SimpleNamespace(runId='a'*32, sessionId='s')))
    worker.start()
    assert entered.wait(1)
    try:
        with pytest.raises(RuntimeError, match='running'):
            harness.run(user, SimpleNamespace(runId='b'*32, sessionId='s'))
    finally:
        release.set(); worker.join()


def test_engineering_harness_disables_optional_model_calls(monkeypatch, tmp_path):
    from evaluation.harness import runner
    from app.core.config import Settings
    monkeypatch.setattr(runner.os, 'environ', dict(runner.os.environ))
    monkeypatch.setattr(runner, '__file__', str(tmp_path/'app/harness/runner.py'))
    keys = ['RERANKER_ENABLED', 'KNOWLEDGE_REWRITE_ENABLED', 'KNOWLEDGE_CONTEXTUAL_ENABLED']
    for key in keys:
        monkeypatch.setenv(key, 'true')
    runner.configure_environment()
    settings = Settings(_env_file=None)
    assert settings.ai_provider == 'mock'
    assert not settings.paid_api_enabled
    assert not settings.reranker_enabled
    assert not settings.knowledge_rewrite_enabled
    assert not settings.knowledge_contextual_enabled
