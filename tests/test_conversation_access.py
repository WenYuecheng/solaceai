"""Persistent admission limits; real SQLite transactions shared by worker processes."""
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace

import pytest
from fastapi import HTTPException


def config(path):
    return SimpleNamespace(api_budget_path=str(path), runtime_profile='online', conversation_timeout_seconds=180)


def admit_process(args):
    from app.services.conversation_access import ConversationAccess
    path, stamp, release = args
    access = ConversationAccess(config(path))
    try:
        lease = access.acquire(42, timestamp=stamp)
        if release:
            lease.release()
        return True
    except HTTPException as exc:
        assert exc.status_code == 429
        return False


def test_minute_limit_survives_restart_and_is_rolling(tmp_path):
    from app.services.conversation_access import ConversationAccess
    path = tmp_path / 'budget.sqlite'
    for stamp in range(100, 106):
        ConversationAccess(config(path)).acquire(42, timestamp=stamp).release()
    with pytest.raises(HTTPException) as error:
        ConversationAccess(config(path)).acquire(42, timestamp=159)
    assert error.value.status_code == 429
    ConversationAccess(config(path)).acquire(42, timestamp=160).release()


def test_daily_limit_is_shared_and_uses_china_day(tmp_path):
    from app.services.conversation_access import ConversationAccess
    path = tmp_path / 'budget.sqlite'
    for index in range(30):
        ConversationAccess(config(path)).acquire(42, timestamp=1000 + index * 61).release()
    with pytest.raises(HTTPException):
        ConversationAccess(config(path)).acquire(42, timestamp=5000)
    # Unix epoch + 16h is the next Asia/Shanghai calendar day.
    ConversationAccess(config(path)).acquire(42, timestamp=57600).release()


def test_atomic_concurrency_across_processes_and_restart(tmp_path):
    path = str(tmp_path / 'budget.sqlite')
    with ProcessPoolExecutor(max_workers=4) as pool:
        admitted = list(pool.map(admit_process, [(path, 100, False)] * 10))
    assert sum(admitted) == 1
    assert not admit_process((path, 110, False))
    assert admit_process((path, 286, True))  # deadline plus cleanup allowance


def test_minute_counter_atomic_across_processes(tmp_path):
    path = str(tmp_path / 'budget.sqlite')
    # Each task retries only concurrency rejection so all successful admissions
    # still share the same rolling-minute quota across process connections.
    for _ in range(6):
        with ProcessPoolExecutor(max_workers=1) as pool:
            assert list(pool.map(admit_process, [(path, 100, True)])) == [True]
    assert not admit_process((path, 100, True))


def test_old_release_cannot_delete_replacement_lease(tmp_path):
    from app.services.conversation_access import ConversationAccess
    access = ConversationAccess(config(tmp_path / 'budget.sqlite'))
    old = access.acquire(42, timestamp=100)
    current = access.acquire(42, timestamp=286)
    old.release()
    with pytest.raises(HTTPException):
        access.acquire(42, timestamp=287)
    current.release()
    access.acquire(42, timestamp=287).release()


@pytest.fixture
def chat_api(tmp_path, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from app.api import routes
    from app.core.security import current_user
    from app.core.database import get_db
    from app.core.config import Settings
    settings = Settings(_env_file=None, runtime_profile='online', api_budget_path=str(tmp_path / 'budget.sqlite'))
    monkeypatch.setattr(routes, 'get_settings', lambda: settings)
    calls = []
    class FakeChat:
        def __init__(self, *args):
            pass
        async def stream_chat(self, user, request):
            calls.append(user.id)
            yield 'event: done\ndata: {}\n\n'
    monkeypatch.setattr(routes, 'ChatService', FakeChat)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[current_user] = lambda: SimpleNamespace(id=42, roles=['ROLE_USER'])
    app.dependency_overrides[get_db] = lambda: None
    return TestClient(app), app, calls, settings


def test_chat_route_limits_before_model_creation(chat_api):
    client, _, calls, _ = chat_api
    for _ in range(6):
        assert client.post('/api/chat/stream', json={'message': 'hello'}).status_code == 200
    assert client.post('/api/chat/stream', json={'message': 'hello'}).status_code == 429
    assert len(calls) == 6


def test_unauthenticated_request_never_acquires_quota(chat_api):
    from app.core.security import current_user
    from app.services.conversation_access import ConversationAccess
    client, app, calls, settings = chat_api
    def denied():
        raise HTTPException(401, '请先登录')
    app.dependency_overrides[current_user] = denied
    assert client.post('/api/chat/stream', json={'message': 'hello'}).status_code == 401
    assert calls == []
    lease = ConversationAccess(settings).acquire(42)
    lease.release()


def test_sse_disconnect_holds_lease_until_actual_worker_stops(tmp_path):
    import asyncio
    from app.services.conversation_access import ConversationAccess, protected_stream
    access = ConversationAccess(config(tmp_path / 'budget.sqlite'))
    lease = access.acquire(42)
    async def scenario():
        stop = asyncio.Event()
        class Service:
            async def stream_chat(self, user, request):
                self._worker_task = asyncio.create_task(stop.wait())
                yield 'first'
                await self._worker_task
        service = Service()
        stream = protected_stream(service, None, None, lease)
        assert await anext(stream) == 'first'
        await stream.aclose()
        with pytest.raises(HTTPException):
            access.acquire(42)
        stop.set()
        await service._worker_task
        await asyncio.sleep(0)
        access.acquire(42).release()
    asyncio.run(scenario())


def test_deadline_blocks_paid_calls_before_network(tmp_path, monkeypatch):
    import time
    from app.core.config import Settings
    from app.services.api_budget import guard_remote
    from app.services.conversation_access import ConversationAccess, _current_turn
    settings = Settings(_env_file=None, paid_api_enabled=True, api_budget_cny=1, api_budget_path=str(tmp_path / 'budget.sqlite'))
    lease = ConversationAccess(settings).acquire(42)
    lease.deadline = time.monotonic() - 1
    token = _current_turn.set(lease)
    try:
        with pytest.raises(TimeoutError):
            guard_remote(settings, 'chat', 'model', 'https://api.example', 1, 1)
    finally:
        _current_turn.reset(token)
        lease.release()


def test_model_stream_has_absolute_deadline_despite_trickled_tokens(tmp_path, monkeypatch):
    import asyncio
    import time
    from app.core.config import Settings
    from app.services.ai import AiClient
    from app.services.conversation_access import ConversationAccess, _current_turn
    settings = Settings(_env_file=None, api_budget_path=str(tmp_path / 'budget.sqlite'))
    lease = ConversationAccess(settings).acquire(42)
    lease.deadline = time.monotonic() + .05
    class Response:
        def raise_for_status(self):
            pass
        async def aiter_lines(self):
            for _ in range(60):
                await asyncio.sleep(.005)
                yield 'data: {"choices":[{"delta":{"content":"x"}}]}'
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
    class Client(Response):
        def __init__(self, **kwargs):
            pass
        def stream(self, *args, **kwargs):
            return Response()
    monkeypatch.setattr('app.services.ai.httpx.AsyncClient', Client)
    token = _current_turn.set(lease)
    try:
        with pytest.raises(TimeoutError):
            asyncio.run(AiClient(settings)._stream_decision({}, lambda event: None))
    finally:
        _current_turn.reset(token)
        lease.release()


def test_budget_storage_failure_never_reaches_model_http(tmp_path, monkeypatch):
    from app.core.config import Settings
    from app.schemas.dtos import AiMessage
    from app.services.ai import AiClient
    from app.services.api_budget import ApiBudget
    settings = Settings(_env_file=None, ai_provider='openai', paid_api_enabled=True,
                        api_budget_cny=1, api_budget_path=str(tmp_path / 'budget.sqlite'),
                        api_price_chat_input_cny_per_million=1, api_price_chat_output_cny_per_million=1)
    calls = []
    def failed(*args, **kwargs):
        raise OSError('ledger unavailable')
    monkeypatch.setattr(ApiBudget, 'reserve', failed)
    monkeypatch.setattr('app.services.ai.httpx.post', lambda *args, **kwargs: calls.append(True))
    with pytest.raises(OSError):
        AiClient(settings).complete([AiMessage(role='user', content='hello')])
    assert calls == []


def competing_admission(args):
    import time
    from app.services.conversation_access import ConversationAccess
    path, stamp = args
    access = ConversationAccess(config(path))
    for _ in range(500):
        try:
            access.acquire(42, timestamp=stamp).release()
            return True
        except HTTPException as exc:
            if '正在回复' not in exc.detail:
                return False
            time.sleep(.002)
    raise AssertionError('lease failed to release')


def test_rolling_minute_limit_with_simultaneous_process_contention(tmp_path):
    path = str(tmp_path / 'budget.sqlite')
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(competing_admission, [(path, 100)] * 20))
    assert sum(result) == 6


def test_daily_limit_atomic_with_simultaneous_process_contention(tmp_path):
    from app.services.conversation_access import ConversationAccess
    path = str(tmp_path / 'budget.sqlite')
    for index in range(29):
        ConversationAccess(config(path)).acquire(42, timestamp=1000 + index * 61).release()
    with ProcessPoolExecutor(max_workers=4) as pool:
        result = list(pool.map(competing_admission, [(path, 5000)] * 12))
    assert sum(result) == 1


@pytest.mark.parametrize("cancel_wrapper", [False, True])
def test_real_chat_disconnect_keeps_worker_ownership(tmp_path, monkeypatch, cancel_wrapper):
    import asyncio
    import threading
    from app.services.chat import ChatService
    from app.services.conversation_access import ConversationAccess, protected_stream
    from app.schemas.dtos import ChatRequest
    access = ConversationAccess(config(tmp_path / 'budget.sqlite'))
    lease = access.acquire(42)
    started, stop = threading.Event(), threading.Event()
    def worker(*args):
        started.set()
        assert stop.wait(3)
    async def scenario():
        service = object.__new__(ChatService)
        service._run_in_worker = worker
        user = SimpleNamespace(id=42)
        stream = protected_stream(service, user, ChatRequest(message='hello'), lease)
        await anext(stream)  # initial status, before actual worker
        pending = asyncio.create_task(anext(stream))
        await asyncio.to_thread(started.wait, 1)
        if cancel_wrapper:
            service._worker_task.cancel()
            await asyncio.sleep(0)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        with pytest.raises(HTTPException):
            access.acquire(42)
        stop.set()
        if not cancel_wrapper:
            await service._worker_task
        else:
            await asyncio.to_thread(service._worker_finished.wait, 1)
        await asyncio.sleep(.01)
        access.acquire(42).release()
    asyncio.run(scenario())


def test_sync_paid_post_has_absolute_deadline(tmp_path, monkeypatch):
    import asyncio
    import time
    from app.services.conversation_access import ConversationAccess, _current_turn, paid_post
    access = ConversationAccess(config(tmp_path / 'budget.sqlite'))
    lease = access.acquire(42)
    lease.deadline = time.monotonic() + .05
    class Client:
        def __init__(self, **kwargs):
            pass
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            pass
        async def post(self, *args, **kwargs):
            await asyncio.sleep(1)
            raise AssertionError('request exceeded deadline')
    monkeypatch.setattr('app.services.conversation_access.httpx.AsyncClient', Client)
    token = _current_turn.set(lease)
    try:
        with pytest.raises(TimeoutError):
            paid_post('https://api.example', json={})
    finally:
        _current_turn.reset(token)
        lease.release()


def test_langgraph_worker_nodes_inherit_turn_deadline(tmp_path):
    import time
    from langgraph.graph import StateGraph, START, END
    from app.services.conversation_access import ConversationAccess, _current_turn, check_turn
    lease = ConversationAccess(config(tmp_path / 'budget.sqlite')).acquire(42)
    lease.deadline = time.monotonic() - 1
    graph = StateGraph(dict)
    def node(state):
        check_turn()
        return state
    graph.add_node('paid', node)
    graph.add_edge(START, 'paid')
    graph.add_edge('paid', END)
    token = _current_turn.set(lease)
    try:
        with pytest.raises(TimeoutError):
            graph.compile().invoke({})
    finally:
        _current_turn.reset(token)
        lease.release()
