"""SolaceAI 外部工具弹性容灾、故障分类与断路熔断测试套件 (Resilience Strategy Unit Tests)"""

import time
from unittest.mock import Mock

import httpx
import pytest

from app.services.resilience import (
    CircuitBreaker,
    CircuitBreakerOpenException,
    FaultCategory,
    FaultClassifier,
    TaskBudget,
    execute_with_resilience,
)


def test_fault_classifier_deterministic_errors():
    """验证确定性错误（参数错误、类型错误、权限不足）分类为不可重试"""
    assert FaultClassifier.classify(ValueError("Invalid tool args"))[0] == FaultCategory.DETERMINISTIC_FATAL
    assert FaultClassifier.classify(TypeError("Unexpected type"))[0] == FaultCategory.DETERMINISTIC_FATAL
    assert FaultClassifier.classify(PermissionError("Unauthorized"))[0] == FaultCategory.DETERMINISTIC_FATAL
    assert FaultClassifier.classify(KeyError("missing_key"))[0] == FaultCategory.DETERMINISTIC_FATAL


def test_fault_classifier_http_and_transient_errors():
    """验证 HTTP 429、503、超时与连接中断分类为瞬时可恢复故障"""
    # 429 带 Retry-After
    request = httpx.Request("POST", "http://test")
    resp_429 = httpx.Response(429, headers={"Retry-After": "4"}, request=request)
    exc_429 = httpx.HTTPStatusError("Rate limited", request=request, response=resp_429)
    cat_429, reason_429, wait_429 = FaultClassifier.classify(exc_429)
    assert cat_429 == FaultCategory.UPSTREAM_OVERLOAD
    assert wait_429 == 4.0
    assert "429" in reason_429

    # 503 服务不可用
    resp_503 = httpx.Response(503, request=request)
    exc_503 = httpx.HTTPStatusError("Service unavailable", request=request, response=resp_503)
    cat_503, _, _ = FaultClassifier.classify(exc_503)
    assert cat_503 == FaultCategory.TRANSIENT_RETRYABLE

    # 400 客户端错误（应归为不可重试）
    resp_400 = httpx.Response(400, request=request)
    exc_400 = httpx.HTTPStatusError("Bad request", request=request, response=resp_400)
    assert FaultClassifier.classify(exc_400)[0] == FaultCategory.DETERMINISTIC_FATAL

    # 网络超时与断网
    assert FaultClassifier.classify(httpx.ReadTimeout("Read timed out"))[0] == FaultCategory.TRANSIENT_RETRYABLE
    assert FaultClassifier.classify(httpx.ConnectError("Connection refused"))[0] == FaultCategory.TRANSIENT_RETRYABLE


def test_circuit_breaker_transitions():
    """验证三态断路器状态机生命周期：CLOSED -> OPEN -> HALF_OPEN -> CLOSED"""
    cb = CircuitBreaker(failure_threshold=3, recovery_time=0.1)
    assert cb.state == "CLOSED"
    assert cb.can_execute() is True

    # 1. 两次失败，未达到阈值，依然 CLOSED
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "CLOSED"
    assert cb.can_execute() is True

    # 2. 第三次失败，达到阈值，触发熔断，状态变为 OPEN
    cb.record_failure()
    assert cb.state == "OPEN"
    assert cb.can_execute() is False

    # 3. 冷却窗口未到期前，持续拒绝放行
    assert cb.can_execute() is False

    # 4. 模拟时间流逝超过冷却窗口 0.1s
    time.sleep(0.12)
    # 状态应跃迁为 HALF_OPEN 允许单探针探测
    assert cb.can_execute() is True
    assert cb.state == "HALF_OPEN"

    # 5. 半开探针成功，恢复为 CLOSED
    cb.record_success()
    assert cb.state == "CLOSED"
    assert cb.failure_count == 0


def test_circuit_breaker_half_open_failure_re_opens():
    """验证半开状态下若探测失败立即再次熔断为 OPEN"""
    cb = CircuitBreaker(failure_threshold=2, recovery_time=0.05)
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "OPEN"

    time.sleep(0.06)
    assert cb.can_execute() is True
    assert cb.state == "HALF_OPEN"

    # 探测失败
    cb.record_failure()
    assert cb.state == "OPEN"
    assert cb.can_execute() is False


def test_execute_with_resilience_zero_retry_on_deterministic_error():
    """验证确定性错误（参数/权限）执行严格的 Zero-Retry 策略，立即快速失败"""
    mock_func = Mock(side_effect=ValueError("Invalid parameters schema"))
    cb = CircuitBreaker(failure_threshold=3)

    with pytest.raises(ValueError, match="Invalid parameters"):
        execute_with_resilience(mock_func, circuit_breaker=cb, max_retries=3)

    # 仅调用 1 次，严禁盲目重试
    assert mock_func.call_count == 1
    # 确定性客户端错误不视为服务端下游故障，不累加断路器失败
    assert cb.failure_count == 0
    assert cb.state == "CLOSED"


def test_execute_with_resilience_retry_and_succeed():
    """验证瞬时故障在有限次数内按退避重试并成功恢复"""
    sleep_calls = []
    attempts = [
        httpx.ConnectError("Connection drop"),
        {"status": "success", "data": "recovered"},
    ]

    def action():
        item = attempts.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    cb = CircuitBreaker(failure_threshold=3)
    result = execute_with_resilience(
        action,
        circuit_breaker=cb,
        max_retries=2,
        base_delay=0.5,
        sleep_func=lambda s: sleep_calls.append(s),
    )

    assert result == {"status": "success", "data": "recovered"}
    assert len(sleep_calls) == 1
    assert sleep_calls[0] >= 0.0
    assert cb.state == "CLOSED"


def test_execute_with_resilience_respects_retry_after():
    """验证当服务端返回 429 且附带 Retry-After 标头时严格遵守该时长"""
    sleep_calls = []
    request = httpx.Request("GET", "http://test")
    resp = httpx.Response(429, headers={"Retry-After": "3"}, request=request)
    attempts = [
        httpx.HTTPStatusError("Rate limited", request=request, response=resp),
        "ok",
    ]

    def action():
        item = attempts.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    result = execute_with_resilience(
        action,
        max_retries=2,
        max_delay=10.0,
        sleep_func=lambda s: sleep_calls.append(s),
    )

    assert result == "ok"
    assert len(sleep_calls) == 1
    assert sleep_calls[0] == 3.0


def test_execute_with_resilience_exhausts_and_trips_circuit_breaker():
    """验证瞬时故障持续失败直至耗尽重试次数后抛出并累加断路器计数"""
    cb = CircuitBreaker(failure_threshold=1)
    mock_func = Mock(side_effect=httpx.ReadTimeout("Server timed out"))

    with pytest.raises(httpx.ReadTimeout):
        execute_with_resilience(mock_func, circuit_breaker=cb, max_retries=1, sleep_func=lambda s: None)

    assert mock_func.call_count == 2  # 初次 + 1次重试
    assert cb.state == "OPEN"

    # 下一次调用立即被断路器阻断，抛出 CircuitBreakerOpenException，零冲击下游
    with pytest.raises(CircuitBreakerOpenException):
        execute_with_resilience(mock_func, circuit_breaker=cb, max_retries=1)


def test_execute_with_resilience_aborts_when_budget_expired():
    """验证当总任务时间预算耗尽时提前终止重试，杜绝长时间挂起"""
    budget = TaskBudget(deadline=time.monotonic() - 1.0)  # 已超时
    mock_func = Mock(side_effect=httpx.ConnectError("Connection drop"))

    with pytest.raises(httpx.ConnectError):
        execute_with_resilience(mock_func, budget=budget, max_retries=3)

    assert mock_func.call_count == 1  # 预算已过期，不发起后续重试


def test_graph_runtime_circuit_open_degrades_gracefully():
    """验证在 LangGraph 运行时中当工具发生断路熔断时，系统能优雅降级且自动收敛"""
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.core.config import Settings
    from app.services.skills import ProgressiveSkills

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    r.skills = ProgressiveSkills()
    r.memory_brief = ""
    r.history = []
    r.user_id = 1
    r.retrieved = []

    # 预先将 search_knowledge 工具的断路器置为 OPEN 状态
    breaker = r._get_tool_circuit_breaker("search_knowledge")
    breaker.state = "OPEN"
    breaker.last_state_change = time.monotonic()

    # 1. 无已有证据切片时：验证自动降级为“只读建议支持模式” (circuit_open_advisory) 并强行收敛
    state_no_evidence = {
        "input": "我很焦虑",
        "tool": "search_knowledge",
        "arguments": {"query": "焦虑"},
        "evidence": [],
        "observations": [],
        "searches": 0,
        "trace": [],
    }
    out_advisory = r._tools_impl(state_no_evidence)
    assert out_advisory["force_final"] is True
    assert out_advisory["searches"] == 1
    last_obs = out_advisory["observations"][-1]
    assert last_obs["status"] == "circuit_open_advisory"
    assert "只读建议" in last_obs["notice"]

    # 2. 存在已有证据切片时：验证自动降级为“复用当前切片” (circuit_open_cached)
    state_with_evidence = {
        "input": "我很焦虑",
        "tool": "search_knowledge",
        "arguments": {"query": "焦虑"},
        "evidence": [{"chunk_id": 42, "content": "深呼吸放松"}],
        "observations": [],
        "searches": 0,
        "trace": [],
    }
    out_cached = r._tools_impl(state_with_evidence)
    assert out_cached["force_final"] is True
    last_obs_cached = out_cached["observations"][-1]
    assert last_obs_cached["status"] == "circuit_open_cached"
    assert "复用" in last_obs_cached["notice"]


def test_graph_runtime_deterministic_error_marks_observation():
    """验证在 LangGraph 运行时中当工具发生确定性参数错误时，不盲目重试，标记为 deterministic"""
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.core.config import Settings
    from app.services.skills import ProgressiveSkills

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    r.skills = ProgressiveSkills()
    r.memory_brief = ""
    r.history = []
    r.user_id = 1
    r.retrieved = []

    # 模拟知识检索抛出 Schema 校验不通过错误
    mock_registry = Mock()
    mock_registry.call.side_effect = ValueError("Missing required query argument")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("app.services.agent_tools.agent_tool_registry", lambda runtime: mock_registry)
        state = {
            "input": "测试",
            "tool": "search_knowledge",
            "arguments": {},
            "evidence": [],
            "observations": [],
            "searches": 0,
            "trace": [],
        }
        out = r._tools_impl(state)
        assert out["force_final"] is False
        last_obs = out["observations"][-1]
        assert last_obs["error_type"] == "deterministic"
        assert "Missing required query" in last_obs["error"]
