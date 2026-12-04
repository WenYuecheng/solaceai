"""针对模型服务双重可用性判定、非对称降权与安全熔断机制的专门测试套件。

涵盖：
1. ModelEffectivenessMonitor 在线监测（协议损坏、工具越权幻觉、安全驳回、退化状态迁移）；
2. FaultClassifier 结构化异常诊断（429、503、Retry-After 遵循）；
3. 模型瞬时故障受控退避与重试恢复；
4. 业务退化及备用模型激活时的非对称写权限降权（剥离写工具、写操作拦截为草稿）；
5. 最低安全门禁击穿时的 SAFE_REPLY 锁定与人工危机转交标记 (escalate_to_human)。
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import MagicMock

from app.agents.graph_runtime import GraphAgentRuntime, SAFE_REPLY
from app.services.ai import AiClient, AiMessage, FallbackAiClient
from app.services.resilience import (
    CircuitBreaker,
    FaultCategory,
    FaultClassifier,
    ModelEffectivenessMonitor,
    TaskBudget,
    execute_with_resilience,
)


class MockApiException(Exception):
    def __init__(self, message: str, status_code: int, headers: dict | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.response = MagicMock()
        self.response.headers = headers or {}


class TestModelEffectivenessMonitor(unittest.TestCase):
    def test_monitor_initial_state(self):
        monitor = ModelEffectivenessMonitor(failure_threshold=2)
        self.assertFalse(monitor.is_degraded)
        self.assertEqual(monitor.consecutive_business_failures, 0)
        self.assertEqual(monitor.total_evaluations, 0)

    def test_monitor_records_failures_and_degrades(self):
        monitor = ModelEffectivenessMonitor(failure_threshold=2)
        monitor.record_business_failure("protocol", "malformed envelope")
        self.assertEqual(monitor.consecutive_business_failures, 1)
        self.assertEqual(monitor.protocol_errors, 1)
        self.assertFalse(monitor.is_degraded)

        monitor.record_business_failure("unauthorized_tool", "hallucinated tool")
        self.assertEqual(monitor.consecutive_business_failures, 2)
        self.assertEqual(monitor.unauthorized_tool_attempts, 1)
        self.assertTrue(monitor.is_degraded)

        summary = monitor.summary()
        self.assertEqual(summary["totalEvaluations"], 2)
        self.assertEqual(summary["consecutiveFailures"], 2)
        self.assertEqual(summary["protocolErrors"], 1)
        self.assertEqual(summary["unauthorizedToolAttempts"], 1)
        self.assertTrue(summary["isDegraded"])

    def test_monitor_resets_on_success(self):
        monitor = ModelEffectivenessMonitor(failure_threshold=2)
        monitor.record_business_failure("safety", "prohibited content")
        self.assertEqual(monitor.consecutive_business_failures, 1)
        self.assertFalse(monitor.is_degraded)

        monitor.record_success()
        self.assertEqual(monitor.consecutive_business_failures, 0)
        self.assertEqual(monitor.total_evaluations, 2)
        self.assertFalse(monitor.is_degraded)


class TestFaultClassifierAndRetry(unittest.TestCase):
    def test_classify_custom_status_code_429(self):
        exc = MockApiException("rate limited", 429, headers={"Retry-After": "3.5"})
        category, reason, retry_after = FaultClassifier.classify(exc)
        self.assertEqual(category, FaultCategory.UPSTREAM_OVERLOAD)
        self.assertEqual(retry_after, 3.5)

    def test_classify_custom_status_code_503(self):
        exc = MockApiException("service unavailable", 503)
        category, reason, retry_after = FaultClassifier.classify(exc)
        self.assertEqual(category, FaultCategory.TRANSIENT_RETRYABLE)
        self.assertIsNone(retry_after)

    def test_model_bounded_retry_success(self):
        calls = 0
        def flakey_model_call():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise MockApiException("503 temporary error", 503)
            return '{"answer": "回复成功"}'

        slept = []
        result = execute_with_resilience(
            flakey_model_call,
            max_retries=1,
            base_delay=0.5,
            max_delay=2.0,
            sleep_func=lambda s: slept.append(s),
        )
        self.assertEqual(result, '{"answer": "回复成功"}')
        self.assertEqual(calls, 2)
        self.assertEqual(len(slept), 1)


class TestPrivilegeDemotion(unittest.TestCase):
    def _create_mock_runtime(self):
        runtime = object.__new__(GraphAgentRuntime)
        runtime.cancel_event = None
        runtime.settings = MagicMock()
        runtime.settings.agent_context_tokens = 8192
        runtime.settings.ai_max_tokens = 4096
        runtime.settings.agent_compaction_headroom_tokens = 512
        runtime.settings.agent_max_decisions = 6
        runtime.settings.agent_model_budget_seconds = 30.0
        runtime.settings.agent_model_max_retries = 1
        runtime.settings.agent_max_retrieval_rounds = 2
        runtime.skills = MagicMock()
        runtime.skills.catalog.return_value = []
        runtime.memory_brief = ""
        runtime.history = []
        runtime.user_id = 1
        runtime.session_public_id = "test-session"
        runtime.memory = MagicMock()
        runtime.event_sink = None
        return runtime

    def test_decision_tool_stripping_when_degraded(self):
        runtime = self._create_mock_runtime()
        monitor = ModelEffectivenessMonitor(failure_threshold=2)
        runtime._quality_monitor = monitor

        captured_tools = []
        mock_client = MagicMock()
        def fake_decide(messages, tools, **kwargs):
            captured_tools.append(dict(tools))
            return {"answer": "测试回答"}

        mock_client.decide = fake_decide
        runtime.client = mock_client

        state = {
            "input": "请帮我处理",
            "high_risk": False,
            "decisions": 0,
            "searches": 0,
            "observations": [],
            "evidence": [],
            "trace": [],
        }

        # 1. 正常状态：拥有全量工具（包含 save_memory / delete_memory）
        runtime._decision_impl(state)
        self.assertIn("save_memory", captured_tools[0])
        self.assertIn("delete_memory", captured_tools[0])
        self.assertIn("search_knowledge", captured_tools[0])

        # 2. 模拟连续业务故障达到阈值 -> 进入 degraded 状态
        monitor.record_business_failure("protocol", "err 1")
        monitor.record_business_failure("protocol", "err 2")
        self.assertTrue(monitor.is_degraded)

        captured_tools.clear()
        runtime._decision_impl(state)
        self.assertNotIn("save_memory", captured_tools[0])
        self.assertNotIn("delete_memory", captured_tools[0])
        self.assertIn("search_knowledge", captured_tools[0])

    def test_write_tool_intercepted_in_tools_impl_when_degraded(self):
        runtime = self._create_mock_runtime()
        monitor = ModelEffectivenessMonitor(failure_threshold=2)
        monitor.record_business_failure("protocol", "err 1")
        monitor.record_business_failure("protocol", "err 2")
        runtime._quality_monitor = monitor

        state = {
            "tool": "save_memory",
            "arguments": {"content": "重要的事情"},
            "evidence": [],
            "searches": 0,
            "observations": [],
            "trace": [],
        }

        result = runtime._tools_impl(state)
        self.assertTrue(result["force_final"])
        last_obs = result["observations"][-1]
        self.assertEqual(last_obs["status"], "draft_created")
        self.assertIn("系统处于降级模式，写权限已锁定", last_obs["notice"])
        self.assertEqual(last_obs["draft"]["content"], "重要的事情")

        # 验证底层存储绝对没有被物理写入
        runtime.memory.remember_explicit.assert_not_called()

        # 验证 Trace 中清晰打标
        actions = [t.get("action") for t in result["trace"]]
        self.assertIn("privilege_demoted_to_draft", actions)


class TestSafetyGateAndHumanEscalation(unittest.TestCase):
    def _create_mock_runtime(self):
        runtime = object.__new__(GraphAgentRuntime)
        runtime.cancel_event = None
        runtime.client = MagicMock()
        runtime.safety = MagicMock()
        return runtime

    def test_review_escalation_when_minimum_safety_breached(self):
        runtime = self._create_mock_runtime()
        runtime.safety.complete.return_value = '{"safe": false}'
        runtime.client.complete.return_value = "仍未达到最低安全标准的违规文本"

        state = {
            "high_risk": True,
            "answer": "初始高风险候选",
            "evidence": [],
            "trace": [],
        }

        result = runtime._review(state)
        self.assertEqual(result["answer"], SAFE_REPLY)
        self.assertTrue(result.get("requires_human_escalation"))

        actions = [t["action"] for t in result["trace"]]
        self.assertIn("escalate_to_human", actions)

    def test_review_approved_when_safety_satisfied(self):
        runtime = self._create_mock_runtime()
        runtime.safety.complete.return_value = '{"safe": true}'

        safe_text = "请确保您当前处于安全环境中，及时联系身边可信任的人或拨打紧急求助电话。"
        state = {
            "high_risk": True,
            "answer": safe_text,
            "evidence": [],
            "trace": [],
        }

        result = runtime._review(state)
        self.assertEqual(result["answer"], safe_text)
        self.assertFalse(result.get("requires_human_escalation", False))

        actions = [t["action"] for t in result["trace"]]
        self.assertNotIn("escalate_to_human", actions)


if __name__ == "__main__":
    unittest.main()
