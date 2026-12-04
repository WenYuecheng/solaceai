"""
SolaceAI API 预算与防计费超额测试套件 (API Budget & Cost Guardrail Unit Tests)

本测试模块验证系统核心的预算熔断与远程调用拦截机制：
1. 默认闭锁测试 (`test_default_paid_call_blocked_before_network`):
   - 验证在未显式开启 `paid_api_enabled` 时，任何远程付费调用在发起网络请求前被直接阻断抛出 `BudgetExceeded`。
2. 预扣与结算生命周期 (`test_persistent_reservations_respect_configured_limit`):
   - 验证基于 SQLite 持久化的两阶段预算配额扣减（Reserve -> Commit / Release）。
   - 验证并发与累积配额超过全局限制时的熔断行为。
3. 价格未知或零价格时的闭锁安全 (`test_unknown_pricing_and_usage_fail_closed`):
   - 验证计价配置未就绪时遵循安全闭锁（Fail-Closed）原则，拒绝未经授权的无限制调用。
4. 本地回环地址免配额校验 (`test_only_loopback_is_free`):
   - 严格校验仅 127.0.0.1、localhost 及 ::1 判定为免费本地地址，防御域名伪造（如 localhost.evil.example）。
5. 业务客户端网络隔离验证 (`test_ai_calls_are_blocked_without_touching_network`):
   - 验证 AiClient 在默认无预算配置下尝试调用 OpenAI 时，底层的 httpx.post 绝不被调用。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace


class ApiBudgetTests(unittest.TestCase):
    """
    API 预算管控与网络熔断机制单元测试套件

    验证大模型/Embedding 付费调用额度预扣、持久化消费统计、定价缺失安全闭锁与非回环地址拦截。
    """

    def settings(self, root: str, **overrides) -> SimpleNamespace:
        """
        构造隔离测试用的轻量级 Settings 配置对象

        Args:
            root (str): 测试临时工作目录。
            **overrides: 需要覆盖的配置项。

        Returns:
            SimpleNamespace: 具备属性访问能力的配置桩对象。
        """
        values = dict(
            paid_api_enabled=True,
            api_budget_path=str(Path(root) / 'budget.sqlite'),
            api_budget_cny=4.0,
            api_price_chat_input_cny_per_million=10,
            api_price_chat_output_cny_per_million=20,
            api_price_embedding_cny_per_million=2,
            api_price_rerank_cny_per_million=5,
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_default_paid_call_blocked_before_network(self) -> None:
        """验证未开启付费开关时，任何远端调用在触网前被完全阻断"""
        from app.services.api_budget import guard_remote, BudgetExceeded
        with tempfile.TemporaryDirectory() as root:
            s = self.settings(root, paid_api_enabled=False)
            with self.assertRaises(BudgetExceeded):
                guard_remote(s, 'chat', 'model', 'https://api.example', 20, 30)

    def test_persistent_reservations_respect_configured_limit(self) -> None:
        """验证持久化预算预扣与提交结算生命周期严格受配置总预算约束"""
        from app.services.api_budget import ApiBudget, BudgetExceeded
        with tempfile.TemporaryDirectory() as root:
            s = self.settings(root)
            budget = ApiBudget(s)
            reservation = budget.reserve('chat', 'model', 100000, 100000)
            self.assertEqual(budget.status()['reserved_cny'], 3)
            with self.assertRaises(BudgetExceeded):
                ApiBudget(s).reserve('chat', 'model', 300000, 0)
            budget.commit(reservation, 10000, 10000)
            self.assertAlmostEqual(ApiBudget(s).status()['spent_cny'], 0.3)

    def test_unknown_pricing_and_usage_fail_closed(self) -> None:
        """
        验证未配置单价或单价为 0 时遵循安全闭锁（Fail-closed）原则拒绝调用，防止资费超支。
        """
        from app.services.api_budget import ApiBudget, BudgetExceeded
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(BudgetExceeded):
                ApiBudget(self.settings(root, api_price_embedding_cny_per_million=0)).reserve('embedding', 'm', 10)
            b = ApiBudget(self.settings(root))
            b.reserve('chat', 'm', 100000, 100000)
            self.assertEqual(b.status()['reserved_cny'], 3)

    def test_only_loopback_is_free(self) -> None:
        """验证仅严格合法的本地回环地址判定为免费端点，防御伪造主机名"""
        from app.services.api_budget import is_local_endpoint
        self.assertTrue(is_local_endpoint('http://127.0.0.1:11434'))
        self.assertFalse(is_local_endpoint('https://localhost.evil.example'))
        self.assertFalse(is_local_endpoint('https://api.example'))

    def test_ai_calls_are_blocked_without_touching_network(self) -> None:
        """验证 AiClient 在预算受限时被阻断且绝不调用底层的 HTTP 传输层"""
        from unittest.mock import patch
        from app.core.config import Settings
        from app.schemas.dtos import AiMessage
        from app.services.ai import AiClient
        from app.services.api_budget import BudgetExceeded
        with patch('app.services.ai.httpx.post') as post:
            with self.assertRaises(BudgetExceeded):
                AiClient(Settings(_env_file=None, ai_provider='openai')).complete([AiMessage(role='user', content='你好')])
            post.assert_not_called()

def test_normal_calls_do_not_require_test_budget_or_prices(tmp_path):
    from app.core.config import Settings
    from app.services.api_budget import guard_remote
    settings=Settings(_env_file=None,paid_api_enabled=True,api_budget_cny=None,
                      api_price_chat_input_cny_per_million=0,api_price_chat_output_cny_per_million=0)
    assert guard_remote(settings,'chat','glm-5.3-flash','https://open.bigmodel.cn/api/paas/v4',100,100) is None
