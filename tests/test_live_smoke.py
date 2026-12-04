"""
SolaceAI 在线冒烟评测安全参数防御测试 (Live Smoke Security & Budget Guardrail Tests)

本测试模块验证在线 API 冒烟测试入口（`live_smoke.py`）的命令行安全防护门禁：
1. 强制显式授权参数校验 (`test_live_smoke_requires_explicit_paid_opt_in`):
   - 验证在未传入 `--allow-paid` 显式确认参数时，命令直接抛出 SystemExit 退出，且绝不发起任何网络 POST 请求。
2. 费用熔断上限硬拦截 (`test_live_smoke_rejects_budget_above_ten_cents`):
   - 验证当传入的费用上限超出 0.1 元（例如设置为 5 元）时，安全规则直接判定非法并拒绝执行，杜绝误操作导致大额开销。
"""

from __future__ import annotations

from unittest.mock import patch

import pytest


def test_live_smoke_requires_explicit_paid_opt_in() -> None:
    """验证未显式声明 --allow-paid 时直接退出且绝不调用 HTTP 接口"""
    from evaluation.suites.live_smoke import main
    with patch('app.services.ai.httpx.post') as post, pytest.raises(SystemExit):
        main([])
    post.assert_not_called()


def test_live_smoke_rejects_budget_above_ten_cents() -> None:
    """验证单次冒烟预算上限超过一角钱（0.1 元）时被安全拦截"""
    from evaluation.suites.live_smoke import main
    with patch('app.services.ai.httpx.post') as post, pytest.raises(SystemExit):
        main(['--allow-paid', '--cap-cny', '5'])
    post.assert_not_called()
