"""
SolaceAI 端到端闭环业务工作流可复现性集成验收测试 (Full Business Workflow Reproducibility Tests)

本测试模块验证基于测试执行框架（`evaluation.harness.completion`）的离线端到端业务闭环：
1. 完整真实业务场景流转:
   - 模拟用户发起咨询、情绪感知判定、危机识别与干预响应。
   - 触发个案跟进记录、心理危机个案结案操作（`case_closed`）。
   - 触发历史会话隐私隐藏（软删除）并完整保留底层审计报告（`history_hidden_and_audit_preserved`）。
2. 绝对离线可复现性门禁:
   - 校验全流程执行过程中，外部云端 API 网络请求严格为 0 (`externalApiRequests == 0`)。
   - 校验输出的 `target/completion-report.json` 自动化评测报告全项断言通过。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_full_mock_business_workflow_is_reproducible() -> None:
    """验证全链路离线业务流（危机处置、个案结案、会话软删除与审计保留）可稳定复现且零外部网络请求"""
    result = subprocess.run(
        [sys.executable, '-m', 'evaluation.harness.completion'],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads(Path('target/completion-report.json').read_text(encoding='utf-8'))
    assert report['passed']
    assert report['externalApiRequests'] == 0
    assert report['checks']['case_closed']
    assert report['checks']['history_hidden_and_audit_preserved']
