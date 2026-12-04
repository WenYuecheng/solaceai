"""
SolaceAI 对话流式服务升级单元测试 (Chat Service Stream & Security Unit Tests)

本测试模块验证 ChatService 流式响应与异常防御机制：
1. 审核输出复用与成本防御 (`test_graph_answer_not_generated_again`):
   - 验证 LangGraph 生成并通过前置 Review 审核的 `final_response`，在 SSE 流式推送阶段直接切片推流，绝不重复调用 `_response_client` 重新生成，防止二次计费与延迟。
   - 验证引用事件（event: citation）与文本切片事件正常推送。
2. 内部异常信息脱敏与通用安全报错 (`test_runtime_failure_is_public_error_without_exception_details`):
   - 验证当后台运行时抛出包含敏感系统信息的异常时，向前端 SSE 推送标准脱敏错误事件，绝不泄露内部堆栈或敏感异常文本。
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from app.services.chat import ChatService


class ChatUpgradeTests(unittest.IsolatedAsyncioTestCase):
    """
    SolaceAI 对话流式服务升级、SSE 协议封装及内容安全防御单元测试套件

    验证包含多模态流式输出、引用凭证解析、敏感信息屏蔽与安全兜底。
    """

    def service(self, final: str = '已经审核的回答') -> ChatService:
        """
        构造插桩的 ChatService 实例，注入模拟的 AgentHarness 返回对象

        Args:
            final (str): 预置的最终回复文本。

        Returns:
            ChatService: 具备插桩依赖的对话服务实例。
        """
        service = ChatService.__new__(ChatService)
        service.db = Mock()
        service.settings = SimpleNamespace()
        service.agent_harness = Mock()
        service.agent_harness.run.return_value = SimpleNamespace(
            session=SimpleNamespace(public_id='s1'),
            final_response=final,
            citations=[{'source': 'sleep.md', 'chunk_id': 1, 'preview': '作息建议'}],
            response_messages=[],
            risk_level='LOW',
            tool_plan=SimpleNamespace(),
        )
        service.agent_harness.dispatch_tools = AsyncMock()
        return service

    async def test_graph_answer_not_generated_again(self) -> None:
        """验证已审核图回答直接流式推送，不再额外调用大模型生成客户端"""
        service = self.service()
        with patch.object(service, '_response_client') as client:
            events = [item async for item in service.stream_chat(SimpleNamespace(id=1), SimpleNamespace())]
        client.assert_not_called()
        self.assertTrue(any('event: citation' in x for x in events))
        self.assertTrue(any('已经审核的回答' in x for x in events))

    async def test_runtime_failure_is_public_error_without_exception_details(self) -> None:
        """验证底层运行时异常对外输出脱敏错误，防止内部敏感信息外泄"""
        service = self.service()
        service.agent_harness.run.side_effect = RuntimeError('secret internal details')
        events = [item async for item in service.stream_chat(SimpleNamespace(id=1), SimpleNamespace())]
        self.assertTrue(any('event: error' in x for x in events))
        self.assertFalse(any('secret internal details' in x for x in events))
