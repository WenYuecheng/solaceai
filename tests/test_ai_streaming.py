"""
SolaceAI 大语言模型异步流式、结构化同步补全与高可用双活降级单元测试 (AI Streaming & Fallback Suite)。

测试覆盖范围：
1. 流式静默空包自愈：验证当上游大模型流式 SSE 连接已建立但未吐出任何实际字符就结束时，
   系统能够自动降级转为非流式同步重试，杜绝前端界面白屏与无响应；
2. 零首包安全回退原则 (Zero-Chunk Fallback)：验证当主模型在输出第一个 Token 之前抛出连接中断或
   5xx 异常时，系统能够安全切流至备用模型（如本地 Ollama），保证咨询会话连续可用；
3. 结构化 JSON 约束传递：验证同步调用在要求结构化评估输出时，正确向下游网关传递 `response_format`；
4. 动态模型画像路由绑定：验证回复生成阶段能够精准绑定 `ResponseAgent` 的专有主备模型画像。
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.core.config import Settings
from app.schemas.dtos import AiMessage
from app.services.ai import AiClient, FallbackAiClient
from app.services.ai import AgentModelProfile, AgentModelRoute
from app.services.chat import ChatService


class AiStreamingTests(unittest.IsolatedAsyncioTestCase):
    """
    异步流式传输生命周期、空流自动补偿与零首包主备双活降级单元测试。
    """

    async def test_openai_empty_stream_retries_with_non_stream_response(self) -> None:
        """
        验证当流式接口未产生任何有效 Token 就提前结束时，客户端自动回退至同客户端同步补全进行容灾补偿。
        """
        settings = Settings(
            _env_file=None,
            ai_provider="openai",
            openai_api_key="test-key",
            openai_model="test-model",
        )
        client = AiClient(settings)
        messages = [AiMessage(role="user", content="你好")]

        with patch.object(client, "_openai_stream", new=lambda _messages: _empty_stream()), patch.object(
            client,
            "_openai",
            return_value="补偿回答",
        ) as complete:
            chunks = [chunk async for chunk in client.stream(messages)]

        self.assertEqual(chunks, ["补偿回答"])
        complete.assert_called_once_with(messages, stream=False)

    async def test_fallback_stream_uses_secondary_client_when_primary_fails_before_output(self) -> None:
        """
        验证零首包容灾原则：当主模型流式在产出首个字符前抛出异常时，无缝切换至备用客户端流式输出。
        """
        primary = unittest.mock.Mock()
        primary.stream = lambda _messages: _failing_stream()
        fallback = unittest.mock.Mock()
        fallback.stream = lambda _messages: _text_stream("本地回退")
        client = FallbackAiClient(primary, fallback)

        chunks = [chunk async for chunk in client.stream([AiMessage(role="user", content="你好")])]

        self.assertEqual(chunks, ["本地回退"])


class AiCompletionTests(unittest.TestCase):
    """
    大语言模型同步调用参数透传、JSON 结构化输出约束及主备降级路由单元测试。
    """

    def test_openai_json_completion_sends_response_format(self) -> None:
        """
        验证当需要模型输出结构化 JSON 时，客户端能够向远程兼容网关正确下发 response_format 参数。
        """
        settings = Settings(
            _env_file=None,
            ai_provider="openai",
            openai_base_url="https://api.example/v1",
            openai_api_key="test-key",
            openai_model="test-model",
        )
        client = AiClient(settings)
        response = unittest.mock.Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"choices": [{"message": {"content": "{}"}}]}

        with patch("app.services.ai.guard_remote", return_value=None), patch("app.services.ai.httpx.post", return_value=response) as post:
            client.complete([AiMessage(role="user", content="评估")], response_format="json_object")

        self.assertEqual(post.call_args.kwargs["json"]["response_format"], {"type": "json_object"})

    def test_fallback_completion_uses_secondary_client(self) -> None:
        """
        验证主客户端在发生网络超时或 5xx 运行时异常时，能够完整保留请求参数并透明降级至备用客户端。
        """
        primary = unittest.mock.Mock()
        primary.complete.side_effect = RuntimeError("api unavailable")
        fallback = unittest.mock.Mock()
        fallback.complete.return_value = "本地结果"
        client = FallbackAiClient(primary, fallback)
        messages = [AiMessage(role="user", content="评估")]

        result = client.complete(messages, response_format="json_object")

        self.assertEqual(result, "本地结果")
        fallback.complete.assert_called_once_with(messages, response_format="json_object")

    def test_chat_service_uses_response_agent_route_for_final_generation(self) -> None:
        """
        验证业务编排服务在流式吐字阶段，精确装配属于 ResponseAgent 的独立主模型与本地回退模型画像。
        """
        settings = Settings(
            _env_file=None,
            ai_provider="ollama",
            ollama_model="global-local",
            openai_model="global-api",
        )
        service = ChatService.__new__(ChatService)
        service.settings = settings
        route = AgentModelRoute(AgentModelProfile("openai", "deepseek-v4-flash", 0.35, 512),
                                AgentModelProfile("ollama", "solaceai-local", 0.35, 512))

        client = service._response_client(SimpleNamespace(response_model_route=route))

        self.assertIsInstance(client, FallbackAiClient)
        self.assertEqual(client.primary.settings.ai_provider, "openai")
        self.assertEqual(client.primary.settings.openai_model, "deepseek-v4-flash")
        self.assertEqual(client.fallback.settings.ollama_model, "solaceai-local")


async def _empty_stream():
    """
    构造测试专用的合法但内容为空的异步生成器（用于模拟上游异常静默）。
    """
    if False:
        yield ""


async def _failing_stream():
    """
    构造在吐出首个 Token 之前即抛出异常的测试异步生成器（用于验证零首包降级机制）。
    """
    raise RuntimeError("api unavailable")
    yield ""


async def _text_stream(text):
    """
    构造测试专用的单块文本异步生成器（用于模拟备用客户端成功返回）。
    """
    yield text


if __name__ == "__main__":
    unittest.main()
