"""
SolaceAI 原生工具调用与意图解析测试套件 (Native Tools & Decision Protocol Tests)

本测试模块验证大模型原生函数调用（Native Function Calling）、JSON 包裹解析与确定性重放：
1. 畸形响应与纯文本回复解析 (`test_malformed_answer_envelope_is_not_shown_as_student_text`, `test_plain_student_reply_is_accepted_without_json`):
   - 验证当模型输出未转义双引号导致 JSON 畸形时拒绝将其作为普通文本暴露给学生，抛出 ValueError。
   - 验证模型直接回复常规非 JSON 纯文本时能被正常接收作为 answer 呈现。
2. 批量只读工具排队 (`test_native_batch_preserves_additional_read_only_calls`):
   - 验证模型单次返回多个 `tool_calls` 时，主工具被正确提取，后续只读工具被置入 `additional_tool_calls` 排队处理。
3. 文本中内联工具 JSON 的容错解析 (`test_tool_json_in_content_is_not_displayed_as_answer`):
   - 验证部分兼容模型在 content 文本中输出 `{"tool": ...}` 时，被正确识别为工具调度而非向用户展现的回答。
4. DeepSeek 专属关闭思考模式参数适配 (`test_explicit_deepseek_non_thinking_request`):
   - 验证指向 api.deepseek.com 时，按官方规范正确附加 `thinking: {type: 'disabled'}`。
5. 离线 Mock 观察闭环 (`test_offline_mock_observes_tool_results`):
   - 验证离线环境下的 Mock 客户端观察到检索结果后，能在最终回答中精准附带 `[chunk:id]` 引用标记。
6. 原生 Tools Schema 格式对齐 (`test_native_function_call_roundtrip`):
   - 验证生成的 tools 结构符合 OpenAI 标准，包含 function name、parameters 及 required 字段。
7. 幂等回合重放与审计防重写入 (`test_api_turn_replay_does_not_duplicate_report`):
   - 验证基于 AgentTurnReceipt 的回执缓存，在相同 run_id 重放时，不会重复生成心理评估报告或重复插入助手消息。
"""

from __future__ import annotations

import json
import unittest
from unittest.mock import Mock, patch

from app.core.config import Settings
from app.schemas.dtos import AiMessage
from app.services.ai import AiClient


class NativeToolsTests(unittest.TestCase):
    """
    大语言模型原生工具调用（Function Calling / Tools API）与决策协议单元测试套件

    验证模型决策协议解析、畸形 JSON 包裹异常拦截、纯文本平滑兼容与多工具排队。
    """

    def test_malformed_answer_envelope_is_not_shown_as_student_text(self) -> None:
        """验证畸形 JSON 包裹不会被错误降级为纯文本回显给学生，而是抛出 ValueError 拦截"""
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': '{"answer":"不用急着"变好"，可以先保持作息。"}'}}]}
        with patch('app.services.ai.guard_remote', return_value=None), patch('app.services.ai.httpx.post', return_value=response):
            with self.assertRaises(ValueError):
                AiClient(Settings(_env_file=None, ai_provider='openai')).decide([AiMessage(role='user', content='情绪低落')], {'recall_memory': {}})

    def test_plain_student_reply_is_accepted_without_json(self) -> None:
        """
        验证模型在无需调用工具时直接输出的非 JSON 纯文本回复能够被优雅识别并作为最终回答采纳。
        """
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': '听起来最近很消耗，可以先保持作息。'}}]}
        with patch('app.services.ai.guard_remote', return_value=None), patch('app.services.ai.httpx.post', return_value=response):
            result = AiClient(Settings(_env_file=None, ai_provider='openai')).decide([AiMessage(role='user', content='情绪低落')], {'recall_memory': {}})
        self.assertEqual(result['answer'], '听起来最近很消耗，可以先保持作息。')

    def test_native_batch_preserves_additional_read_only_calls(self) -> None:
        """验证批量返回的多个工具调用中首个被调度，其余只读调用安全挂起排队"""
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'tool_calls': [
            {'function': {'name': 'search_knowledge', 'arguments': '{"query":"考试"}'}},
            {'function': {'name': 'load_skill', 'arguments': '{"name":"academic_stress_planning"}'}},
        ]}}]}
        with patch('app.services.ai.guard_remote', return_value=None), patch('app.services.ai.httpx.post', return_value=response):
            result = AiClient(Settings(_env_file=None, ai_provider='openai')).decide(
                [AiMessage(role='user', content='查考试资料')],
                {'search_knowledge': {'query': 'string'}, 'load_skill': {'name': 'string'}},
            )
        self.assertEqual(result['tool'], 'search_knowledge')
        self.assertEqual(result['additional_tool_calls'][0]['tool'], 'load_skill')

    def test_tool_json_in_content_is_not_displayed_as_answer(self) -> None:
        """验证模型在普通文本字段中输出的工具 JSON 结构被准确拦截解析，不直接暴露给用户"""
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': '{"tool":"search_knowledge","arguments":{"query":"考试压力"}}'}}]}
        with patch('app.services.ai.guard_remote', return_value=None), patch('app.services.ai.httpx.post', return_value=response):
            result = AiClient(Settings(_env_file=None, ai_provider='openai')).decide([AiMessage(role='user', content='查资料')], {'search_knowledge': {'query': 'string'}})
        self.assertEqual(result, {'tool': 'search_knowledge', 'arguments': {'query': '考试压力'}})

    def test_explicit_deepseek_non_thinking_request(self) -> None:
        """验证调用 DeepSeek 官方接口时正确添加关闭思考的参数结构"""
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'content': '{"answer":"你好"}'}}]}
        settings = Settings(_env_file=None, ai_provider='openai', openai_base_url='https://api.deepseek.com', openai_thinking_enabled=False)
        with patch('app.services.ai.guard_remote', return_value=None), patch('app.services.ai.httpx.post', return_value=response) as post:
            AiClient(settings).decide([AiMessage(role='user', content='你好')], {'recall_memory': {}})
        self.assertEqual(post.call_args.kwargs['json']['thinking'], {'type': 'disabled'})

    def test_offline_mock_observes_tool_results(self) -> None:
        """验证离线 Mock 客户端根据工具调用返回的观察事实自动生成精准切片引用"""
        client = AiClient(Settings(_env_file=None, ai_provider='mock'))
        prompt = {'task': '我考试压力很大', 'observations': [], 'skill_catalog': [], 'high_risk': False}
        first = client.decide([AiMessage(role='user', content=json.dumps(prompt, ensure_ascii=False))], {'search_knowledge': {'query': 'string'}})
        self.assertEqual(first['tool'], 'search_knowledge')
        prompt['observations'] = [{'tool': 'search_knowledge', 'result': [{'chunk_id': 4, 'source': 'exam', 'excerpt': '把任务拆成小步'}]}]
        second = client.decide([AiMessage(role='user', content=json.dumps(prompt, ensure_ascii=False))], {'search_knowledge': {'query': 'string'}})
        self.assertIn('[chunk:4]', second['answer'])

    def test_native_function_call_roundtrip(self) -> None:
        """验证标准 OpenAI Tools 格式工具调用解析及必填参数校验"""
        response = Mock()
        response.json.return_value = {'choices': [{'message': {'tool_calls': [{'function': {'name': 'search_knowledge', 'arguments': '{"query":"睡眠"}'}}]}}]}
        client = AiClient(Settings(_env_file=None, ai_provider='openai'))
        with patch('app.services.ai.guard_remote', return_value=None), patch('app.services.ai.httpx.post', return_value=response) as post:
            result = client.decide([AiMessage(role='user', content='睡眠不好')], {'search_knowledge': {'query': 'string'}})
        self.assertEqual(result, {'tool': 'search_knowledge', 'arguments': {'query': '睡眠'}})
        self.assertEqual(post.call_args.kwargs['json']['tools'][0]['function']['parameters']['required'], ['query'])

    def test_api_turn_replay_does_not_duplicate_report(self) -> None:
        """验证同 run_id 的幂等重放不会导致评估报告或工具任务产生二次重复插入"""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.agents.harness import SolaceAIAgentHarness
        from app.agents.result import AgentRunResult
        from app.core.database import Base
        from app.core.enums import IntentType, RiskLevel
        from app.models.entities import AgentTurnReceipt, ChatMessage, ChatSession, PsychologicalReport, ToolJob, UserAccount
        from app.schemas.dtos import ChatRequest
        from app.services.ai import default_response_route
        from app.services.assessment import PsychologicalAssessmentService

        engine = create_engine('sqlite://')
        Base.metadata.create_all(engine)
        from tempfile import TemporaryDirectory
        directory = self.enterContext(TemporaryDirectory(prefix='native-tools-test-'))
        settings = Settings(_env_file=None, ai_provider='mock', redis_url='', tool_queue_enabled=False,
                            agent_checkpoint_path=f'{directory}/checkpoint.sqlite',
                            agent_memory_path=f'{directory}/memory.sqlite')
        with Session(engine) as db:
            user = UserAccount(username='x', display_name='x', password_hash='x')
            db.add(user)
            db.commit()
            assessment = PsychologicalAssessmentService(AiClient(settings)).assess('我不想活了')
            run = AgentRunResult(
                IntentType.RISK, RiskLevel.HIGH, assessment, [], [],
                default_response_route(settings), [], '',
                final_response='安全回复', run_id='a' * 32,
                collaboration_artifacts=[{'chunk_id': 1, 'source': 'sleep', 'content': '原文'}],
            )
            request = ChatRequest(message='我不想活了', runId='a' * 32)
            with patch('app.agents.harness.RedisShortTermMemoryStore'), patch('app.agents.harness.create_agent_runtime') as factory:
                factory.return_value.run.return_value = run
                harness = SolaceAIAgentHarness(db, settings)
                first = harness.run(user, request)
                with Session(engine, expire_on_commit=False) as other:
                    stale = other.get(AgentTurnReceipt, first.run_id)
                    self.assertFalse(stale.assistant_saved)
                    harness.save_assistant_message(user, first.session, first.final_response, run_id=first.run_id)
                    replay_harness = SolaceAIAgentHarness(other, settings)
                    replay_harness.save_assistant_message(
                        other.get(UserAccount, user.id),
                        other.get(ChatSession, first.session.id),
                        '安全回复',
                        run_id=first.run_id,
                    )
                request.sessionId = first.session.public_id
                second = harness.run(user, request)
                self.assertEqual(second.final_response, first.final_response)
                self.assertEqual(factory.return_value.run.call_count, 1)
                self.assertEqual(db.query(ChatMessage).filter(ChatMessage.role == 'ASSISTANT').count(), 1)
            self.assertEqual(db.query(PsychologicalReport).count(), 1)
            from app.models.entities import ToolExecution
            self.assertEqual(db.query(ToolExecution).filter_by(status='SUCCESS').count(), 2)
            self.assertEqual(db.query(ToolJob).count(), 0)
