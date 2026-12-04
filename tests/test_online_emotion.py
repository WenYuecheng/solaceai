"""
SolaceAI 在线情绪观测与辅助判定单元测试 (Online Emotion Observation & Audit Tests)

本测试模块验证在线情绪感知（observe_emotion）与图工作流的结合安全边界：
1. 观察标签合规与免临床诊断声明 (`test_observation_matches_training_labels_and_is_not_a_diagnosis`):
   - 验证情绪输出匹配微调标准标签，元数据中显式声明 `clinicalValidated=False`（非临床诊断结论），符合心理安全规范。
2. 异常捕获与显式不可用标记 (`test_failure_is_an_explicit_observation_not_a_normal_label`):
   - 验证当底层模型超时或异常时，结果返回 `status='unavailable'` 且标签为 None，绝不伪造或静默默认返回“正常”，确保审计真实。
3. Mock 模式网络隔离 (`test_mock_mode_never_calls_local_model`):
   - 验证 `ai_provider='mock'` 时，情绪观测模块绝对不发起本地或远端 HTTP POST 请求。
4. 本地分类驱动风险：高风险标签触发RISK与回复审核，恢复不重复分类或云端评估。
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import Base


class OnlineEmotionTests(unittest.TestCase):
    """
    在线情绪状态实时观测、非侵入式追踪与非临床诊断声明单元测试套件

    验证情绪标签对齐、大模型推理故障显式上报机制与图状态机情绪元数据集成。
    """

    def test_observation_matches_training_labels_and_is_not_a_diagnosis(self) -> None:
        """验证情绪观测标签匹配微调枚举，且元数据明确声明非临床诊断结论"""
        from apps.offline.emotion_classifier import observe_emotion
        client = SimpleNamespace(complete=lambda *args, **kwargs: '焦虑')
        result = observe_emotion(Settings(_env_file=None), '考试压力大', client)
        self.assertEqual(result['label'], '焦虑')
        self.assertEqual(result['status'], 'ok')
        self.assertFalse(result['clinicalValidated'])

    def test_failure_is_an_explicit_observation_not_a_normal_label(self) -> None:
        """验证模型推理失败时显式输出 unavailable 状态，绝不伪造正常标签"""
        from apps.offline.emotion_classifier import observe_emotion
        client = Mock()
        client.complete.side_effect = TimeoutError('local inference unavailable')
        result = observe_emotion(Settings(_env_file=None), '睡不好', client)
        self.assertEqual(result['status'], 'unavailable')
        self.assertIsNone(result['label'])

    def test_mock_mode_never_calls_local_model(self) -> None:
        """验证 Mock 模式下情绪感知不调用任何 HTTP 接口直接返回 offline 状态"""
        from apps.offline.emotion_classifier import observe_emotion
        with patch('apps.offline.emotion_classifier.httpx.post') as post:
            result = observe_emotion(Settings(_env_file=None, ai_provider='mock'), '睡不好')
        post.assert_not_called()
        self.assertEqual(result['status'], 'offline')

    def test_graph_local_high_risk_triggers_safety_and_reuses_checkpoint(self) -> None:
        """本地高风险标签驱动风险流程，恢复不重复分类或云端评估。"""
        from app.agents.graph_runtime import GraphAgentRuntime
        from app.core.enums import RiskLevel
        from app.services.assessment import heuristic

        engine = create_engine('sqlite://')
        Base.metadata.create_all(engine)
        emotion = Mock()
        emotion.complete.return_value = '高风险'
        main = SimpleNamespace(complete=lambda *args, **kwargs: '{"answer":"你好，我在听。"}')
        intent = SimpleNamespace(complete=lambda *args, **kwargs: 'CHAT')
        with tempfile.TemporaryDirectory() as directory, Session(engine) as db:
            settings = Settings(
                _env_file=None,
                ai_provider='mock',
                risk_assessment_source='local',
                knowledge_vector_enabled=False,
                agent_checkpoint_path=str(Path(directory) / 'checkpoint.sqlite'),
                agent_memory_path=str(Path(directory) / 'memory.sqlite'),
            )
            runtime = GraphAgentRuntime(db, settings, decision_client=main, intent_client=intent, emotion_client=emotion)
            with patch('app.agents.graph_runtime.PsychologicalAssessmentService.assess', return_value=heuristic('你好')) as cloud_assess:
                result = runtime.run(SimpleNamespace(id=1, display_name='测试'), SimpleNamespace(id=1, public_id='test', user_id=1), '你好', '你好', 'emotion-observed')
                self.assertEqual(result.risk_level, RiskLevel.HIGH)
                self.assertEqual(result.intent.value, 'RISK')
                self.assertTrue(any(s.action == 'review_reply' for s in result.steps))
                self.assertIn('high_risk_safety_plan', runtime.skills.loaded)
                self.assertTrue(any(s.agent == 'EmotionClassifier' and '高风险' in s.observation for s in result.steps))
                # Restore an old-format unfinished checkpoint containing the removed field.
                import sqlite3
                from langgraph.checkpoint.sqlite import SqliteSaver
                with sqlite3.connect(settings.agent_checkpoint_path) as connection:
                    saver = SqliteSaver(connection)
                    saved = saver.get_tuple({'configurable': {'thread_id': '1:test'}})
                    saved.checkpoint['channel_values']['assessment']['confidence'] = .99
                    saved.checkpoint['channel_values']['reviewed'] = False
                    saver.put(saved.config, saved.checkpoint, saved.metadata, saved.checkpoint['channel_versions'])
                restored = runtime.run(SimpleNamespace(id=1, display_name='测试'), SimpleNamespace(id=1, public_id='test', user_id=1), '你好', '你好', 'emotion-observed')
                self.assertEqual(restored.risk_level, RiskLevel.HIGH)
                self.assertFalse(hasattr(restored.assessment, 'confidence'))
                cloud_assess.assert_not_called()
            emotion.complete.assert_called_once()
