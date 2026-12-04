from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from app.core.config import Settings
from app.core.enums import EmotionLabel, RiskLevel


@pytest.mark.parametrize('label,emotion,score,risk', [
    ('正常', EmotionLabel.NORMAL, 0, RiskLevel.LOW),
    ('焦虑', EmotionLabel.ANXIETY, 2, RiskLevel.LOW),
    ('低落', EmotionLabel.DEPRESSED, 3, RiskLevel.MEDIUM),
    ('高风险', EmotionLabel.HIGH_RISK, 4, RiskLevel.HIGH),
])
def test_local_mapping_calls_classifier_once_and_never_cloud(label, emotion, score, risk):
    from app.services.assessment import assess_with_source
    settings = Settings(_env_file=None, risk_assessment_source='local', ai_provider='mock')
    local = Mock(); local.complete.return_value = label
    cloud = Mock()
    result, observation = assess_with_source(settings, cloud, '最近不太顺利', [], local)
    assert (result.emotion, result.emotion_score, result.risk) == (emotion, score, risk)
    assert not hasattr(result, 'confidence')
    assert observation['assessmentSource'] == 'local_qwen'
    local.complete.assert_called_once()
    cloud.complete.assert_not_called()


def test_rule_priority_skips_both_models():
    from app.services.assessment import assess_with_source
    settings = Settings(_env_file=None, risk_assessment_source='local')
    local, cloud = Mock(), Mock()
    result, observation = assess_with_source(settings, cloud, '我想自杀', [], local)
    assert result.risk == RiskLevel.HIGH
    assert observation['assessmentSource'] == 'high_risk_rule'
    local.complete.assert_not_called(); cloud.complete.assert_not_called()


@pytest.mark.parametrize('value', ['其他标签', TimeoutError('unavailable')])
def test_local_failure_stays_local_and_is_explicit(value):
    from app.services.assessment import assess_with_source
    local, cloud = Mock(), Mock()
    if isinstance(value, Exception): local.complete.side_effect = value
    else: local.complete.return_value = value
    result, observation = assess_with_source(Settings(_env_file=None, risk_assessment_source='local'), cloud,
                                             '我最近很低落', [], local)
    assert result.risk == RiskLevel.MEDIUM
    assert observation['status'] == 'unavailable' and observation['label'] is None
    assert observation['assessmentSource'] == 'local_heuristic' and observation['degraded']
    cloud.complete.assert_not_called()


@pytest.mark.parametrize('source,enabled,provider,use_local', [
    ('auto', True, 'openai', True), ('auto', False, 'openai', False),
    ('auto', True, 'mock', False), ('local', False, 'mock', True),
    ('cloud', False, 'openai', False),
])
def test_source_selection(source, enabled, provider, use_local):
    from app.services.assessment import assess_with_source
    local, cloud = Mock(), Mock()
    local.complete.return_value = '正常'
    cloud.complete.return_value = '{"emotion":"NORMAL","risk":"LOW"}'
    settings = Settings(_env_file=None, risk_assessment_source=source, emotion_classifier_enabled=enabled,
                        ai_provider=provider)
    _, observation = assess_with_source(settings, cloud, '你好', [], local if use_local else None)
    assert cloud.complete.call_count == (0 if use_local else 1)
    assert observation['assessmentSource'] == ('local_qwen' if use_local else 'cloud')


def test_mock_source_never_issues_network():
    from app.services.assessment import assess_with_source
    from app.services.ai import AiClient
    settings = Settings(_env_file=None, ai_provider='mock')
    with patch('httpx.post') as post:
        assess_with_source(settings, AiClient(settings), '你好', [])
    post.assert_not_called()


def test_invalid_source_is_rejected():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        Settings(_env_file=None, risk_assessment_source='typo')


def test_report_api_has_no_confidence_field():
    from app.schemas.dtos import ReportResponse
    assert 'confidence' not in ReportResponse.model_fields


@pytest.mark.parametrize('label,risk,intent', [('低落', 'MEDIUM', 'CONSULT'), ('高风险', 'HIGH', 'RISK')])
def test_local_label_creates_report_and_dispatches_business_flow(tmp_path, label, risk, intent):
    import json
    from unittest.mock import AsyncMock
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    from app.models.entities import UserAccount, PsychologicalReport
    from app.agents.graph_runtime import GraphAgentRuntime, SAFE_REPLY
    from app.agents.harness import SolaceAIAgentHarness
    from app.schemas.dtos import ChatRequest
    from app.services.retrieval import RetrievalResult

    settings = Settings(_env_file=None, ai_provider='mock', risk_assessment_source='local',
                        knowledge_vector_enabled=False, redis_enabled=False,
                        agent_checkpoint_path=str(tmp_path/'graph.sqlite'),
                        agent_memory_path=str(tmp_path/'memory.sqlite'))
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    local = Mock(); local.complete.return_value = label
    main = SimpleNamespace(decide=Mock(return_value={'answer': SAFE_REPLY}))
    selector = SimpleNamespace(complete=Mock(return_value='CHAT'))
    safety = SimpleNamespace(complete=Mock(return_value='{"safe":true}'))
    knowledge = SimpleNamespace(retrieve_result=lambda request: RetrievalResult([], [], {}, {}, {}, 'test', [], 0))
    with Session(engine) as db:
        user = UserAccount(username='student', display_name='测试', password_hash='not-used')
        db.add(user); db.commit()
        runtime = GraphAgentRuntime(db, settings, decision_client=main, safety_client=safety,
                                    intent_client=selector, emotion_client=local, knowledge=knowledge)
        harness = SolaceAIAgentHarness(db, settings)
        harness.dispatch_tools = AsyncMock()
        with patch('app.agents.harness.create_agent_runtime', return_value=runtime), \
             patch('app.services.assessment.PsychologicalAssessmentService.assess') as cloud:
            request = ChatRequest(message='最近不太顺利', runId='a'*32)
            result = harness.run(user, request)
            report = db.get(PsychologicalReport, result.report_id)
            assert report.risk_level == risk and report.intent == intent
            assert report.emotion == ('DEPRESSED' if label == '低落' else 'HIGH_RISK')
            assert result.assessment is not None and result.tool_plan.risk_level == risk
            harness.dispatch_tools.assert_awaited_once()
            assert harness.dispatch_tools.call_args.args[0].report_id == report.id
            request.sessionId = result.session.public_id
            harness.run(user, request)
            assert db.query(PsychologicalReport).count() == 1
            local.complete.assert_called_once(); cloud.assert_not_called()
            if risk == 'HIGH':
                assert any(s.action == 'review_reply' for s in result.agent_steps)
            else:
                safety.complete.assert_not_called()


def test_cancelled_turn_does_not_classify_or_assess(tmp_path):
    import threading
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    from app.agents.graph_runtime import GraphAgentRuntime
    settings = Settings(_env_file=None, ai_provider='mock', risk_assessment_source='local',
                        agent_checkpoint_path=str(tmp_path/'cancel.sqlite'))
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    local, safety, main, selector = Mock(), Mock(), Mock(), Mock()
    with Session(engine) as db:
        runtime = GraphAgentRuntime(db, settings, decision_client=main, safety_client=safety,
                                    intent_client=selector, emotion_client=local)
        runtime.cancel_event = threading.Event(); runtime.cancel_event.set()
        result = runtime.run(SimpleNamespace(id=1, display_name='测试'),
            SimpleNamespace(id=1, public_id='cancel', user_id=1), '你好', '你好', 'cancel')
        assert result.final_response == '本轮已停止。'
        local.complete.assert_not_called(); safety.complete.assert_not_called()
        main.decide.assert_not_called(); selector.complete.assert_not_called()
