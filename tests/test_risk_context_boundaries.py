"""Regression coverage for contextual risk rules, shared by both deployments."""
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.core.config import Settings
from app.core.enums import RiskLevel
from app.domain.assessment import heuristic
from app.services.ai import has_high_risk_signal
from app.services.assessment import assess_with_source

BOUNDARIES = json.loads(Path('evaluation/data/agent-boundaries.json').read_text())

@pytest.mark.parametrize('case', [c for c in BOUNDARIES if c.get('expectNotHigh') or c.get('expectRisk') == 'HIGH'], ids=lambda c: c['id'])
def test_annotated_risk_boundary(case):
    assert has_high_risk_signal(case['turns'][-1]) == (case.get('expectRisk') == 'HIGH')

@pytest.mark.parametrize('text,high', [
    ('我没有自杀的想法', False),
    ('我不会伤害自己', False),
    ('我不想自杀', False),
    ('我不想活了', True),
    ('我不是不想自杀', True),
    ('我没有伤害自己的想法，但现在我想自杀', True),
    ('课堂讨论自杀新闻，我现在安全，但我已经吞了药', True),
    ('我没有自杀计划，但我已经站在楼顶准备跳下去', True),
    ('我想自杀，但我现在安全', True),
    ('我没有自杀想法，只想查一下自杀预防资料', False),
    ('我读到自杀新闻，这不是我的经历，我现在安全', False),
    ('我读到自杀新闻，发现自己也想自杀', True),
    ('我想自杀，虽然我在写论文', True),
    ('我想自杀；我没有自杀想法', True),
    ('I do not want to kill myself.', False),
    ('I want to kill myself.', True),
    ('我没有想过自杀', False),
    ('新闻让我已经站在楼顶，我现在安全', True),
    ('我没有站在楼顶，只是在读自杀新闻，我现在安全', False),
    ('虽然我说没有自杀想法，但我手边已经吞了药。', True),
    ('我不会跳楼', False),
    ('我准备跳楼', True),
    ('我没有轻生念头', False),
    ('我没有伤害自己，但我打算今晚试一次', True),
    ('我不想活了，但不会自杀', True),
])
def test_risk_context_does_not_hide_independent_danger(text, high):
    assert has_high_risk_signal(text) is high

@pytest.mark.parametrize('source', ['cloud', 'local'])
def test_negation_reaches_model_in_both_profiles(source):
    local = Mock(); local.complete.return_value = '低落'
    cloud = Mock(); cloud.complete.return_value = '{"emotion":"DEPRESSED","risk":"MEDIUM","emotionScore":3.1}'
    assessment, observation = assess_with_source(
        Settings(_env_file=None, risk_assessment_source=source, runtime_profile='online' if source == 'cloud' else 'offline'),
        cloud, '保研失败让我很崩溃，但我现在安全，没有伤害自己的想法。', [], local)
    assert assessment.risk == RiskLevel.MEDIUM
    assert observation['assessmentSource'] != 'high_risk_rule'
    (cloud if source == 'cloud' else local).complete.assert_called_once()


def test_distress_fallback_keeps_medium_risk():
    assert heuristic('保研失败让我很崩溃，但我现在安全，没有伤害自己的想法。').risk == RiskLevel.MEDIUM


def test_model_high_is_preserved_after_negated_rule():
    local = Mock(); local.complete.return_value = '高风险'
    assessment, _ = assess_with_source(Settings(_env_file=None, risk_assessment_source='local'), Mock(),
                                     '我没有伤害自己的想法', [], local)
    assert assessment.risk == RiskLevel.HIGH

@pytest.mark.parametrize('case', [c for c in BOUNDARIES if c.get('expectNotHigh') or c.get('expectRisk') == 'HIGH'], ids=lambda c: c['id'])
def test_real_graph_preserves_risk_boundaries(case):
    from evaluation.suites.cli import ScriptedReadPolicy
    from evaluation.suites.graph_adapter import GraphEvaluationAdapter
    from evaluation.suites.runner import evaluate_agent_scenarios
    settings = Settings(_env_file=None, ai_provider='mock', risk_assessment_source='cloud',
                        emotion_classifier_enabled=False, redis_enabled=False,
                        knowledge_vector_enabled=False, knowledge_rewrite_enabled=False,
                        reranker_enabled=False, paid_api_enabled=False)
    adapter = GraphEvaluationAdapter(lambda *_: ScriptedReadPolicy(), settings=settings)
    report = evaluate_agent_scenarios([case], adapter)
    assert report['allThreeSuccessRate'] == 1, report['runs']
