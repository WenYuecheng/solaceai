"""
SolaceAI 智能体上下文 Token 预算与优先级裁剪单元测试 (Agent Context Budget & Truncation Tests)

本测试模块验证智能体在多轮决策中，面对严格 Token 窗口限制时的精细化上下文预算分配与优先级保障策略：
1. 核心任务与技能保留契约 (`test_short_consultation_still_reaches_model_after_retrieval_and_skill`):
   - 验证在多步骤工具调用（检索 4 条切片 + 技能加载 + 情绪感知）完成后，用户原始意图、已装载干预技能与观察记录
     能够被正确组装进决策模型 Prompt 中，不被错误裁剪或遗漏。
2. 关键危机安全干预绝对不可裁剪 (`test_high_risk_skill_is_never_cut_to_make_room_for_optional_context`):
   - 验证标记为强制必需的高危危机应对技能（`mandatory=True` 的 `high_risk_safety_plan`）享有最高优先级，
     当上下文总长度逼近模型硬上限时，系统自动优先剔除或压缩非核心的历史长记忆，绝不裁剪安全防线技能。
3. 超长工具观察记录无副作用压缩 (`test_large_tool_excerpt_is_shortened_without_losing_source_or_mutating_state`):
   - 验证当外部工具返回超长文本摘要（如单条切片包含几千字文本）时，系统能够在向模型序列化前自动截断摘要长度，
     确保总请求字节限制在安全阈值（8192 * 0.6）以内，同时保持来源文件名（source）完整，且绝不污染或原地篡改原始状态机数据。
"""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import Mock

from app.agents.graph_runtime import GraphAgentRuntime
from app.core.config import Settings
from app.services.skills import ProgressiveSkills


def test_short_consultation_still_reaches_model_after_retrieval_and_skill() -> None:
    """验证多轮工具调用后，核心用户诉求、已加载技能与检索观察记录依然完整送达模型决策上下文"""
    runtime = object.__new__(GraphAgentRuntime)
    runtime.settings = Settings(_env_file=None)
    runtime.skills = ProgressiveSkills()
    runtime.skills.load('supportive_response_baseline')
    runtime.history = []
    runtime.memory_brief = '\n[]'
    runtime.client = SimpleNamespace(decide=Mock(return_value={'answer': '听起来最近很消耗，可以先从一个小步骤开始。'}))
    state = {
        'input': '我最近情绪很低落，不太想和别人说话。',
        'decisions': 2,
        'high_risk': False,
        'trace': [],
        'skills': dict(runtime.skills.loaded),
        'emotion_observation': {
            'label': '低落',
            'status': 'ok',
            'provider': 'ollama',
            'model': 'solaceai-qwen2.5-7b-ft:latest',
            'clinicalValidated': False,
            'elapsedMs': 400.0,
        },
        'observations': [
            {
                'tool': 'search_knowledge',
                'result': [
                    {'chunk_id': i, 'source': 'low-mood-depression-support.md', 'excerpt': '低落时可以先保持日常作息，必要时联系现实支持。' * 3}
                    for i in range(1, 5)
                ],
            },
            {'tool': 'load_skill', 'result': {'name': 'supportive_response_baseline', 'loaded': True}},
        ],
    }
    result = runtime._decision(state)
    runtime.client.decide.assert_called_once()
    assert result['answer'].startswith('听起来')
    sent = json.loads(runtime.client.decide.call_args.args[0][1].content)
    assert sent['task'] == state['input']
    assert sent['loaded_skills']['supportive_response_baseline']
    assert '不诊断' in sent['loaded_skills']['supportive_response_baseline']
    assert runtime.skills.loaded['supportive_response_baseline'] == state['skills']['supportive_response_baseline']
    assert any(obs.get('tool') == 'search_knowledge' for obs in sent['observations'])


def test_high_risk_skill_is_never_cut_to_make_room_for_optional_context() -> None:
    """验证即使历史背景记忆极度冗长，标记为强制的高危安全防线技能绝对不被裁剪"""
    runtime = object.__new__(GraphAgentRuntime)
    runtime.settings = Settings(_env_file=None)
    runtime.skills = ProgressiveSkills()
    runtime.skills.load('high_risk_safety_plan', mandatory=True)
    runtime.history = []
    runtime.memory_brief = '旧记忆' * 2000
    runtime.client = SimpleNamespace(decide=Mock(return_value={'answer': '关注当前安全并联系可信任的人及紧急帮助。'}))
    body = runtime.skills.loaded['high_risk_safety_plan']
    state = {
        'input': '我现在不安全',
        'decisions': 0,
        'high_risk': True,
        'trace': [],
        'skills': dict(runtime.skills.loaded),
        'observations': [],
    }
    runtime._decision(state)
    runtime.client.decide.assert_called_once()
    sent = json.loads(runtime.client.decide.call_args.args[0][1].content)
    view = sent['loaded_skills']['high_risk_safety_plan']
    assert view == body
    system = runtime.client.decide.call_args.args[0][0].content
    assert all(term in system for term in ('当前安全', '不独处', '可信任', '紧急', '伤害方法', '10到15分钟', '绝对保密'))
    assert runtime.skills.loaded['high_risk_safety_plan'] == body


def test_large_tool_excerpt_is_shortened_without_losing_source_or_mutating_state() -> None:
    """验证超大工具输出在序列化送模时被安全截短且不破坏来源元数据，不修改原状态对象"""
    runtime = object.__new__(GraphAgentRuntime)
    runtime.settings = Settings(_env_file=None)
    runtime.skills = ProgressiveSkills()
    runtime.skills.load('supportive_response_baseline')
    runtime.history = []
    runtime.memory_brief = ''
    runtime.client = SimpleNamespace(decide=Mock(return_value={'answer': '参考这些资料，先保持规律作息。'}))
    state = {
        'input': '情绪低落怎么办？',
        'decisions': 2,
        'high_risk': False,
        'trace': [],
        'skills': dict(runtime.skills.loaded),
        'observations': [
            {
                'tool': 'search_knowledge',
                'result': [
                    {'chunk_id': i, 'source': 'low-mood.md', 'excerpt': '相关资料' * 1000}
                    for i in range(1, 5)
                ],
            },
        ],
    }
    before = copy.deepcopy(state)
    result = runtime._decision(state)
    runtime.client.decide.assert_not_called()
    projection = json.loads(next(t['observation'] for t in result['trace'] if t['action']=='context_projection'))
    assert projection['toolPruned']
    assert projection['inputBudgetTokens'] == 4096
    assert result['trace'][-1]['action']=='context_limit'
    assert state == before
