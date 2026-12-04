from unittest.mock import Mock

import httpx
import pytest

from app.agents.graph_runtime import GraphAgentRuntime
from app.core.config import Settings
from app.services.ai import AiClient
from app.services.skills import ProgressiveSkills


@pytest.mark.parametrize('emit_first, expected_calls', [(True, 1), (False, 2)])
def test_model_retry_stops_after_visible_output(emit_first, expected_calls, monkeypatch):
    runtime = object.__new__(GraphAgentRuntime)
    runtime.settings = Settings(_env_file=None, ai_provider='mock')
    runtime.skills = ProgressiveSkills()
    runtime.memory_brief = ''
    runtime.history = []
    runtime.user_id = 1
    runtime.client = AiClient(runtime.settings)
    events = []
    runtime.event_sink = events.append

    def fail(messages, tools, event_sink=None, **kwargs):
        if emit_first:
            event_sink({'type': 'token', 'content': '已经输出'})
        raise httpx.ReadTimeout('interrupted')

    runtime.client.decide = Mock(side_effect=fail)
    monkeypatch.setattr('app.services.resilience.random.uniform', lambda *_: 0)
    runtime._decision_impl({'input': '你好', 'high_risk': False, 'decisions': 0,
                            'searches': 0, 'observations': [], 'evidence': [], 'trace': []})
    assert runtime.client.decide.call_count == expected_calls
    assert sum(e.get('type') == 'token' for e in events) == (1 if emit_first else 0)
