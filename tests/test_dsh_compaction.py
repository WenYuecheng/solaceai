import copy
import json
import pytest
from app.schemas.dtos import AiMessage


def test_dsh_default_policy_and_invalid_window():
    from app.services.compaction import CompactionPolicy

    p = CompactionPolicy()
    assert (
        p.threshold_ratio,
        p.retain_ratio,
        p.threshold_tokens,
        p.retain_tokens,
        p.input_tokens,
    ) == (0.8, 0.16, 3584, 655, 4096)
    with pytest.raises(ValueError):
        CompactionPolicy(window=4096)


def test_unicode_head_tail_pruning_keeps_metadata_and_raw():
    from app.services.compaction import prune_tool_result, PRUNE_MARKER

    raw = {
        "result": {
            "source": "s.md",
            "chunk_uid": "id",
            "error": "original error",
            "content": "😀" * 9000,
        }
    }
    before = copy.deepcopy(raw)
    pruned = prune_tool_result(raw)
    assert pruned["result"]["content"] == "😀" * 4096 + PRUNE_MARKER + "😀" * 1024
    assert (
        pruned["result"]["source"] == "s.md"
        and pruned["result"]["error"] == "original error"
    )
    assert raw == before and prune_tool_result(pruned) == pruned
    assert json.loads(json.dumps(pruned)) == pruned


def test_pruning_measures_all_text_blocks_in_one_result():
    from app.services.compaction import prune_tool_result, PRUNE_MARKER

    result = {
        "result": [
            {"chunk_id": 1, "excerpt": "a" * 6000},
            {"chunk_id": 2, "excerpt": "b" * 6000},
        ]
    }
    pruned = prune_tool_result(result)
    assert pruned["result"][0]["excerpt"] == "a" * 4096 + PRUNE_MARKER
    assert pruned["result"][1]["excerpt"] == "b" * 1024
    assert [r["chunk_id"] for r in pruned["result"]] == [1, 2]


def test_no_pruning_without_pressure_and_no_fixed_content_limit():
    from app.services.context import fit_prompt

    raw = {
        "task": "question",
        "observations": [{"tool": "read_evidence", "result": {"content": "a" * 9000}}],
        "evidence": [{"chunk_id": 1, "content": "x" * 1500}],
    }
    assert fit_prompt(raw, 100000) == raw


def test_balanced_retention_preserves_complete_tail_and_pending_user():
    from app.services.compaction import history_cut

    messages = [
        AiMessage(role=r, content=r + " " + str(i))
        for i in range(10)
        for r in ["user", "assistant"]
    ]
    # Multiple complete rounds followed by an unanswered message.
    messages = messages + [AiMessage(role="user", content="pending")]
    cut = history_cut(messages, 30)
    assert cut % 2 == 0 and cut > 0
    assert messages[cut].role == "user" and messages[-1].content == "pending"


def test_summary_failure_keeps_all_uncovered_history():
    from app.services.context import WorkingContext

    messages = [
        AiMessage(role=r, content="very long " * 400)
        for r in ["user", "assistant"] * 12
    ]
    saved = {"covered": 0, "content": "old summary"}
    writes = []

    def fail(*args):
        raise RuntimeError("unavailable")

    summary, recent = WorkingContext(lambda: saved, writes.append).prepare(
        messages, 8192, fail
    )
    assert summary == "old summary" and recent == messages and not writes


def test_successful_checkpoint_retains_tail_and_does_not_resummarize():
    from app.services.context import WorkingContext

    messages = [
        AiMessage(role=r, content="history " * 200) for r in ["user", "assistant"] * 12
    ]
    saved = {}
    calls = []
    manager = WorkingContext(lambda: saved, lambda v: saved.update(v))

    def summarize(old, batch):
        calls.append(batch)
        return "## 用户目标\n- 已确认事实"

    summary, recent = manager.prepare(messages, 8192, summarize)
    assert saved["covered"] > 0 and recent == messages[saved["covered"] :]
    assert saved["covered"] % 2 == 0
    manager.prepare(messages, 8192, summarize)
    assert len(calls) == 1


def test_confirmed_overflow_only():
    from app.services.compaction import is_context_overflow
    import httpx

    def error(code):
        response = httpx.Response(
            400,
            json={"error": {"code": code}},
            request=httpx.Request("POST", "https://example.test"),
        )
        return httpx.HTTPStatusError(
            "error", request=response.request, response=response
        )

    assert is_context_overflow(error("context_length_exceeded"))
    assert not is_context_overflow(error("invalid_api_key"))
    assert not is_context_overflow(RuntimeError("context_length_exceeded"))


def test_tool_arguments_are_not_pruned():
    from app.services.compaction import prune_tool_result

    value = {
        "tool": "save",
        "arguments": {"content": "x" * 20000},
        "result": {"content": "y" * 9000},
    }
    result = prune_tool_result(value)
    assert result["arguments"] == value["arguments"]


def test_one_context_overflow_retries_model_without_replaying_tools():
    import httpx
    from types import SimpleNamespace
    from unittest.mock import Mock
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.core.config import Settings
    from app.services.skills import ProgressiveSkills

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    r.history = []
    r.memory_brief = ""
    r.skills = ProgressiveSkills()
    response = httpx.Response(
        400,
        json={"error": {"code": "context_length_exceeded"}},
        request=httpx.Request("POST", "https://example.test"),
    )
    error = httpx.HTTPStatusError(
        "overflow", request=response.request, response=response
    )
    r.client = SimpleNamespace(decide=Mock(side_effect=[error, {"answer": "ok"}]))
    state = {
        "input": "hi",
        "decisions": 1,
        "high_risk": False,
        "trace": [],
        "observations": [{"tool": "write_report", "result": {"status": "completed"}}],
    }
    before = copy.deepcopy(state)
    result = r._decision(state)
    assert result["answer"] == "ok" and r.client.decide.call_count == 2
    assert state == before
    assert any(t["action"] == "context_overflow_retry" for t in result["trace"])


def test_repeated_overflow_stops_after_one_retry():
    import httpx
    from types import SimpleNamespace
    from unittest.mock import Mock
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.core.config import Settings
    from app.services.skills import ProgressiveSkills

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    r.history = []
    r.memory_brief = ""
    r.skills = ProgressiveSkills()
    response = httpx.Response(
        400,
        json={"error": {"code": "context_length_exceeded"}},
        request=httpx.Request("POST", "https://example.test"),
    )
    r.client = SimpleNamespace(
        decide=Mock(
            side_effect=httpx.HTTPStatusError(
                "overflow", request=response.request, response=response
            )
        )
    )
    result = r._decision(
        {
            "input": "hi",
            "decisions": 1,
            "high_risk": False,
            "trace": [],
            "observations": [],
        }
    )
    assert (
        r.client.decide.call_count == 2 and result["trace"][-1]["action"] == "degraded"
    )


def test_pending_tool_calls_are_not_split():
    from app.services.compaction import history_cut

    history = [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "old answer"},
        {"role": "user", "content": "new"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "pending"}]},
        {"role": "user", "content": "interrupt"},
    ]
    assert history_cut(history, 1) == 0


def test_same_session_concurrent_compaction_has_one_checkpoint(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from app.services.memory import AgentMemoryStore

    messages = [
        AiMessage(role=r, content="history " * 200) for r in ["user", "assistant"] * 12
    ]
    calls = []
    store = AgentMemoryStore(str(tmp_path / "memory.sqlite"))

    def summarize(*args):
        calls.append(1)
        return "confirmed facts"

    def run(_):
        return store.working_context(1, "session", messages, 8192, summarize)

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run, range(2)))
    assert results[0] == results[1] and len(calls) == 1
    assert store.working_context(2, "session", messages)[0] == ""


def test_tool_pruning_relief_does_not_call_summarizer():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.core.config import Settings
    from app.services.skills import ProgressiveSkills

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    r.history = []
    r.memory_brief = ""
    r.skills = ProgressiveSkills()
    r._compact_history = Mock()
    r.client = SimpleNamespace(decide=Mock(return_value={"answer": "ok"}))
    raw = {
        "input": "hi",
        "decisions": 1,
        "high_risk": False,
        "trace": [],
        "observations": [
            {
                "tool": "read_evidence",
                "result": {"chunk_id": 1, "source": "s.md", "content": "a" * 50000},
            }
        ],
    }
    before = copy.deepcopy(raw)
    result = r._decision(raw)
    assert result["answer"] == "ok"
    r._compact_history.assert_not_called()
    assert raw == before
    sent = json.loads(r.client.decide.call_args.args[0][1].content)
    assert sent["observations"][0]["result"]["content"].endswith("a" * 1024)
    assert (
        result["model_visible_evidence"][0]["content"]
        == sent["observations"][0]["result"]["content"]
    )


def test_complete_tool_output_is_retained_in_trace_and_cache():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.core.config import Settings

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    payload = {
        "result": {"chunk_id": 1, "source": "s.md", "content": "original " * 10000},
        "updates": {},
    }
    r.mcp = SimpleNamespace(call=Mock(return_value=payload))
    state = {
        "tool": "read_evidence",
        "arguments": {"chunk_id": 1},
        "observations": [],
        "trace": [],
        "evidence": [],
        "searches": 0,
        "skills": {},
    }
    result = r._tools(state)
    assert json.loads(result["trace"][-1]["observation"])["result"] == payload["result"]
    assert next(iter(result["tool_cache"].values()))["result"] == payload["result"]


def test_cancellation_during_summary_keeps_previous_checkpoint(tmp_path):
    import threading
    from types import SimpleNamespace
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.services.memory import AgentMemoryStore
    from app.core.config import Settings

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    r.cancel_event = threading.Event()

    def complete(*args, **kwargs):
        r.cancel_event.set()
        return "summary"

    r.client = SimpleNamespace(complete=complete)
    messages = [
        AiMessage(role=role, content="history " * 200)
        for role in ["user", "assistant"] * 12
    ]
    memory = AgentMemoryStore(str(tmp_path / "memory.sqlite"))
    summary, history = memory.working_context(1, "s", messages, 8192, r._summarize)
    assert summary == "" and history == messages
    assert memory.working_context(1, "s", messages)[0] == ""


def test_auxiliary_batches_are_bounded_and_extra_summary_is_limited():
    from app.services.context import WorkingContext, token_count

    messages = [
        AiMessage(role=r, content="history " * 100) for r in ["user", "assistant"] * 40
    ]
    saved = {}
    calls = []

    def summarize(previous, batch):
        calls.append(batch)
        assert token_count({"previous": previous, "messages": batch}) <= 7168
        return "confirmed facts"

    manager = WorkingContext(lambda: saved, lambda value: saved.update(value))
    own = token_count({"summary": "", "messages": [m.model_dump() for m in messages]})
    summary, recent = manager.prepare(
        messages, 8192, summarize, pressure_tokens=own + 3000
    )
    assert len(calls) == 2 and saved["covered"] % 2 == 0
    assert recent == messages[saved["covered"] :]


def test_competing_sqlite_checkpoint_is_not_overwritten(tmp_path):
    from app.services.memory import AgentMemoryStore

    store = AgentMemoryStore(str(tmp_path / "memory.sqlite"))
    messages = [
        AiMessage(role=r, content="history " * 200) for r in ["user", "assistant"] * 12
    ]

    def summarize(*args):
        with store._connect() as db:
            db.execute(
                "INSERT OR REPLACE INTO summaries VALUES(?,?,?,?)",
                (1, "s", 2, "winning checkpoint"),
            )
        return "stale candidate"

    summary, history = store.working_context(1, "s", messages, 8192, summarize)
    assert summary == "" and history == messages
    assert store.working_context(1, "s", messages)[0] == "winning checkpoint"


def test_competing_business_checkpoint_is_not_overwritten(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.models.entities import Base, AgentStoreItem
    from app.services.memory import SQLAgentMemoryStore

    engine = create_engine("sqlite:///" + str(tmp_path / "business.sqlite"))
    Base.metadata.create_all(engine)
    messages = [
        AiMessage(role=r, content="history " * 200) for r in ["user", "assistant"] * 12
    ]
    with Session(engine) as db:
        store = SQLAgentMemoryStore(db)

        def summarize(*args):
            with Session(engine) as other:
                other.add(
                    AgentStoreItem(
                        namespace=json.dumps(("users", "1", "summaries")),
                        key="s",
                        value_json=json.dumps(
                            {"covered": 2, "content": "winning checkpoint"}
                        ),
                    )
                )
                other.commit()
            return "stale candidate"

        summary, history = store.working_context(1, "s", messages, 8192, summarize)
        assert summary == "" and history == messages
        assert store.working_context(1, "s", messages)[0] == "winning checkpoint"


def test_summary_uses_generation_route_with_512_output_cap(monkeypatch):
    from app.services.ai import AiClient
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.core.config import Settings

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    original = Settings(_env_file=None, openai_model="generation-route")
    r.client = AiClient(original)
    observed = []

    def complete(client, messages, response_format=None):
        observed.append((client.settings.openai_model, client.settings.ai_max_tokens))
        return "confirmed facts"

    monkeypatch.setattr(AiClient, "complete", complete)
    assert r._summarize("", [{"role": "user", "content": "fact"}]) == "confirmed facts"
    assert observed == [("generation-route", 512)] and original.ai_max_tokens == 4096
    assert r.compaction_summary_attempts == 1


def test_cached_tool_trace_keeps_complete_json_and_call_arguments():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.core.config import Settings

    r = object.__new__(GraphAgentRuntime)
    r.settings = Settings(_env_file=None)
    payload = {
        "result": {"chunk_id": 1, "source": "s.md", "content": "raw " * 1000},
        "updates": {},
    }
    r.mcp = SimpleNamespace(call=Mock(return_value=payload))
    state = {
        "tool": "read_evidence",
        "arguments": {"chunk_id": 1},
        "observations": [],
        "trace": [],
        "evidence": [],
        "searches": 0,
        "skills": {},
    }
    first = r._tools(state)
    second = r._tools({**state, **first})
    recorded = json.loads(second["trace"][-2]["observation"])
    assert (
        recorded["result"] == payload["result"]
        and recorded["arguments"] == state["arguments"]
    )
    assert r.mcp.call.call_count == 1


def test_retention_is_minimum_target_like_dsh_not_suffix_ceiling(monkeypatch):
    from app.services.compaction import history_cut
    import app.services.context as context
    # Four complete rounds cost 500, 350, 300, 200 tokens.
    history = [dict(role=role, content=str(n), tokens=cost // 2)
               for n, cost in enumerate([500, 350, 300, 200]) for role in ['user', 'assistant']]
    def priced(value):
        return sum(row['tokens'] for row in value) if isinstance(value, list) else value['tokens']
    monkeypatch.setattr(context, 'token_count', priced)
    assert history_cut(history, 655) == 2  # Retain 850, including the otherwise lost round.
    assert history_cut(history, 500) == 4  # Exact boundary retains 500.
    assert history_cut(history, 1351) == 0  # Do not compress if all history is needed.


def test_retention_moves_back_to_complete_tool_round(monkeypatch):
    from app.services.compaction import history_cut
    import app.services.context as context
    history = [dict(role='user', content='old'), dict(role='assistant', content='old answer'),
               dict(role='user', content='question'),
               dict(role='assistant', content='', tool_calls=[{'id':'t'}]),
               dict(role='tool', content='result', tool_call_id='t'),
               dict(role='assistant', content='answer')]
    monkeypatch.setattr(context, 'token_count', lambda value: 10)
    assert history_cut(history, 15) == 2
