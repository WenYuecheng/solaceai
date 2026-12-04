import json
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from app.schemas.dtos import AiMessage


def test_context_selection_is_one_call_and_validates_catalog():
    from app.services.context import select_context

    client = SimpleNamespace(
        complete=Mock(
            return_value=json.dumps(
                {
                    "intent": "CONSULT",
                    "selected_skills": ["support", "unknown"],
                    "selected_memory_ids": [4, 99],
                }
            )
        )
    )
    result = select_context(
        client,
        "最近睡不好",
        [],
        [{"name": "support", "description": "情绪支持"}],
        [{"id": 4, "content": "喜欢简短建议"}] * 4,
    )
    assert result.intent.value == "CONSULT"
    assert result.selected_skills == ["support"]
    assert result.selected_memory_ids == [4]
    assert client.complete.call_count == 1
    assert client.complete.call_args.kwargs["response_format"] == "json_object"


def test_invalid_selector_returns_safe_context_without_keyword_router():
    from app.services.context import select_context

    result = select_context(
        SimpleNamespace(complete=lambda *a, **k: "bad json"), "写一个程序", [], [], []
    )
    assert result.intent.value == "CONSULT"
    assert result.selected_skills == []


def test_prompt_fits_tokens_without_changing_task_or_safety():
    from app.services.context import fit_prompt, token_count

    prompt = {
        "task": "我不安全",
        "loaded_skills": {"high_risk_safety_plan": "关注当前安全"},
        "skill_catalog": [],
        "memory": "旧记忆" * 5000,
        "history": [],
        "observations": [],
    }
    result = fit_prompt(prompt, 300)
    assert result["task"] == prompt["task"]
    assert result["loaded_skills"] == prompt["loaded_skills"]
    assert token_count(result) > 300  # Unsafe/uncompressible content is not silently dropped.
    assert prompt["memory"] == "旧记忆" * 5000


def test_summary_failure_never_advances_coverage_and_can_retry():
    from app.services.context import WorkingContext

    saved = {"covered": 0, "content": "已确认事实"}
    writes = []
    manager = WorkingContext(
        lambda: dict(saved), lambda value: (writes.append(value), saved.update(value))
    )
    messages = [AiMessage(role=r, content="之前的事实。" * 100) for r in ["user","assistant"]*6]

    def fail(previous, batch):
        raise RuntimeError("API unavailable")

    summary, recent = manager.prepare(messages, 8192, fail)
    assert summary == "已确认事实" and saved["covered"] == 0 and not writes
    assert recent == messages
    summary, recent = manager.prepare(
        messages, 8192, lambda previous, batch: "用户希望保持规律作息。"
    )
    assert saved["covered"] == 10 and summary == "用户希望保持规律作息。"
    assert len(writes) == 1
    manager.prepare(
        messages, 8192, lambda *args: pytest.fail("covered history summarized again")
    )


def test_many_memories_are_selected_by_model_not_lexical_matching():
    from app.services.context import select_memories

    memories = [{"id": i, "content": f"事实{i}"} for i in range(5)]
    assert [m["id"] for m in select_memories(memories, [3, 0, 99])] == [3, 0]
    assert select_memories(memories, []) == []
    assert select_memories(memories[:3], []) == memories[:3]


def test_graph_injects_selected_skill_and_owned_memory_before_decision(tmp_path):
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    from app.core.config import Settings
    from app.agents.graph_runtime import GraphAgentRuntime
    from app.services.memory import SQLAgentMemoryStore

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        memory = SQLAgentMemoryStore(db)
        ids = [memory.remember_explicit(1, "s", f"请记住：偏好{i}") for i in range(4)]
        foreign = memory.remember_explicit(2, "other", "请记住：别人的秘密")
        route = SimpleNamespace(
            complete=Mock(
                return_value=json.dumps(
                    {
                        "intent": "CONSULT",
                        "selected_skills": ["supportive_response_baseline"],
                        "selected_memory_ids": [ids[2], foreign],
                    }
                )
            )
        )
        main = SimpleNamespace(
            decide=Mock(return_value={"answer": "我在听，可以先从一个小步骤开始。"})
        )
        settings = Settings(
            _env_file=None,
            ai_provider="mock",
            knowledge_vector_enabled=False,
            emotion_classifier_enabled=False,
            agent_checkpoint_path=str(tmp_path / "graph.sqlite"),
            agent_memory_path=str(tmp_path / "memory.sqlite"),
        )
        runtime = GraphAgentRuntime(
            db, settings, decision_client=main, intent_client=route, memory_store=memory
        )
        result = runtime.run(
            SimpleNamespace(id=1, display_name="学生"),
            SimpleNamespace(id=1, public_id="s", user_id=1),
            "我最近情绪低落",
            "我最近情绪低落",
            "test-auto",
        )
        prompt = json.loads(main.decide.call_args.args[0][1].content)
        assert prompt["loaded_skills"]["supportive_response_baseline"]
        assert "偏好2" in prompt["memory"] and "别人的秘密" not in prompt["memory"]
        assert route.complete.call_count == 1
        assert not any(step.action == "load_skill" for step in result.steps)
        assert any(step.action == "context_selected" for step in result.steps)


def test_token_meter_works_without_network_on_cold_cache(tmp_path, monkeypatch):
    import requests
    from app.services.context import tokenizer, token_count

    tokenizer.cache_clear()
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(
        requests,
        "get",
        lambda *a, **k: pytest.fail("Vocabulary attempted network download"),
    )
    import tiktoken.registry

    cached = tiktoken.registry.ENCODINGS.pop("cl100k_base", None)
    try:
        assert token_count("中文内容与English") > 0
    finally:
        if cached is not None:
            tiktoken.registry.ENCODINGS["cl100k_base"] = cached
        tokenizer.cache_clear()


def test_composite_search_uses_same_retrieval_interface_and_configuration():
    from app.services.agent_tools import agent_tool_registry
    from app.services.retrieval import RetrievalResult

    knowledge = SimpleNamespace(
        retrieve_result=Mock(
            return_value=RetrievalResult([], [], {}, {}, {}, "none", [], 0)
        )
    )
    runtime = SimpleNamespace(
        knowledge=knowledge,
        retrieved=[],
        history=[AiMessage(role="user", content="我最近睡不好")],
        settings=SimpleNamespace(
            agent_max_retrieval_rounds=2, knowledge_rewrite_enabled=False, knowledge_top_k=6
        ),
        _active_tool_state={"evidence": [], "searches": 0},
    )
    agent_tool_registry(runtime).call("search_knowledge", {"query": "失眠以及考试压力"})
    request = knowledge.retrieve_result.call_args.args[0]
    assert request.history == ("我最近睡不好",)
    assert request.rewrite is False
    assert request.top_k == 6
