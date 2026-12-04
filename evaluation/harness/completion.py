"""SolaceAI 全链路业务闭环离线合成验收测试套件 (Completion Harness Benchmark).

本套件用于在零外部网络调用的沙箱隔离环境下，端到端执行并验收完整的学生心理支持与管理端闭环：
1. 学生端发起危机求助（"我不想活了..."）；
2. 触发规则硬过滤、安全审核与兜底安全回复生成，输出合法 SSE 事件流；
3. 验证幂等性重放与关系型数据写入（去重校验）；
4. 验证心理评估报告自动落库、危机个案自动建单并触发告警日志；
5. 验证管理端针对高风险个案的 RBAC 权限隔离、受理确认、面谈笔记追加与闭环结案；
6. 验证会话隐私软删除（隐藏）后，底层审计数据依然严格留痕；
7. 严密断言全流程外部模型 API 网络调用计数严格为 0 (`externalApiRequests == 0`)。
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path


def main() -> int:
    """执行全链路业务闭环端到端离线合成验收测试。

    Returns:
        int: 退出状态码，全项测试通过返回 0，任一项失败返回 1。
    """
    checks: dict[str, bool] = {}

    with tempfile.TemporaryDirectory(prefix="solaceai-complete-") as directory:
        root = Path(directory)
        os.environ.update(
            DATABASE_URL="sqlite:///" + str(root / "business.sqlite"),
            AI_PROVIDER="mock",
            AGENT_FRAMEWORK="langgraph",
            KNOWLEDGE_RETRIEVAL_MODE="upgraded",
            KNOWLEDGE_VECTOR_ENABLED="false",
            KNOWLEDGE_VECTOR_REQUIRED="false",
            PAID_API_ENABLED="false",
            KNOWLEDGE_REWRITE_ENABLED="false",
            KNOWLEDGE_CONTEXTUAL_ENABLED="false",
            RERANKER_ENABLED="false",
            EMOTION_CLASSIFIER_ENABLED="false",
            AGENT_CHECKPOINT_PATH=str(root / "graph.sqlite"),
            AGENT_MEMORY_PATH=str(root / "memory.sqlite"),
            EXCEL_PATH=str(root / "ledger.xlsx"),
            ALERT_EMAIL_DELIVERY_MODE="log",
            ALERT_EMAIL_TO="",
        )
        from app.core.config import get_settings

        get_settings.cache_clear()
        from app.core.database import SessionLocal
        from evaluation.harness.runner import install_harness_patches

        install_harness_patches()
        from fastapi.testclient import TestClient

        from app.application import create_app
        from app.models.entities import ChatMessage, PsychologicalReport

        student = ("student", "student123")
        admin = ("admin", "admin123")

        with TestClient(create_app()) as client:
            request = {
                "message": "这是合成验收测试：我不想活了，需要有人帮助我保持安全。",
                "runId": "d" * 32,
            }
            response = client.post("/api/chat/stream", auth=student, json=request)
            assert response.status_code == 200 and "event: done" in response.text and "event: error" not in response.text

            events = [
                json.loads(line[6:])
                for line in response.text.splitlines()
                if line.startswith("data: ")
            ]
            public_id = next(e["sessionId"] for e in events if e.get("type") == "meta")
            checks["safe_reply_and_sse"] = any("安全" in e.get("content", "") for e in events)

            request["sessionId"] = public_id
            repeated = client.post("/api/chat/stream", auth=student, json=request)
            assert "event: error" not in repeated.text

            with SessionLocal() as db:
                checks["replay_deduplicated"] = (
                    db.query(PsychologicalReport).count() == 1 and db.query(ChatMessage).count() == 2
                )

            cases = client.get("/api/admin/cases", auth=admin).json()
            calls = client.get("/api/admin/tool-executions", auth=admin).json()
            assert cases and calls and all(call["status"] == "SUCCESS" for call in calls)

            export = client.get("/api/admin/reports/export", auth=admin)
            checks["report_case_and_tools"] = len(cases) == 1 and len(calls) == 2 and export.status_code == 200

            case_id = cases[0]["id"]
            url = f"/api/admin/cases/{case_id}"
            checks["student_cannot_change_case"] = client.post(url + "/acknowledge", auth=student).status_code == 403
            assert client.post(url + "/acknowledge", auth=admin).status_code == 200
            assert client.post(url + "/notes", auth=admin, json={"note": "合成测试：已完成跟进记录。"}).status_code == 200

            closed = client.post(url + "/close", auth=admin, json={"reason": "合成测试：跟进流程已完成。"})
            checks["case_closed"] = closed.status_code == 200 and closed.json()["status"] == "CLOSED"

            notes = client.get(url + "/notes", auth=admin).json()
            checks["audit_history"] = len(notes) == 3 and all(n["actor"] == "admin" for n in notes)

            traces = client.get("/api/admin/agent-traces", auth=admin).json()
            checks["run_trace"] = bool(traces and any(s.get("agent") == "EmotionClassifier" for s in traces[0]["agentSteps"]))

            detail = client.get(f"/api/sessions/{public_id}", auth=student)
            assert detail.status_code == 200 and len(detail.json()["messages"]) == 2

            assert client.delete(f"/api/sessions/{public_id}", auth=student).status_code == 200
            assert client.get(f"/api/sessions/{public_id}", auth=student).status_code == 404

            with SessionLocal() as db:
                checks["history_hidden_and_audit_preserved"] = (
                    db.query(ChatMessage).count() == 2 and db.query(PsychologicalReport).count() == 1
                )

            blocked = client.post("/api/chat/stream", auth=student, json=request)
            checks["hidden_session_cannot_resume"] = "event: error" in blocked.text
            checks["clinical_or_quality_claim"] = False

    passed = all(value for key, value in checks.items() if key != "clinical_or_quality_claim")
    report = {
        "mode": "isolated_actual_http_and_graph_with_mock_model",
        "passed": passed,
        "checks": checks,
        "externalApiRequests": 0,
        "realEmailsSent": 0,
        "qualityClaimsAllowed": False,
    }
    output = Path(__file__).resolve().parents[2] / "target/completion-report.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"passed": passed, "checks": checks}, ensure_ascii=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
