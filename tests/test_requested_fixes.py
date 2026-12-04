from app.services.memory import AgentMemoryStore
from app.services.answer_trace import project_step


def test_embedded_explicit_memory(tmp_path):
    store = AgentMemoryStore(str(tmp_path / 'memory.db'))
    assert store.remember_explicit(1, 's', '对了，请记住我喜欢简短回复')
    assert store.list(1)[0]['content'] == '我喜欢简短回复'
    assert store.remember_explicit(1, 's', '另外请记住我喜欢音乐')


def test_negated_memory_not_saved(tmp_path):
    store = AgentMemoryStore(str(tmp_path / 'memory.db'))
    assert store.remember_explicit(1, 's', '请不要记住：我的地址') is None


def test_trace_has_actual_bounded_results():
    step = project_step(dict(stage='selection', status='completed', intent='CONSULT'))
    assert '心理咨询' in step['result']
    step = project_step(dict(stage='risk', status='completed', risk='HIGH', emotion='HIGH_RISK'))
    assert '高风险' in step['result']


def test_session_case_reuse_escalation_and_report_list():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.models.entities import Base, UserAccount, ChatSession, PsychologicalReport
    from app.core.config import Settings
    from app.services.business_tools import ToolOrchestrationService
    from app.services.report import ReportService
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = UserAccount(username='student', display_name='Student', password_hash='x')
        db.add(user); db.flush()
        session = ChatSession(public_id='s', title='咨询', user_id=user.id)
        db.add(session); db.flush()
        def report(risk):
            value = PsychologicalReport(user_id=user.id, session_id=session.id, content='test', intent='CONSULT', emotion='DEPRESSED', emotion_score=3, risk_level=risk, summary='test')
            db.add(value); db.commit()
            return value
        service = ToolOrchestrationService(db, Settings(_env_file=None))
        first = service.create_case(report('MEDIUM'))
        next_report = report('HIGH')
        second = service.create_case(next_report)
        assert first.id == second.id
        assert second.risk_level == 'HIGH' and second.report_id == next_report.id
        assert len(ReportService(db).latest_reports()) == 1
