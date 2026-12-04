from io import BytesIO
from datetime import datetime
import pytest
from openpyxl import load_workbook
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from app.core.database import Base
from app.models.entities import UserAccount, ChatSession, PsychologicalReport


def test_export_chinese_headers_filters_and_formula_safety():
    from app.services.report import export_reports
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = UserAccount(username='=danger', display_name='Student', password_hash='x')
        db.add(user); db.flush()
        session = ChatSession(public_id='s', title='t', user_id=user.id)
        db.add(session); db.flush()
        for risk in ['LOW', 'HIGH']:
            db.add(PsychologicalReport(user_id=user.id, session_id=session.id, content='x', intent='CONSULT', emotion='NORMAL', emotion_score=0, risk_level=risk, _legacy_confidence=.5, summary='=1+1', created_at=datetime(2026, 1, 2)))
        db.commit()
        workbook = load_workbook(BytesIO(export_reports(db, risk='HIGH')))
        rows = list(workbook.active.values)
        assert rows[0][0] == '报告编号'
        assert len(rows) == 2
        assert rows[1][1] == "'=danger"
        assert rows[1][-2] == "'=1+1"
        assert workbook.active.cell(2, 9).data_type == 's'
        assert len(list(load_workbook(BytesIO(export_reports(db, start=datetime(2027,1,1)))).active.values)) == 1


def test_feedback_and_evidence_reject_other_owner():
    from fastapi import HTTPException
    from app.services.conversations import save_feedback, evidence_detail
    from app.schemas.dtos import AnswerFeedbackRequest
    from app.models.entities import ChatMessage, ChatMessageRun, AgentTurnReceipt
    engine = create_engine('sqlite://'); Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = UserAccount(username='one', display_name='One', password_hash='x'); db.add(user); db.flush()
        session = ChatSession(public_id='s', title='t', user_id=user.id); db.add(session); db.flush()
        message = ChatMessage(user_id=user.id, session_id=session.id, role='ASSISTANT', content='answer'); db.add(message); db.flush()
        db.add(ChatMessageRun(message_id=message.id,user_id=user.id,run_id='run'))
        db.add(AgentTurnReceipt(run_id='run',user_id=user.id,session_id=session.id,input_hash='x',citations_json='[{"chunk_id": 99,"source":"old.md","preview":"old evidence"}]')); db.commit()
        request = AnswerFeedbackRequest(messageId=message.id,runId='run',helpful=True)
        assert save_feedback(db,user.id,request)['saved']
        assert save_feedback(db,user.id,request)['saved']
        with pytest.raises(HTTPException): save_feedback(db,user.id+1,request)
        assert evidence_detail(db,user.id,'run',99)['content'] == 'old evidence'
        with pytest.raises(HTTPException): evidence_detail(db,user.id+1,'run',99)
        with pytest.raises(HTTPException): evidence_detail(db,user.id,'run',100)


def test_export_http_admin_guard_and_validation():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.pool import StaticPool
    from app.api.routes import router
    from app.core.database import get_db
    from app.core.security import hash_password
    engine = create_engine('sqlite://',connect_args={'check_same_thread':False},poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add_all([UserAccount(username='admin',display_name='Admin',password_hash=hash_password('password'),roles_csv='ROLE_ADMIN'),UserAccount(username='student',display_name='Student',password_hash=hash_password('password'),roles_csv='ROLE_USER')]); db.commit()
    application = FastAPI(); application.include_router(router)
    def database():
        with Session(engine) as db: yield db
    application.dependency_overrides[get_db] = database
    client = TestClient(application)
    assert client.get('/api/admin/reports/export').status_code == 401
    assert client.get('/api/admin/reports/export',auth=('student','password')).status_code == 403
    response = client.get('/api/admin/reports/export',auth=('admin','password'))
    assert response.status_code == 200
    assert response.content.startswith(b'PK')
    assert client.get('/api/admin/reports/export?risk=INVALID',auth=('admin','password')).status_code == 422
    assert client.get('/api/admin/reports/export?start=2026-02-01&end=2026-01-01',auth=('admin','password')).status_code == 422
