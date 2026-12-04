"""Mail checks run without contacting a mail server."""
import smtplib
from unittest.mock import MagicMock, patch

from app.core.config import Settings


def config(**overrides):
    values = dict(_env_file=None, alert_email_delivery_mode='smtp', smtp_host='smtp.qq.com',
                  smtp_port=465, smtp_use_ssl=True, smtp_use_tls=False,
                  smtp_username='sender@qq.com', smtp_password='test-authorization-code',
                  alert_email_to='counselor@example.com')
    values.update(overrides)
    return Settings(**values)


def test_log_mode_never_reports_code_sent():
    from app.services.mailer import MailService
    result = MailService(config(alert_email_delivery_mode='log')).send_code('student@qq.com', '123456', 'register')
    assert result['status'] == 'LOG_ONLY'
    assert '123456' not in str(result)


def test_smtp_acceptance_and_sanitized_failure():
    from app.services.mailer import MailService
    server = MagicMock()
    server.send_message.return_value = {}
    with patch('app.services.mailer.smtplib.SMTP_SSL') as smtp:
        smtp.return_value.__enter__.return_value = server
        assert MailService(config()).send_code('student@qq.com', '123456', 'register')['status'] == 'SMTP_ACCEPTED'
        server.send_message.side_effect = smtplib.SMTPAuthenticationError(535, b'test-authorization-code')
        result = MailService(config()).send_code('student@qq.com', '123456', 'reset')
        assert result['status'] == 'FAILED'
        assert 'test-authorization-code' not in str(result)


def test_status_is_safe_and_checks_qq_ssl_and_credentials():
    from app.services.mailer import MailService
    status = MailService(config()).status()
    assert status['ready'] is True
    assert 'test-authorization-code' not in str(status)
    assert 'smtp_password' not in status
    invalid = MailService(config(smtp_password='', smtp_port=587)).status()
    assert invalid['ready'] is False
    assert 'SMTP_PASSWORD' in invalid['missing']
    assert invalid['issues']


def test_refused_recipient_is_not_accepted():
    from app.services.mailer import MailService
    with patch('app.services.mailer.smtplib.SMTP_SSL') as smtp:
        smtp.return_value.__enter__.return_value.send_message.return_value = {'student@qq.com': (550, b'refused')}
        assert MailService(config()).send_code('student@qq.com', '123456', 'register')['status'] == 'FAILED'


def test_alert_records_log_only_and_redacts_transport_errors():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    from app.models.entities import PsychologicalReport, AlertRecord
    from app.services.business_tools import ToolOrchestrationService
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        report = PsychologicalReport(user_id=1, session_id=1, content='private', intent='RISK', emotion='HIGH_RISK', emotion_score=4, risk_level='HIGH', summary='needs followup')
        db.add(report)
        db.commit()
        logged = ToolOrchestrationService(db, config(alert_email_delivery_mode='log')).notify(report)
        assert logged.status == 'LOG_ONLY'
        assert logged.channel == 'log'
        with patch('app.services.business_tools.ToolOrchestrationService._send_alert_email', side_effect=RuntimeError('test-authorization-code')):
            failed = ToolOrchestrationService(db, config()).notify(report)
        assert failed.status == 'FAILED'
        assert 'test-authorization-code' not in failed.message
        assert db.query(AlertRecord).count() == 2


def test_admin_mail_routes_protect_test_destination_and_retry_once():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from sqlalchemy.pool import StaticPool
    from app.core.database import Base, get_db
    from app.core.config import get_settings
    from app.core.security import require_admin
    from app.api.mail_routes import router
    from app.models.entities import PsychologicalReport, AlertRecord, UserAccount
    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        report = PsychologicalReport(user_id=1, session_id=1, content='private', intent='RISK', emotion='HIGH_RISK', emotion_score=4, risk_level='HIGH', summary='needs followup')
        db.add(report)
        db.commit()
        record = AlertRecord(report_id=report.id, channel='email', recipient='counselor@example.com', status='FAILED', message='failed')
        db.add(record)
        db.commit()
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_db] = lambda: db
        app.dependency_overrides[get_settings] = lambda: config()
        with TestClient(app) as client:
            assert client.get('/api/admin/mail/status').status_code == 401
            app.dependency_overrides[require_admin] = lambda: UserAccount(id=99, username='admin', roles_csv='ROLE_ADMIN')
            with patch('app.services.mailer.MailService.send', return_value={'status':'SMTP_ACCEPTED', 'message':'accepted'}) as send:
                assert client.post('/api/admin/mail/test', json={'recipient':'attacker@example.com'}).status_code == 422
                assert client.post('/api/admin/mail/test').status_code == 200
                assert send.call_args.args[0] == ['counselor@example.com']
            with patch('app.services.business_tools.ToolOrchestrationService._send_alert_email') as deliver:
                response = client.post(f'/api/admin/mail/alerts/{record.id}/retry')
                assert response.status_code == 200, response.text
                assert response.json()['status'] == 'SUCCESS'
                assert client.post(f'/api/admin/mail/alerts/{record.id}/retry').status_code == 409
                deliver.assert_called_once()


def test_login_code_email_explains_purpose_and_expiry():
    from app.services.mailer import MailService
    with patch.object(MailService, 'send', return_value={'status': 'SMTP_ACCEPTED'}) as send:
        MailService(config()).send_code('student@qq.com', '123456', 'login')
    assert '登录' in send.call_args.args[1]
    assert '5 分钟' in send.call_args.args[2]


def test_historical_log_success_does_not_suppress_smtp_delivery():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    from app.models.entities import PsychologicalReport, AlertRecord
    from app.services.business_tools import ToolOrchestrationService
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        report = PsychologicalReport(user_id=1, session_id=1, content='private', intent='RISK', emotion='HIGH_RISK', emotion_score=4, risk_level='HIGH', summary='needs followup')
        db.add(report)
        db.commit()
        db.add(AlertRecord(report_id=report.id, channel='email', recipient='log', status='SUCCESS', message='高风险预警已记录 deliveryMode=log'))
        db.commit()
        with patch('app.services.business_tools.ToolOrchestrationService._send_alert_email') as send:
            result = ToolOrchestrationService(db, config()).notify(report)
            assert result.recipient == 'counselor@example.com'
            send.assert_called_once()


def test_invalid_alert_destination_does_not_disable_valid_account_mail():
    from app.services.mailer import MailService
    mail = MailService(config(alert_email_to='not-an-address'))
    with patch('app.services.mailer.smtplib.SMTP_SSL') as smtp:
        smtp.return_value.__enter__.return_value.send_message.return_value = {}
        assert mail.send_code('student@qq.com', '123456', 'login')['status'] == 'SMTP_ACCEPTED'
    assert mail.status()['alertReady'] is False


def test_interrupted_retry_requires_expired_lease_and_explicit_recovery():
    import json
    import pytest
    from datetime import datetime, timedelta, timezone
    from fastapi import HTTPException
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    from app.models.entities import PsychologicalReport, AlertRecord, UserAccount
    from app.api.mail_routes import retry_alert, RetryMailRequest
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        report = PsychologicalReport(user_id=1, session_id=1, content='private', intent='RISK', emotion='HIGH_RISK', emotion_score=4, risk_level='HIGH', summary='needs followup')
        db.add(report)
        db.commit()
        record = AlertRecord(report_id=report.id, channel='email', recipient='counselor@example.com', status='FAILED', message='failed')
        db.add(record)
        db.commit()
        original_time = record.created_at
        actor = UserAccount(id=99, username='admin', roles_csv='ROLE_ADMIN')
        with patch('app.services.business_tools.ToolOrchestrationService.notify', side_effect=SystemExit('process stopped')):
            with pytest.raises(SystemExit):
                retry_alert(record.id, actor, db, config(), None)
        db.refresh(record)
        assert record.status == 'RUNNING'
        assert record.created_at == original_time
        with pytest.raises(HTTPException) as active:
            retry_alert(record.id, actor, db, config(), RetryMailRequest(recoverInterrupted=True))
        assert active.value.status_code == 409
        record.message = json.dumps({'mailRetryLease': (datetime.now(timezone.utc) - timedelta(seconds=1)).isoformat(), 'actor': 'admin'})
        db.commit()
        with pytest.raises(HTTPException) as unconfirmed:
            retry_alert(record.id, actor, db, config(), None)
        assert unconfirmed.value.status_code == 409
        with patch('app.services.business_tools.ToolOrchestrationService._send_alert_email') as deliver:
            result = retry_alert(record.id, actor, db, config(), RetryMailRequest(recoverInterrupted=True))
            assert result['status'] == 'SUCCESS'
            assert result['recoveredInterrupted'] is True
            deliver.assert_called_once()
        db.refresh(record)
        assert record.status == 'RETRIED'
        assert record.created_at == original_time
        assert '可能重复' in record.message


def test_smtp_augments_ca_trust_without_disabling_certificate_checks():
    import ssl
    import certifi
    from app.services.mailer import MailService
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    with patch('app.services.mailer.ssl.create_default_context', return_value=context), patch.object(ssl.SSLContext, 'load_verify_locations') as load_ca, patch('app.services.mailer.smtplib.SMTP_SSL') as smtp:
        smtp.return_value.__enter__.return_value.send_message.return_value = {}
        assert MailService(config()).send_code('student@qq.com', '123456', 'login')['status'] == 'SMTP_ACCEPTED'
        load_ca.assert_called_once_with(cafile=certifi.where())
        used_context = smtp.call_args.kwargs['context']
        assert used_context.check_hostname is True
        assert used_context.verify_mode == ssl.CERT_REQUIRED
