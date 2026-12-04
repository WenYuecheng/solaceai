from datetime import timedelta

import pytest
from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, select, text
from sqlalchemy.orm import sessionmaker

from app.core.database import Base, get_db
from app.core.security import current_user, hash_password
from app.models.entities import UserAccount


@pytest.fixture
def auth(tmp_path, monkeypatch):
    from app.api.auth_routes import router
    from app.services.mailer import MailService
    sent = []
    def send(self, email, code, purpose):
        sent.append((email, code, purpose))
        return {'status': 'SMTP_ACCEPTED'}
    monkeypatch.setattr(MailService, 'send_code', send)
    engine = create_engine(f'sqlite:///{tmp_path}/auth.db', connect_args={'check_same_thread': False})
    Base.metadata.create_all(engine)
    factory = sessionmaker(engine)
    def database():
        with factory() as db:
            yield db
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db] = database
    @app.get('/api/profile')
    def profile(user=Depends(current_user)):
        return {'username': user.username, 'roles': user.roles}
    @app.post('/mutate')
    def mutate(user=Depends(current_user)):
        return {'ok': True}
    client = TestClient(app, headers={'X-Requested-With': 'SolaceAI'})
    return client, factory, sent



def email_access(client, sent, email='student@example.com'):
    assert client.post('/api/auth/code',json={'email':email}).status_code == 200
    return client.post('/api/auth/email-login',json={'email':email,'code':sent[-1][1]})


def test_verified_email_registers_student_and_creates_session(auth):
    client,factory,sent=auth
    response=email_access(client,sent)
    assert response.status_code==200
    assert response.json()['username'].startswith('student_')
    assert response.json()['roles']==[{'authority':'ROLE_USER'}]
    assert 'httponly' in response.headers['set-cookie'].lower()
    assert client.get('/api/profile').status_code==200
    with factory() as db:
        user=db.scalar(select(UserAccount))
        assert user.email=='student@example.com' and set(user.roles)=={'ROLE_USER'}
        assert user.password_hash and user.password_hash!=sent[-1][1]
        assert all(sent[-1][1] not in value for value in db.execute(text('SELECT code_hash FROM email_auth_codes')).scalars())
    assert client.post('/api/auth/logout').status_code==200
    assert client.get('/api/profile').status_code==401


def test_no_account_is_created_until_code_is_verified(auth):
    client,factory,sent=auth
    assert client.post('/api/auth/code',json={'email':'new@example.com'}).status_code==200
    with factory() as db:
        assert db.query(UserAccount).count()==0
    wrong='000000' if sent[-1][1]!='000000' else '111111'
    assert client.post('/api/auth/email-login',json={'email':'new@example.com','code':wrong}).status_code==401
    with factory() as db:
        assert db.query(UserAccount).count()==0


def test_existing_student_email_logs_into_same_account(auth):
    client,factory,sent=auth
    with factory() as db:
        db.add(UserAccount(username='legacy',email='student@example.com',display_name='Student',password_hash=hash_password('Passw0rd!long'),roles_csv='ROLE_USER'))
        db.commit()
    response=email_access(client,sent)
    assert response.status_code==200 and response.json()['username']=='legacy'
    with factory() as db:
        assert db.query(UserAccount).count()==1


def test_admin_email_cannot_use_student_login(auth):
    client,factory,sent=auth
    with factory() as db:
        db.add(UserAccount(username='admin',display_name='Admin',email='admin@example.com',password_hash=hash_password('adminpass'),roles_csv='ROLE_ADMIN,ROLE_USER'))
        db.commit()
    assert client.post('/api/auth/code',json={'email':'admin@example.com'}).status_code==200
    assert not sent
    assert client.post('/api/auth/email-login',json={'email':'admin@example.com','code':'123456'}).status_code==401
    assert client.post('/api/auth/login',json={'username':'admin','password':'adminpass'}).status_code==200


@pytest.mark.parametrize('extra',[{'roles':['ROLE_ADMIN']},{'username':'chosen'},{'password':'SecretPassword123'}])
def test_email_login_rejects_account_or_privilege_injection(auth,extra):
    client,_,_=auth
    response=client.post('/api/auth/email-login',json={'email':'safe@example.com','code':'987654',**extra})
    assert response.status_code==422
    assert 'SecretPassword123' not in response.text and '987654' not in response.text


def test_separate_registration_endpoint_and_purpose_are_removed(auth):
    client,_,_=auth
    assert client.post('/api/auth/register',json={}).status_code==404
    assert client.post('/api/auth/code',json={'email':'a@example.com','purpose':'register'}).status_code==422


def test_code_cooldown_expiry_and_attempt_limit(auth):
    from app.models.auth import EmailAuthCode
    from app.models.entities import now
    client,factory,sent=auth
    body={'email':'a@example.com','purpose':'login'}
    assert client.post('/api/auth/code',json=body).status_code==200
    assert client.post('/api/auth/code',json=body).status_code==429
    code=sent[-1][1]
    wrong='000000' if code!='000000' else '111111'
    payload={'email':body['email'],'code':wrong}
    for _ in range(5):assert client.post('/api/auth/email-login',json=payload).status_code==401
    payload['code']=code
    assert client.post('/api/auth/email-login',json=payload).status_code==401
    with factory() as db:
        challenge=db.scalar(select(EmailAuthCode));challenge.attempts=0
        challenge.expires_at=now()-timedelta(seconds=1);db.commit()
    assert client.post('/api/auth/email-login',json=payload).status_code==401


def test_successful_code_cannot_be_replayed(auth):
    client,_,sent=auth
    assert email_access(client,sent).status_code==200
    assert client.post('/api/auth/email-login',json={'email':'student@example.com','code':sent[-1][1]}).status_code==401


def test_resend_replaces_code_after_cooldown(auth):
    from app.models.auth import EmailAuthCode
    from app.models.entities import now
    client,factory,sent=auth
    body={'email':'rotate@example.com'}
    assert client.post('/api/auth/code',json=body).status_code==200
    old=sent[-1][1]
    with factory() as db:
        db.scalar(select(EmailAuthCode)).sent_at=now()-timedelta(seconds=61);db.commit()
    assert client.post('/api/auth/code',json=body).status_code==200
    if old!=sent[-1][1]:
        assert client.post('/api/auth/email-login',json={**body,'code':old}).status_code==401
    assert client.post('/api/auth/email-login',json={**body,'code':sent[-1][1]}).status_code==200


def test_code_is_bound_to_requested_email(auth):
    client,_,sent=auth
    assert client.post('/api/auth/code',json={'email':'owner@example.com'}).status_code==200
    assert client.post('/api/auth/email-login',json={'email':'other@example.com','code':sent[-1][1]}).status_code==401


def test_delivery_failure_never_reports_code_sent(auth,monkeypatch):
    from app.services.mailer import MailService
    from app.models.auth import EmailAuthCode
    client,factory,_=auth
    monkeypatch.setattr(MailService,'send_code',lambda *args:{'status':'FAILED'})
    response=client.post('/api/auth/code',json={'email':'x@example.com'})
    assert response.status_code==503 and 'code' not in response.json()
    with factory() as db:assert db.scalar(select(EmailAuthCode)).consumed


def test_password_login_throttle_and_basic_compatibility(auth):
    client,factory,_=auth
    with factory() as db:
        db.add(UserAccount(username='legacy',display_name='Student',password_hash=hash_password('Passw0rd!long'),roles_csv='ROLE_USER'));db.commit()
    for _ in range(31):assert client.get('/api/profile',auth=('legacy','Passw0rd!long')).status_code==200
    for _ in range(10):assert client.post('/api/auth/login',json={'username':'missing','password':'wrong'}).status_code==401
    assert client.post('/api/auth/login',json={'username':'missing','password':'wrong'}).status_code==429


def test_cookie_csrf_and_session_expiry(auth):
    from app.models.auth import AuthSession
    from app.models.entities import now
    client,factory,sent=auth
    assert email_access(client,sent).status_code==200
    assert finish_setup(client).status_code == 200
    assert client.post('/mutate',headers={'Origin':'https://evil.example'}).status_code==403
    assert client.post('/mutate').status_code==200
    client.headers.pop('X-Requested-With')
    assert client.post('/mutate').status_code==403
    cookie=client.cookies['solace_session']
    with factory() as db:
        session=db.scalar(select(AuthSession));assert session.token_hash!=cookie
        session.expires_at=now()-timedelta(seconds=1);db.commit()
    assert client.get('/api/profile').status_code==401


def test_cookie_is_secure_on_https(auth):
    client,_,sent=auth
    with TestClient(client.app,base_url='https://testserver',headers={'X-Requested-With':'SolaceAI'}) as secure:
        response=email_access(secure,sent)
        assert response.status_code==200
        assert '; Secure' in response.headers['set-cookie'] and 'Max-Age=28800' in response.headers['set-cookie']


def test_concurrent_code_use_creates_only_one_account(auth):
    from concurrent.futures import ThreadPoolExecutor
    client,factory,sent=auth
    assert client.post('/api/auth/code',json={'email':'race@example.com'}).status_code==200
    payload={'email':'race@example.com','code':sent[-1][1]}
    def submit(_):
        with TestClient(client.app,headers={'X-Requested-With':'SolaceAI'}) as other:
            return other.post('/api/auth/email-login',json=payload).status_code
    with ThreadPoolExecutor(max_workers=2) as pool:statuses=list(pool.map(submit,range(2)))
    assert sorted(statuses)==[200,401]
    with factory() as db:assert db.query(UserAccount).count()==1


def test_ip_limit_cannot_be_bypassed_with_different_emails(auth):
    client,_,sent=auth
    for index in range(30):
        assert client.post('/api/auth/code',json={'email':f'new{index}@example.com'}).status_code==200
    assert client.post('/api/auth/code',json={'email':'another@example.com'}).status_code==429
    assert len(sent)==30


def test_email_budget_persists_across_resends(auth):
    from app.models.auth import EmailAuthCode
    from app.models.entities import now
    client,factory,_=auth
    for _ in range(6):
        assert client.post('/api/auth/code',json={'email':'limited@example.com'}).status_code==200
        with factory() as db:
            db.scalar(select(EmailAuthCode)).sent_at=now()-timedelta(seconds=61);db.commit()
    assert client.post('/api/auth/code',json={'email':'limited@example.com'}).status_code==429


def test_missing_origin_requires_custom_header_on_auth(auth):
    client,_,_=auth;client.headers.pop('X-Requested-With')
    assert client.post('/api/auth/login',json={'username':'x','password':'y'}).status_code==403
    assert client.post('/api/auth/login',headers={'Origin':'http://testserver'},json={'username':'x','password':'y'}).status_code==401


@pytest.mark.parametrize('headers',[{}, {'Authorization':'Bearer invalid'}, {'Authorization':'Basic invalid-base64'}, {'Authorization':'Basic eDp5'}])
def test_unauthorized_api_never_opens_browser_basic_login(auth,headers):
    client,_,_=auth
    response=client.get('/api/profile',headers=headers)
    assert response.status_code==401 and 'www-authenticate' not in response.headers
    assert 'username' not in response.json()


def finish_setup(client, username='chosen_student'):
    return client.post('/api/auth/setup', json={'username': username, 'password': 'NewPassword123!', 'confirmPassword': 'NewPassword123!'})


def test_email_account_requires_setup_before_business_access(auth):
    client, _, sent = auth
    response = email_access(client, sent)
    assert response.json()['requiresSetup'] is True
    assert client.post('/mutate').status_code == 403
    assert finish_setup(client).status_code == 200
    assert client.post('/mutate').status_code == 200
    client.post('/api/auth/logout')
    for identifier in ['chosen_student', 'STUDENT@example.com']:
        response = client.post('/api/auth/login', json={'username': identifier, 'password': 'NewPassword123!'})
        assert response.status_code == 200
        assert response.json()['requiresSetup'] is False


def test_password_change_requires_old_password_and_revokes_sessions(auth):
    client, _, sent = auth
    email_access(client, sent)
    assert finish_setup(client).status_code == 200
    with TestClient(client.app, headers={'X-Requested-With': 'SolaceAI'}) as other:
        other.post('/api/auth/login', json={'username': 'chosen_student', 'password': 'NewPassword123!'})
        payload = {'currentPassword': 'wrong', 'password': 'ChangedPassword123!', 'confirmPassword': 'ChangedPassword123!'}
        assert client.post('/api/auth/password', json=payload).status_code == 401
        payload['currentPassword'] = 'NewPassword123!'
        assert client.post('/api/auth/password', json=payload).status_code == 200
        assert other.get('/api/profile').status_code == 401
    assert client.post('/api/auth/login', json={'username': 'chosen_student', 'password': 'NewPassword123!'}).status_code == 401
    assert client.post('/api/auth/login', json={'username': 'student@example.com', 'password': 'ChangedPassword123!'}).status_code == 200


def test_bind_email_requires_password_and_ownership(auth):
    client, factory, sent = auth
    with factory() as db:
        db.add(UserAccount(username='legacy', display_name='Student', password_hash=hash_password('LegacyPassword123!'), roles_csv='ROLE_USER'))
        db.commit()
    client.post('/api/auth/login', json={'username': 'legacy', 'password': 'LegacyPassword123!'})
    payload = {'email': 'bound@example.com', 'currentPassword': 'wrong'}
    assert client.post('/api/auth/email/code', json=payload).status_code == 401
    payload['currentPassword'] = 'LegacyPassword123!'
    assert client.post('/api/auth/email/code', json=payload).status_code == 200
    assert client.post('/api/auth/email', json={**payload, 'code': 'invalid'}).status_code == 422
    assert client.post('/api/auth/email', json={**payload, 'code': sent[-1][1]}).status_code == 200
    assert client.post('/api/auth/login', json={'username': 'bound@example.com', 'password': 'LegacyPassword123!'}).status_code == 200


def test_setup_rejects_duplicate_and_mismatched_passwords(auth):
    client, factory, sent = auth
    with factory() as db:
        db.add(UserAccount(username='taken', display_name='Student', password_hash=hash_password('LegacyPassword123!'), roles_csv='ROLE_USER')); db.commit()
    email_access(client, sent)
    assert finish_setup(client, 'taken').status_code == 409
    assert client.post('/api/auth/setup', json={'username': 'available', 'password': 'NewPassword123!', 'confirmPassword': 'Different123!'}).status_code == 422
    assert finish_setup(client).status_code == 200
    assert finish_setup(client, 'changed_again').status_code == 409


def test_public_profile_keeps_setup_and_binding_state(auth):
    from app.api.routes import profile
    client, factory, sent = auth
    email_access(client, sent)
    with factory() as db:
        data = profile(db.scalar(select(UserAccount)))
        assert data['requiresSetup'] is True
        assert data['email'] == 'student@example.com'


def test_binding_codes_cannot_cross_users_or_login_purpose(auth):
    client, factory, sent = auth
    for username in ['first', 'second']:
        with factory() as db:
            db.add(UserAccount(username=username, display_name=username, password_hash=hash_password('LegacyPassword123!'), roles_csv='ROLE_USER')); db.commit()
    client.post('/api/auth/login', json={'username': 'first', 'password': 'LegacyPassword123!'})
    body = {'email': 'bind@example.com', 'currentPassword': 'LegacyPassword123!'}
    client.post('/api/auth/email/code', json=body)
    code = sent[-1][1]
    assert client.post('/api/auth/email-login', json={'email': body['email'], 'code': code}).status_code == 401
    client.post('/api/auth/login', json={'username': 'second', 'password': 'LegacyPassword123!'})
    assert client.post('/api/auth/email', json={**body, 'code': code}).status_code == 401
    client.post('/api/auth/login', json={'username': 'first', 'password': 'LegacyPassword123!'})
    assert client.post('/api/auth/email', json={**body, 'code': code}).status_code == 200
    assert client.post('/api/auth/email', json={**body, 'code': code}).status_code == 409


@pytest.mark.parametrize('endpoint', ['setup', 'password'])
def test_concurrent_credentials_only_one_update_wins(auth, monkeypatch, endpoint):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from app.api import account_routes
    client, _, sent = auth
    email_access(client, sent)
    if endpoint == 'password':
        finish_setup(client)
    cookie = client.cookies['solace_session']
    barrier = threading.Barrier(2)
    original = account_routes.hash_password
    def hashing(password):
        result = original(password)
        barrier.wait(timeout=10)
        return result
    monkeypatch.setattr(account_routes, 'hash_password', hashing)
    def submit(i):
        with TestClient(client.app, headers={'X-Requested-With': 'SolaceAI'}) as other:
            other.cookies.set('solace_session', cookie)
            payload = {'password': f'ConcurrentPassword{i}!', 'confirmPassword': f'ConcurrentPassword{i}!'}
            if endpoint == 'setup': payload['username'] = f'chosen_{i}'
            else: payload['currentPassword'] = 'NewPassword123!'
            return other.post('/api/auth/' + endpoint, json=payload).status_code
    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = list(pool.map(submit, range(2)))
    assert sorted(statuses) == [200, 409]


@pytest.fixture
def closed_auth(auth, monkeypatch):
    from app.api import auth_routes
    from app.core.config import Settings
    monkeypatch.setattr(auth_routes, 'get_settings', lambda: Settings(_env_file=None, runtime_profile='online'))
    return auth


def test_closed_registration_unknown_email_gets_generic_reply_without_delivery(closed_auth):
    from app.models.auth import EmailAuthCode
    client, factory, sent = closed_auth
    response = client.post('/api/auth/code', json={'email': 'unknown@example.com'})
    assert response.status_code == 200
    assert response.json()['message'] == '如邮箱可用于学生登录，验证码将发送至该邮箱'
    assert sent == []
    with factory() as db:
        assert db.query(EmailAuthCode).count() == 0
        assert db.query(UserAccount).count() == 0


def test_closed_registration_rejects_preissued_valid_code(closed_auth):
    from app.services.auth import issue_code
    client, factory, _ = closed_auth
    with factory() as db:
        code = issue_code(db, 'preissued@example.com', 'login')
    response = client.post('/api/auth/email-login', json={'email': 'preissued@example.com', 'code': code})
    assert response.status_code == 403
    assert response.json()['detail'] == '根据有关要求暂不开放注册，实际账号体验请联系管理员。'
    with factory() as db:
        assert db.query(UserAccount).count() == 0


def test_closed_registration_preserves_existing_student_login(closed_auth):
    client, factory, sent = closed_auth
    with factory() as db:
        db.add(UserAccount(username='existing', email='existing@example.com', display_name='Student', password_hash=hash_password('ExistingPassword123!'), roles_csv='ROLE_USER'))
        db.commit()
    assert client.post('/api/auth/login', json={'username': 'existing', 'password': 'ExistingPassword123!'}).status_code == 200
    assert email_access(client, sent, 'existing@example.com').status_code == 200
    with factory() as db:
        assert db.query(UserAccount).count() == 1
