"""Portable auth migrations and OTP consumption, with opt-in isolated MySQL.

SOLACE_TEST_MYSQL=1 uses connection-local TEMPORARY tables on the configured
server. They shadow names only on this test connection and disappear on close.
No persistent application table or user record is modified.
"""
import os

import pytest
from sqlalchemy import create_engine, event, inspect, select, text
from sqlalchemy.pool import StaticPool
from sqlalchemy.orm import Session

from app.core.auth_migration import migrate_auth_schema
from app.core.config import get_settings
from app.models.auth import EmailAuthCode
from app.services.auth import consume_code, issue_code


@pytest.fixture(params=['sqlite', 'mysql'])
def auth_engine(request, tmp_path):
    if request.param == 'sqlite':
        engine = create_engine(f'sqlite:///{tmp_path}/auth.db')
        yield engine
        engine.dispose()
        return
    if os.environ.get('SOLACE_TEST_MYSQL') != '1':
        pytest.skip('Set SOLACE_TEST_MYSQL=1 for isolated MySQL regression checks')
    engine = create_engine(get_settings().database_url, poolclass=StaticPool)
    assert engine.dialect.name == 'mysql'

    @event.listens_for(engine, 'before_cursor_execute', retval=True)
    def temporary_test_tables(connection, cursor, statement, parameters, context, many):
        if statement.lstrip().startswith('CREATE TABLE '):
            statement = statement.replace('CREATE TABLE ', 'CREATE TEMPORARY TABLE ', 1)
        return statement, parameters

    try:
        yield engine
    finally:
        # Closing the sole physical connection removes its temporary tables.
        engine.dispose()



def test_legacy_migration_can_repeat_and_preserves_credentials(auth_engine):
    with auth_engine.begin() as connection:
        connection.execute(text('CREATE TABLE user_accounts (id INTEGER PRIMARY KEY, username VARCHAR(64), password_hash VARCHAR(128))'))
        connection.execute(text("INSERT INTO user_accounts(id,username,password_hash) VALUES (1,'legacy','unchanged-hash')"))
    migrate_auth_schema(auth_engine)
    migrate_auth_schema(auth_engine)
    with auth_engine.connect() as connection:
        assert tuple(connection.execute(text('SELECT username,password_hash,email FROM user_accounts')).one()) == ('legacy', 'unchanged-hash', None)
        assert any(index['unique'] and index['column_names'] == ['email'] for index in inspect(connection).get_indexes('user_accounts'))


def test_code_consumption_is_portable_and_single_use(auth_engine):
    from fastapi import HTTPException
    EmailAuthCode.__table__.create(auth_engine)
    with Session(auth_engine) as db:
        code = issue_code(db, 'student@example.com', 'register')
        consume_code(db, 'student@example.com', 'register', code)
        db.commit()
        assert db.scalar(select(EmailAuthCode)).consumed is True
        with pytest.raises(HTTPException) as failure:
            consume_code(db, 'student@example.com', 'register', code)
        assert failure.value.status_code == 401


def test_failed_code_attempts_persist_on_both_databases(auth_engine):
    from fastapi import HTTPException
    EmailAuthCode.__table__.create(auth_engine)
    with Session(auth_engine) as db:
        code = issue_code(db, 'student@example.com', 'login')
        wrong = '111111' if code != '111111' else '222222'
        for _ in range(5):
            with pytest.raises(HTTPException):
                consume_code(db, 'student@example.com', 'login', wrong)
        with pytest.raises(HTTPException):
            consume_code(db, 'student@example.com', 'login', code)
        assert db.scalar(select(EmailAuthCode)).attempts == 5


def test_auto_email_accounts_migrate_once_without_changing_real_usernames(tmp_path):
    engine = create_engine(f'sqlite:///{tmp_path}/legacy.db')
    with engine.begin() as conn:
        conn.execute(text('CREATE TABLE user_accounts (id INTEGER PRIMARY KEY, username VARCHAR(64), password_hash VARCHAR(128), email VARCHAR(254), display_name VARCHAR(128), roles_csv VARCHAR(256))'))
        conn.execute(text('INSERT INTO user_accounts VALUES (1,:username,:hash,:email,:name,:roles)'), {'username': 'student_' + 'a'*24, 'hash': 'unchanged', 'email': 'old@example.com', 'name': '新同学', 'roles': 'ROLE_USER'})
        conn.execute(text('INSERT INTO user_accounts VALUES (2,:username,:hash,:email,:name,:roles)'), {'username': 'student_chosen', 'hash': 'unchanged', 'email': 'chosen@example.com', 'name': '新同学', 'roles': 'ROLE_USER'})
    migrate_auth_schema(engine)
    with engine.begin() as conn:
        assert conn.execute(text('SELECT requires_setup FROM user_accounts ORDER BY id')).scalars().all() == [1,0]
        conn.execute(text('UPDATE user_accounts SET requires_setup = 0 WHERE id=1'))
    migrate_auth_schema(engine)
    with engine.connect() as conn:
        assert conn.execute(text('SELECT requires_setup FROM user_accounts WHERE id=1')).scalar() == 0
