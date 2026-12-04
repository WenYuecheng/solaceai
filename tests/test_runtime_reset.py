"""Reset operations run exclusively against disposable fixture databases."""
import json
import sqlite3
from datetime import datetime

import pytest
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.orm import Session

from app.core.database import Base
from app.models import entities, auth, answer_trace
from app.core.security import verify_password


def seeded_engine(tmp_path, engine=None):
    engine = engine or create_engine('sqlite:///' + str(tmp_path / 'fixture.sqlite'))
    if engine.dialect.name == 'sqlite':
        event.listen(engine, 'connect', lambda conn, _: conn.execute('PRAGMA foreign_keys=ON'))
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        user = entities.UserAccount(username='existing', display_name='Existing', password_hash='unchanged', roles_csv='ROLE_STUDENT')
        db.add(user)
        db.flush()
        session = entities.ChatSession(public_id='fixture', title='private', user_id=user.id)
        db.add(session)
        db.flush()
        message = entities.ChatMessage(user_id=user.id, session_id=session.id, role='user', content='private')
        db.add(message)
        db.flush()
        db.add(entities.ChatMessageRun(message_id=message.id, user_id=user.id, run_id='fixture-run'))
        db.add(entities.AnswerFeedback(user_id=user.id, message_id=message.id, helpful=True))
        db.add(entities.SessionVisibility(user_id=user.id, session_id=session.id))
        db.add(auth.AuthSession(token_hash='fixture-token', user_id=user.id, expires_at=datetime(2030, 1, 1)))
        db.commit()
    with engine.begin() as conn:
        conn.execute(text('CREATE TABLE paid_api_cost_ledger (id INTEGER PRIMARY KEY, cost INTEGER)'))
        conn.execute(text('INSERT INTO paid_api_cost_ledger VALUES (1, 12)'))
    return engine


def test_local_reset_preserves_users_schema_knowledge_and_costs_with_backup(tmp_path):
    from app.core.runtime_reset import reset_runtime_data
    engine = seeded_engine(tmp_path)
    with engine.begin() as conn:
        conn.execute(entities.KnowledgeChunk.__table__.insert().values(source='source', source_index=0, content='knowledge'))
    result = reset_runtime_data(engine, tmp_path / 'backups', profile='local')
    with engine.connect() as conn:
        for table in ('chat_sessions', 'chat_messages', 'chat_message_runs', 'answer_feedback', 'session_visibility', 'auth_sessions'):
            assert conn.scalar(text(f'SELECT count(*) FROM {table}')) == 0
        assert conn.scalar(select(entities.UserAccount.password_hash)) == 'unchanged'
        assert conn.scalar(select(entities.KnowledgeChunk.content)) == 'knowledge'
        assert conn.scalar(text('SELECT cost FROM paid_api_cost_ledger')) == 12
    with sqlite3.connect(result['backup']) as conn:
        assert conn.execute('SELECT count(*) FROM chat_messages').fetchone()[0] == 1
    assert result['backup'].stat().st_mode & 0o777 == 0o600


def test_online_prune_requires_flag_then_creates_exact_accounts(tmp_path):
    from app.core.runtime_reset import reset_runtime_data
    engine = seeded_engine(tmp_path)
    with pytest.raises(ValueError, match='prune'):
        reset_runtime_data(engine, tmp_path / 'backups', profile='online')
    reset_runtime_data(engine, tmp_path / 'backups', profile='online', prune_online_accounts=True)
    with Session(engine) as db:
        users = db.scalars(select(entities.UserAccount).order_by(entities.UserAccount.username)).all()
        assert [(u.username, u.roles_csv) for u in users] == [('admin', 'ROLE_ADMIN'), ('student', 'ROLE_STUDENT')]
        assert all(verify_password(u.username + '123', u.password_hash) for u in users)


def test_backup_failure_does_not_delete_rows(tmp_path):
    from app.core.runtime_reset import reset_runtime_data
    engine = seeded_engine(tmp_path)
    backup_dir = tmp_path / 'occupied'
    backup_dir.write_text('occupied')
    with pytest.raises(FileExistsError):
        reset_runtime_data(engine, backup_dir, profile='local')
    with engine.connect() as conn:
        assert conn.scalar(select(entities.ChatMessage.id))


def test_auxiliary_sqlite_reset_preserves_schema_and_backups(tmp_path):
    from app.core.runtime_reset import reset_auxiliary_sqlite
    path = tmp_path / 'memory.sqlite'
    with sqlite3.connect(path) as conn:
        conn.execute('CREATE TABLE preferences (content TEXT)')
        conn.execute("INSERT INTO preferences VALUES ('private')")
        conn.execute('CREATE TABLE unrelated (content TEXT)')
        conn.execute("INSERT INTO unrelated VALUES ('preserve')")
    result = reset_auxiliary_sqlite(path, tmp_path / 'backups', tables={'preferences'})
    with sqlite3.connect(path) as conn:
        assert conn.execute('SELECT count(*) FROM preferences').fetchone()[0] == 0
        assert conn.execute('SELECT content FROM unrelated').fetchone()[0] == 'preserve'
    with sqlite3.connect(result['backup']) as conn:
        assert conn.execute('SELECT content FROM preferences').fetchone()[0] == 'private'


def test_redis_reset_only_selected_namespace_and_backs_up(tmp_path):
    from app.core.runtime_reset import reset_redis_sessions
    class RedisFixture:
        def __init__(self):
            self.data = {b'solaceai:online:history:v2:1:abc': b'private', b'solaceai:online:lock:abc': b'lock', b'other:history:v2:x': b'other'}
        def scan_iter(self, match, count):
            import fnmatch
            return iter(k for k in self.data if fnmatch.fnmatchcase(k.decode(), match))
        def dump(self, key): return self.data[key]
        def pttl(self, key): return -1
        def delete(self, key): return int(self.data.pop(key, None) is not None)
    client = RedisFixture()
    result = reset_redis_sessions(client, 'solaceai:online', tmp_path / 'backups')
    assert result['deleted'] == 1
    assert len(client.data) == 2
    assert json.loads(result['backup'].read_text())['keys']
    with pytest.raises(ValueError):
        reset_redis_sessions(client, '*', tmp_path / 'backups')


def test_reset_clears_every_runtime_table_and_preserves_document_versions(tmp_path):
    from app.core.runtime_reset import RESET_TABLES, reset_runtime_data
    from sqlalchemy import Boolean, DateTime, Float, Integer
    engine = seeded_engine(tmp_path)
    # Populate the remaining current model tables, exercising all domain cleanup.
    # SQLAlchemy supplies model defaults; required foreign IDs point to the seed.
    with engine.begin() as conn:
        for table in Base.metadata.sorted_tables:
            if table.name not in RESET_TABLES | {'knowledge_document_versions'}:
                continue
            if conn.scalar(select(table.c[next(iter(table.c.keys()))]).limit(1)) is not None:
                continue
            values = {}
            for column in table.c:
                if column.default is not None or column.nullable or column.autoincrement is True:
                    continue
                if isinstance(column.type, Boolean): values[column.name] = True
                elif isinstance(column.type, Integer): values[column.name] = 1
                elif isinstance(column.type, Float): values[column.name] = 0.5
                elif isinstance(column.type, DateTime): values[column.name] = datetime(2026, 1, 1)
                else: values[column.name] = 'fixture'
            conn.execute(table.insert().values(**values))
    reset_runtime_data(engine, tmp_path / 'backups', profile='local')
    with engine.connect() as conn:
        for table_name in RESET_TABLES:
            table = Base.metadata.tables[table_name]
            assert conn.execute(select(table)).first() is None, table_name
        assert conn.execute(select(entities.KnowledgeDocumentVersion)).first() is not None


def test_delete_failure_rolls_back_all_runtime_changes(tmp_path):
    from app.core.runtime_reset import reset_runtime_data
    engine = seeded_engine(tmp_path)
    with engine.begin() as conn:
        conn.execute(text("CREATE TRIGGER prevent_reset BEFORE DELETE ON chat_sessions BEGIN SELECT RAISE(ABORT, 'fixture failure'); END"))
    with pytest.raises(Exception, match='fixture failure'):
        reset_runtime_data(engine, tmp_path / 'backups', profile='local')
    with engine.connect() as conn:
        assert conn.execute(select(entities.ChatMessage)).first() is not None
        assert conn.execute(select(entities.AnswerFeedback)).first() is not None


def test_retained_table_foreign_key_blocks_reset_before_mutation(tmp_path):
    from app.core.runtime_reset import reset_runtime_data
    engine = seeded_engine(tmp_path)
    with engine.begin() as conn:
        conn.execute(text('CREATE TABLE future_retained_table (id INTEGER PRIMARY KEY, session_id INTEGER REFERENCES chat_sessions(id))'))
        conn.execute(text('INSERT INTO future_retained_table VALUES (1, 1)'))
    with pytest.raises(ValueError, match='Retained table'):
        reset_runtime_data(engine, tmp_path / 'backups', profile='local')
    with engine.connect() as conn:
        assert conn.execute(select(entities.ChatMessage)).first() is not None


def test_portable_logical_backup_serializes_rows_ddl_and_private_mode(tmp_path):
    from app.core.runtime_reset import backup_database
    from sqlalchemy.dialects.mysql import dialect as mysql_dialect
    engine = seeded_engine(tmp_path)
    # Exercise the logical export with real SQLAlchemy rows and MySQL DDL,
    # using a disposable SQLite connection as the data source.
    class ConnectionContext:
        def execution_options(self, **kwargs):
            assert kwargs == {'isolation_level': 'REPEATABLE READ'}
            return engine.connect()
    class LogicalEngine:
        dialect = mysql_dialect()
        def connect(self): return ConnectionContext()
    backup = backup_database(LogicalEngine(), tmp_path / 'backups')
    payload = json.loads(backup.read_text())
    tables = {table['name']: table for table in payload['tables']}
    assert tables['user_accounts']['rows'][0][tables['user_accounts']['columns'].index('password_hash')] == 'unchanged'
    assert tables['chat_sessions']['rows']
    assert 'CREATE TABLE' in tables['chat_sessions']['ddl']
    assert payload['dialect'] == 'mysql'
    assert backup.stat().st_mode & 0o777 == 0o600


def test_mysql_parity_in_explicit_disposable_database(tmp_path):
    import os
    if os.environ.get('RUN_RUNTIME_RESET_MYSQL_TEST') != '1':
        pytest.skip('Opt in to create and drop an isolated MySQL test database')
    from uuid import uuid4
    from sqlalchemy.engine import make_url
    from apps.offline.settings import load_settings
    from app.core.runtime_reset import reset_runtime_data
    url = make_url(load_settings(knowledge_backend='milvus_bge', risk_assessment_source='local').database_url)
    assert url.get_backend_name() == 'mysql'
    container = os.environ.get('MYSQL_TEST_ADMIN_FROM_DOCKER_CONTAINER')
    if container:
        import subprocess
        details = json.loads(subprocess.check_output(['docker', 'inspect', container]))
        env = dict(item.split('=', 1) for item in details[0]['Config']['Env'] if '=' in item)
        url = url.set(username='root', password=env['MYSQL_ROOT_PASSWORD'])
    database = 'solaceai_reset_test_' + uuid4().hex
    created = False
    admin_engine = create_engine(url.set(database=None))
    engine = create_engine(url.set(database=database))
    try:
        with admin_engine.begin() as conn:
            conn.exec_driver_sql(f'CREATE DATABASE `{database}` CHARACTER SET utf8mb4')
        created = True
        seeded_engine(tmp_path, engine=engine)
        with engine.begin() as conn:
            conn.execute(entities.KnowledgeChunk.__table__.insert().values(source='fixture', source_index=0, content='knowledge'))
        local = reset_runtime_data(engine, tmp_path / 'backups', profile='local')
        assert json.loads(local['backup'].read_text())['dialect'] == 'mysql'
        with engine.connect() as conn:
            assert conn.scalar(select(entities.UserAccount.password_hash)) == 'unchanged'
            for name in ('chat_messages', 'chat_message_runs', 'answer_feedback', 'chat_sessions'):
                assert conn.scalar(text(f'SELECT count(*) FROM {name}')) == 0
        reset_runtime_data(engine, tmp_path / 'backups', profile='online', prune_online_accounts=True)
        with Session(engine) as db:
            users = db.scalars(select(entities.UserAccount).order_by(entities.UserAccount.username)).all()
            assert [(u.username, u.roles_csv) for u in users] == [('admin', 'ROLE_ADMIN'), ('student', 'ROLE_STUDENT')]
            assert all(verify_password(u.username + '123', u.password_hash) for u in users)
            assert db.scalar(select(entities.KnowledgeChunk.content)) == 'knowledge'
            assert db.scalar(text('SELECT cost FROM paid_api_cost_ledger')) == 12
    finally:
        engine.dispose()
        if created:
            with admin_engine.begin() as conn:
                conn.exec_driver_sql(f'DROP DATABASE IF EXISTS `{database}`')
        admin_engine.dispose()


def test_cli_preview_does_not_open_database_or_expose_credentials(monkeypatch, capsys):
    from app.core.runtime_reset import main
    import app.core.runtime_reset as module
    monkeypatch.setenv('DATABASE_URL', 'mysql+pymysql://fixture:private-value@invalid/fixture')
    def fail_if_connected(*args, **kwargs):
        pytest.fail('Preview must not connect to any database')
    monkeypatch.setattr(module, 'create_engine', fail_if_connected)
    main(['local'])
    output = capsys.readouterr().out
    assert 'Preview only' in output
    assert 'private-value' not in output
