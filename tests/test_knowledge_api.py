"""管理接口身份及恢复操作的离线检查，不运行应用启动或模型。"""
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.api import routes
from app.core.config import Settings
from app.models.entities import Base


def test_admin_api_creates_distinct_same_named_documents_and_deletes_by_id(monkeypatch):
    engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
    Base.metadata.create_all(engine)
    monkeypatch.setattr(routes, 'get_settings', lambda: Settings(_env_file=None, knowledge_vector_enabled=False))
    with Session(engine) as db:
        app = FastAPI(); app.include_router(routes.router)
        app.dependency_overrides[routes.get_db] = lambda: db
        app.dependency_overrides[routes.require_admin] = lambda: object()
        with TestClient(app) as client:
            first = client.post('/api/admin/knowledge', json={'source': 'same.md', 'content': '甲内容'})
            second = client.post('/api/admin/knowledge', json={'source': 'same.md', 'content': '乙内容'})
            assert first.status_code == second.status_code == 200
            first_id, second_id = first.json()['document_id'], second.json()['document_id']
            assert first_id != second_id
            assert client.delete('/api/admin/knowledge/documents?source=same.md').status_code == 422
            assert client.post('/api/admin/knowledge', json={
                'source': 'renamed.md', 'content': '更新内容', 'document_id': first_id}).status_code == 200
            content = client.get('/api/admin/knowledge/document-content', params={'document_id': first_id})
            assert content.status_code == 200
            assert '更新内容' in str(content.json())
            assert client.get('/api/admin/knowledge/document-content', params={'document_id': 'missing'}).status_code == 404
            documents = client.get('/api/admin/knowledge/documents').json()
            active = next(d for d in documents if d['document_id'] == first_id)
            active_version = next(v for v in active['versions'] if v['status'] == 'ACTIVE')['id']
            assert client.post(f'/api/admin/knowledge/versions/{active_version}/cleanup').status_code == 422
            assert client.delete(f'/api/admin/knowledge/documents?document_id={first_id}').status_code == 200
            remaining = client.get('/api/admin/knowledge/documents').json()
            assert [d['document_id'] for d in remaining] == [second_id]
    engine.dispose()
