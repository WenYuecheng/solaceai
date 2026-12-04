"""Worker endpoints must accept JSON request bodies without loading model weights."""
import sys
from unittest.mock import Mock
from fastapi.testclient import TestClient
from apps.rag_worker.main import create_worker


def test_local_worker_models_are_json_bodies(monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', Mock())
    app = create_worker('models/bge-m3', 'models/bge-reranker-large')
    for route in app.routes:
        if route.path in {'/embed', '/rerank'}:
            assert len(route.dependant.body_params) == 1
            assert not route.dependant.query_params
    client = TestClient(app)
    for path in ('/embed', '/rerank'):
        response = client.post(path, json={'texts': []})
        assert response.status_code == 422
        assert response.json()['detail'][0]['loc'][0] == 'body'
