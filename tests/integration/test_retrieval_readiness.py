"""Interactive retrieval never rebuilds a corpus or loses a completed MCP result."""
import json
import time
from types import SimpleNamespace
from unittest.mock import Mock


def test_query_index_sync_only_reuses_cached_vectors():
    from app.services.knowledge import KnowledgeService
    service = KnowledgeService.__new__(KnowledgeService)
    service.db = Mock()
    cached = SimpleNamespace(id=1, embedding_json='[0.1,0.2]')
    missing = SimpleNamespace(id=2, embedding_json=None)
    service._all_chunks = lambda: [cached, missing]
    service.vector_store = Mock()
    service.vector_store.collection.get.return_value = {'ids': []}
    service.vector_store._id.side_effect = lambda n: str(n)
    service._index_vector_chunks = Mock()
    service._ensure_vector_index()
    service._index_vector_chunks.assert_called_once_with([cached])


def test_successful_synchronous_mcp_result_is_not_discarded_after_deadline():
    from app.services.mcp import ToolRegistry, McpClient
    calls = []
    def tool(args):
        calls.append(1)
        time.sleep(.05)
        return {'evidence': [1]}
    registry = ToolRegistry()
    registry.register('slow', 'slow', {'type':'object','properties':{}}, tool)
    with McpClient(registry) as connection:
        connection.timeout = .02
        assert connection.call('slow', {}) == {'evidence': [1]}
    assert len(calls) == 1


def test_explicit_lexical_ranking_is_not_a_failed_semantic_rerank():
    from app.core.config import Settings
    from app.services.knowledge import KnowledgeService
    from app.services.retrieval import RetrievalRequest
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.core.database import Base
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        service = KnowledgeService(db, Settings(_env_file=None, knowledge_vector_enabled=False,
            knowledge_rewrite_enabled=False, reranker_enabled=True, reranker_provider='lexical'))
        service.ingest('stress.md', '考试焦虑时可以拆分学习计划，保持规律作息。')
        result = service.retrieve_request(RetrievalRequest('考试焦虑', rewrite=False))
        assert result.evidence
        assert result.rerank_method == 'lexical'
        assert 'semantic_rerank_failed' not in result.degradation_reasons
        assert 'semantic_rerank_unavailable' not in result.degradation_reasons
