from types import SimpleNamespace
from unittest.mock import Mock
from test_agent_loop_completion import runtime, state


def test_consult_searches_before_first_decision(tmp_path):
    from app.services.retrieval import Evidence, RetrievalResult
    r = runtime(tmp_path)
    r.knowledge = SimpleNamespace(retrieve_result=Mock(return_value=RetrievalResult(
        [Evidence(1, 'a.md', '建议', 1)], ['压力'], {}, {}, {}, 'test', [], 0)))
    r.client.decide.return_value = {'answer': '建议[chunk:1]'}
    out = r._decision({**state(), 'intent': 'CONSULT'})
    assert r.knowledge.retrieve_result.call_count == 1
    assert out['searches'] == 1
    assert out['evidence'][0]['chunk_id'] == 1
    assert any(t['action'] == 'consult_retrieval' for t in out['trace'])


def test_chat_and_high_risk_do_not_force_retrieval(tmp_path):
    for intent, high in [('CHAT', False), ('CONSULT', True)]:
        r = runtime(tmp_path)
        r.knowledge = SimpleNamespace(retrieve_result=Mock())
        r.client.decide.return_value = {'answer': '支持你'}
        r._decision({**state(), 'intent': intent, 'high_risk': high})
        r.knowledge.retrieve_result.assert_not_called()


def test_public_citations_distinguish_recall_from_cited():
    from app.services.citations import citation_payloads
    rows = [{'chunk_id': 1, 'source': 'folder/sleep.md', 'content': '睡眠建议',
             'metadata': {'title': '睡眠指南', 'section_path': ['睡眠', '作息']}},
            {'chunk_id': 2, 'source': 'stress.md', 'content': '压力建议'}]
    payloads = citation_payloads(rows, '建议[chunk:1]')
    assert payloads[0]['cited'] is True
    assert payloads[1]['cited'] is False
    assert payloads[0]['title'] == '睡眠指南'
    assert payloads[0]['sectionPath'] == ['睡眠', '作息']
    assert payloads[0]['preview'] == '睡眠建议'
    assert payloads[0]['chunkId'] == payloads[0]['chunk_id'] == 1


def test_failed_initial_search_counts_and_is_not_repeated(tmp_path):
    r = runtime(tmp_path)
    r.knowledge = SimpleNamespace(retrieve_result=Mock(side_effect=RuntimeError('offline')))
    r.client.decide.return_value = {'answer': '我们先整理困扰'}
    out = r._decision({**state(), 'intent': 'CONSULT'})
    assert out['searches'] == 1
    r._decision({**state(), 'intent': 'CONSULT', **out})
    assert r.knowledge.retrieve_result.call_count == 1


def test_retrieval_limit_stops_third_call(tmp_path):
    from app.services.agent_tools import agent_tool_registry
    r = runtime(tmp_path)
    r.knowledge = SimpleNamespace(retrieve_result=Mock())
    r._active_tool_state = {**state(), 'searches': 2}
    payload = agent_tool_registry(r).call('search_knowledge', {'query': '压力'})
    assert payload['updates']['force_final']
    r.knowledge.retrieve_result.assert_not_called()


def test_consult_uses_connected_mcp_and_shares_evidence_with_decision(tmp_path):
    r = runtime(tmp_path)
    r.mcp = SimpleNamespace(call=Mock(return_value={
        'result': [{'chunk_id': 3, 'excerpt': '支持建议'}],
        'updates': {'searches': 1, 'evidence': [{'chunk_id': 3, 'source': 'support.md', 'content': '支持建议'}]}}),
        schemas=Mock(return_value={}))
    r.client.decide.return_value = {'answer': '支持建议[chunk:3]'}
    out = r._decision({**state(), 'intent': 'CONSULT'})
    r.mcp.call.assert_called_once_with('search_knowledge', {'query': state()['input']})
    assert out['evidence'][0]['chunk_id'] == 3
    prompt = str(r.client.decide.call_args)
    assert '支持建议' in prompt


def test_ingested_markdown_provenance_is_available_in_evidence():
    import json
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.models.entities import Base
    from app.services.knowledge import KnowledgeService, SearchResult
    from app.core.config import Settings
    from app.models.entities import KnowledgeChunk, KnowledgeDocumentVersion
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        service = KnowledgeService(db, Settings(_env_file=None, knowledge_vector_enabled=False,
                                                knowledge_backend='chroma', knowledge_retrieval_mode='upgraded'))
        source = {'title': 'WHO guide', 'url': 'https://www.who.int/example',
                  'license': 'CC BY-NC-SA 3.0 IGO', 'section': 'Grounding', 'version': '2020'}
        service.ingest('guide.md', '# 焦虑时回到此刻\n\n## 来源\n\n' + json.dumps(source) + '\n\n## 练习\n\n看看周围。')
        chunk = db.query(KnowledgeChunk).first()
        metadata = service._evidence_metadata(SearchResult(chunk.id, chunk.source, chunk.content, 1))
        assert metadata['title'] == '焦虑时回到此刻'
        assert metadata['url'] == source['url']
        assert metadata['license'] == source['license']
        assert metadata['source_title'] == 'WHO guide'
        version = db.query(KnowledgeDocumentVersion).first()
        assert json.loads(version.metadata_json)['license'] == source['license']


def test_bundled_manifest_preserves_original_source_and_markdown_title():
    from pathlib import Path
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.models.entities import Base, KnowledgeChunk
    from app.services.knowledge import KnowledgeService, SearchResult
    from app.core.config import Settings
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        service = KnowledgeService(db, Settings(_env_file=None, knowledge_vector_enabled=False,
                                               knowledge_retrieval_mode='upgraded'))
        import json
        manifest = json.loads(Path('packages/core/app/knowledge/sources.json').read_text())
        source = sorted(manifest)[0]
        expected = manifest[source]
        content = (Path('packages/core/app/knowledge') / source).read_text()
        service.ensure_source(source, content)
        chunk = db.query(KnowledgeChunk).first()
        metadata = service._evidence_metadata(SearchResult(chunk.id, chunk.source, chunk.content, 1))
        assert metadata['title'] == content.splitlines()[0][2:]
        assert metadata['url'] == expected['url']
        assert metadata['license'] == expected['license']
        assert 'reviewed_at' not in metadata
        assert metadata['source_title'] == expected['title']


def test_unknown_non_numeric_citations_are_removed(tmp_path):
    from app.agents.graph_runtime import normalize_citations
    assert normalize_citations('正文[chunk:invented][citation:abc]', []) == '正文'


def test_fenced_citation_is_not_actual_citation():
    from app.services.citations import citation_payloads
    result = citation_payloads([{'chunk_id': 1, 'source': 'a', 'content': '证据'}],
                              '示例：\n```text\n[chunk:1]\n```')
    assert result[0]['cited'] is False


def test_history_rejects_foreign_receipt_binding():
    import json
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.models.entities import Base, ChatSession, ChatMessage, ChatMessageRun, AgentTurnReceipt
    from app.services.conversations import ConversationService
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        session = ChatSession(id=1, user_id=1, public_id='one', title='会话')
        db.add(session)
        message = ChatMessage(id=1, session_id=1, user_id=1, role='assistant', content='正文')
        db.add(message)
        db.add(ChatMessageRun(message_id=1, user_id=1, run_id='foreign'))
        db.add(AgentTurnReceipt(run_id='foreign', user_id=2, session_id=2, input_hash='x',
                               citations_json=json.dumps([{'chunk_id': 9, 'content': 'private'}])))
        db.commit()
        assert ConversationService(db).detail(1, 'one')['messages'][0]['citations'] == []
        db.get(AgentTurnReceipt, 'foreign').user_id = 1
        db.commit()
        assert ConversationService(db).detail(1, 'one')['messages'][0]['citations'] == []


def test_legacy_snapshot_does_not_borrow_current_chunk_metadata():
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session
    from app.models.entities import Base, ChatSession, AgentTurnReceipt, KnowledgeChunk, KnowledgeChunkMetadata
    from app.services.conversations import evidence_detail
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.add(ChatSession(id=1, user_id=1, public_id='one', title='会话'))
        db.add(AgentTurnReceipt(run_id='r', user_id=1, session_id=1, input_hash='x',
             citations_json='[{"chunk_id":1,"source":"old","content":"旧证据"}]'))
        db.add(KnowledgeChunk(id=1, source='new', source_index=0, content='新版'))
        db.add(KnowledgeChunkMetadata(chunk_id=1, document_id='new', document_version='new',
             section_path='["新章节"]', parent_id='new', parent_content='新正文'))
        db.commit()
        result = evidence_detail(db, 1, 'r', 1)
        assert result['content'] == '旧证据'
        assert result['sectionPath'] == []
        assert result['documentVersion'] is None
