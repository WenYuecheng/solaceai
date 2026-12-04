"""离线验证版本恢复、隔离与部分向量失败，不调用付费模型。"""
import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.models.entities import Base, KnowledgeChunk, KnowledgeDocumentVersion
from app.services.knowledge import KnowledgeService


@pytest.fixture
def service():
    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        yield KnowledgeService(db, Settings(_env_file=None, knowledge_vector_enabled=False,
            knowledge_backend='chroma_bm25', knowledge_retrieval_mode='upgraded'))
    engine.dispose()


def test_empty_document_is_rejected_before_creating_version(service):
    with pytest.raises(ValueError, match='没有可导入'):
        service.ingest('empty.md', '   ')
    assert service.db.query(KnowledgeDocumentVersion).count() == 0


def test_same_chunks_refresh_hash_and_parser(service):
    service.ingest('a.md', '文字', {'content_hash': 'a'*64})
    service.ingest('a.md', '文字', {'content_hash': 'b'*64, 'parser': 'docling', 'parser_version': 'unified-v1'})
    row = service.db.query(KnowledgeDocumentVersion).one()
    assert (row.content_hash, row.parser, row.parser_version) == ('b'*64, 'docling', 'unified-v1')


def test_duplicate_filename_has_distinct_identity_and_ambiguous_legacy_delete(service):
    service.ingest('same.md', '甲内容', document_id='doc-a')
    service.ingest('same.md', '乙内容', document_id='doc-b')
    assert service.count() == 2
    with pytest.raises(ValueError, match='document_id'):
        service.delete_document('same.md')
    service.delete_document(document_id='doc-a')
    assert [row.content for row in service._all_chunks()] == ['乙内容']


def test_scope_isolation(service):
    other = KnowledgeService(service.db, service.settings, tenant_id='other', knowledge_base_id='kb')
    service.ingest('same.md', '默认内容', document_id='doc')
    other.ingest('same.md', '另一租户', document_id='doc')
    assert [r.content for r in service._all_chunks()] == ['默认内容']
    assert [r.content for r in other._all_chunks()] == ['另一租户']
    service.delete_document(document_id='doc')
    assert other.count() == 1


def test_partial_vector_failure_is_persisted_and_retryable(service):
    service.ingest('a.md', '原版')
    service.vector_store = SimpleNamespace(can_embed=True,
        embed_texts=Mock(return_value=[[1.0]]), upsert_chunks=Mock(side_effect=RuntimeError('partial write')),
        delete_chunks=Mock())
    with pytest.raises(RuntimeError, match='partial write'):
        service.ingest('a.md', '新版')
    failed = service.db.query(KnowledgeDocumentVersion).filter_by(status='FAILED').one()
    version_id = failed.id
    assert [r.content for r in service._all_chunks()] == ['原版']
    assert service.db.query(KnowledgeChunk).count() == 2
    service.vector_store.upsert_chunks.side_effect = None
    service.retry_version(version_id)
    assert [r.content for r in service._all_chunks()] == ['新版']
    assert service.db.get(KnowledgeDocumentVersion, version_id).status == 'ACTIVE'


def test_failed_deletion_can_retry_and_never_returns_deleted_evidence(service):
    service.ingest('a.md', '文字')
    service.vector_store = SimpleNamespace(can_embed=True, delete_chunks=Mock(side_effect=RuntimeError('offline')))
    with pytest.raises(RuntimeError):
        service.delete_document('a.md')
    assert service.count() == 0
    assert service.db.query(KnowledgeDocumentVersion).one().status == 'DELETE_PENDING'
    service.vector_store.delete_chunks.side_effect = None
    service.delete_document('a.md')
    assert service.db.query(KnowledgeDocumentVersion).one().status == 'DELETED'
    assert service.db.query(KnowledgeChunk).count() == 0


def test_no_chunk_version_is_still_deleted(service):
    service.ingest('a.md', '文字')
    service.db.query(KnowledgeChunk).delete(); service.db.commit()
    service.delete_document('a.md')
    assert service.db.query(KnowledgeDocumentVersion).one().status == 'DELETED'
    from app.models.entities import KnowledgeChunkMetadata
    assert service.db.query(KnowledgeChunkMetadata).count() == 0


def test_structured_node_mismatch_fails_before_persist(service, monkeypatch):
    monkeypatch.setattr('app.services.retrieval.document_nodes', lambda *args: (None, []))
    with pytest.raises(ValueError, match='切片'):
        service.ingest('a.md', '内容')
    assert service.db.query(KnowledgeDocumentVersion).count() == 0


def test_metadata_keeps_identity_on_update(service):
    service.ingest('a.md', '旧版', document_id='doc')
    service.ingest('renamed.md', '新版', document_id='doc')
    assert service.documents()[0]['document_id'] == 'doc'
    assert service.documents()[0]['source'] == 'renamed.md'
    assert service.count() == 1
    version = service.db.query(KnowledgeDocumentVersion).filter_by(status='ACTIVE').one()
    assert json.loads(version.metadata_json)['document_id'] == 'doc'


def test_failed_activation_is_recoverable_without_losing_old_version(service, monkeypatch):
    service.ingest('a.md', '原版')
    original = service._activate_version
    monkeypatch.setattr(service, '_activate_version', Mock(side_effect=RuntimeError('commit failure')))
    with pytest.raises(RuntimeError):
        service.ingest('a.md', '新版')
    assert [r.content for r in service._all_chunks()] == ['原版']
    failed = service._versions().filter_by(status='FAILED').one()
    monkeypatch.setattr(service, '_activate_version', original)
    service.retry_version(failed.id)
    assert [r.content for r in service._all_chunks()] == ['新版']


def test_newer_active_version_blocks_replay_of_old_failed_version(service):
    service.vector_store = SimpleNamespace(can_embed=True, embed_texts=Mock(side_effect=RuntimeError('offline')))
    with pytest.raises(RuntimeError):
        service.ingest('a.md', '旧失败版', document_id='doc')
    failed = service._versions().filter_by(status='FAILED').one().id
    service.vector_store = SimpleNamespace(can_embed=False)
    service.ingest('a.md', '最新成功版', document_id='doc')
    with pytest.raises(ValueError, match='更新'):
        service.retry_version(failed)
    service.cleanup_version(failed)
    assert [r.content for r in service._all_chunks()] == ['最新成功版']


def test_active_version_cleanup_is_rejected(service):
    service.ingest('a.md', '文字')
    with pytest.raises(ValueError, match='活动'):
        service.cleanup_version(service._versions().one().id)


def test_embedding_count_mismatch_is_failed_not_silently_truncated(service):
    service.vector_store = SimpleNamespace(can_embed=True, embed_texts=Mock(return_value=[]), upsert_chunks=Mock())
    with pytest.raises(ValueError):
        service.ingest('a.md', '文字')
    assert service.count() == 0
    assert service._versions().one().status == 'FAILED'
    service.vector_store.upsert_chunks.assert_not_called()


def test_offline_precomputed_docling_chunks_keep_page_and_identity(service):
    from app.models.entities import KnowledgeChunkMetadata
    metadata = {'parser': 'docling', 'structured_chunks': [{'content': '表格内容', 'document_id': 'external',
        'document_version': 'a'*64, 'section_path': ['表格'], 'parent_id': 'b'*64,
        'parent_content': '表格内容', 'page': 2}]}
    service.ingest('a.pdf', '表格内容', metadata, document_id='trusted-doc')
    row = service.db.query(KnowledgeChunkMetadata).one()
    assert (row.document_id, row.page_no) == ('trusted-doc', 2)


def test_old_sqlite_schema_migrates_idempotently():
    from sqlalchemy import text
    from app.core.knowledge_migration import migrate_knowledge_schema
    engine = create_engine('sqlite://')
    with engine.begin() as conn:
        conn.execute(text('CREATE TABLE knowledge_chunks(id INTEGER PRIMARY KEY, source TEXT, content TEXT)'))
        conn.execute(text('CREATE TABLE knowledge_document_versions(id INTEGER PRIMARY KEY, source TEXT, status TEXT)'))
        conn.execute(text('CREATE TABLE knowledge_chunk_metadata(chunk_id INTEGER PRIMARY KEY)'))
        conn.execute(text("INSERT INTO knowledge_chunks VALUES(7,'a.md','文字')"))
        conn.execute(text("INSERT INTO knowledge_document_versions VALUES(3,'a.md','ACTIVE')"))
    migrate_knowledge_schema(engine); migrate_knowledge_schema(engine)
    with engine.connect() as conn:
        chunk = conn.execute(text('SELECT document_id,version_id,tenant_id FROM knowledge_chunks')).one()
        version = conn.execute(text('SELECT document_id,active_key FROM knowledge_document_versions')).one()
        assert chunk.document_id == version.document_id and chunk.version_id == 3
        assert chunk.tenant_id == 'default' and version.active_key
    engine.dispose()


def test_legacy_without_version_is_hidden_after_failed_delete(service):
    service.db.add(KnowledgeChunk(source='legacy.md', source_index=0, content='旧切片'))
    service.db.commit()
    service.vector_store = SimpleNamespace(can_embed=True, delete_chunks=Mock(side_effect=RuntimeError('offline')))
    with pytest.raises(RuntimeError):
        service.delete_document('legacy.md')
    assert service.count() == 0
    version = service._versions().one()
    assert version.status == 'DELETE_PENDING'
    service.vector_store.delete_chunks.side_effect = None
    service.delete_document(document_id=version.document_id)
    assert not service.documents()


def test_database_commit_failure_after_vectors_were_written(service, monkeypatch):
    service.ingest('a.md', '原版')
    vectors = set()
    service.vector_store = SimpleNamespace(can_embed=True,
        embed_texts=Mock(return_value=[[0.1]]),
        upsert_chunks=lambda rows, embeddings: vectors.update(row.id for row in rows),
        delete_chunks=lambda ids: vectors.difference_update(ids))
    original_commit = service.db.commit
    injected = False
    def commit():
        nonlocal injected
        if not injected and any(isinstance(v, KnowledgeDocumentVersion) and v.id > 1 and v.status == 'ACTIVE'
                                for v in service.db.identity_map.values()):
            injected = True
            raise RuntimeError('database commit failed')
        original_commit()
    monkeypatch.setattr(service.db, 'commit', commit)
    with pytest.raises(RuntimeError, match='database commit failed'):
        service.ingest('a.md', '新版')
    failed = service._versions().filter_by(status='FAILED').one()
    pending_ids = {r.id for r in service._chunk_query(active=False).filter_by(version_id=failed.id).all()}
    assert pending_ids <= vectors
    assert [r.content for r in service._all_chunks()] == ['原版']
    service.retry_version(failed.id)
    assert [r.content for r in service._all_chunks()] == ['新版']


def test_equal_text_nodes_with_wrong_structure_are_rejected(service, monkeypatch):
    from app.services import retrieval
    original = retrieval.document_nodes
    def mismatched(*args):
        document, nodes = original(*args)
        nodes[0].metadata['section_path'] = ['错误章节']
        return document, nodes
    monkeypatch.setattr(retrieval, 'document_nodes', mismatched)
    with pytest.raises(ValueError, match='不一一对应'):
        service.ingest('a.md', '# 原章节\n\n内容')
    assert service._versions().count() == 0
