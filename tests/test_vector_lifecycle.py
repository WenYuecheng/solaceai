from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from apps.offline.milvus_bge import MilvusBGEStore
from apps.online.vector_store import ChromaKnowledgeStore


class Iterator:
    def __init__(self, rows):
        self.rows = rows
    def next(self):
        rows, self.rows = self.rows, []
        return rows
    def close(self):
        pass


class MilvusClient:
    def __init__(self):
        self.rows = {}
        self.dropped = []
    def has_collection(self, **kw):
        return True
    def query_iterator(self, **kw):
        return Iterator([{'id': value} for value in self.rows])
    def upsert(self, *, data, **kw):
        self.rows.update({row['id']: row for row in data})
    def delete(self, *, ids, **kw):
        for value in ids:
            self.rows.pop(value, None)
    def flush(self, **kw):
        pass
    def list_collections(self):
        return ['kb_0123456789abcdef', 'kb_v2_0123456789abcdef', 'unrelated_0123456789abcdef']
    def drop_collection(self, *, collection_name):
        self.dropped.append(collection_name)


def row(value, text='内容'):
    return SimpleNamespace(id=value, source='same.md', source_index=0, content=text)


def milvus():
    client = MilvusClient()
    encoder = SimpleNamespace(identity=lambda: 'model-a',
        embed=lambda texts: ([[0.1]*1024 for _ in texts], [{1: 1.0} for _ in texts]))
    return MilvusBGEStore('', '', 'kb', '', client=client, encoder=encoder), client


def test_milvus_uses_stable_collection_and_real_id_checks():
    store, client = milvus()
    client.rows[999] = {}
    name = store.ensure_index([row(1)], lambda row: {})
    assert 1 in client.rows  # 相同计数、不同ID不能认为已完成索引。
    assert store.ensure_index([row(2)], lambda row: {}) == name
    assert not client.dropped
    store.delete_chunks([1])
    assert 1 not in client.rows
    store.rebuild([row(2)], metadata=lambda row: {})
    assert set(client.rows) == {2}
    store.rebuild([], metadata=lambda row: {})
    assert not client.rows


def test_milvus_rejects_embedding_mismatch_before_upsert():
    store, client = milvus()
    store.encoder.embed = lambda texts: ([], [])
    with pytest.raises(ValueError, match='数量'):
        store.upsert_chunks([row(1)], metadata=lambda row: {})
    assert not client.rows


def test_legacy_collection_cleanup_is_prefix_bounded():
    store, client = milvus()
    assert store.legacy_collections() == ['kb_0123456789abcdef']
    with pytest.raises(ValueError):
        store.cleanup_legacy_collections(['unrelated_0123456789abcdef'])
    store.cleanup_legacy_collections(store.legacy_collections())
    assert client.dropped == ['kb_0123456789abcdef']


def test_chroma_rebuild_writes_before_removing_old_vectors():
    store = ChromaKnowledgeStore.__new__(ChromaKnowledgeStore)
    store.can_embed = True
    store.snapshot = Mock()
    store.collection = Mock()
    store.collection.get.return_value = {'ids': ['knowledge-99']}
    store.collection.upsert.side_effect = RuntimeError('partial write')
    with pytest.raises(RuntimeError):
        store.rebuild([row(1)], [[0.1]])
    store.collection.delete.assert_not_called()
    with pytest.raises(ValueError):
        store.upsert_chunks([row(1)], [])


def test_milvus_hybrid_and_single_lanes_filter_active_ids():
    store, client = milvus()
    client.rows[1] = {}  # Query an already prepared corpus; chat must not build it.
    client.search = Mock(return_value=[[]])
    client.hybrid_search = Mock(return_value=[[]])
    store.recall('问题', 4, [row(1)], lambda row: {})
    assert all(call.kwargs['filter'] == 'id in [1]' for call in client.search.call_args_list)
    assert all(request.expr == 'id in [1]' for request in client.hybrid_search.call_args.kwargs['reqs'])
