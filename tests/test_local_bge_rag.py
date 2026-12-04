"""
SolaceAI 本地 BGE-M3 与 Milvus 混合 RAG 单元测试套件 (Local BGE & Milvus Hybrid RAG Unit Tests)

本测试模块验证新一代基于本地神经表示与分布式向量库的高阶检索能力：
1. 父子两级切片层级结构约束 (`test_parent_chunks_have_bounded_size_and_child_links`):
   - 验证结构化分块算法支持两级分层：子切片控制在较小粒度用于精准向量表征，父切片限制在 `parent_size` 边界内提供完整上下文。
   - 验证子切片内容必然是对应父切片内容的真子集，且父块拼接后与原始段落完全无损对齐。
2. 本地交叉重排适配器格式契约 (`test_local_cross_encoder_validates_indices_and_has_distinct_method`):
   - 验证 `LocalCrossEncoderReranker` 暴露标准方法名 `semantic_local_cross_encoder`，并对返回的重排序索引与分值执行精准转发。
3. 网络隔离安全防御 (`test_local_model_client_refuses_remote_endpoint`):
   - 验证 `LocalBGEClient` 在被传入非回环地址（如 "https://example.com"）时抛出 ValueError，杜绝未经授权的网络请求外溢。
4. Milvus 密集与稀疏通道追踪与融合单次性 (`test_milvus_lanes_are_traced_but_only_fused_once`):
   - 验证 Milvus 召回结果在 rankings 审计跟踪中清晰记录密集、稀疏与融合三个通道的命中，且稀疏通道不被错误降级为传统 BM25。
5. 向量库网络连接中断时的优雅降级 (`test_milvus_failure_is_explicit_and_falls_back_to_bm25`):
   - 验证当 Milvus 服务断开或不可用时，检索流水线能够安全降级回退至传统 BM25 词法通道，并在 degradation_reasons 中明确登记标记。
6. 切片元数据逆向对齐 (`test_knowledge_bge_adapter_resolves_metadata_from_database_chunk_id`):
   - 验证知识库服务能够依据数据库切片 ID 准确关联并组装结构化元数据（section_path、parent_id 等）。
7. 元数据批量预加载与 N+1 数据库查询消除 (`test_bulk_metadata_read_avoids_per_chunk_database_round_trips`):
   - 验证 `_chunk_metadata` 采用全量元数据批量缓存优化，多次读取切片元数据时对 `knowledge_chunk_metadata` 表仅发起 1 次 SQL 查询，彻底消除 N+1 性能瓶颈。
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.database import Base


def test_parent_chunks_have_bounded_size_and_child_links() -> None:
    """验证父子分块算法生成的父切片大小有界、子切片完全包含于父切片中且父切片可无损还原原段落"""
    from app.services.chunking import structural_chunks
    text = '# 情绪\n\n' + '低落时保持规律作息。' * 60
    chunks = structural_chunks(text, 'mood.md', 80, 10, parent_size=200)
    assert len({c.parent_id for c in chunks}) > 1
    assert all(len(c.parent_content) <= 200 and c.content in c.parent_content for c in chunks)
    assert ''.join(c.parent_content for i, c in enumerate(chunks) if i == 0 or c.parent_id != chunks[i - 1].parent_id) == text.split('\n\n')[1]


def test_local_cross_encoder_validates_indices_and_has_distinct_method() -> None:
    """验证本地 Cross-Encoder 适配器规范声明方法名，并正确委托底层客户端执行排序"""
    from app.services.retrieval import LocalCrossEncoderReranker
    client = Mock()
    client.rerank.return_value = [(1, 3.0), (0, -2.0)]
    model = LocalCrossEncoderReranker(client)
    assert model.method == 'semantic_local_cross_encoder'
    assert model.rerank('低落', ['甲', '乙']) == [(1, 3.0), (0, -2.0)]


def test_local_model_client_refuses_remote_endpoint() -> None:
    """验证本地模型客户端对非回环远程地址的安全防御阻断，严禁未经授权的外网通信"""
    from apps.offline.local_rag import LocalBGEClient
    with pytest.raises(ValueError):
        LocalBGEClient('https://example.com')


def test_milvus_lanes_are_traced_but_only_fused_once() -> None:
    """验证 Milvus 双路召回在审计追踪中保留独立的密集与稀疏轨迹，且融合排序准确生效"""
    from app.services.knowledge import SearchResult
    from app.services.retrieval import RetrievalRequest, retrieve_upgraded

    a, b = SearchResult(1, 'a', '低落支持', 0.9), SearchResult(2, 'b', '睡眠支持', 0.8)

    class Service:
        """用于模拟 Milvus BGE 多路召回审计轨迹测试的知识服务替身"""
        settings = SimpleNamespace(knowledge_backend='milvus_bge', knowledge_evidence_token_budget=2000)
        vector_store = SimpleNamespace(can_embed=False)

        def _all_chunks(self):
            """返回全量切片列表桩实现（返回空列表以测试召回分支）"""
            return []

        def _retrieve_bge(self, q, k, chunks):
            """模拟返回包含 dense、sparse 和 milvus_fused 三通道的分支召回结果"""
            return {'dense': [a, b], 'sparse': [b, a], 'milvus_fused': [b, a]}

        def _evidence_metadata(self, item):
            """返回空的证据元数据字典桩实现（单测桩实现，无需复杂元数据注入）。"""
            return {}

        def _retrieve_bm25(self, *args):
            """断言稀疏检索不被错误降级为 BM25（触发则测试失败）"""
            raise AssertionError('BGE sparse must not be substituted with BM25')

    rerank = SimpleNamespace(
        method='semantic_local_cross_encoder',
        rerank=lambda q, t: [(i, float(10 - i)) for i in range(len(t))],
    )
    result = retrieve_upgraded(Service(), RetrievalRequest('低落'), reranker=rerank)
    assert result.rankings['0:sparse'] == [2, 1]
    assert result.rankings['0:milvus_fused'] == [2, 1]
    assert result.evidence[0].chunk_id == 2
    assert result.rerank_method == 'semantic_local_cross_encoder'
    assert 'dense_unavailable' not in result.degradation_reasons


def test_milvus_failure_is_explicit_and_falls_back_to_bm25() -> None:
    """验证当 Milvus 向量连接异常时，检索流水线显式捕获故障并优雅降级为 BM25 词法通道"""
    from app.services.knowledge import SearchResult
    from app.services.retrieval import RetrievalRequest, retrieve_upgraded

    class Service:
        """用于模拟 Milvus 服务故障断联并降级为 BM25 的测试替身"""
        settings = SimpleNamespace(knowledge_backend='milvus_bge')
        vector_store = SimpleNamespace(can_embed=False)

        def _all_chunks(self):
            """返回全量切片列表桩实现（空切片模拟，验证降级回退执行分支）。"""
            return []

        def _retrieve_bge(self, *args):
            """模拟 Milvus 网络连接中断并抛出 ConnectionError"""
            raise ConnectionError('offline')

        def _retrieve_bm25(self, *args):
            """模拟降级回退至 BM25 词法通道并返回保底候选结果"""
            return [SearchResult(1, 'a', '心理支持', 1)]

        def _evidence_metadata(self, item):
            """返回空的证据元数据字典桩实现（单测桩实现，无需复杂元数据注入）。"""
            return {}

    result = retrieve_upgraded(Service(), RetrievalRequest('心理'))
    assert result.evidence
    assert any(reason.startswith('milvus_bge_failed') for reason in result.degradation_reasons)


def test_knowledge_bge_adapter_resolves_metadata_from_database_chunk_id() -> None:
    """验证 BGE 适配器在执行多路向量召回时能准确解析切片在数据库中的章节路径元数据"""
    from app.services.knowledge import KnowledgeService

    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        service = KnowledgeService(db, Settings(_env_file=None, knowledge_vector_enabled=False))
        service.ingest('a.md', '# 情绪\n\n低落可以保持作息。')

        def recall(query, k, chunks, metadata):
            """模拟 Milvus 多路召回，并验证切片章节元数据已被准确提取"""
            assert metadata(chunks[0])['section_path'] == ['情绪']
            return {'dense': [], 'sparse': [], 'milvus_fused': []}

        with patch('apps.offline.milvus_bge.get_milvus_store', return_value=SimpleNamespace(recall=recall)):
            service._retrieve_bge('低落', 4, service._all_chunks())


def test_bulk_metadata_read_avoids_per_chunk_database_round_trips() -> None:
    """验证切片元数据查询具备批量内存缓存能力，高频调阅时避免产生 N+1 次数据库往返开销"""
    from app.services.knowledge import KnowledgeService

    engine = create_engine('sqlite://')
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        service = KnowledgeService(
            db,
            Settings(
                _env_file=None,
                knowledge_vector_enabled=False,
                knowledge_chunk_size=40,
                knowledge_chunk_overlap=5,
            ),
        )
        service.ingest('a.md', '# 情绪\n\n' + '低落时保持规律作息。' * 20)
        chunks = service._all_chunks()
        queries = []

        def capture(conn, cursor, statement, parameters, context, executemany):
            """SQLAlchemy 事件监听钩子，捕获针对 knowledge_chunk_metadata 表的 SELECT 语句"""
            if statement.startswith('SELECT') and 'knowledge_chunk_metadata' in statement:
                queries.append(statement)

        event.listen(engine, 'before_cursor_execute', capture)
        for _ in range(2):
            for c in chunks:
                assert service._chunk_metadata(c)['section_path'] == ['情绪']
        event.remove(engine, 'before_cursor_execute', capture)
        assert len(queries) <= 1

        service.ingest('a.md', '# 更新\n\n低落时寻求现实支持。')
        assert service._chunk_metadata(service._all_chunks()[0])['section_path'] == ['更新']
