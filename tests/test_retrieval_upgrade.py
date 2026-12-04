"""
SolaceAI 结构化检索增强与 RAG 流水线升级单元测试 (Upgraded Retrieval & RAG Pipeline Tests)

本测试模块验证现代 RAG 检索体系的核心算法与安全控制：
1. 结构化 Markdown 切片与层级元数据 (`test_structural_chunks_keep_heading_and_parent`):
   - 验证标题层级树解析（section_path: ('学习', '考试')）、父段落唯一标识（parent_id）及内容标题脱除。
2. 多查询扩展与 RRF 倒数排名融合去重 (`test_rrf_deduplicates_and_preserves_original_query`):
   - 验证多路子查询执行（原查询 + 独立重写查询 + 衍生子查询），倒数排名融合（RRF）加权计算与跨查询候选集去重。
3. 查询改写与语义重排故障优雅降级 (`test_failed_rewrite_and_rerank_fall_back_with_budget`):
   - 验证在改写服务不可用或 Cross-Encoder 语义重排抛出异常时，流水线自动降级回退至纯词法 BM25 初排，并在降级原因中记录追踪标记。
4. 查询改写防幻觉与实体伪造校验 (`test_untrusted_rewrite_cannot_invent_dates_or_identity`):
   - 验证非法改写包含未在对话历史中出现的时间、人名等伪造实体时，改写结果被安全门禁拦截拒绝。
5. 语义重排服务响应格式防御 (`test_semantic_response_rejects_duplicate_indexes`):
   - 验证远程 Cross-Encoder 返回重复 index 索引时抛出 ValueError，防止排序数组越界或逻辑污染。
6. 嵌入预算守卫 (`EmbeddingBudgetTests`):
   - 验证未授权付费调用时，ChromaKnowledgeStore 向量计算在发起 HTTP 传输前被拦截。
7. 知识库摄入幂等性与上下文前缀生成 (`KnowledgeIntegrationTests`):
   - 验证重复摄入相同文档时命中快速缓存保持幂等；验证父段落级别上下文前缀（Contextual Retrieval）仅调用一次并在重新摄入时保持稳定 UID。
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace


class RetrievalUpgradeTests(unittest.TestCase):
    """
    SolaceAI 结构化切片、多查询 RRF 融合与 Cross-Encoder 重排序流水线单元测试套件

    验证知识库切片层级保留、倒数排名融合去重、查询改写安全门禁及服务优雅降级机制。
    """

    def test_structural_chunks_keep_heading_and_parent(self) -> None:
        """验证结构化切片保留标题路径层级、共享父块 ID 并剥离 Markdown 标题标记"""
        from app.services.chunking import structural_chunks
        chunks = structural_chunks('# 学习\n\n## 考试\n\n' + '压力处理。' * 20, 'stress.md', 40, 5)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0].section_path, ('学习', '考试'))
        self.assertEqual(chunks[0].parent_id, chunks[1].parent_id)
        self.assertNotIn('#', chunks[0].content)
        self.assertEqual(chunks[0].document_version, chunks[-1].document_version)

    def test_rrf_deduplicates_and_preserves_original_query(self) -> None:
        """验证多查询 RRF 倒数排名融合保留原始查询、去重候选切片并输出完整排序轨迹"""
        from app.services.knowledge import SearchResult
        from app.services.retrieval import RetrievalRequest, retrieve_upgraded

        calls = []
        a, b = SearchResult(1, 'a', '焦虑缓解', 0.8), SearchResult(2, 'b', '睡眠改善', 0.3)

        class Service:
            """用于模拟多路召回（向量与 BM25）的知识服务测试替身"""
            settings = SimpleNamespace(knowledge_rewrite_enabled=True, knowledge_evidence_token_budget=20)
            vector_store = SimpleNamespace(can_embed=True)

            def _retrieve_vector(self, query, k):
                """记录传入的查询词并返回固定的模拟向量候选结果切片列表（用于验证多路召回）。"""
                calls.append(query)
                return [a, b]

            def _retrieve_bm25(self, query, k, chunks):
                """模拟词法 BM25 检索，返回相反顺序的切片候选集"""
                return [b, a]

            def _all_chunks(self):
                """返回空的基础切片全集列表（单测桩实现，无需提供全量文档数据）。"""
                return []

            def _evidence_metadata(self, item):
                """返回空的证据块元数据字典（单测桩实现，无需复杂元数据注入）。"""
                return {}

        result = retrieve_upgraded(
            Service(),
            RetrievalRequest('焦虑', history=('最近睡眠不好',)),
            rewrite_client=lambda q, h: {'standalone_query': '焦虑睡眠', 'subqueries': ['睡眠', '焦虑', '额外']},
        )
        self.assertEqual(calls, ['焦虑', '焦虑睡眠', '睡眠'])
        self.assertEqual(len(result.evidence), 2)
        self.assertEqual(result.rerank_method, 'lexical_fallback')
        self.assertEqual(len(result.rankings), 6)

    def test_failed_rewrite_and_rerank_fall_back_with_budget(self) -> None:
        """验证改写与重排服务异常时优雅回退至词法检索，并受到证据 Token 预算截断"""
        from app.services.knowledge import SearchResult
        from app.services.retrieval import RetrievalRequest, retrieve_upgraded

        class Service:
            """用于模拟向量服务离线及仅词法可用的异常降级测试替身"""
            settings = SimpleNamespace(knowledge_rewrite_enabled=True, knowledge_evidence_token_budget=4)
            vector_store = SimpleNamespace(can_embed=False, error='offline')

            def _retrieve_bm25(self, q, k, chunks):
                """模拟 BM25 降级检索，返回长文本切片测试预算截断"""
                return [SearchResult(1, 'a', '焦虑' * 20, 1)]

            def _all_chunks(self):
                """返回空的基础切片全集列表（单测桩实现，验证纯词法降级行为）。"""
                return []

            def _evidence_metadata(self, item):
                """返回空的证据块元数据字典（单测桩实现，无需复杂元数据注入）。"""
                return {}

        class Broken:
            """模拟故障重排服务的测试替身（在调用时始终抛出运行时异常）"""
            def rerank(self, *args):
                """模拟 Cross-Encoder 语义重排服务发生运行时宕机异常"""
                raise RuntimeError('service down')

        def broken(*args):
            """模拟改写模型服务发生语法或解析错误的测试替身（始终抛出 ValueError）"""
            raise ValueError('bad rewrite')

        result = retrieve_upgraded(Service(), RetrievalRequest('焦虑'), rewrite_client=broken, reranker=Broken())
        self.assertEqual(result.queries, ['焦虑'])
        self.assertLessEqual(len(result.evidence[0].content), 4)
        self.assertIn('rewrite_failed', result.degradation_reasons)
        self.assertIn('semantic_rerank_failed', result.degradation_reasons)

    def test_untrusted_rewrite_cannot_invent_dates_or_identity(self) -> None:
        """验证安全规则拦截包含未授权实体或日期的不可信改写查询"""
        from app.services.retrieval import validate_rewrite
        self.assertFalse(validate_rewrite('我最近压力大', (), '张三于2026年10月患有抑郁症'))
        self.assertTrue(validate_rewrite('我考试压力大', ('最近失眠',), '考试压力与失眠'))

    def test_semantic_response_rejects_duplicate_indexes(self) -> None:
        """
        验证远程 Cross-Encoder 重排序接口返回重复候选索引时抛出 ValueError，防止排序数组越界与状态污染。
        """
        from app.services.retrieval import validate_rerank_response
        with self.assertRaises(ValueError):
            validate_rerank_response({'results': [{'index': 0, 'relevance_score': 0.9}, {'index': 0, 'relevance_score': 0.8}]}, 2)


class EmbeddingBudgetTests(unittest.TestCase):
    """
    向量嵌入与大模型付费 API 额度与预算熔断测试套件

    验证在付费 API 开关关闭或配额耗尽时，系统严格执行本地拦截，杜绝产生未经授权的网络调用。
    """

    def test_remote_embedding_disabled_before_http(self) -> None:
        """验证未开启付费开关时向量计算在发起网络请求前被阻断"""
        from unittest.mock import patch
        from app.core.config import Settings
        from app.services.api_budget import BudgetExceeded
        from apps.online.vector_store import ChromaKnowledgeStore

        store = object.__new__(ChromaKnowledgeStore)
        store.settings = Settings(paid_api_enabled=False, embedding_base_url="https://example.com/v1")
        with patch('apps.online.vector_store.httpx.post') as post:
            with self.assertRaises(BudgetExceeded):
                store._embed(['焦虑'])
            post.assert_not_called()


class KnowledgeIntegrationTests(unittest.TestCase):
    """
    知识库结构化切片摄入、元数据持久化与上下文前缀集成测试套件

    验证从 Markdown 文档解析到 SQLite/MySQL 元数据表插入、版本幂等性及 Contextual Retrieval 前缀生成。
    """

    def test_structural_ingest_metadata_parent_dedup_and_idempotency(self) -> None:
        """验证结构化摄入、元数据表同步插入、重复摄入幂等及父切片去重"""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.core.config import Settings
        from app.core.database import Base
        from app.models.entities import KnowledgeChunkMetadata
        from app.services.knowledge import KnowledgeService
        from app.services.retrieval import RetrievalRequest

        engine = create_engine('sqlite:///:memory:')
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            settings = Settings(knowledge_vector_enabled=False, knowledge_retrieval_mode='upgraded', knowledge_chunk_size=30, knowledge_chunk_overlap=4)
            service = KnowledgeService(db, settings)
            count = service.ingest('study.md', '# 学习\n\n## 焦虑\n\n' + '考试焦虑时可以练习呼吸。' * 12)
            self.assertEqual(db.query(KnowledgeChunkMetadata).count(), count)
            self.assertEqual(service.ensure_source('study.md', '# 学习\n\n## 焦虑\n\n' + '考试焦虑时可以练习呼吸。' * 12), count)
            result = service.retrieve_request(RetrievalRequest('考试焦虑'))
            self.assertEqual(len(result.evidence), 1)
            self.assertEqual(result.evidence[0].metadata['section_path'], ['学习', '焦虑'])
            service.ingest('study.md', '# 新版\n\n考试焦虑可以寻求帮助。')
            self.assertEqual(db.query(KnowledgeChunkMetadata).count(), 1)

    def test_contextual_prefix_cached_once_per_parent_and_keeps_original(self) -> None:
        """验证上下文增强前缀按父段落缓存仅生成一次，且不污染原始父块文本"""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.core.config import Settings
        from app.core.database import Base
        from app.models.entities import KnowledgeChunkMetadata
        from app.services.knowledge import KnowledgeService

        engine = create_engine('sqlite:///:memory:')
        Base.metadata.create_all(engine)
        calls = []
        with Session(engine) as db:
            service = KnowledgeService(
                db,
                Settings(
                    _env_file=None,
                    knowledge_vector_enabled=False,
                    knowledge_retrieval_mode='upgraded',
                    knowledge_contextual_enabled=True,
                    knowledge_chunk_size=30,
                    knowledge_chunk_overlap=4,
                ),
            )

            def prefix(source, path, paragraph):
                """模拟上下文前缀生成客户端，记录调用来源并返回固定测试前缀"""
                calls.append(source)
                return '检索上下文'

            service.contextual_client = prefix
            text = '# 考试\n\n' + '考试焦虑呼吸练习。' * 20
            service.ingest('a.md', text)
            rows = db.query(KnowledgeChunkMetadata).all()
            self.assertGreater(len(rows), 1)
            self.assertEqual(calls, ['a.md'])
            self.assertEqual(rows[0].contextual_prefix, '检索上下文')
            self.assertNotIn('检索上下文', rows[0].parent_content)
            uid = rows[0].chunk_uid
            service.ingest('a.md', text)
            self.assertEqual(db.query(KnowledgeChunkMetadata).first().chunk_uid, uid)


if __name__ == '__main__':
    unittest.main()


def test_rrf_uses_ranks_and_preserves_first_node():
    import pytest
    from llama_index.core.schema import NodeWithScore, TextNode
    from app.services.retrieval import RRFFusion

    def hit(key, score, text):
        return NodeWithScore(node=TextNode(id_=key, text=text), score=score)

    dense = [hit('a', .99, 'first'), hit('b', .01, 'second')]
    sparse = [hit('b', 100, 'other'), hit('a', 50, 'other')]
    fused = RRFFusion().fuse([dense, [], sparse])
    assert [row.node.node_id for row in fused] == ['a', 'b']
    assert [row.score for row in fused] == pytest.approx([1/61 + 1/62] * 2)
    assert fused[0].node.text == 'first'
    assert dense[0].score == .99
    assert RRFFusion().fuse([[], []]) == []
    assert len(RRFFusion().fuse([dense], top_k=1)) == 1
    with pytest.raises(ValueError):
        RRFFusion(k=0)


def test_milvus_fused_lane_is_not_fused_again_with_diagnostic_lanes():
    import pytest
    from app.services.knowledge import SearchResult
    from app.services.retrieval import RetrievalRequest, retrieve_upgraded

    class Service:
        settings = SimpleNamespace(knowledge_backend='milvus_bge', knowledge_vector_enabled=True)
        vector_store = SimpleNamespace(can_embed=False)
        def _all_chunks(self):
            return []
        def _evidence_metadata(self, item):
            return {}
        def _retrieve_bge(self, query, top_k, chunks):
            hit = SearchResult(1, 'source', '考试焦虑', .9)
            return {'milvus_dense': [hit], 'milvus_sparse': [hit], 'milvus_fused': [hit, hit]}

    result = retrieve_upgraded(Service(), RetrievalRequest('考试焦虑'))
    assert result.fused_scores == pytest.approx({'1': 1/61})
    assert all(ids == [1] for ids in result.rankings.values())
    assert len(result.evidence) == 1


def test_empty_milvus_response_returns_empty_evidence():
    from app.services.retrieval import RetrievalRequest, retrieve_upgraded
    service = SimpleNamespace(
        settings=SimpleNamespace(knowledge_backend='milvus_bge', knowledge_vector_enabled=True),
        vector_store=SimpleNamespace(can_embed=False),
        _all_chunks=lambda: [], _retrieve_bge=lambda *args: {},
    )
    result = retrieve_upgraded(service, RetrievalRequest('考试焦虑'))
    assert result.evidence == []
    assert result.fused_scores == {}
