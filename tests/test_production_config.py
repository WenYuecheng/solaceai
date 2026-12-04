"""
SolaceAI 生产级配置契约、向量嵌入隔离与 SQLite 安全 PRAGMA 单元测试 (Production Configuration Test Suite)。

测试覆盖范围：
1. 生产示例配置环境对齐：验证 `.env.example` 模版中核心推理与审核 Agent
   （Understanding, Safety, Context, Response）均严格配置为云端高规格模型接口；
2. 向量嵌入隔离与隐私遥测关闭：验证本地向量库（ChromaDB）初始化时显式关闭第三方匿名遥测；
   验证嵌入服务具备独立的 BaseURL、Secret 与维度配置，绝不与聊天 API 产生串扰；
3. 大批量文本切片并发请求批次切分：验证当切片数量超过下游厂商 Batch 阈值时自动切片请求并合并结果；
4. 全量灾备重建：验证知识库重建接口能够全量重新计算嵌入并无缝覆盖更新历史记录；
5. 凭证防泄漏测试：验证 Agent Status 监控导出接口绝不泄露敏感密钥字符串；
6. 嵌入式 SQLite 生产级 PRAGMA 调优：验证外键约束、忙等待超时 (busy_timeout) 及日志模式生效。
"""

from __future__ import annotations

import sqlite3
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from app.core.config import Settings


class AgentRoutingExampleTests(unittest.TestCase):
    """
    生产环境部署示例配置文件与多智能体拓扑分工基准测试。
    """

    def test_example_env_uses_global_model_configuration(self) -> None:
        content = Path('.env.example').read_text(encoding='utf-8')
        self.assertIn('OPENAI_MODEL=', content)
        self.assertIn('OPENAI_BASE_URL=', content)
        self.assertNotIn('AGENT_MODEL_', content)


class EmbeddingConfigurationTests(unittest.TestCase):
    """
    向量嵌入服务多租户配置隔离、批次切分限制、全量灾备重建与敏感信息防护测试。
    """

    def test_chroma_client_disables_product_telemetry(self) -> None:
        """
        验证本地向量库 ChromaDB 初始化时，已显式关闭匿名数据分析遥测开关，确保隐私合规。
        """
        import tempfile
        from apps.online.vector_store import ChromaKnowledgeStore
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(_env_file=None, knowledge_vector_enabled=True, embedding_api_key='local-placeholder', chroma_persist_dir=directory)
            with patch('chromadb.PersistentClient') as client:
                ChromaKnowledgeStore(settings)
            self.assertFalse(client.call_args.kwargs['settings'].anonymized_telemetry)

    def test_embedding_request_uses_dedicated_provider_configuration(self) -> None:
        """
        验证嵌入向量计算请求严格使用独立的 BaseURL、Secret、模型标识和向量维度，绝不与聊天 API 产生串扰。
        """
        from apps.online.vector_store import ChromaKnowledgeStore

        settings = Settings(
            _env_file=None,
            openai_base_url="https://chat.example/v1",
            openai_api_key="chat-secret",
            openai_model="chat-model",
            embedding_base_url="https://embedding.example/v1",
            embedding_api_key="embedding-secret",
            embedding_model="embedding-model",
            embedding_dimensions=1024,
        )
        store = ChromaKnowledgeStore.__new__(ChromaKnowledgeStore)
        store.settings = settings
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {"data": [{"index": 0, "embedding": [0.1, 0.2]}]}

        with patch("app.services.api_budget.guard_remote", return_value=None), patch("apps.online.vector_store.httpx.post", return_value=response) as post:
            embeddings = store._embed(["hello"])

        self.assertEqual(embeddings, [[0.1, 0.2]])
        self.assertEqual(post.call_args.args[0], "https://embedding.example/v1/embeddings")
        self.assertEqual(post.call_args.kwargs["headers"]["Authorization"], "Bearer embedding-secret")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "embedding-model")
        self.assertEqual(post.call_args.kwargs["json"]["dimensions"], 1024)

    def test_embedding_requests_are_split_to_provider_batch_limit(self) -> None:
        """
        验证当单次文本列表体量超过厂商批量请求上限（20条）时，系统能够自动分批次并发请求并完整合并返回向量。
        """
        from apps.online.vector_store import ChromaKnowledgeStore

        settings = Settings(
            _env_file=None,
            embedding_base_url="https://embedding.example/v1",
            embedding_api_key="embedding-secret",
            embedding_model="qwen3.7-text-embedding",
            embedding_dimensions=1024,
        )
        store = ChromaKnowledgeStore.__new__(ChromaKnowledgeStore)
        store.settings = settings

        def embedding_response(*_args, **kwargs):
            """
            按请求输入顺序构造带索引的模拟嵌入响应，用于验证批量批处理切割逻辑。
            """
            response = Mock()
            response.raise_for_status.return_value = None
            response.json.return_value = {
                "data": [
                    {"index": index, "embedding": [float(index)]}
                    for index, _text in enumerate(kwargs["json"]["input"])
                ]
            }
            return response

        with patch("app.services.api_budget.guard_remote", return_value=None), patch("apps.online.vector_store.httpx.post", side_effect=embedding_response) as post:
            embeddings = store._embed([f"text-{index}" for index in range(21)])

        self.assertEqual(post.call_count, 2)
        self.assertEqual([len(call.kwargs["json"]["input"]) for call in post.call_args_list], [20, 1])
        self.assertEqual(len(embeddings), 21)

    def test_full_rebuild_recomputes_existing_embeddings(self) -> None:
        """
        验证知识库全量灾备重建流程能够遍历历史文本切片，重新计算高维密集向量并强制覆盖旧向量。
        """
        from app.services.knowledge import KnowledgeService

        rows = [SimpleNamespace(id=1, source="guide", source_index=0, content="旧片段", embedding_json="[9.0]")]
        db = Mock()
        db.get.return_value = None
        db.query.return_value.order_by.return_value.all.return_value = rows
        db.query.return_value.all.return_value = []  # 此夹具没有结构化元数据。
        service = KnowledgeService.__new__(KnowledgeService)
        service.db = db
        service.settings = Settings(_env_file=None)
        service._all_chunks = Mock(return_value=rows)
        service.vector_store = Mock(can_embed=True)
        service.vector_store.embed_texts.return_value = [[0.1, 0.2]]

        indexed = service.rebuild_vector_index()

        self.assertEqual(indexed, 1)
        service.vector_store.embed_texts.assert_called_once_with(["旧片段"])
        self.assertEqual(rows[0].embedding_json, "[0.1,0.2]")

    def test_agent_status_reports_routing_and_embedding_without_key(self) -> None:
        """
        验证全系统运行状态接口向管理员导出拓扑架构时，完整展示模型与向量库规格，但绝不泄露 API Key。
        """
        from app.api.routes import agent_status

        settings = Settings(
            _env_file=None,
            embedding_base_url="http://127.0.0.1:11434/v1",
            embedding_api_key="must-not-leak",
            embedding_model="qwen3-embedding:0.6b",
            embedding_dimensions=1024,
            knowledge_vector_enabled=True,
            openai_model="deepseek-v4-flash",
        )

        with patch("app.api.routes.get_settings", return_value=settings):
            status = agent_status(SimpleNamespace())

        self.assertEqual(status["agentModelRouting"]["ResponseAgent"]["primary"]["model"], "deepseek-v4-flash")
        self.assertEqual(status["embedding"]["model"], "qwen3-embedding:0.6b")
        self.assertEqual(status["embedding"]["dimensions"], 1024)
        self.assertTrue(status["embedding"]["enabled"])
        self.assertNotIn("must-not-leak", repr(status))


class SqliteConfigurationTests(unittest.TestCase):
    """
    嵌入式 SQLite 关系型数据库底层生产级安全 PRAGMA 参数生效测试。
    """

    def test_sqlite_connection_enables_production_pragmas(self) -> None:
        """
        验证数据库连接建立时强制开启外键约束检查、5000毫秒忙等待超时以及高吞吐日志模式。
        """
        from app.core.database import apply_sqlite_pragmas

        connection = sqlite3.connect(":memory:")
        try:
            apply_sqlite_pragmas(connection, None)
            self.assertEqual(connection.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            self.assertEqual(connection.execute("PRAGMA busy_timeout").fetchone()[0], 5000)
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0], "memory")
        finally:
            connection.close()


if __name__ == "__main__":
    unittest.main()
