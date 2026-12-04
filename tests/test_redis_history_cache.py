"""
Redis Agent 历史会话快照缓存单元与边界测试套件 (Redis History Cache Unit & Boundary Tests)

覆盖验收场景：
1. 空会话、短会话、40 条边界：快照存储、校验与完整脱敏恢复
2. 41 条及更长会话：超过上限跳过缓存，不截断历史
3. 新消息提交、旧查询延迟回填：SQL 水位 (lastMessageId) 不一致时严格回源
4. 缓存主动驱逐 (evict)：消息提交和会话隐藏后正确清理
5. 隐私安全：缓存中敏感信息自动脱敏，不留存用户明文隐私
6. 资源限制：超过 256 KiB 超大快照跳过写入
7. 容错与熔断：损坏数据、格式版本不匹配、Redis 异常 5 秒冷却降级
8. 配置开关：REDIS_HISTORY_CACHE_ENABLED 为 False 时完全旁路
9. Runtime 集成：SQL 水位校验、缓存命中免读正文、隐藏/越权防御
"""

import json
import time
import unittest
from unittest.mock import MagicMock, patch

from app.core.config import Settings
from app.services.memory import RedisShortTermMemoryStore
from app.schemas.dtos import AiMessage


class FakeRedisClient:
    """用于测试快照读写的纯内存假 Redis 客户端"""

    def __init__(self):
        self.data: dict[str, str] = {}
        self.ttls: dict[str, int] = {}
        self.fail_next = False

    def get(self, key: str) -> str | None:
        if self.fail_next:
            raise ConnectionError("Redis unreachable")
        return self.data.get(key)

    def set(self, key: str, value: str, ex: int | None = None) -> bool:
        if self.fail_next:
            raise ConnectionError("Redis unreachable")
        self.data[key] = value
        if ex is not None:
            self.ttls[key] = ex
        return True

    def delete(self, key: str) -> int:
        if self.fail_next:
            raise ConnectionError("Redis unreachable")
        return 1 if self.data.pop(key, None) is not None else 0


class RedisHistoryCacheUnitTests(unittest.TestCase):
    def setUp(self):
        self.settings = Settings(
            _env_file=None,
            redis_url="redis://127.0.0.1:6379/0",
            redis_memory_max_messages=40,
            redis_memory_ttl_seconds=3600,
            redis_socket_timeout_seconds=0.2,
            redis_history_cache_enabled=True,
        )
        self.fake_redis = FakeRedisClient()
        self.store = RedisShortTermMemoryStore(self.settings)
        # 注入 fake redis client 避开网络连接
        self.store._client = self.fake_redis

    def test_key_format(self):
        key = self.store._key(101, "sess_abc")
        self.assertEqual(key, "solaceai:history:v2:101:sess_abc")

    def test_empty_session_snapshot(self):
        """验证空会话（0 条消息，水位 0）成功缓存与加载"""
        stored = self.store.store(1, "s_empty", [])
        self.assertTrue(stored)

        # 检查 Redis 原始内容
        raw = self.fake_redis.data["solaceai:history:v2:1:s_empty"]
        payload = json.loads(raw)
        self.assertEqual(payload["schemaVersion"], 2)
        self.assertEqual(payload["userId"], 1)
        self.assertEqual(payload["sessionId"], "s_empty")
        self.assertEqual(payload["lastMessageId"], 0)
        self.assertTrue(payload["complete"])
        self.assertEqual(payload["messages"], [])

        # 正确水位读取
        snapshot = self.store.load(1, "s_empty", latest_message_id=0)
        self.assertIsNotNone(snapshot)
        self.assertEqual(snapshot["messages"], [])

        # 错误水位（SQL 中已有新消息）则未命中
        self.assertIsNone(self.store.load(1, "s_empty", latest_message_id=1))

    def test_short_session_and_boundary_40_messages(self):
        """验证 1~40 条边界内的消息完整缓存与加载"""
        messages_3 = [
            {"id": 1, "role": "user", "content": "你好", "createdAt": "2026-10-20T10:00:00"},
            {"id": 2, "role": "assistant", "content": "你好，请问有什么可以帮你？", "createdAt": "2026-10-20T10:00:01"},
            {"id": 3, "role": "user", "content": "我有点焦虑", "createdAt": "2026-10-20T10:00:02"},
        ]
        self.assertTrue(self.store.store(2, "s_3", messages_3))
        snapshot = self.store.load(2, "s_3", latest_message_id=3)
        self.assertIsNotNone(snapshot)
        self.assertEqual(len(snapshot["messages"]), 3)
        self.assertEqual(snapshot["lastMessageId"], 3)
        self.assertEqual(snapshot["messages"][2]["content"], "我有点焦虑")

        # 40 条临界值
        messages_40 = [
            {"id": i, "role": "user" if i % 2 == 1 else "assistant", "content": f"msg {i}", "createdAt": "t"}
            for i in range(1, 41)
        ]
        self.assertTrue(self.store.store(2, "s_40", messages_40))
        snap_40 = self.store.load(2, "s_40", latest_message_id=40)
        self.assertIsNotNone(snap_40)
        self.assertEqual(len(snap_40["messages"]), 40)
        self.assertEqual(snap_40["lastMessageId"], 40)

    def test_over_limit_41_messages_skips_cache(self):
        """验证 41 条超限长会话跳过写入，不截断尾部"""
        messages_41 = [
            {"id": i, "role": "user", "content": f"msg {i}", "createdAt": "t"}
            for i in range(1, 42)
        ]
        stored = self.store.store(3, "s_41", messages_41)
        self.assertFalse(stored)
        self.assertNotIn("solaceai:history:v2:3:s_41", self.fake_redis.data)

    def test_watermark_mismatch_rejects_stale_cache(self):
        """验证 SQL 水位变更时拒绝旧快照（防止并发延迟回填脏数据）"""
        messages = [{"id": 1, "role": "user", "content": "m1", "createdAt": "t"}]
        self.store.store(4, "s_stale", messages)

        # SQL 最新消息已到 id=2
        snapshot = self.store.load(4, "s_stale", latest_message_id=2)
        self.assertIsNone(snapshot)

    def test_evict_removes_cache(self):
        """验证 evict 主动驱逐缓存"""
        messages = [{"id": 1, "role": "user", "content": "m1", "createdAt": "t"}]
        self.store.store(5, "s_evict", messages)
        self.assertIn("solaceai:history:v2:5:s_evict", self.fake_redis.data)

        self.store.evict(5, "s_evict")
        self.assertNotIn("solaceai:history:v2:5:s_evict", self.fake_redis.data)
        self.assertIsNone(self.store.load(5, "s_evict", latest_message_id=1))

    def test_privacy_sanitization_in_cache(self):
        """验证存入 Redis 的内容必须彻底脱敏，绝不包含原始手机号或邮箱"""
        sensitive_messages = [
            {"id": 1, "role": "user", "content": "电话 13800138000 邮箱 alice@example.com", "createdAt": "t"}
        ]
        self.store.store(6, "s_priv", sensitive_messages)
        raw_json = self.fake_redis.data["solaceai:history:v2:6:s_priv"]
        self.assertNotIn("13800138000", raw_json)
        self.assertNotIn("alice@example.com", raw_json)
        self.assertIn("[已脱敏]", raw_json)

    def test_oversized_payload_skips_cache(self):
        """验证超过 256 KiB 的超大快照跳过写入"""
        huge_text = "x" * (260 * 1024)
        messages = [{"id": 1, "role": "user", "content": huge_text, "createdAt": "t"}]
        stored = self.store.store(7, "s_huge", messages)
        self.assertFalse(stored)
        self.assertNotIn("solaceai:history:v2:7:s_huge", self.fake_redis.data)

    def test_corrupt_data_and_schema_version_fallback(self):
        """验证数据损坏或版本不匹配时安全回源（返回 None）"""
        key = self.store._key(8, "s_corrupt")

        # 非法 JSON
        self.fake_redis.data[key] = "not a json"
        self.assertIsNone(self.store.load(8, "s_corrupt", 1))

        # schemaVersion 不匹配
        self.fake_redis.data[key] = json.dumps({"schemaVersion": 1, "userId": 8, "sessionId": "s_corrupt", "lastMessageId": 1, "complete": True, "messages": []})
        self.assertIsNone(self.store.load(8, "s_corrupt", 1))

        # userId 不匹配
        self.fake_redis.data[key] = json.dumps({"schemaVersion": 2, "userId": 999, "sessionId": "s_corrupt", "lastMessageId": 1, "complete": True, "messages": []})
        self.assertIsNone(self.store.load(8, "s_corrupt", 1))

        # 消息未排序（乱序）
        disordered = [
            {"id": 5, "role": "user", "content": "a", "createdAt": "t"},
            {"id": 3, "role": "user", "content": "b", "createdAt": "t"},
        ]
        self.fake_redis.data[key] = json.dumps({"schemaVersion": 2, "userId": 8, "sessionId": "s_corrupt", "lastMessageId": 5, "complete": True, "messages": disordered})
        self.assertIsNone(self.store.load(8, "s_corrupt", 5))

    def test_circuit_breaker_5s_cooldown_on_redis_error(self):
        """验证 Redis 操作异常后进入 5 秒冷却熔断，直接回源走 SQL"""
        self.fake_redis.fail_next = True
        # 触发异常
        res = self.store.load(9, "s_err", 1)
        self.assertIsNone(res)
        self.assertTrue(self.store.is_in_cooldown())

        # 即使底层恢复，5 秒内依然不访问 Redis
        self.fake_redis.fail_next = False
        self.assertIsNone(self.store.load(9, "s_err", 1))

    def test_switch_disabled_skips_redis(self):
        """验证配置开关关闭时直接禁用 Redis"""
        disabled_settings = self.settings.model_copy()
        disabled_settings.redis_history_cache_enabled = False
        disabled_store = RedisShortTermMemoryStore(disabled_settings)
        disabled_store._client = self.fake_redis

        self.assertFalse(disabled_store.store(10, "s_off", []))
        self.assertIsNone(disabled_store.load(10, "s_off", 0))


class RedisHistoryRuntimeIntegrationTests(unittest.TestCase):
    """验证 Agent Runtime 与 SQL 水位、缓存命中及主动失效的端到端集成测试"""

    def setUp(self):
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.core.database import Base
        from app.models.entities import UserAccount, ChatSession, ChatMessage

        self.engine = create_engine("sqlite://")
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)

        self.settings = Settings(
            _env_file=None,
            ai_provider="mock",
            redis_url="redis://127.0.0.1:6379/0",
            redis_memory_max_messages=40,
            redis_history_cache_enabled=True,
            tool_queue_enabled=False,
        )

        self.user = UserAccount(id=1, username="student", display_name="Student", password_hash="hash")
        self.user2 = UserAccount(id=2, username="other", display_name="Other", password_hash="hash")
        self.session = ChatSession(id=1, public_id="sess_integration", user_id=1, title="Test")
        self.db.add_all([self.user, self.user2, self.session])
        self.db.commit()

        self.fake_redis = FakeRedisClient()
        self.store = RedisShortTermMemoryStore(self.settings)
        self.store._client = self.fake_redis

    def tearDown(self):
        self.db.close()
        self.engine.dispose()

    def test_runtime_cache_miss_then_hit_lifecycle(self):
        """验证初次未命中回填快照，再次运行直接命中快照且内容一致"""
        from app.models.entities import ChatMessage
        from app.agents.graph_runtime import GraphAgentRuntime
        from app.schemas.dtos import ChatRequest

        # 插入 2 条历史消息
        self.db.add_all([
            ChatMessage(id=1, session_id=1, user_id=1, role="USER", content="第一句话"),
            ChatMessage(id=2, session_id=1, user_id=1, role="ASSISTANT", content="收到"),
        ])
        self.db.commit()

        runtime = GraphAgentRuntime(self.db, self.settings, redis_memory=self.store)

        # 1. 首次运行：缓存未命中，回源 SQL 并回填快照
        self.assertIsNone(self.store.load(1, "sess_integration", 2))
        outcome1 = runtime.run(self.user, self.session, "第三句话", "第三句话")
        self.assertIsNotNone(outcome1)

        # 快照应该已被成功写入 Redis，且水位为 2
        cached = self.store.load(1, "sess_integration", 2)
        self.assertIsNotNone(cached)
        self.assertEqual(len(cached["messages"]), 2)
        self.assertEqual(cached["messages"][0]["content"], "第一句话")
        self.assertEqual(cached["messages"][1]["content"], "收到")

        # 2. 再次运行相同的历史（无新消息入库前）：直接命中快照
        outcome2 = runtime.run(self.user, self.session, "再次咨询", "再次咨询")
        self.assertIsNotNone(outcome2)

    def test_harness_commit_evicts_cache(self):
        """验证新消息写入提交后主动驱逐快照，保持与 SQL 水位一致"""
        from app.agents.harness import SolaceAIAgentHarness
        from app.core.enums import MessageRole

        # 先假造一份旧快照
        self.store.store(1, "sess_integration", [{"id": 1, "role": "user", "content": "hello", "createdAt": "t"}])
        self.assertIsNotNone(self.store.load(1, "sess_integration", 1))

        harness = SolaceAIAgentHarness(self.db, self.settings)
        harness.memory = self.store

        # 写入一条新消息并提交
        harness.save_message(self.user, self.session, MessageRole.USER, "新输入内容")

        # 验证缓存已被主动驱逐
        self.assertIsNone(self.store.load(1, "sess_integration", 1))

    def test_conversation_hide_evicts_cache_and_blocks_runtime(self):
        """验证会话隐藏后驱逐快照，且 Runtime 禁止越权/隐藏会话加载"""
        from app.services.conversations import ConversationService
        from app.agents.graph_runtime import GraphAgentRuntime
        from app.schemas.dtos import ChatRequest

        self.store.store(1, "sess_integration", [{"id": 1, "role": "user", "content": "hello", "createdAt": "t"}])
        self.assertIsNotNone(self.store.load(1, "sess_integration", 1))

        # 隐藏会话
        conv_service = ConversationService(self.db)
        with patch("app.core.config.get_settings", return_value=self.settings):
            with patch("app.services.memory.RedisShortTermMemoryStore", return_value=self.store):
                conv_service.hide(1, "sess_integration")

        # 缓存应已被删除
        self.assertIsNone(self.store.load(1, "sess_integration", 1))

        # Runtime 加载隐藏会话必须拒绝 (ValueError)
        runtime = GraphAgentRuntime(self.db, self.settings, redis_memory=self.store)
        with self.assertRaises(ValueError):
            runtime.run(self.user, self.session, "test", "test")

    def test_long_session_over_40_messages_does_not_cache(self):
        """验证当会话消息超过 40 条时，不缓存尾部窗口，全部回源 SQL 保持摘要完整"""
        from app.models.entities import ChatMessage
        from app.agents.graph_runtime import GraphAgentRuntime
        from app.schemas.dtos import ChatRequest

        # 插入 42 条消息
        rows = [
            ChatMessage(id=i, session_id=1, user_id=1, role="USER", content=f"msg {i}")
            for i in range(1, 43)
        ]
        self.db.add_all(rows)
        self.db.commit()

        runtime = GraphAgentRuntime(self.db, self.settings, redis_memory=self.store)
        outcome = runtime.run(self.user, self.session, "第 43 句话", "第 43 句话")
        self.assertIsNotNone(outcome)

        # 超过 40 条，不写入 Redis
        self.assertIsNone(self.store.load(1, "sess_integration", 42))
