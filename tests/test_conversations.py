"""
SolaceAI 会话管理服务与端点单元测试 (Conversation Service & API Security Unit Tests)

本测试模块验证会话管理层（ConversationService）与对应 API 路由的安全边界、数据隔离与脱敏机制：
1. 列表分页、归属隔离与 PII 脱敏 (`test_list_is_owned_paginated_and_sanitized`):
   - 验证用户仅能获取自己归属的会话列表，越权会话被完全隔离。
   - 验证会话标题中包含的手机号等敏感信息经过自动清洗脱敏。
2. 会话详情公开角色过滤与消息脱敏 (`test_detail_exposes_only_owned_public_roles_and_sanitizes`):
   - 详情接口仅暴露 user 与 assistant 角色的公开对话，系统级提示词（SYSTEM）严格屏蔽不向前端泄露。
   - 用户输入中包含的邮箱等隐私字段自动被脱敏标记 `[已脱敏]` 替换。
3. 越权访问防御 (`test_other_user_cannot_read_or_delete`):
   - 验证用户 1 尝试查看或删除用户 2 的会话时，统一返回 404 Not Found（避免以 403 形式泄露资源存在性）。
4. 软删除与合规审计留痕 (`test_hide_keeps_audit_messages_but_blocks_history_and_reuse`):
   - 隐藏（软删除）会话后，普通列表和详情中不再展现，但底层原始消息及心理评估报告被安全保留供心理危机合规审计追溯。
5. 路由端点参数边界与身份认证 (`ConversationRouteTests`):
   - 验证 limit [1..50]、offset >= 0 的参数合法性校验及未经登录访问返回 401 Unauthorized。
"""

from __future__ import annotations

import unittest
from fastapi import HTTPException
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from app.core.database import Base
from app.models.entities import ChatMessage, ChatSession, PsychologicalReport, UserAccount
from app.services.conversations import ConversationService


class ConversationTests(unittest.TestCase):
    """
    会话管理服务底层业务逻辑与多租户用户数据隔离单元测试套件

    验证会话归属严格隔离、分页参数校验、敏感 PII 数据脱敏、软删除隐藏与防越权读取。
    """

    def setUp(self) -> None:
        """初始化内存 SQLite 数据库与跨用户测试数据集"""
        self.engine = create_engine('sqlite://')
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.db.add_all([
            UserAccount(id=1, username='one', display_name='One', password_hash='x'),
            UserAccount(id=2, username='two', display_name='Two', password_hash='x'),
        ])
        self.db.flush()
        self.db.add_all([
            ChatSession(id=1, public_id='own', user_id=1, title='电话13800138000'),
            ChatSession(id=2, public_id='other', user_id=2, title='Other'),
        ])
        self.db.flush()
        self.db.add_all([
            ChatMessage(session_id=1, user_id=1, role='USER', content='a@example.com'),
            ChatMessage(session_id=1, user_id=1, role='ASSISTANT', content='听到了'),
            ChatMessage(session_id=1, user_id=1, role='SYSTEM', content='private prompt'),
            ChatMessage(session_id=1, user_id=2, role='USER', content='foreign'),
        ])
        self.db.add(PsychologicalReport(
            user_id=1, session_id=1, content='audit original', intent='RISK',
            emotion='HIGH_RISK', emotion_score=4, risk_level='HIGH', _legacy_confidence=0.95, summary='audit',
        ))
        self.db.commit()
        self.service = ConversationService(self.db)

    def tearDown(self) -> None:
        """
        清理当前单元测试用例的数据库会话并释放内存 SQLite 数据库引擎资源。
        """
        self.db.close()
        self.engine.dispose()

    def test_list_is_owned_paginated_and_sanitized(self) -> None:
        """验证会话列表严格按用户隔离、支持标准分页且标题 PII 自动脱敏"""
        result = self.service.list(1, limit=1, offset=0)
        self.assertEqual(result['total'], 1)
        self.assertEqual(result['items'][0]['sessionId'], 'own')
        self.assertNotIn('13800138000', result['items'][0]['title'])
        self.assertEqual(self.service.list(1, limit=1, offset=1)['items'], [])

    def test_detail_exposes_only_owned_public_roles_and_sanitizes(self) -> None:
        """验证会话详情仅向前端暴露属于当前用户的公开角色消息并执行内容脱敏"""
        result = self.service.detail(1, 'own')
        self.assertEqual([m['role'] for m in result['messages']], ['user', 'assistant'])
        self.assertEqual(result['messages'][0]['content'], '[已脱敏]')

    def test_other_user_cannot_read_or_delete(self) -> None:
        """验证跨用户越权读取或删除他人会话时统一返回 404"""
        for action in (self.service.detail, self.service.hide):
            with self.assertRaises(HTTPException) as error:
                action(1, 'other')
            self.assertEqual(error.exception.status_code, 404)

    def test_hide_keeps_audit_messages_but_blocks_history_and_reuse(self) -> None:
        """验证软删除隐藏会话后普通查询被屏蔽，但数据库审计数据完整保留"""
        self.service.hide(1, 'own')
        self.assertTrue(self.service.is_hidden(1, 1))
        self.assertEqual(self.service.list(1)['items'], [])
        self.assertEqual(len(self.db.scalars(select(ChatMessage)).all()), 4)
        self.assertIsNotNone(self.db.get(ChatSession, 1))
        self.assertEqual(self.db.scalar(select(PsychologicalReport)).content, 'audit original')
        with self.assertRaises(HTTPException):
            self.service.detail(1, 'own')


class ConversationRouteTests(unittest.TestCase):
    """
    会话 HTTP 接口路由权限、身份认证拦截与参数校验测试套件

    验证 FastAPI 路由层分页边界校验、登录状态拦截以及会话软删除端点交互。
    """

    def setUp(self) -> None:
        """
        初始化 FastAPI 测试应用实例、挂载会话路由并注入模拟认证用户与数据库会话。
        """
        from fastapi import FastAPI
        from fastapi.testclient import TestClient
        from sqlalchemy.pool import StaticPool
        from app.api.conversation_routes import router
        from app.core.database import get_db
        from app.core.security import current_user

        self.engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.user = UserAccount(id=1, username='one', display_name='One', password_hash='x')
        self.db.add(self.user)
        self.db.flush()
        self.db.add(ChatSession(public_id='owned', user_id=1, title='Owned'))
        self.db.commit()
        self.app = FastAPI()
        self.app.include_router(router)
        self.app.dependency_overrides[get_db] = lambda: self.db
        self.app.dependency_overrides[current_user] = lambda: self.user
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        """
        清理 HTTP 路由测试客户端、关闭数据库会话并释放底层引擎连接池。
        """
        self.client.close()
        self.db.close()
        self.engine.dispose()

    def test_endpoint_pagination_bounds_and_ownership(self) -> None:
        """验证分页参数边界 [limit<=50, offset>=0] 与删除端点行为"""
        self.assertEqual(self.client.get('/api/sessions?limit=51').status_code, 422)
        self.assertEqual(self.client.get('/api/sessions?offset=-1').status_code, 422)
        self.assertEqual(self.client.get('/api/sessions').json()['items'][0]['sessionId'], 'owned')
        self.assertEqual(self.client.get('/api/sessions/missing').status_code, 404)
        self.assertEqual(self.client.delete('/api/sessions/owned').status_code, 200)
        self.assertEqual(self.client.get('/api/sessions/owned').status_code, 404)

    def test_endpoint_requires_authentication(self) -> None:
        """
        验证未登录匿名用户尝试访问会话列表接口时，鉴权依赖注入拦截并正确返回 401 Unauthorized。
        """
        from app.core.security import current_user
        self.app.dependency_overrides.pop(current_user)
        self.assertEqual(self.client.get('/api/sessions').status_code, 401)
