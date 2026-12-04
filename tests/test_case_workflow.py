"""
SolaceAI 心理危机个案流转工作流单元测试 (Risk Case Workflow & Lifecycle Tests)

本测试模块验证心理危机个案（RiskCase）的状态机扭转、权限控制、幂等性与审计回滚：
1. 权限与身份防伪造 (`test_admin_only_and_actor_cannot_be_forged`):
   - 验证仅具有管理员角色（ROLE_ADMIN）的用户有权接手、记录与结案，普通学生访问返回 403 Forbidden。
   - 验证操作人（actor）严格绑定自登录会话上下文，请求体中伪造 actor 字段被 Pydantic Schema 校验阻断 (422)。
2. 生命周期流转与终态幂等 (`test_lifecycle_idempotence_and_terminal_closed_state`):
   - 状态必须按照 OPEN -> ACKNOWLEDGED -> CLOSED 顺序流转，未接手前直接结案返回 409 Conflict。
   - 验证重复接手与重复结案的幂等性（保留首次接手时间戳，不重复新增跟进记录）。
   - 验证结案（CLOSED）为终态，结案后禁止再次接手或追加常规记录。
3. 边界输入与不存在实体防御 (`test_text_bounds_and_missing_case`):
   - 验证记录内容非空约束、去除首尾空格以及 2000 字符上限截断。
   - 验证对不存在个案 ID 操作时返回 404 Not Found。
4. 审计失败原子回滚 (`test_audit_failure_rolls_back_transition`):
   - 模拟事务提交异常，验证数据库原子回滚，个案状态与跟进记录不产生半提交脏数据。
5. 并发陈旧缓存与竞态安全 (`test_stale_mcp_client_cannot_reopen_a_closed_case`):
   - 验证持有陈旧内存对象的客户端在个案已被其他事务结案后，尝试接手将被乐观锁条件更新拒绝 (409)。
"""

from __future__ import annotations

import unittest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from sqlalchemy.pool import StaticPool

from app.core.database import Base, get_db
from app.core.security import hash_password
from app.models.entities import CaseNote, RiskCase, UserAccount


class CaseWorkflowTests(unittest.TestCase):
    """
    心理高危个案生命周期流转工作流与管理端路由集成测试套件

    验证个案确认受理（acknowledge）、流转跟进记录（notes）以及闭环归档（close）的状态机流转与权限控制。
    """

    def setUp(self) -> None:
        """初始化测试数据库、测试账号与 FastAPI 隔离测试客户端"""
        from app.api.case_routes import router

        self.engine = create_engine('sqlite://', connect_args={'check_same_thread': False}, poolclass=StaticPool)
        Base.metadata.create_all(self.engine)
        self.db = Session(self.engine)
        self.db.add_all([
            UserAccount(username='teacher', display_name='Teacher', password_hash=hash_password('pass'), roles_csv='ROLE_ADMIN'),
            UserAccount(username='student', display_name='Student', password_hash=hash_password('pass')),
        ])
        self.case = RiskCase(report_id=1, risk_level='HIGH', status='OPEN', summary='Needs followup')
        self.db.add(self.case)
        self.db.commit()

        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_db] = lambda: self.db
        self.client = TestClient(app)
        self.url = f'/api/admin/cases/{self.case.id}'

    def tearDown(self) -> None:
        """
        清理测试用例执行过程中创建的测试客户端与内存数据库连接池资源。
        """
        self.client.close()
        self.db.close()
        self.engine.dispose()

    def post(self, action: str, body: dict | None = None, user: str = 'teacher'):
        """
        辅助测试方法：构造携带 HTTP Basic Auth 指定用户认证凭证的 POST 请求。

        Args:
            action (str): 个案操作动作名称（acknowledge / notes / close）。
            body (dict | None): 请求体 JSON 载荷。
            user (str): 认证用户账号名称，默认使用具有管理员权限的 'teacher'。

        Returns:
            httpx.Response: 测试客户端的 HTTP 响应对象。
        """
        return self.client.post(self.url + '/' + action, json=body, auth=(user, 'pass'))

    def test_admin_only_and_actor_cannot_be_forged(self) -> None:
        """验证端点受管理员权限保护，且操作人身份严格取自认证凭证不可客户端伪造"""
        for action, body in [('acknowledge', None), ('notes', {'note': 'checked'}), ('close', {'reason': 'resolved'})]:
            self.assertEqual(self.post(action, body, 'student').status_code, 403)
            self.assertEqual(self.client.post(self.url + '/' + action, json=body).status_code, 401)
        self.assertEqual(self.post('notes', {'note': 'checked', 'actor': 'forged'}).status_code, 422)
        self.assertEqual(self.db.query(CaseNote).count(), 0)
        response = self.post('acknowledge')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()['acknowledgedBy'], 'teacher')
        self.assertEqual(self.db.query(CaseNote).one().actor, 'teacher')

    def test_lifecycle_idempotence_and_terminal_closed_state(self) -> None:
        """验证生命周期流转状态机、重复操作幂等性以及结案终态不可逆"""
        self.assertEqual(self.post('close', {'reason': 'resolved'}).status_code, 409)
        first = self.post('acknowledge').json()
        self.assertEqual(self.post('acknowledge').json()['acknowledgedAt'], first['acknowledgedAt'])
        self.assertEqual(self.db.query(CaseNote).count(), 1)
        note = self.post('notes', {'note': '  Interview complete  '})
        self.assertEqual(note.status_code, 200)
        self.assertEqual(note.json()['note'], 'Interview complete')
        self.assertEqual(note.json()['actor'], 'teacher')
        closed = self.post('close', {'reason': '  Followup complete  '})
        self.assertEqual(closed.status_code, 200)
        self.assertEqual(closed.json()['status'], 'CLOSED')
        self.assertEqual(self.post('close', {'reason': 'Followup complete'}).status_code, 200)
        self.assertEqual(self.db.query(CaseNote).count(), 3)
        self.assertIn('Followup complete', self.db.query(CaseNote).order_by(CaseNote.id.desc()).first().note)
        self.assertEqual(self.post('acknowledge').status_code, 409)
        self.assertEqual(self.post('notes', {'note': 'reopen'}).status_code, 409)

    def test_text_bounds_and_missing_case(self) -> None:
        """验证文本内容长度上下限校验及对不存在个案操作的 404 处理"""
        for action, field in [('notes', 'note'), ('close', 'reason')]:
            for text in ['', '   ', 'x' * 2001]:
                self.assertEqual(self.post(action, {field: text}).status_code, 422)
        self.url = '/api/admin/cases/9999'
        self.assertEqual(self.post('acknowledge').status_code, 404)
        self.assertEqual(self.db.query(CaseNote).count(), 0)

    def test_audit_failure_rolls_back_transition(self) -> None:
        """验证数据库提交失败时个案状态流转与笔记插入执行原子事务回滚"""
        from unittest.mock import patch
        from app.services.case_workflow import CaseWorkflow
        with patch.object(self.db, 'commit', side_effect=RuntimeError('database unavailable')):
            with self.assertRaises(RuntimeError):
                CaseWorkflow(self.db).apply(self.case.id, 'teacher', 'acknowledge')
        self.db.refresh(self.case)
        self.assertEqual(self.case.status, 'OPEN')
        self.assertIsNone(self.case.acknowledged_by)
        self.assertEqual(self.db.query(CaseNote).count(), 0)

    def test_stale_mcp_client_cannot_reopen_a_closed_case(self) -> None:
        """验证持陈旧状态的客户端或工具试图重新接手已结案个案时被乐观锁拦截"""
        from fastapi import HTTPException
        from app.core.config import Settings
        from app.services.business_tools import ToolOrchestrationService
        with Session(self.engine, expire_on_commit=False) as stale_db:
            held = stale_db.get(RiskCase, self.case.id)
            self.assertEqual(held.status, 'OPEN')
            self.post('acknowledge')
            self.post('close', {'reason': '已完成跟进'})
            with self.assertRaises(HTTPException):
                ToolOrchestrationService(stale_db, Settings(_env_file=None)).acknowledge_case(held.id, 'teacher')
        self.db.expire_all()
        self.assertEqual(self.db.get(RiskCase, self.case.id).status, 'CLOSED')
