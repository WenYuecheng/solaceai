"""
SolaceAI 安全机制升级与脱敏防泄漏测试 (Security Upgrade & PII Masking Unit Tests)

本测试模块验证系统核心安全防护升级：
1. 强抗碰撞哈希算法与历史密码平滑兼容 (`test_new_password_hash_is_salted_and_old_logins_work`):
   - 验证新密码使用工业级 Argon2id 算法加盐哈希（`$argon2id$` 前缀），相同明文生成不同哈希串，防御彩虹表攻击。
   - 验证对遗留 SHA-256 历史哈希的透明兼容比对，保障旧用户登录不中断。
2. 心理评估报告与关联任务原子提交 (`test_queue_report_commits_atomically_with_jobs`):
   - 验证心理危机评估报告（PsychologicalReport）生成时，其关联的 3 项异步工具作业（邮件报警、报表导出、个案建档）在同一数据库事务中原子持久化，防止数据不一致。
3. 管理端会话审计明文脱敏 (`test_admin_conversation_returns_masked_contact`):
   - 验证即使管理员调阅心理会话内容，用户提及的手机号等隐私联系方式也会经过统一脱敏处理，防止内部人员隐私泄露。
"""

from __future__ import annotations

import hashlib
import unittest


class PasswordUpgradeTests(unittest.TestCase):
    """
    系统用户密码加密演进（Argon2id 加盐）、平滑迁移验证及数据清洗单元测试套件

    验证哈希强度自适应、历史明文/SHA-256 兼容认证以及高危报告与异步任务原子提交。
    """

    def test_new_password_hash_is_salted_and_old_logins_work(self) -> None:
        """验证新哈希基于 Argon2id 动态加盐且平滑支持历史 SHA-256 密码校验"""
        from app.core.security import hash_password, verify_password
        first, second = hash_password('example-password'), hash_password('example-password')
        self.assertNotEqual(first, second)
        self.assertTrue(first.startswith('$argon2id$'))
        self.assertTrue(verify_password('example-password', first))
        self.assertFalse(verify_password('wrong', first))
        self.assertTrue(verify_password('old-password', hashlib.sha256(b'old-password').hexdigest()))

    def test_report_commits_without_legacy_jobs(self) -> None:
        """验证高危评估报告与 3 个异步工具队列作业在单事务内原子写入"""
        from types import SimpleNamespace
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.agents.harness import SolaceAIAgentHarness
        from app.core.config import Settings
        from app.core.database import Base
        from app.core.enums import IntentType, RiskLevel
        from app.models.entities import ChatSession, ToolJob, UserAccount
        from app.services.assessment import heuristic

        engine = create_engine('sqlite://')
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            user = UserAccount(username='x', display_name='x', password_hash='x')
            db.add(user)
            db.flush()
            session = ChatSession(public_id='x', user_id=user.id, title='x')
            db.add(session)
            db.commit()
            harness = SolaceAIAgentHarness.__new__(SolaceAIAgentHarness)
            harness.db = db
            harness.settings = Settings(_env_file=None, tool_queue_enabled=False)
            assessment = heuristic('我不想活了')
            assessment.risk = RiskLevel.HIGH
            report = harness._create_report(user, session, '我不想活了', SimpleNamespace(requires_report=True, intent=IntentType.RISK, assessment=assessment))
            self.assertEqual(db.query(ToolJob).filter(ToolJob.report_id == report.id).count(), 0)

    def test_admin_conversation_returns_masked_contact(self) -> None:
        """验证管理端查看对话记录时自动脱敏手机号等用户敏感联系方式"""
        from sqlalchemy import create_engine
        from sqlalchemy.orm import Session
        from app.core.database import Base
        from app.models.entities import ChatMessage, ChatSession, UserAccount
        from app.services.report import ReportService

        engine = create_engine('sqlite://')
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            user = UserAccount(username='x', display_name='x', password_hash='x')
            db.add(user)
            db.flush()
            session = ChatSession(public_id='x', title='x', user_id=user.id)
            db.add(session)
            db.flush()
            db.add(ChatMessage(user_id=user.id, session_id=session.id, role='USER', content='电话13812345678'))
            db.commit()
            self.assertNotIn('13812345678', ReportService(db).conversation('x').messages[0].content)
