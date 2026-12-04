"""
SolaceAI 用户管理与安全建号脚本测试 (User Management CLI & Security Unit Tests)

本测试模块验证运维管理命令（`manage.py` 中的 `create_user`）的用户创建与安全约束：
1. 学生角色安全建号与明文密码防泄露 (`test_create_student_without_admin_privilege_and_no_plain_password`):
   - 验证通过 CLI 创建 student 角色用户时，其分配的角色严格受限于普通用户权限（`['ROLE_USER']`），绝不越权赋予管理员权限。
   - 验证密码哈希后存储，绝不保留明文，且能通过标准验证。
   - 验证用户名唯一性冲突防御，重复创建相同用户名抛出 ValueError。
2. 非法角色拦截与弱口令安全门禁 (`test_rejects_unrecognized_role_and_short_password`):
   - 验证未定义非法角色（如 owner）被严格拒绝，防止权限漂移。
   - 验证密码长度少于 8 位的弱口令被安全拦截抛出 ValueError，确保生产账户安全。
"""

from __future__ import annotations

import unittest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.core.database import Base
from app.core.security import verify_password
from app.models.entities import UserAccount


class UserManagementTests(unittest.TestCase):
    """
    系统用户开户管理、最小权限控制（RBAC）与凭证安全门禁单元测试套件

    验证角色权限隔离、密码加盐存储以及重复用户名唯一性约束。
    """

    def test_create_student_without_admin_privilege_and_no_plain_password(self) -> None:
        """验证学生账号创建仅赋予普通权限，密码加盐哈希存储且用户名唯一"""
        from app.manage import create_user
        engine = create_engine('sqlite://')
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            user = create_user(db, 'student-two', '测试学生', 'secure-pass-123', 'student')
            self.assertEqual(user.roles, ['ROLE_USER'])
            self.assertNotEqual(user.password_hash, 'secure-pass-123')
            self.assertTrue(verify_password('secure-pass-123', user.password_hash))
            with self.assertRaises(ValueError):
                create_user(db, 'student-two', 'x', 'secure-pass-123', 'student')
            self.assertEqual(db.query(UserAccount).count(), 1)

    def test_rejects_unrecognized_role_and_short_password(self) -> None:
        """验证非法未声明角色及长度不足 8 位的弱密码被严格拒绝抛出异常"""
        from app.manage import create_user
        engine = create_engine('sqlite://')
        Base.metadata.create_all(engine)
        with Session(engine) as db:
            for role, password in [('owner', 'secure-pass-123'), ('student', 'short')]:
                with self.assertRaises(ValueError):
                    create_user(db, 'student-two', '测试学生', password, role)
            self.assertEqual(db.query(UserAccount).count(), 0)
