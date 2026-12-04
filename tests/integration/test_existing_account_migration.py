"""Preserve existing email login when an application gets an isolated database."""
import pytest
from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session
from app.core.database import Base
from app.models.entities import UserAccount


def account(username, email=None, password='original-hash'):
    return UserAccount(username=username,email=email,password_hash=password,
                       display_name='Student',roles_csv='ROLE_USER')


def test_copy_missing_users_preserves_credentials_and_existing_target_users():
    from app.core.user_migration import migrate_missing_users
    source_engine=create_engine('sqlite://')
    target_engine=create_engine('sqlite://')
    Base.metadata.create_all(source_engine)
    Base.metadata.create_all(target_engine)
    with Session(source_engine) as source, Session(target_engine) as target:
        source.add_all([account('student'),account('registered','student@example.com')]);source.commit()
        target.add(account('student',password='keep-target-hash'));target.commit()
        result=migrate_missing_users(source,target)
        assert result['imported']==1
        migrated=target.scalar(select(UserAccount).where(UserAccount.email=='student@example.com'))
        assert migrated.password_hash=='original-hash'
        assert set(migrated.roles)=={'ROLE_USER'}
        assert target.scalar(select(UserAccount).where(UserAccount.username=='student')).password_hash=='keep-target-hash'
        assert migrate_missing_users(source,target)['imported']==0
        assert len(source.scalars(select(UserAccount)).all())==2


def test_conflicting_email_or_username_rolls_back_without_rebinding_accounts():
    from app.core.user_migration import migrate_missing_users
    a=create_engine('sqlite://');b=create_engine('sqlite://')
    Base.metadata.create_all(a);Base.metadata.create_all(b)
    with Session(a) as source, Session(b) as target:
        source.add_all([account('new','new@example.com'),account('duplicate','old@example.com')]);source.commit()
        target.add(account('duplicate','different@example.com'));target.commit()
        with pytest.raises(ValueError,match='conflict'):
            migrate_missing_users(source,target)
        assert target.scalar(select(UserAccount).where(UserAccount.username=='new')) is None
        assert target.scalar(select(UserAccount).where(UserAccount.username=='duplicate')).email=='different@example.com'


def test_copy_preserves_pending_credential_setup():
    from app.core.user_migration import migrate_missing_users
    a = create_engine('sqlite://'); b = create_engine('sqlite://')
    Base.metadata.create_all(a); Base.metadata.create_all(b)
    with Session(a) as source, Session(b) as target:
        user = account('pending', 'pending@example.com'); user.requires_setup = True
        source.add(user); source.commit()
        migrate_missing_users(source, target)
        assert target.scalar(select(UserAccount)).requires_setup is True
