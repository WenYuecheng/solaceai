"""Daily remote API caps, tested without provider traffic or production ledgers."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import sqlite3
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app.services.api_budget import ApiBudget, BudgetExceeded, guard_remote


def settings(tmp_path, **overrides):
    values = dict(
        paid_api_enabled=True, api_budget_path=str(tmp_path / 'budget.sqlite'),
        api_budget_cny=None, api_daily_budget_cny=1,
        api_price_chat_input_cny_per_million=1,
        api_price_chat_output_cny_per_million=1,
        api_price_embedding_cny_per_million=1,
        api_price_rerank_cny_per_million=1,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def at(utc):
    """Replace only the clock; datetime conversion must use Asia/Shanghai."""
    instant = datetime.fromisoformat(utc).replace(tzinfo=timezone.utc)
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant.astimezone(tz)
    return patch('app.services.api_budget.datetime', Clock, create=True)


@pytest.mark.parametrize('kind', ['chat', 'embedding', 'rerank'])
def test_daily_only_guard_reserves_each_charge_kind_and_survives_restart(tmp_path, kind):
    config = settings(tmp_path)
    with at('2026-10-22T16:00:00'):
        key = guard_remote(config, kind, 'model', 'https://api.example', 600_000)
        assert key
        with pytest.raises(BudgetExceeded):
            guard_remote(config, kind, 'model', 'https://api.example', 500_000)
        assert ApiBudget(config).status()['daily_reserved_cny'] == pytest.approx(.6)


def test_china_midnight_resets_daily_cap_but_commit_stays_on_reservation_day(tmp_path):
    config = settings(tmp_path)
    with at('2026-10-22T15:59:59'):
        budget = ApiBudget(config)
        old_key = budget.reserve('chat', 'm', 900_000)
        assert budget.status()['budget_day'] == '2026-10-22'
    with at('2026-10-22T16:00:00'):
        budget.commit(old_key, 800_000)
        assert budget.status()['daily_spent_cny'] == 0
        budget.reserve('embedding', 'm', 1_000_000)
        status = ApiBudget(config).status()
        assert status['budget_day'] == '2026-10-23'
        assert status['daily_remaining_cny'] == 0
        assert status['spent_cny'] == pytest.approx(.8)
        with pytest.raises(BudgetExceeded):
            budget.reserve('rerank', 'm', 1)


def test_total_cap_remains_enforced_across_days(tmp_path):
    config = settings(tmp_path, api_budget_cny=1.5)
    with at('2026-10-22T15:59:59'):
        ApiBudget(config).reserve('embedding', 'm', 1_000_000)
    with at('2026-10-22T16:00:00'):
        budget = ApiBudget(config)
        budget.reserve('rerank', 'm', 500_000)
        with pytest.raises(BudgetExceeded):
            budget.reserve('chat', 'm', 1)


def test_legacy_ledger_migration_charges_existing_rows_to_today(tmp_path):
    config = settings(tmp_path)
    with sqlite3.connect(config.api_budget_path) as db:
        db.execute('CREATE TABLE api_charges (id TEXT PRIMARY KEY, kind TEXT, model TEXT, amount REAL NOT NULL, settled INTEGER NOT NULL DEFAULT 0)')
        db.execute("INSERT INTO api_charges VALUES ('old','chat','m',0.8,1)")
    with at('2026-10-22T16:00:00'):
        budget = ApiBudget(config)
        assert budget.status()['daily_spent_cny'] == pytest.approx(.8)
        with pytest.raises(BudgetExceeded):
            budget.reserve('chat', 'm', 300_000)
    with at('2026-10-23T16:00:00'):
        assert ApiBudget(config).status()['daily_spent_cny'] == 0


def test_concurrent_instances_share_one_daily_cap(tmp_path):
    config = settings(tmp_path)
    with at('2026-10-22T16:00:00'):
        def reserve(_):
            try:
                return ApiBudget(config).reserve('chat', 'm', 250_000)
            except BudgetExceeded:
                return None
        with ThreadPoolExecutor(max_workers=8) as executor:
            reservations = list(executor.map(reserve, range(12)))
        assert sum(key is not None for key in reservations) == 4
        assert ApiBudget(config).status()['daily_reserved_cny'] == 1


def test_online_default_and_hard_daily_ceiling():
    from apps.online.settings import ProfileSettings
    from app.core.config import Settings
    assert Settings(_env_file=None).api_daily_budget_cny is None
    assert ProfileSettings(_env_file=None).api_daily_budget_cny == 1
    assert ProfileSettings(_env_file=None, api_daily_budget_cny=.2).api_daily_budget_cny == .2
    for invalid in [None, -1, 1.01, float('inf'), float('nan')]:
        with pytest.raises(ValueError):
            ProfileSettings(_env_file=None, api_daily_budget_cny=invalid)


@pytest.mark.parametrize('limit', [float('inf'), float('nan')])
def test_invalid_daily_cap_fails_closed_for_non_pydantic_settings(tmp_path, limit):
    with pytest.raises(BudgetExceeded):
        ApiBudget(settings(tmp_path, api_daily_budget_cny=limit))


def test_chat_output_and_other_kinds_share_the_same_daily_allowance(tmp_path):
    budget = ApiBudget(settings(tmp_path))
    key = budget.reserve('chat', 'm', 100_000, 600_000)
    budget.reserve('embedding', 'm', 200_000)
    with pytest.raises(BudgetExceeded):
        budget.reserve('rerank', 'm', 200_000)
    budget.commit(key, 100_000, 100_000)
    budget.reserve('rerank', 'm', 600_000)
    assert budget.status()['daily_spent_cny'] == pytest.approx(.2)
    assert budget.status()['daily_reserved_cny'] == pytest.approx(.8)
    # Repeated settlement cannot refund the same reservation again.
    budget.commit(key, 0)
    with pytest.raises(BudgetExceeded):
        budget.reserve('chat', 'm', 1)


def test_daily_cap_keeps_disabled_and_loopback_behavior(tmp_path):
    config = settings(tmp_path, paid_api_enabled=False, api_daily_budget_cny=0)
    assert guard_remote(config, 'chat', 'm', 'http://localhost:11434', 1) is None
    with pytest.raises(BudgetExceeded):
        guard_remote(config, 'chat', 'm', 'https://api.example', 1)
    assert not (tmp_path / 'budget.sqlite').exists()
