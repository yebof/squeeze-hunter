"""Agent team settings, budget caps and namespace (spec 2026-12-22 §5.4, §9)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import Settings, load_settings

REPO = Path(__file__).resolve().parents[2]
D = date(2026, 12, 14)
NOW = datetime(2026, 12, 14, 23, 30, tzinfo=UTC)


def test_team_is_off_and_spends_nothing_by_default() -> None:
    s = Settings()
    assert (s.team.enabled, s.team.usd_per_session, s.team.usd_per_month) == (False, 0.0, 0.0)


def test_example_yaml_pins_the_approved_values() -> None:
    t = load_settings(REPO / "config" / "settings.example.yml").team
    assert (t.enabled, t.data_root, t.start_equity) == (False, "data/team", 100_000)
    assert (t.pool.min_si_pct, t.pool.min_price, t.pool.min_dollar_volume) == (0.10, 2.0, 2e6)
    assert (t.breakout.min_si_pct, t.breakout.high_sessions) == (0.15, 60)
    assert (t.breakout.volume_multiple, t.breakout.valid_sessions) == (3.0, 5)
    assert (t.short_interest.publish_lag_bdays, t.short_interest.max_age_days) == (8, 50)
    assert (t.book.position_weight, t.book.max_positions, t.book.max_new_per_day) == (0.02, 15, 3)
    assert (t.book.max_per_industry, t.book.cost_round_trip, t.book.max_gap_up) == (4, 0.01, 0.15)
    assert (t.book.drawdown_pause, t.book.pause_sessions) == (0.20, 20)
    e = t.exits
    assert (e.stop, e.trail, e.trail_arm, e.max_sessions) == (0.30, 0.40, 0.50, 126)
    s = t.sales
    assert (s.covered_share, s.blow_off_multiple) == (0.30, 1.5)
    assert (s.blow_off_rise, s.blow_off_sessions) == (0.50, 5)
    assert (t.offering_block_sessions, t.score.horizon, t.score.min_episodes) == (10, 126, 30)
    assert (t.score.controls, t.usd_per_session, t.usd_per_month) == (3, 3, 60)
    m = t.method
    assert (m.points, m.min_probability, m.max_against, m.need_route) == (0.03, 0.10, 1, True)
    assert (m.fuel_si, m.scarce_fee_pct, m.cash_low_months) == (0.19, 10, 12)


def test_code_defaults_match_the_example_yaml_except_spend() -> None:
    y = load_settings(REPO / "config" / "settings.example.yml").team.model_dump()
    c = Settings().team.model_dump()
    assert {k for k in y if y[k] != c[k]} == {"usd_per_session", "usd_per_month"}


def test_a_misspelled_team_key_fails_loudly() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"team": {"book": {"position_wieght": 0.02}}})


async def test_team_spend_uses_the_caps_not_the_evaluation_grant(tmp_path: Path) -> None:
    settings = load_settings(REPO / "config" / "settings.example.yml")
    ledger = BudgetLedger(tmp_path, settings.team_budget(), clock=lambda: NOW)

    async def reserve(usd: float) -> object:
        return await ledger.reserve(kind="llm", namespace="team", session=D, stage="pm", usd=usd)

    assert await reserve(2.0) is not None
    assert await reserve(1.5) is None  # 3.50 is over the 3.00 session cap
    assert ledger.grant_remaining() == 300
    assert ledger.month_spent(2026, 12) == 2.0


async def test_team_namespace_cannot_book_evaluation_spend(tmp_path: Path) -> None:
    settings = load_settings(REPO / "config" / "settings.example.yml")
    ledger = BudgetLedger(tmp_path, settings.team_budget(), clock=lambda: NOW)
    with pytest.raises(ValueError, match="evaluation"):
        await ledger.reserve(
            kind="llm", namespace="team", session=D, stage="pm", usd=1.0, evaluation=True
        )


def test_team_budget_leaves_the_shared_budget_alone() -> None:
    settings = load_settings(REPO / "config" / "settings.example.yml")
    assert settings.team_budget().monthly_usd == 60
    assert settings.budget.monthly_usd == 350


def test_team_data_is_git_ignored() -> None:
    assert "data/team/" in (REPO / ".gitignore").read_text().splitlines()
