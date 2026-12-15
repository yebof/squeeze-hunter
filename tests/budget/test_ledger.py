"""Phase 2 Task 6: the cross-process budget ledger (spec 2026-12-12 §8)."""

from __future__ import annotations

import asyncio
from datetime import UTC, date, datetime

import pytest

from squeeze_hunter.budget.ledger import BudgetLedger, LedgerCorruptError
from squeeze_hunter.config import BudgetCfg, EvaluationBudgetCfg
from squeeze_hunter.trading_calendar import NY, session_on_or_before

SESSION = date(2026, 12, 14)  # Monday


def _clock() -> datetime:
    return datetime(2026, 12, 14, 23, 0, tzinfo=UTC)


def _cfg(**over) -> BudgetCfg:
    base = dict(
        llm_usd_per_trading_session=9,
        x_usd_per_trading_session=5,
        monthly_usd=350,
        evaluation=EvaluationBudgetCfg(initial_grant_usd=300),
    )
    return BudgetCfg(**{**base, **over})


def _led(root, **over) -> BudgetLedger:
    return BudgetLedger(root, _cfg(**over), clock=_clock)


async def _llm(led, usd, session=SESSION, ns="live"):
    return await led.reserve(kind="llm", namespace=ns, session=session, stage="research", usd=usd)


async def test_budget_exhaustion_refuses_reservation(tmp_path) -> None:
    led = _led(tmp_path)
    assert led.cfg.monthly_usd == 350
    got = [await _llm(led, 2.0) for _ in range(5)]
    assert [r is not None for r in got] == [True, True, True, True, False]
    assert led.session_spent(SESSION, "llm") == pytest.approx(8.0)
    x = await led.reserve(kind="x", namespace="live", session=SESSION, stage="x", usd=4.0)
    assert x is not None


async def test_settle_replaces_reservation_with_actual_cost(tmp_path) -> None:
    led = _led(tmp_path)
    r = await _llm(led, 6.0)
    assert r is not None
    await led.settle(r, actual_usd=0.5, detail={"model": "gpt-6.1-sol"})
    assert led.session_spent(SESSION, "llm") == pytest.approx(0.5)
    with pytest.raises(ValueError, match="already"):
        await led.settle(r, actual_usd=0.5, detail={})
    assert await _llm(led, 8.0) is not None


async def test_ledger_charges_winter_evening_call_to_its_et_session_month(tmp_path) -> None:
    now = datetime(2026, 12, 1, 1, 30, tzinfo=UTC)  # Mon 2026-11-30 20:30 EST
    session = session_on_or_before(now.astimezone(NY).date())
    assert session == date(2026, 11, 30)
    led = BudgetLedger(tmp_path, _cfg(), clock=lambda: now)
    assert await _llm(led, 1.0, session=session) is not None
    assert (tmp_path / "budget" / "live__2026-11-30.parquet").is_file()
    assert (led.month_spent(2026, 11), led.month_spent(2026, 12)) == (pytest.approx(1.0), 0.0)


async def test_non_trading_session_refuses_every_reservation(tmp_path) -> None:
    led = _led(tmp_path)
    for d in (date(2026, 12, 12), date(2026, 12, 25)):  # Saturday, Christmas
        assert await _llm(led, 0.01, session=d) is None
        assert await _llm(led, 0.01, session=d, ns="sim-run1") is None


async def test_monthly_cap_refuses_across_sessions(tmp_path) -> None:
    led = _led(tmp_path, monthly_usd=10)
    assert await _llm(led, 5.0, session=date(2026, 12, 14)) is not None
    assert await _llm(led, 5.0, session=date(2026, 12, 15)) is not None
    assert await _llm(led, 0.5, session=date(2026, 12, 16)) is None


async def test_evaluation_spends_grant_once_then_monthly_cap(tmp_path) -> None:
    led = _led(tmp_path, monthly_usd=10, evaluation=EvaluationBudgetCfg(initial_grant_usd=3))
    d = date(2026, 7, 6)
    assert await _llm(led, 3.0, session=d, ns="sim-run1") is not None
    assert (led.grant_remaining(), led.month_spent(2026, 12)) == (0.0, 0.0)
    assert await _llm(led, 2.0, session=d, ns="sim-run1") is not None
    # a July sim session spent in December counts against December's cap, not July's
    assert (led.month_spent(2026, 7), led.month_spent(2026, 12)) == (0.0, pytest.approx(2.0))
    assert await _llm(led, 9.0, session=d, ns="sim-run1") is None
    with pytest.raises(ValueError, match="evaluation"):
        await led.reserve(
            kind="llm", namespace="live", session=SESSION, stage="s", usd=1.0, evaluation=True
        )


async def test_two_ledgers_on_one_root_cannot_overspend_the_session_cap(tmp_path) -> None:
    a, b = _led(tmp_path), _led(tmp_path)
    got = await asyncio.gather(*[_llm(a if i % 2 else b, 1.0) for i in range(20)])
    assert sum(r is not None for r in got) == 9
    assert b.session_spent(SESSION, "llm") == pytest.approx(9.0)


async def test_corrupt_ledger_partition_fails_closed(tmp_path) -> None:
    p = tmp_path / "budget" / "live__2026-12-14.parquet"
    p.parent.mkdir(parents=True)
    p.write_bytes(b"not parquet")
    with pytest.raises(LedgerCorruptError):
        await _llm(_led(tmp_path), 1.0)


async def test_reserve_rejects_non_finite_or_non_positive_usd(tmp_path) -> None:
    for bad in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite and > 0"):
            await _llm(_led(tmp_path), bad)
