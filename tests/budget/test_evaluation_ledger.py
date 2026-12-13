"""P6 Task 6: run-capped evaluation ledger charged to the grant."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from squeeze_hunter.budget.evaluation import (
    EvaluationNamespaceError,
    RunCappedLedger,
    default_run_cap,
)
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import load_settings

REPO = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 12, 15, tzinfo=UTC)
S = date(2026, 8, 3)


def _cfg():
    return load_settings(REPO / "config/settings.example.yml").budget


def _cfg0():
    cfg = _cfg()
    return cfg.model_copy(
        update={"evaluation": cfg.evaluation.model_copy(update={"initial_grant_usd": 0.0})}
    )


async def test_run_capped_ledger_refuses_live_namespace(tmp_path):
    led = RunCappedLedger(tmp_path, _cfg(), clock=lambda: NOW, max_usd=10.0)
    with pytest.raises(EvaluationNamespaceError):
        await led.reserve(kind="llm", namespace="live", session=S, stage="research", usd=1.0)


async def test_run_capped_ledger_charges_the_evaluation_grant(tmp_path):
    led = RunCappedLedger(tmp_path, _cfg(), clock=lambda: NOW, max_usd=10.0)
    res = await led.reserve(kind="llm", namespace="sim-t", session=S, stage="research", usd=2.0)
    assert res is not None
    await led.settle(res, actual_usd=1.5, detail={})
    assert led.grant_remaining() == pytest.approx(298.5)
    assert led.run_usd == pytest.approx(1.5)


async def test_run_capped_ledger_stops_at_the_run_cap(tmp_path):
    led = RunCappedLedger(tmp_path, _cfg(), clock=lambda: NOW, max_usd=1.0)
    first = await led.reserve(kind="llm", namespace="sim-t", session=S, stage="research", usd=0.6)
    assert first is not None
    assert (
        await led.reserve(kind="llm", namespace="sim-t", session=S, stage="research", usd=0.6)
        is None
    )
    await led.settle(first, actual_usd=0.3, detail={})
    assert (
        await led.reserve(kind="llm", namespace="sim-t", session=S, stage="research", usd=0.6)
        is not None
    )


async def test_run_capped_ledger_kept_reservation_stays_in_the_run(tmp_path):
    led = RunCappedLedger(tmp_path, _cfg(), clock=lambda: NOW, max_usd=1.0)
    res = await led.reserve(kind="llm", namespace="sim-t", session=S, stage="research", usd=0.6)
    assert res is not None
    await led.keep_reserved(res, reason="cancelled")
    assert led.run_usd == pytest.approx(0.6)


async def test_run_capped_ledger_counts_sim_spend_in_the_current_month(tmp_path):
    led = RunCappedLedger(tmp_path, _cfg0(), clock=lambda: NOW, max_usd=10.0)
    res = await led.reserve(kind="llm", namespace="sim-t", session=S, stage="research", usd=2.0)
    assert res is not None
    await led.settle(res, actual_usd=2.0, detail={})
    assert led.month_spent(2026, 12) == pytest.approx(2.0)
    assert led.month_spent(2026, 8) == 0.0


async def test_run_capped_ledger_forces_the_evaluation_flag(tmp_path):
    led = RunCappedLedger(tmp_path, _cfg(), clock=lambda: NOW, max_usd=10.0)
    res = await led.reserve(
        kind="llm", namespace="sim-t", session=S, stage="research", usd=1.0, evaluation=False
    )
    assert res is not None
    assert led.grant_remaining() == pytest.approx(299.0)


def test_default_run_cap_requires_explicit_max_after_grant(tmp_path):
    assert default_run_cap(BudgetLedger(tmp_path, _cfg0(), clock=lambda: NOW), None) is None
    assert default_run_cap(BudgetLedger(tmp_path, _cfg0(), clock=lambda: NOW), 5.0) == 5.0
    assert default_run_cap(
        BudgetLedger(tmp_path, _cfg(), clock=lambda: NOW), None
    ) == pytest.approx(300.0)
