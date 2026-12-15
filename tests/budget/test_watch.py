"""WatchedBudgetLedger: denials, X read counts and LLM overshoots (P5 Task 2)."""

from __future__ import annotations

from datetime import UTC, date, datetime

from squeeze_hunter.budget.watch import WatchedBudgetLedger
from squeeze_hunter.config import Settings
from squeeze_hunter.monitor.metrics import MetricsRegistry


def _ledger(tmp_path, metrics=None):
    s = Settings.model_validate(
        {
            "budget": {
                "llm_usd_per_trading_session": 1.0,
                "x_usd_per_trading_session": 1.0,
                "monthly_usd": 10.0,
            }
        }
    )
    return WatchedBudgetLedger(
        tmp_path, s.budget, clock=lambda: datetime(2026, 12, 14, 23, 0, tzinfo=UTC), metrics=metrics
    )


async def test_watched_ledger_records_denials_and_counts_x_reads(tmp_path):
    m = MetricsRegistry()
    ledger = _ledger(tmp_path, m)
    d = date(2026, 12, 14)
    assert (
        await ledger.reserve(kind="llm", namespace="live", session=d, stage="review", usd=0.6)
        is not None
    )
    assert (
        await ledger.reserve(kind="llm", namespace="live", session=d, stage="research", usd=0.6)
        is None
    )
    assert [(x.kind, x.stage, x.session, x.usd) for x in ledger.drain_denials()] == [
        ("llm", "research", d, 0.6)
    ]
    assert ledger.drain_denials() == []
    res = await ledger.reserve(
        kind="x", namespace="live", session=d, stage="social_ingest", usd=0.5
    )
    assert res is not None
    await ledger.settle(
        res, actual_usd=0.015, detail={"query": "q", "requested": 100, "returned": 3}
    )
    assert m.registry.get_sample_value("sh_x_reads_total") == 3
    llm = await ledger.reserve(kind="llm", namespace="live", session=d, stage="review", usd=0.1)
    assert llm is not None
    await ledger.settle(llm, actual_usd=0.15, detail={"model": "gpt-6.1-sol"})
    assert m.registry.get_sample_value("sh_llm_over_reservation_total", {"stage": "review"}) == 1


async def test_watched_ledger_without_metrics_still_records_denials(tmp_path):
    ledger = _ledger(tmp_path)
    d = date(2026, 12, 14)
    assert (
        await ledger.reserve(kind="x", namespace="live", session=d, stage="premarket", usd=2.0)
        is None
    )
    res = await ledger.reserve(kind="x", namespace="live", session=d, stage="premarket", usd=0.5)
    assert res is not None
    await ledger.settle(res, actual_usd=0.01, detail={"returned": 2})
    assert [x.kind for x in ledger.drain_denials()] == ["x"]
