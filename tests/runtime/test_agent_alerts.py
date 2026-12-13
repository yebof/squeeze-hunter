"""Budget alerts: LOW at 80% of the month, HIGH when a cap stops a stage (P5 Task 12)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime

from squeeze_hunter.agents.ondemand import OnDemandDeps
from squeeze_hunter.ingest.freshness import record_freshness
from squeeze_hunter.monitor.alerts import Severity
from tests.agents.fakes import FakeBars, FakeFinra, FakeOptions, FakeShareCounts, FakeSplits
from tests.fakes.alerts import RecordingAlerts
from tests.fakes.fake_source import (
    NOW,
    D,
    ScriptedSource,
    agent_output,
    agent_runtime,
    agent_settings,
    position,
    seed_close,
)


async def test_budget_low_alert_at_80_percent_of_monthly_cap_once_per_month(tmp_path):
    spend = [8.5, 0.1]

    async def pay(session, ctx):
        assert rc.agent_stack is not None
        res = await rc.agent_stack.ledger.reserve(
            kind="llm", namespace="live", session=session, stage="research", usd=spend[0]
        )
        assert res is not None
        await rc.agent_stack.ledger.settle(res, actual_usd=spend.pop(0), detail={})

    rc = agent_runtime(
        tmp_path,
        ScriptedSource(output=agent_output(), on_enter=pay),
        settings=agent_settings(llm=9.0, monthly=10.0),
    )
    alerts = RecordingAlerts()
    rc.alerts = alerts
    await rc.agent_run(now=NOW)
    await rc.agent_run(now=datetime(2026, 12, 15, 23, 0, tzinfo=UTC))
    low = [t for t, sev in alerts.sent if sev is Severity.LOW and "monthly cap" in t]
    assert low == [
        "squeeze-hunter budget: month spend $8.50 is 85% of the $10.00 monthly cap (alert at 80%)"
    ]
    assert rc._snapshot()["agents"]["budget_low_alerted_month"] == "2026-12"


async def test_budget_cap_stop_sends_high_alert(tmp_path):
    async def over(session, ctx):
        assert rc.agent_stack is not None
        assert (
            await rc.agent_stack.ledger.reserve(
                kind="llm", namespace="live", session=session, stage="research", usd=2.0
            )
            is None
        )

    rc = agent_runtime(
        tmp_path,
        ScriptedSource(output=agent_output(status="budget_exhausted"), on_enter=over),
        settings=agent_settings(llm=1.0),
    )
    alerts = RecordingAlerts()
    rc.alerts = alerts
    await rc.agent_run(now=NOW)
    high = [t for t, sev in alerts.sent if sev is Severity.HIGH]
    assert len(high) == 1
    assert high[0].startswith(
        "squeeze-hunter budget cap stopped research (llm) for session 2026-12-14"
    )


async def test_x_cap_stop_during_social_ingest_sends_high_alert(tmp_path):
    @dataclass
    class _RefusedX:  # stands in for an X search the cap refuses
        name: str = "reddit"

        async def fetch_posts(self, since, until):
            assert (
                await rc._budget().reserve(
                    kind="x", namespace="live", session=D, stage="social_ingest", usd=99.0
                )
                is None
            )
            return []

    rc = agent_runtime(tmp_path, ScriptedSource(), social=(_RefusedX(), None), mode="sim")
    alerts = RecordingAlerts()
    rc.alerts = alerts
    await rc.social_ingest(now=datetime(2026, 12, 14, 22, 30, tzinfo=UTC))
    assert any(
        sev is Severity.HIGH and "budget cap stopped social_ingest (x)" in t
        for t, sev in alerts.sent
    )


async def test_social_ingest_with_agents_off_uses_a_watched_ledger(tmp_path):
    from squeeze_hunter.budget.watch import WatchedBudgetLedger
    from squeeze_hunter.config import Settings
    from squeeze_hunter.data.cache import ParquetCache
    from squeeze_hunter.runtime import RuntimeContext

    rc = RuntimeContext(
        cache=ParquetCache(root=tmp_path), settings=Settings(), tickers=[], mode="sim"
    )
    assert isinstance(rc._budget(), WatchedBudgetLedger)


class _NoBars:
    async def fetch_bars(self, ticker, start, end, resolution="1d"):
        return []


async def test_alert_when_held_agent_ticker_has_no_bar_for_two_sessions(tmp_path, monkeypatch):
    monkeypatch.delenv("FINNHUB_KEY", raising=False)
    rc = agent_runtime(tmp_path, ScriptedSource())
    alerts = RecordingAlerts()
    rc.alerts = alerts
    rc.bar_source = _NoBars()
    rc.ondemand_deps = OnDemandDeps(
        bars=FakeBars({}),
        shares=FakeShareCounts({}),
        finra=FakeFinra({}),
        options=FakeOptions({}),
        splits=FakeSplits({}),
        earnings=None,
    )
    seed_close(rc.cache, ["ZZZ", "GME"], date(2026, 12, 8), 10.0)  # last bar Tue 12-08
    record_freshness(
        rc.cache.root,
        "short_interest",
        as_of=datetime(2026, 12, 1, tzinfo=UTC),
        rows=1,
        now=datetime(2026, 12, 8, tzinfo=UTC),
    )  # FINRA skipped:fresh
    rc.lifecycle_state.positions = {
        "ZZZ": position("ZZZ", source="agent", score=0.7),
        "NEW": position("NEW", source="agent", score=0.7),
        "GME": position("GME", source="factor", score=9.0),
    }
    await rc.ingest_eod(now=datetime(2026, 12, 9, 22, 0, tzinfo=UTC))  # Wed: 1 session missing
    wed = [t for t, sev in alerts.sent if sev is Severity.HIGH]
    assert len(wed) == 1
    assert "NEW (no bars cached)" in wed[0]
    assert "ZZZ" not in wed[0]
    await rc.ingest_eod(now=datetime(2026, 12, 10, 22, 0, tzinfo=UTC))  # Thu: 2 sessions
    thu = [t for t, sev in alerts.sent if sev is Severity.HIGH][-1]
    assert "ZZZ (2 sessions since 2026-12-08)" in thu
    assert "NEW (no bars cached)" in thu
    assert "GME" not in thu
