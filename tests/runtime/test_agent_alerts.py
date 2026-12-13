"""Budget alerts: LOW at 80% of the month, HIGH when a cap stops a stage (P5 Task 12)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime

from squeeze_hunter.monitor.alerts import Severity
from tests.fakes.alerts import RecordingAlerts
from tests.fakes.fake_source import (
    NOW,
    D,
    ScriptedSource,
    agent_output,
    agent_runtime,
    agent_settings,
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
