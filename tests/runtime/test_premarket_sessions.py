"""Phase 1 (agent layer plan): premarket must reason in NYSE sessions, not calendar days.

Bars here exist only on NYSE sessions and are stamped at 00:00 America/New_York
(what the Yahoo provider stores). The older runtime fixtures wrote a bar for every
calendar day, weekends included, which hid the Monday and post-holiday bugs.
"""

from __future__ import annotations

import copy
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.execution.decisions import EntryDecision
from squeeze_hunter.ingest.freshness import record_freshness
from squeeze_hunter.monitor.alerts import AlertSender
from squeeze_hunter.runtime import RuntimeContext
from squeeze_hunter.store.state import JsonStateStore
from squeeze_hunter.trading_calendar import NY, trading_sessions
from tests.fakes.slots import factor_slot


def _et(d: date, hh: int, mm: int = 0) -> datetime:
    return datetime.combine(d, time(hh, mm), tzinfo=NY).astimezone(UTC)


def _seed_sessions(cache: ParquetCache, through: date, n: int = 30) -> None:
    sessions = trading_sessions(
        datetime.combine(through - timedelta(days=90), time(), tzinfo=UTC),
        datetime.combine(through, time(), tzinfo=UTC),
    )[-n:]
    stamps = [datetime.combine(s.date(), time(0), tzinfo=NY).astimezone(UTC) for s in sessions]
    rows = [
        {
            "ticker": "GME",
            "ts": ts,
            "open": 18.0,
            "high": 18.5,
            "low": 17.5,
            "close": 18.0,
            "volume": 1_000_000,
        }
        for ts in stamps
    ]
    cache.write_partition("bars", "GME", pd.DataFrame(rows))
    cache.write_partition(
        "short_interest",
        "all",
        pd.DataFrame(
            columns=[
                "ticker",
                "settlement_date",
                "si_shares",
                "si_pct_float",
                "avg_daily_volume_20d",
            ]
        ),
    )
    cache.write_partition(
        "earnings",
        "all",
        pd.DataFrame(columns=["ticker", "report_at", "actual_eps", "estimate_eps"]),
    )
    record_freshness(cache.root, "bars", as_of=stamps[-1], rows=n, now=_et(through, 17))


async def _rc(tmp_path: Path, through: date) -> RuntimeContext:
    cache = ParquetCache(root=tmp_path)
    _seed_sessions(cache, through)
    settings = Settings()
    settings.score.weights = {"f6_bollinger_breakout": 1.0, "f7_volume_spike": 1.0}
    settings.execution.auto_enter = True
    rc = RuntimeContext(cache=cache, settings=settings, tickers=["GME"], mode="sim")
    await rc.setup()
    rc.alerts = AlertSender(telegram_bot_token="t", telegram_chat_id="c", slack_webhook_url=None)
    rc.alerts._send_telegram = AsyncMock()  # type: ignore[method-assign]
    # The slot the nightly scan after the last bar's session would have written.
    rc.plan_slots["factor"] = factor_slot(_et(through + timedelta(days=1), 8))
    return rc


@pytest.mark.parametrize(
    ("now_day", "last_bar_day"),
    [
        (date(2026, 11, 27), date(2026, 11, 25)),  # after Thanksgiving
        (date(2026, 12, 7), date(2026, 12, 4)),  # Monday
        (date(2026, 12, 8), date(2026, 12, 7)),  # control: Tuesday
    ],
)
async def test_entry_plan_uses_previous_nyse_session_not_yesterday(
    tmp_path: Path, now_day: date, last_bar_day: date
) -> None:
    rc = await _rc(tmp_path, through=last_bar_day)
    assert rc.entries is not None
    decisions = await rc.entries.plan(
        _et(now_day, 8), rc.plan_slots["factor"], kill_active=False, kill_reason=None
    )
    assert [(d.ticker, d.accepted, d.reason) for d in decisions] == [("GME", True, None)]


async def test_premarket_plans_entries_after_thanksgiving(tmp_path: Path) -> None:
    rc = await _rc(tmp_path, through=date(2026, 11, 25))
    await rc.premarket_verify(now=_et(date(2026, 11, 27), 8))
    assert [p.ticker for p in rc.planned_entries] == ["GME"]
    rc.alerts._send_telegram.assert_not_awaited()  # type: ignore[attr-defined]


async def test_premarket_plans_entries_on_monday(tmp_path: Path) -> None:
    rc = await _rc(tmp_path, through=date(2026, 12, 4))
    await rc.premarket_verify(now=_et(date(2026, 12, 7), 8))
    assert [p.ticker for p in rc.planned_entries] == ["GME"]
    rc.alerts._send_telegram.assert_not_awaited()  # type: ignore[attr-defined]


async def test_premarket_refuses_bars_one_session_behind_midweek(tmp_path: Path) -> None:
    rc = await _rc(tmp_path, through=date(2026, 12, 7))
    await rc.premarket_verify(now=_et(date(2026, 12, 9), 8))
    assert rc.planned_entries == []
    send = rc.alerts._send_telegram  # type: ignore[attr-defined]
    send.assert_awaited_once()
    assert "bars: 1 session(s) behind 2026-12-08" in send.await_args.args[0]


_XMAS = date(2026, 12, 25)  # Friday, NYSE closed; 12-24 is a session


async def test_premarket_verify_noops_on_a_midweek_holiday(tmp_path: Path) -> None:
    rc = await _rc(tmp_path, through=date(2026, 12, 24))
    await rc.premarket_verify(now=_et(_XMAS, 8))
    assert rc.planned_entries == []
    await rc.tick(now=_et(_XMAS, 9, 36))
    assert rc.lifecycle_state.positions == {}
    assert rc.pending_buys.open() == []
    rc.alerts._send_telegram.assert_not_awaited()  # type: ignore[attr-defined]


async def test_holiday_premarket_drops_a_plan_restored_from_the_snapshot(tmp_path: Path) -> None:
    rc = await _rc(tmp_path, through=date(2026, 12, 24))
    rc.planned_entries = [EntryDecision("GME", 99.0, "CAR", True, None, 700.0)]  # as _restore would
    await rc.premarket_verify(now=_et(_XMAS, 8))
    assert rc.planned_entries == []
    await rc.tick(now=_et(_XMAS, 9, 36))
    assert rc.lifecycle_state.positions == {}


async def test_restored_plan_from_an_earlier_session_never_buys_after_a_late_restart(
    tmp_path: Path,
) -> None:
    """Phase 1 review finding: the holiday guard lived only in premarket_verify.
    A plan made Thu 12-24 08:00 and persisted, restored by a restart on Fri 12-25
    (a holiday) after the 08:00 cron had passed, was bought by the 09:35 tick."""
    store = JsonStateStore(tmp_path / "state.json")
    rc1 = await _rc(tmp_path / "a", through=date(2026, 12, 23))
    rc1.state_store = store
    await rc1.premarket_verify(now=_et(date(2026, 12, 24), 8))
    assert [p.ticker for p in rc1.planned_entries] == ["GME"]  # persisted, never executed
    snap = store.load()
    assert snap is not None
    assert snap["planned_session"] == "2026-12-24"

    for restart_day in (_XMAS, date(2026, 12, 28)):  # holiday, then the next session
        rc2 = await _rc(tmp_path / restart_day.isoformat(), through=date(2026, 12, 24))
        assert rc2.broker is not None
        rc2._restore(snap)
        assert [p.ticker for p in rc2.planned_entries] == ["GME"]
        await rc2.tick(now=_et(restart_day, 9, 36))
        assert rc2.lifecycle_state.positions == {}, restart_day
        assert rc2.pending_buys.open() == []
        assert rc2.planned_entries == []


async def test_plan_executes_on_its_own_session_and_legacy_snapshot_plan_is_dropped(
    tmp_path: Path,
) -> None:
    rc = await _rc(tmp_path / "a", through=date(2026, 12, 23))
    await rc.premarket_verify(now=_et(date(2026, 12, 24), 8))
    snap = copy.deepcopy(rc._snapshot())
    await rc.tick(now=_et(date(2026, 12, 24), 9, 36))
    assert set(rc.lifecycle_state.positions) == {"GME"}  # same session: buys as before

    legacy = {k: v for k, v in snap.items() if k != "planned_session"}
    rc2 = await _rc(tmp_path / "b", through=date(2026, 12, 23))
    rc2._restore(legacy)
    await rc2.tick(now=_et(date(2026, 12, 24), 9, 36))
    assert rc2.lifecycle_state.positions == {}
