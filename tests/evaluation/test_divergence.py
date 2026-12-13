"""P6 Task 4: replay-vs-live divergence report."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.evaluation.divergence import (
    Divergence,
    divergence_report,
    format_divergence,
    holdings_by_session,
    live_agent_trades,
)
from squeeze_hunter.execution.exit_log import ExitLog
from squeeze_hunter.records import RecordStore

D, D1, D2, D3 = date(2026, 8, 3), date(2026, 8, 4), date(2026, 8, 5), date(2026, 8, 6)


def _fill(live, session, ticker, *, plan_session="2026-08-03", order_id="o1", qty=10):
    live.write(
        "entry_fills",
        session,
        [
            {
                "ts": datetime.combine(session, datetime.min.time(), tzinfo=UTC).isoformat(),
                "ticker": ticker,
                "side": "buy",
                "qty": qty,
                "price": 10.0,
                "reason": "entry",
                "source": "agent",
                "run_id": "r1",
                "plan_session": plan_session,
                "order_id": order_id,
            }
        ],
        dedup_keys=["order_id"],
    )


def _exit(cache, session, ticker, reason, qty=10):
    ExitLog(cache, "live").record(
        {
            "ts": datetime(session.year, session.month, session.day, 15, 0, tzinfo=UTC),
            "ticker": ticker,
            "side": "sell",
            "qty": qty,
            "price": 9.0,
            "reason": reason,
            "partial": False,
            "source": "agent",
            "run_id": "r1",
        }
    )


def _buys(*tickers, day=D1):
    return pd.DataFrame(
        [
            {
                "ts": datetime.combine(day, datetime.min.time(), tzinfo=UTC),
                "ticker": t,
                "side": "buy",
                "qty": 10,
            }
            for t in tickers
        ]
    )


def test_divergence_flags_planned_row_not_filled_live(tmp_path):
    live = RecordStore(ParquetCache(tmp_path), "live")
    _fill(live, D1, "AAA")
    divs = divergence_report(
        replay_trades=_buys("AAA", "BBB"), planned={D: ["AAA", "BBB"]}, live=live, sessions=[D, D1]
    )
    assert Divergence(D, "planned_not_filled_live", "BBB") in divs
    assert Divergence(D1, "held_replay_not_live", "BBB") in divs
    assert not any(d.ticker == "AAA" for d in divs)
    assert divs == sorted(divs)


def test_divergence_flags_live_position_the_replay_never_held(tmp_path):
    live = RecordStore(ParquetCache(tmp_path), "live")
    _fill(live, D1, "CCC")
    divs = divergence_report(
        replay_trades=pd.DataFrame(), planned={D: []}, live=live, sessions=[D, D1]
    )
    assert Divergence(D, "filled_live_not_planned", "CCC") in divs
    assert Divergence(D1, "held_live_not_replay", "CCC") in divs


def test_holdings_by_session_nets_partial_sells():
    trades = pd.DataFrame(
        [
            {"ts": datetime(2026, 8, 4, tzinfo=UTC), "ticker": "AAA", "side": "buy", "qty": 10},
            {"ts": datetime(2026, 8, 5, tzinfo=UTC), "ticker": "AAA", "side": "sell", "qty": 5},
            {"ts": datetime(2026, 8, 6, tzinfo=UTC), "ticker": "AAA", "side": "sell", "qty": 5},
        ]
    )
    held = holdings_by_session(trades, [D1, D2, D3])
    assert held == {D1: frozenset({"AAA"}), D2: frozenset({"AAA"}), D3: frozenset()}


def test_reconciled_flat_duplicate_does_not_hide_a_later_reentry(tmp_path):
    cache = ParquetCache(tmp_path)
    live = RecordStore(cache, "live")
    _fill(live, D1, "AAA", order_id="o1")
    _exit(cache, D2, "AAA", "emergency_flatten")
    _exit(cache, D2, "AAA", "reconciled_flat")  # the same lot, noticed by the reconcile
    _fill(live, D3, "AAA", plan_session="2026-08-05", order_id="o2")
    trades = live_agent_trades(live, [D1, D2, D3])
    assert (trades["reason"] == "reconciled_flat").sum() == 0
    assert holdings_by_session(trades, [D1, D2, D3])[D3] == frozenset({"AAA"})


def test_empty_replay_and_empty_live_namespace_give_no_divergence(tmp_path):
    live = RecordStore(ParquetCache(tmp_path), "live")
    assert (
        divergence_report(replay_trades=pd.DataFrame(), planned={}, live=live, sessions=[D, D1])
        == []
    )
    assert holdings_by_session(pd.DataFrame(), [D]) == {D: frozenset()}


def test_format_divergence_header_and_lines():
    text = format_divergence([Divergence(D, "planned_not_filled_live", "BBB")])
    lines = text.splitlines()
    assert lines[0] == (
        "Divergences from live (replay starts flat; live positions opened before --start "
        "show as held_live_not_replay): 1"
    )
    assert lines[1] == "2026-08-03  planned_not_filled_live  BBB"
