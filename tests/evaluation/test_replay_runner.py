"""P6 Task 4: the unchanged runner trades a recorded plan through ReplaySource."""

from __future__ import annotations

from datetime import UTC, datetime

import pandas as pd

from squeeze_hunter.backtest.runner import BacktestConfig, run_backtest
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.replay_source import ReplaySource
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.records import RecordStore
from squeeze_hunter.trading_calendar import trading_sessions
from tests.backtest.synthetic_universe import build_synthetic_universe
from tests.decision.test_replay_source import ROW


async def test_replay_backtest_fills_recorded_plan_at_next_open(tmp_path):
    cache = ParquetCache(tmp_path / "parquet")
    tickers = build_synthetic_universe(cache)
    start, end = datetime(2023, 3, 1, tzinfo=UTC), datetime(2023, 3, 10, tzinfo=UTC)
    sessions = [d.date() for d in trading_sessions(start, end)]
    records = RecordStore(cache, "sim-test")
    row = ROW | {"ticker": "AAA", "invalidation_price": 1.0, "limit_price": None}
    for s in sessions:
        records.write_terminal_plan(
            s, PlanSlot("agent", s, "ok", 0.6, [row] if s == sessions[0] else [])
        )
    src = ReplaySource(records)
    res = await run_backtest(
        BacktestConfig(tickers, start, end, source=src), cache=cache, settings=Settings()
    )
    buys = res.trade_log[res.trade_log["side"] == "buy"]
    assert list(buys["ticker"]) == ["AAA"]
    assert pd.Timestamp(buys.iloc[0]["ts"]).date() == sessions[1]
    assert src.status_counts == {"ok": len(sessions)}
    assert src.planned[sessions[0]] == ("AAA",)
    again = await run_backtest(
        BacktestConfig(tickers, start, end, source=ReplaySource(records)),
        cache=cache,
        settings=Settings(),
    )
    pd.testing.assert_frame_equal(res.trade_log, again.trade_log)
