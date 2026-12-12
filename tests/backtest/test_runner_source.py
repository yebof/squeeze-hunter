"""Phase 2 Task 19: the runner takes decisions from a DecisionSource
(spec 2026-12-12 §6.1, §6.2)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from unittest.mock import patch

import pandas as pd

from squeeze_hunter.backtest.runner import BacktestConfig, BacktestResult, run_backtest
from squeeze_hunter.backtest.walk_forward import WalkForwardConfig, run_walk_forward
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from tests.backtest.test_runner_session_alignment import _bar, _run_full, _sessions, _write
from tests.backtest.test_walk_forward import _cfg_kwargs
from tests.fakes.scripted_source import ScriptedSource, agent_output, agent_row


async def _agent_run(tmp_path, source, n=6, start="2024-06-03", end="2024-06-10", bars=None):
    cache = ParquetCache(root=tmp_path)
    d = _sessions(start, n)
    _write(cache, bars or [_bar(t, 100, 101, 99, 100) for t in d])
    cfg = BacktestConfig(
        tickers=["AMC"],
        start=datetime.fromisoformat(start).replace(tzinfo=UTC),
        end=datetime.fromisoformat(end).replace(tzinfo=UTC),
        score_threshold=99.0,
        source=source,
    )
    return await run_backtest(cfg, cache=cache, settings=Settings())


async def test_runner_default_source_matches_patched_scan(tmp_path) -> None:
    cache = ParquetCache(root=tmp_path)
    _write(cache, [_bar(t, 100, 101, 99, 100) for t in _sessions("2024-06-03", 4)])
    res = await _run_full(cache, "2024-06-03", "2024-06-06")
    buys = res.trade_log[res.trade_log["side"] == "buy"]
    assert len(buys) == 1
    assert buys.iloc[0]["source"] == "factor"
    assert res.final_book["GME"]["source"] == "factor"


async def test_runner_takes_threshold_and_gate_universe_from_source_output(tmp_path) -> None:
    src = ScriptedSource({date(2024, 6, 3): agent_output([agent_row(conviction=0.7, horizon=10)])})
    res = await _agent_run(tmp_path, src)
    buys = res.trade_log[res.trade_log["side"] == "buy"]
    assert list(buys["ticker"]) == ["GME"]
    assert buys.iloc[0]["source"] == "agent"
    assert buys.iloc[0]["run_id"] == "run-1"
    assert res.decisions.iloc[0]["conviction"] == 0.7
    assert src.calls[0][0] == date(2024, 6, 3)


async def test_runner_entry_meta_comes_from_the_decision(tmp_path) -> None:
    res = await _agent_run(
        tmp_path, ScriptedSource({date(2024, 6, 3): agent_output([agent_row(horizon=10)])})
    )
    meta = res.final_book["GME"]
    assert (
        meta["source"],
        meta["agent_stop_price"],
        meta["horizon_sessions"],
        meta["run_id"],
        meta["entry_score"],
    ) == ("agent", 50.0, 10, "run-1", 0.8)
    assert meta["qty"] == int(0.04 * 100_000 // 100.0)


async def test_walk_forward_passes_source_through(tmp_path) -> None:
    seen = []

    async def fake_bt(cfg, cache, settings):
        seen.append(cfg.source)
        return BacktestResult(pd.Series(dtype=float), pd.DataFrame(), pd.DataFrame())

    src = ScriptedSource({})
    with patch("squeeze_hunter.backtest.walk_forward.run_backtest", side_effect=fake_bt):
        await run_walk_forward(
            WalkForwardConfig(**_cfg_kwargs(source=src)), ParquetCache(tmp_path), Settings()
        )
    assert seen
    assert all(s is src for s in seen)
