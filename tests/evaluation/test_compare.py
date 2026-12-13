"""P6 Task 12: `agents compare` — replay vs factor model vs buy-and-hold."""

from __future__ import annotations

from datetime import UTC, datetime, time
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from squeeze_hunter.backtest.runner import BacktestConfig, run_backtest
from squeeze_hunter.cli import app
from squeeze_hunter.config import load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.factor_source import FactorModelSource
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.evaluation.compare import (
    buy_and_hold_equity,
    compare_sources,
    format_compare,
)
from squeeze_hunter.records import RecordStore
from squeeze_hunter.trading_calendar import trading_sessions
from tests.backtest.synthetic_universe import build_synthetic_universe

REPO = Path(__file__).resolve().parents[2]
START = datetime(2023, 3, 1, tzinfo=UTC)
END = datetime(2023, 3, 10, tzinfo=UTC)
SESSIONS = [d.date() for d in trading_sessions(START, END)]


def _world(tmp_path: Path, *, spy: bool = True):
    cache = ParquetCache(tmp_path / "parquet")
    tickers = build_synthetic_universe(cache)
    if spy:
        cache.write_partition(
            "bars",
            "SPY",
            pd.DataFrame(
                {
                    "ticker": "SPY",
                    "ts": [datetime.combine(s, time(5), tzinfo=UTC) for s in SESSIONS],
                    "open": [400.0 + i for i in range(len(SESSIONS))],
                    "high": [401.0 + i for i in range(len(SESSIONS))],
                    "low": [399.0 + i for i in range(len(SESSIONS))],
                    "close": [400.0 + i for i in range(len(SESSIONS))],
                    "volume": 1_000_000,
                }
            ),
        )
    records = RecordStore(cache, "sim-test")
    for s in SESSIONS:
        records.write_terminal_plan(
            s, PlanSlot(source="agent", session=s, status="ok", score_threshold=0.6, rows=[])
        )
    return cache, tickers


async def test_compare_runs_replay_factor_and_benchmark_over_the_same_sessions(tmp_path):
    cache, tickers = _world(tmp_path)
    settings = load_settings(REPO / "config/settings.example.yml")
    rep = await compare_sources(
        cache=cache,
        settings=settings,
        tickers=tickers,
        start=START.date(),
        end=END.date(),
        namespace="sim-test",
    )
    assert len(SESSIONS) == 8
    assert rep.sessions == 8
    assert [r.label for r in rep.rows] == [
        "agent replay (sim-test)",
        "factor model",
        "SPY buy-and-hold",
    ]
    assert rep.rows[0].final_equity == 100_000.0
    assert rep.rows[0].n_buys == 0
    assert rep.rows[0].hit_rate is None
    direct = await run_backtest(
        BacktestConfig(tickers, START, END, source=FactorModelSource()),
        cache=cache,
        settings=settings,
    )
    assert rep.rows[1].final_equity == pytest.approx(float(direct.equity_curve.iloc[-1]))
    assert rep.rows[2].total_return == pytest.approx(407.0 / 400.0 - 1)
    assert rep.rows[2].n_buys == 0
    assert rep.rows[2].hit_rate is None
    assert rep.replay_status_counts == {"ok": rep.sessions}
    text = format_compare(rep)
    assert "SPY buy-and-hold (gross of costs)" in text
    assert text.splitlines()[0] == "=== Compare 2023-03-01..2023-03-10 (8 sessions) ==="


async def test_compare_notes_a_missing_benchmark(tmp_path):
    cache, tickers = _world(tmp_path, spy=False)
    rep = await compare_sources(
        cache=cache,
        settings=load_settings(REPO / "config/settings.example.yml"),
        tickers=tickers,
        start=START.date(),
        end=END.date(),
        namespace="sim-test",
    )
    assert [r.label for r in rep.rows] == ["agent replay (sim-test)", "factor model"]
    assert rep.notes == ["SPY: no bars in the cache; ingest them with squeeze-hunter ingest bars"]
    assert rep.notes[0] in format_compare(rep)


def test_buy_and_hold_without_bars_returns_none(tmp_path):
    cache = ParquetCache(tmp_path)
    labels = [pd.Timestamp(datetime.combine(s, time(23, 59), tzinfo=UTC)) for s in SESSIONS]
    assert buy_and_hold_equity(cache, "SPY", labels, 100_000.0) is None


def test_buy_and_hold_forward_fills_missing_sessions(tmp_path):
    cache = ParquetCache(tmp_path)
    days = [SESSIONS[0], SESSIONS[2]]
    cache.write_partition(
        "bars",
        "SPY",
        pd.DataFrame(
            {
                "ts": [datetime.combine(d, time(5), tzinfo=UTC) for d in days],
                "close": [100.0, 110.0],
            }
        ),
    )
    labels = [pd.Timestamp(datetime.combine(s, time(23, 59), tzinfo=UTC)) for s in SESSIONS[:3]]
    eq = buy_and_hold_equity(cache, "SPY", labels, 1000.0)
    assert eq is not None
    assert list(eq) == [1000.0, 1000.0, 1100.0]
    assert list(eq.index) == labels
    late = [pd.Timestamp(datetime.combine(SESSIONS[1], time(23, 59), tzinfo=UTC))]
    cache.write_partition(
        "bars",
        "SPY",
        pd.DataFrame({"ts": [datetime.combine(SESSIONS[2], time(5), tzinfo=UTC)], "close": [1.0]}),
    )
    assert buy_and_hold_equity(cache, "SPY", late, 1000.0) is None


def test_compare_cli_writes_report_and_exits_2_on_missing_record(tmp_path):
    cache, _ = _world(tmp_path)
    tickers = tmp_path / "universe.txt"
    tickers.write_text("AAA\nBBB\n")
    base = [
        "agents",
        "compare",
        "--namespace",
        "sim-test",
        "--data",
        str(cache.root),
        "--tickers",
        str(tickers),
        "--out",
        str(tmp_path / "out"),
    ]
    ok = CliRunner().invoke(app, [*base, "--start", "2023-03-01", "--end", "2023-03-10"])
    assert ok.exit_code == 0, ok.output
    assert (tmp_path / "out/compare_sim-test_2023-03-01_2023-03-10.txt").is_file()
    missing = CliRunner().invoke(app, [*base, "--start", "2023-03-01", "--end", "2023-03-13"])
    assert missing.exit_code == 2
    assert "no terminal plan record" in missing.output
