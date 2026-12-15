"""P6 Task 5: `backtest --source factor|replay --namespace`."""

from __future__ import annotations

from datetime import UTC, datetime

from typer.testing import CliRunner

from squeeze_hunter.cli import app
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.records import RecordStore
from squeeze_hunter.trading_calendar import trading_sessions
from tests.backtest.synthetic_universe import build_synthetic_universe
from tests.decision.test_replay_source import ROW

START, END = "2023-03-01", "2023-03-10"


def _seed(tmp_path):
    cache = ParquetCache(tmp_path / "parquet")
    tickers = build_synthetic_universe(cache)
    tickers_file = tmp_path / "tickers.txt"
    tickers_file.write_text("\n".join(tickers))
    sessions = [
        d.date()
        for d in trading_sessions(
            datetime(2023, 3, 1, tzinfo=UTC), datetime(2023, 3, 10, tzinfo=UTC)
        )
    ]
    records = RecordStore(cache, "sim-test")
    row = ROW | {"ticker": "AAA", "invalidation_price": 1.0, "limit_price": None}
    for s in sessions:
        records.write_terminal_plan(
            s, PlanSlot("agent", s, "ok", 0.6, [row] if s == sessions[0] else [])
        )
    return cache, tickers_file, sessions


def _replay_args(tmp_path, tickers_file, *extra):
    return [
        "backtest",
        "--source",
        "replay",
        "--namespace",
        "sim-test",
        "--start",
        START,
        "--end",
        END,
        "--data",
        str(tmp_path / "parquet"),
        "--tickers",
        str(tickers_file),
        "--out",
        str(tmp_path / "out"),
        *extra,
    ]


def test_backtest_cli_replay_writes_report_with_status_counts(tmp_path):
    _, tickers_file, sessions = _seed(tmp_path)
    result = CliRunner().invoke(app, _replay_args(tmp_path, tickers_file))
    assert result.exit_code == 0, result.output
    assert f"Statuses: ok={len(sessions)}" in result.output
    assert "Divergences: n/a for sim namespaces" in result.output
    assert "=== Replay backtest (namespace sim-test) ===" in result.output
    out = tmp_path / "out" / "replay_sim-test"
    for name in ("trades.csv", "equity.csv", "decisions.parquet", "replay_report.txt"):
        assert (out / name).is_file(), name


def test_backtest_cli_replay_missing_terminal_record_exits_2(tmp_path):
    cache, tickers_file, sessions = _seed(tmp_path)
    (cache.root / "agent_plans" / f"sim-test__{sessions[3].isoformat()}.parquet").unlink()
    result = CliRunner().invoke(app, _replay_args(tmp_path, tickers_file))
    assert result.exit_code == 2
    assert "no terminal plan record" in result.output


def test_backtest_cli_replay_without_start_end_exits_2(tmp_path):
    _, tickers_file, _ = _seed(tmp_path)
    args = [a for a in _replay_args(tmp_path, tickers_file) if a not in ("--start", START)]
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 2


def test_backtest_cli_factor_without_windows_exits_2(tmp_path):
    result = CliRunner().invoke(app, ["backtest", "--train-start", "2023-01-01"])
    assert result.exit_code == 2
    assert "factor backtest needs --train-start, --train-end and --holdout" in result.output


def test_backtest_cli_factor_rejects_start_end(tmp_path):
    result = CliRunner().invoke(
        app,
        [
            "backtest",
            "--train-start",
            "2023-01-01",
            "--train-end",
            "2023-06-01",
            "--holdout",
            "2023-07-01:2023-08-01",
            "--start",
            START,
        ],
    )
    assert result.exit_code == 2
    assert "--start/--end apply to --source replay" in result.output


def test_backtest_cli_unknown_source_exits_2(tmp_path):
    result = CliRunner().invoke(app, ["backtest", "--source", "llm"])
    assert result.exit_code == 2


def test_backtest_cli_replay_reproduction_mismatch_exits_3_after_writing(tmp_path):
    from dataclasses import replace

    from squeeze_hunter.execution.decision_inputs import encode_decision_inputs
    from tests.execution.test_decision_inputs import _inputs

    cache, tickers_file, sessions = _seed(tmp_path)
    inputs = _inputs()
    tampered = replace(
        inputs,
        plan_session=sessions[0],
        decisions=[replace(inputs.decisions[0], size_usd=1.0), *inputs.decisions[1:]],
    )
    RecordStore(cache, "sim-test").write(
        "decision_inputs",
        sessions[0],
        [encode_decision_inputs(tampered)],
        dedup_keys=["slot_source"],
    )
    result = CliRunner().invoke(app, _replay_args(tmp_path, tickers_file))
    assert result.exit_code == 3, result.output
    assert f"MISMATCH {sessions[0].isoformat()}" in result.output
    assert "0/1 sessions match" in result.output
    assert (tmp_path / "out" / "replay_sim-test" / "replay_report.txt").is_file()
