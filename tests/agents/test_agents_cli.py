"""`squeeze-hunter agents run --session D` (P5 Task 16)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from typer.testing import CliRunner

from squeeze_hunter.agents.cli import SnapshotUnreadableError, readonly_runtime, run_manual
from squeeze_hunter.cli import app
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.runtime import RuntimeContext
from squeeze_hunter.store.state import JsonStateStore
from tests.fakes.fake_source import (
    NOW,
    ROW_ABC,
    D,
    ScriptedSource,
    agent_output,
    agent_settings,
    make_stack,
    position,
)


def test_agents_run_refuses_a_session_other_than_today():
    out = CliRunner().invoke(app, ["agents", "run", "--session", "2020-01-02"])
    assert out.exit_code == 2
    assert "only today's ET session" in out.output


def test_agents_run_refuses_a_malformed_session():
    out = CliRunner().invoke(app, ["agents", "run", "--session", "yesterday"])
    assert out.exit_code == 2


async def test_run_manual_reads_the_snapshot_and_never_writes_it(tmp_path):
    s = agent_settings(state_path=str(tmp_path / "state.json"))
    cache = ParquetCache(root=tmp_path / "parquet")
    seed = RuntimeContext(cache=cache, settings=s, tickers=["GME"], mode="paper")
    seed.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    seed.telemetry.record_equity(datetime(2026, 12, 14, 20, 0, tzinfo=UTC), 100_000.0)
    JsonStateStore(tmp_path / "state.json").save(seed._snapshot())
    before = (tmp_path / "state.json").read_bytes()
    src = ScriptedSource(output=agent_output([ROW_ABC]))
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, src)
    assert await run_manual(rc, NOW) == 0
    assert src.contexts[0].book.positions["B"]["source"] == "agent"
    plan = rc.agent_stack.records.read_terminal_plan(D)
    assert plan is not None
    assert plan.status == "ok"
    assert (tmp_path / "state.json").read_bytes() == before


async def test_run_manual_refuses_without_known_equity(tmp_path):
    s = agent_settings()
    cache = ParquetCache(root=tmp_path)
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, ScriptedSource(output=agent_output()))
    assert await run_manual(rc, NOW) == 2
    assert rc.agent_stack.records.read_terminal_plan(D) is None
    assert rc.agent_stack.records.read("agent_runs", D).empty


async def test_run_manual_maps_a_non_ok_status_to_exit_1(tmp_path):
    s = agent_settings()
    cache = ParquetCache(root=tmp_path)
    rc = readonly_runtime(cache, s, ["GME"])
    rc.telemetry.record_equity(datetime(2026, 12, 14, 20, 0, tzinfo=UTC), 100_000.0)
    rc.agent_stack = make_stack(
        cache, s, ScriptedSource(output=agent_output(status="budget_exhausted"))
    )
    assert await run_manual(rc, NOW) == 1


def test_readonly_runtime_leaves_a_corrupt_snapshot_in_place(tmp_path):
    path = tmp_path / "state.json"
    path.write_text("{not json")
    s = agent_settings(state_path=str(path))
    with pytest.raises(SnapshotUnreadableError):
        readonly_runtime(ParquetCache(root=tmp_path / "parquet"), s, ["GME"])
    assert path.read_text() == "{not json"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["state.json"]


def test_agents_run_refuses_before_the_evening_run(monkeypatch):
    import squeeze_hunter.agents.cli as agents_cli

    monkeypatch.setattr(agents_cli, "_utcnow", lambda: datetime(2026, 12, 14, 20, 0, tzinfo=UTC))
    out = CliRunner().invoke(app, ["agents", "run", "--session", "2026-12-14"])
    assert out.exit_code == 2
    assert "not before 18:00 ET" in out.output
