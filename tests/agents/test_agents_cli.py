"""`squeeze-hunter agents run --session D` (P5 Task 16)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import AsyncMock

import pytest
import yaml
from typer.testing import CliRunner

from squeeze_hunter.agents.cli import (
    SnapshotUnreadableError,
    readonly_runtime,
    run_manual,
    shadow_day,
)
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


# --- shadow evening run without a broker (spec §6.1 amendment 2026-12-15) ---


async def test_shadow_equity_sizes_a_shadow_run_without_broker_or_snapshot(tmp_path):
    s = agent_settings(source="factor", shadow_equity=100_000.0)
    cache = ParquetCache(root=tmp_path)
    src = ScriptedSource(output=agent_output())
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, src)
    assert await run_manual(rc, NOW) == 0
    assert src.contexts[0].equity_usd == 100_000.0


async def test_shadow_equity_never_sizes_agent_decisions(tmp_path):
    s = agent_settings(source="agent", shadow_equity=100_000.0)
    cache = ParquetCache(root=tmp_path)
    src = ScriptedSource(output=agent_output())
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, src)
    assert await run_manual(rc, NOW) == 2
    assert src.calls == []


async def test_snapshot_equity_wins_over_shadow_equity(tmp_path):
    s = agent_settings(source="factor", shadow_equity=100_000.0)
    cache = ParquetCache(root=tmp_path)
    src = ScriptedSource(output=agent_output())
    rc = readonly_runtime(cache, s, ["GME"])
    rc.telemetry.record_equity(datetime(2026, 12, 14, 20, 0, tzinfo=UTC), 50_000.0)
    rc.agent_stack = make_stack(cache, s, src)
    assert await run_manual(rc, NOW) == 0
    assert src.contexts[0].equity_usd == 50_000.0


async def test_shadow_equity_never_stands_in_for_a_connected_broker(tmp_path):
    s = agent_settings(source="factor", shadow_equity=100_000.0)
    rc = readonly_runtime(ParquetCache(root=tmp_path), s, ["GME"])
    rc.broker = cast(Any, SimpleNamespace(get_equity_usd=AsyncMock(return_value=None)))
    assert await rc._agent_equity() is None


async def test_shadow_day_ingests_then_runs_the_session(tmp_path):
    s = agent_settings(source="factor", shadow_equity=100_000.0)
    cache = ParquetCache(root=tmp_path)
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, ScriptedSource(output=agent_output()))
    order: list[str] = []

    def job(name: str, ok: bool) -> Any:
        async def run(now: datetime) -> bool:
            assert now == NOW
            order.append(name)
            return ok

        return run

    rc.ingest_eod_safe = job("ingest_eod", True)  # type: ignore[method-assign]
    rc.social_ingest_safe = job("social_ingest", True)  # type: ignore[method-assign]
    assert await shadow_day(rc, NOW, clock=lambda: NOW) == 0
    assert order == ["ingest_eod", "social_ingest"]
    plan = rc.agent_stack.records.read_terminal_plan(D)
    assert plan is not None
    assert plan.status == "ok"


async def test_shadow_day_still_runs_the_session_when_an_ingest_failed(tmp_path, capsys):
    s = agent_settings(source="factor", shadow_equity=100_000.0)
    cache = ParquetCache(root=tmp_path)
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, ScriptedSource(output=agent_output()))

    async def failed(now: datetime) -> bool:
        return False

    rc.ingest_eod_safe = failed  # type: ignore[method-assign]
    rc.social_ingest_safe = failed  # type: ignore[method-assign]
    assert await shadow_day(rc, NOW, clock=lambda: NOW) == 0
    err = capsys.readouterr().err
    assert "EOD ingest failed" in err
    assert "social ingest failed" in err
    assert rc.agent_stack.records.read_terminal_plan(D) is not None


def _config_file(tmp_path: Path, source: str) -> Path:
    s = agent_settings(source=source, shadow_equity=100_000.0)
    path = tmp_path / "settings.yml"
    path.write_text(yaml.safe_dump(s.model_dump(mode="json")))
    return path


def test_agents_shadow_refuses_when_agents_decide(tmp_path, monkeypatch):
    import squeeze_hunter.agents.cli as agents_cli

    monkeypatch.setattr(agents_cli, "_utcnow", lambda: datetime(2026, 12, 14, 23, 30, tzinfo=UTC))
    cfg = _config_file(tmp_path, "agent")
    out = CliRunner().invoke(app, ["agents", "shadow", "--config", str(cfg)])
    assert out.exit_code == 2
    assert "shadow mode only" in out.output


def test_agents_shadow_refuses_before_the_evening_run(tmp_path, monkeypatch):
    import squeeze_hunter.agents.cli as agents_cli

    monkeypatch.setattr(agents_cli, "_utcnow", lambda: datetime(2026, 12, 14, 20, 0, tzinfo=UTC))
    cfg = _config_file(tmp_path, "factor")
    out = CliRunner().invoke(app, ["agents", "shadow", "--config", str(cfg)])
    assert out.exit_code == 2
    assert "not before 18:00 ET" in out.output


def test_agents_shadow_refuses_on_a_non_trading_day(tmp_path, monkeypatch):
    import squeeze_hunter.agents.cli as agents_cli

    monkeypatch.setattr(agents_cli, "_utcnow", lambda: datetime(2026, 12, 12, 23, 30, tzinfo=UTC))
    cfg = _config_file(tmp_path, "factor")
    out = CliRunner().invoke(app, ["agents", "shadow", "--config", str(cfg)])
    assert out.exit_code == 2
    assert "not a trading session" in out.output


async def test_shadow_day_refuses_when_the_ingests_ran_past_the_deadline(tmp_path, capsys):
    # Review finding: the session ran on the clock from before the ingests.
    s = agent_settings(source="factor", shadow_equity=100_000.0)
    cache = ParquetCache(root=tmp_path)
    src = ScriptedSource(output=agent_output())
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, src)

    async def ok(now: datetime) -> bool:
        return True

    rc.ingest_eod_safe = ok  # type: ignore[method-assign]
    rc.social_ingest_safe = ok  # type: ignore[method-assign]
    after_deadline = datetime(2026, 12, 15, 2, 31, tzinfo=UTC)  # 21:31 ET on D
    assert await shadow_day(rc, NOW, clock=lambda: after_deadline) == 2
    assert "past the agent deadline" in capsys.readouterr().err
    assert src.calls == []


async def test_shadow_day_runs_the_session_on_the_clock_after_the_ingests(tmp_path):
    s = agent_settings(source="factor", shadow_equity=100_000.0)
    cache = ParquetCache(root=tmp_path)
    src = ScriptedSource(output=agent_output())
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, src)

    async def ok(now: datetime) -> bool:
        return True

    rc.ingest_eod_safe = ok  # type: ignore[method-assign]
    rc.social_ingest_safe = ok  # type: ignore[method-assign]
    later = datetime(2026, 12, 15, 0, 10, tzinfo=UTC)  # 19:10 ET on D
    assert await shadow_day(rc, NOW, clock=lambda: later) == 0
    assert src.as_of == [later]


async def test_shadow_day_skips_the_paid_ingests_when_the_session_is_recorded(tmp_path, capsys):
    # Review finding: a second run the same evening bought X reads again.
    s = agent_settings(source="factor", shadow_equity=100_000.0)
    cache = ParquetCache(root=tmp_path)
    rc = readonly_runtime(cache, s, ["GME"])
    rc.agent_stack = make_stack(cache, s, ScriptedSource(output=agent_output()))
    calls: list[str] = []

    async def ok(now: datetime) -> bool:
        calls.append("ingest")
        return True

    rc.ingest_eod_safe = ok  # type: ignore[method-assign]
    rc.social_ingest_safe = ok  # type: ignore[method-assign]
    assert await shadow_day(rc, NOW, clock=lambda: NOW) == 0
    calls.clear()
    assert await shadow_day(rc, NOW, clock=lambda: NOW) == 2
    assert calls == []
    assert "already recorded" in capsys.readouterr().err


def test_agents_shadow_refuses_while_a_daemon_snapshot_exists(tmp_path, monkeypatch):
    # Review finding: a leftover snapshot's equity, book and killswitch
    # silently replaced the daemon-less shadow state.
    import squeeze_hunter.agents.cli as agents_cli

    monkeypatch.setattr(agents_cli, "_utcnow", lambda: datetime(2026, 12, 14, 23, 30, tzinfo=UTC))
    state = tmp_path / "runtime.json"
    state.write_text("{}")
    s = agent_settings(source="factor", shadow_equity=100_000.0, state_path=str(state))
    cfg = tmp_path / "settings.yml"
    cfg.write_text(yaml.safe_dump(s.model_dump(mode="json")))
    out = CliRunner().invoke(app, ["agents", "shadow", "--config", str(cfg)])
    assert out.exit_code == 2
    assert "daemon state" in out.output
    assert state.read_text() == "{}"
