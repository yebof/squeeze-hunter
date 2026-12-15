"""P6 Task 10: `agents simulate` — isolated, offline, namespaced, capped."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from squeeze_hunter.backtest.runner import BacktestResult
from squeeze_hunter.cli import app
from squeeze_hunter.config import load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.source import SourceContext, SourceOutput
from squeeze_hunter.evaluation.sim_env import create_sim_environment
from squeeze_hunter.evaluation.simulate import (
    SimPreflightError,
    SimSessionSource,
    SimulationReport,
    contaminated_sessions,
    format_simulation_report,
    run_simulation,
)
from squeeze_hunter.execution.lifecycle import LifecycleState
from tests.backtest.synthetic_universe import build_synthetic_universe
from tests.evaluation.fixtures import seed_agent_reference
from tests.fakes.stage_llm import StageScriptedLLM, json_text, refusal

REPO = Path(__file__).resolve().parents[2]
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)
RUN = "20261212T000000-abc123"
SESSIONS = [date(2023, 3, 1), date(2023, 3, 2), date(2023, 3, 3)]


def _settings(tmp: Path):
    s = load_settings(REPO / "config/settings.example.yml")
    s.agents.simulation.root = str(tmp / "sim")
    s.agents.simulation.training_cutoff = {
        "gpt-6.1-sol": date(2023, 3, 2),
        "gpt-6-luna": date(2023, 3, 2),
    }
    s.data.state_path = ""
    return s


def _hashes(root: Path) -> dict[Path, str]:
    return {
        p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in root.rglob("*")
        if p.is_file() and p.relative_to(root) != Path("budget/.lock")
    }


def _llm():
    return StageScriptedLLM(
        {
            "research": refusal,
            "review": refusal,
            "portfolio": json_text({"entries": [], "position_actions": []}),
        }
    )


@pytest.mark.parametrize("anonymize", [False, True])
async def test_simulation_is_isolated_offline_and_namespaced(tmp_path, no_network, anonymize):
    shared = tmp_path / "shared"
    cache = ParquetCache(shared)
    tickers = build_synthetic_universe(cache)
    seed_agent_reference(cache, tickers, SESSIONS)
    before = _hashes(shared)
    llm = _llm()
    rep = await run_simulation(
        shared_root=shared,
        settings=_settings(tmp_path),
        tickers=tickers,
        start=SESSIONS[0],
        end=SESSIONS[-1],
        client=llm,
        max_usd=5.0,
        anonymize=anonymize,
        run_id=RUN,
        clock=lambda: NOW,
    )
    after = _hashes(shared)
    assert set(before) <= set(after)
    assert all(p.parts[0] == "budget" for p in after if after[p] != before.get(p))
    root = tmp_path / "sim" / RUN / "parquet"
    for d in ("2023-03-01", "2023-03-02", "2023-03-03"):
        assert (root / f"agent_plans/sim-{RUN}__{d}.parquet").is_file()
    assert not list(root.rglob("live__*"))
    assert sum(rep.status_counts.values()) == 3
    assert rep.sessions == SESSIONS
    assert rep.technicals_only_sessions == rep.sessions
    assert rep.contaminated_sessions == [date(2023, 3, 1), date(2023, 3, 2)]
    assert rep.anonymized is anonymize
    assert any(r.stage == "research" for r in llm.requests)
    assert 0 < rep.spent_usd <= 5.0
    for name in ("report.txt", "trades.csv", "equity.csv", "decisions.parquet"):
        assert (root.parent / name).is_file()
    assert (
        (root.parent / "report.txt").read_text().startswith(f"=== Agent simulation sim-{RUN} ===")
    )
    if anonymize:
        seen = json.dumps([[r.system, r.messages] for r in llm.requests])
        assert not re.search(
            r"\b(AAA|BBB|CCC|DDD|EEE|FFF|GGG|HHH|III|JJJ)\b|\d{4}-\d{2}-\d{2}", seen
        )


class _RecordingAnonymizer:
    def __init__(self) -> None:
        self.calls: list[tuple] = []

    def begin_session(self, session, universe, names) -> None:
        self.calls.append((session, universe, dict(names)))


class _StubSource:
    async def decide(self, session, as_of, ctx) -> SourceOutput:
        return SourceOutput(
            source="agent",
            status="ok",
            candidates=pd.DataFrame(),
            position_actions={},
            held_scores={},
            gate_universe=frozenset(),
            score_threshold=0.5,
        )


async def test_sim_session_source_passes_company_names_to_the_anonymizer(tmp_path):
    s = date(2023, 3, 1)
    shared = tmp_path / "shared"
    cache = ParquetCache(shared)
    build_synthetic_universe(cache)
    seed_agent_reference(cache, ["AAA"], [s])
    env = create_sim_environment(shared, tmp_path / "sim", RUN)
    stub = _RecordingAnonymizer()
    src = SimSessionSource(_StubSource(), env.cache, stub)
    as_of = datetime(2023, 3, 1, 23, 59, tzinfo=UTC)
    ctx = SourceContext(
        BacktestProvider(cache=env.cache, clock=Clock(now=as_of)),
        env.cache,
        _settings(tmp_path),
        ["AAA", "BBB"],
        LifecycleState(positions={"HELD": {"source": "agent"}}),
        100_000.0,
        False,
    )
    await src.decide(s, as_of, ctx)
    assert env.cache.as_of_session == s
    session, universe, names = stub.calls[0]
    assert session == s
    assert {"AAA", "BBB", "HELD"} <= universe
    assert names == {"AAA": "AAA Corp - Common Stock", "ZZZZ": "ZZZZ Corp Common Stock"}


async def test_simulation_preflight_stops_before_any_llm_call_when_nothing_is_eligible(
    tmp_path, no_network
):
    shared = tmp_path / "shared"
    tickers = build_synthetic_universe(ParquetCache(shared))
    llm = _llm()
    with pytest.raises(SimPreflightError, match="not_listed_common_stock"):
        await run_simulation(
            shared_root=shared,
            settings=_settings(tmp_path),
            tickers=tickers,
            start=SESSIONS[0],
            end=SESSIONS[-1],
            client=llm,
            max_usd=5.0,
            anonymize=False,
            run_id=RUN,
            clock=lambda: NOW,
        )
    assert llm.requests == []


def test_contaminated_sessions_up_to_latest_cutoff_and_all_when_unknown():
    s = [date(2026, 6, 29), date(2026, 6, 30), date(2026, 7, 1)]
    assert contaminated_sessions(s, {"gpt-6.1-sol": date(2026, 6, 30)}) == s[:2]
    assert contaminated_sessions(s, {"gpt-6.1-sol": date(2026, 6, 30), "gpt-unknown": None}) == s
    july = [date(2026, 7, 1), date(2026, 11, 30)]  # the funded simulation window
    cutoffs = {"gpt-6.1-sol": date(2026, 4, 30), "gpt-6-luna": date(2026, 5, 18)}
    assert contaminated_sessions(july, cutoffs) == []


def _empty_result() -> BacktestResult:
    return BacktestResult(
        equity_curve=pd.Series([100_000.0, 100_000.0]),
        trade_log=pd.DataFrame(columns=["ticker", "side", "qty", "price", "pnl"]),
        daily_metrics=pd.DataFrame(),
    )


def test_simulation_report_header_names_cutoffs_modes_and_spend():
    sessions = [date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 6)]
    rep = SimulationReport(
        run_id=RUN,
        namespace=f"sim-{RUN}",
        sessions=sessions,
        status_counts={"ok": 3},
        technicals_only_sessions=sessions,
        model_cutoffs={"gpt-6.1-sol": date(2026, 4, 30), "gpt-6-luna": date(2026, 5, 18)},
        contaminated_sessions=[],
        anonymized=False,
        spent_usd=1.25,
        max_usd=300.0,
        grant_remaining_usd=298.75,
        result=_empty_result(),
    )
    text = format_simulation_report(rep)
    lines = text.splitlines()
    assert lines[0] == f"=== Agent simulation sim-{RUN} ==="
    assert lines[1] == "Sessions: 2026-07-01..2026-07-06 (3)"
    for want in (
        "Model gpt-6.1-sol: training cutoff 2026-04-30",
        "Model gpt-6-luna: training cutoff 2026-05-18",
        "Contaminated (on or before a model's training cutoff): 0/3 sessions",
        "Technicals and fundamentals only (no social archive): 3/3 sessions",
        "Recheck: not run in sim; fill-time gap and invalidation rules applied at the next open",
        "X candidate checks: not run in sim",
        "Anonymized: no",
        "Spend: $1.25 of run cap $300.00; evaluation grant remaining $298.75",
        "Statuses: ok=3",
        "Portfolio sees no closed-trade history in sim",
    ):
        assert want in lines, want
    assert any(ln.startswith("Sharpe=") for ln in lines)


def test_simulation_report_marks_unknown_cutoff():
    rep = SimulationReport(
        run_id=RUN,
        namespace=f"sim-{RUN}",
        sessions=[date(2026, 7, 1)],
        status_counts={"ok": 1},
        technicals_only_sessions=[],
        model_cutoffs={"gpt-x": None},
        contaminated_sessions=[date(2026, 7, 1)],
        anonymized=True,
        spent_usd=0.0,
        max_usd=1.0,
        grant_remaining_usd=0.0,
        result=_empty_result(),
    )
    text = format_simulation_report(rep)
    assert "Model gpt-x: training cutoff unknown" in text
    assert "Anonymized: yes (tickers, company names, ISO dates)" in text


def _yaml_copy(tmp_path: Path, **budget_eval) -> Path:
    data = yaml.safe_load((REPO / "config/settings.example.yml").read_text())
    data["budget"]["evaluation"].update(budget_eval)
    p = tmp_path / "settings.yml"
    p.write_text(yaml.safe_dump(data))
    return p


def test_simulate_cli_refuses_without_grant_or_max_usd(tmp_path):
    cfg = _yaml_copy(tmp_path, initial_grant_usd=0)
    out = CliRunner().invoke(
        app,
        [
            "agents",
            "simulate",
            "--start",
            "2023-03-01",
            "--end",
            "2023-03-03",
            "--config",
            str(cfg),
            "--data",
            str(tmp_path / "parquet"),
        ],
    )
    assert out.exit_code == 2
    assert "pass --max-usd" in out.output


def test_simulate_cli_does_not_require_agents_enabled(tmp_path, monkeypatch):
    """Simulations run before live enablement: the example YAML ships
    agents.enabled false, and the command gets past that to the client."""
    import squeeze_hunter.agents.stack as stack_mod

    def fail(settings):
        raise stack_mod.AgentStackConfigError("no key in test")

    monkeypatch.setattr(stack_mod, "build_live_llm_client", fail)
    cfg = _yaml_copy(tmp_path)
    out = CliRunner().invoke(
        app,
        [
            "agents",
            "simulate",
            "--start",
            "2023-03-01",
            "--end",
            "2023-03-03",
            "--config",
            str(cfg),
            "--data",
            str(tmp_path / "parquet"),
        ],
    )
    assert out.exit_code == 2
    assert "no key in test" in out.output
    assert "agents.enabled" not in out.output


def test_simulation_report_prints_the_reference_backfill_note():
    note = (
        "Reference snapshots: 3/3 sessions backfilled (shares x close; symbol list from "
        "2026-12-14, survivorship caveat; float not backfilled)"
    )
    rep = SimulationReport(
        run_id=RUN,
        namespace=f"sim-{RUN}",
        sessions=[date(2026, 7, 1)],
        status_counts={"ok": 1},
        technicals_only_sessions=[date(2026, 7, 1)],
        model_cutoffs={},
        contaminated_sessions=[],
        anonymized=False,
        spent_usd=0.0,
        max_usd=1.0,
        grant_remaining_usd=0.0,
        result=_empty_result(),
        reference_note=note,
    )
    assert note in format_simulation_report(rep).splitlines()
