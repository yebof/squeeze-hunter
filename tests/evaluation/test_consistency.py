"""P6 Task 11: `agents consistency` — research reruns per recorded ticker."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml
from typer.testing import CliRunner

from squeeze_hunter.agents.schemas import ResearchReport
from squeeze_hunter.cli import app
from squeeze_hunter.config import load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.evaluation.consistency import (
    format_consistency,
    run_consistency,
    summarize_runs,
)
from squeeze_hunter.records import RecordStore
from tests.backtest.synthetic_universe import build_synthetic_universe
from tests.evaluation.fixtures import seed_agent_reference
from tests.fakes.stage_llm import StageScriptedLLM, refusal

REPO = Path(__file__).resolve().parents[2]
S = date(2023, 3, 1)
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)


def _report(conviction: float, setup: str | None, *, no_trade: bool = False) -> ResearchReport:
    return ResearchReport.model_validate(
        {
            "ticker": "AAA",
            "no_trade": no_trade,
            "setup_type": setup,
            "conviction": conviction,
            "thesis": "t",
            "bull_points": [],
            "bear_points": [],
            "catalysts": [],
            "invalidation_price": None if no_trade else 9.0,
            "horizon_sessions": None if no_trade else 10,
            "evidence": [],
            "report_id": f"{S.isoformat()}_AAA_r",
            "session": S,
        }
    )


def test_summarize_runs_reports_spread_and_label_agreement():
    row = summarize_runs(
        "AAA",
        {"conviction": 0.66, "setup_type": "CAR", "no_trade": False},
        [(_report(0.70, "CAR"), True), (_report(0.62, "CAR"), False), (None, False)],
    )
    assert row.conviction_spread == pytest.approx(0.08)
    assert row.labels == ("CAR", "CAR", "none")
    assert row.label_agreement == pytest.approx(2 / 3)
    assert row.evidence_passed == 1
    assert row.live_conviction == 0.66
    assert row.live_setup == "CAR"
    assert row.convictions == (0.70, 0.62, None)


def test_summarize_runs_no_trade_label_and_single_trade_has_no_spread():
    row = summarize_runs(
        "AAA",
        None,
        [(_report(0.2, None, no_trade=True), True), (_report(0.7, "GME"), True)],
    )
    assert row.labels == ("no_trade", "GME")
    assert row.conviction_spread is None
    assert row.label_agreement == pytest.approx(0.5)
    assert row.live_conviction is None
    assert row.live_setup is None


def _settings(tmp: Path):
    s = load_settings(REPO / "config/settings.example.yml")
    s.agents.simulation.root = str(tmp / "sim")
    return s


def _live_reports(shared: Path, rows: list[dict]) -> None:
    base = {
        "report_id": "",
        "run_id": "live-r",
        "loop_id": "l",
        "session": S.isoformat(),
        "reason": "",
        "report_json": "",
    }
    RecordStore(ParquetCache(shared), "live").write(
        "agent_reports", S, [base | r for r in rows], dedup_keys=["ticker", "run_id"]
    )


async def test_consistency_reruns_research_per_recorded_ticker_in_a_sim_namespace(
    tmp_path, no_network
):
    shared = tmp_path / "shared"
    cache = ParquetCache(shared)
    tickers = build_synthetic_universe(cache)
    seed_agent_reference(cache, tickers, [S])
    _live_reports(
        shared,
        [
            {"ticker": "AAA", "status": "accepted", "conviction": 0.7, "setup_type": "CAR"},
            {"ticker": "BBB", "status": "refused", "conviction": None, "setup_type": ""},
            {"ticker": "CCC", "status": "skipped_budget", "conviction": None, "setup_type": ""},
        ],
    )
    cache.write_partition(
        "social_labels",
        f"live__{S.isoformat()}",
        pd.DataFrame({"post_id": ["t3_x"], "tickers": [["AAA"]], "run_id": ["live-r"]}),
    )
    llm = StageScriptedLLM({"research": refusal})
    rows = await run_consistency(
        shared_root=shared,
        settings=_settings(tmp_path),
        session=S,
        runs=3,
        static_tickers=tickers,
        client=llm,
        max_usd=5.0,
        run_id="t1",
        clock=lambda: NOW,
    )
    assert [r.ticker for r in rows] == ["AAA", "BBB"]
    assert all(r.labels == ("none",) * 3 for r in rows)
    assert rows[1].live_conviction is None
    assert rows[1].live_setup is None
    assert sum(q.stage == "research" for q in llm.requests) == 6
    assert not list(shared.glob("budget/live__*"))
    assert list((tmp_path / "sim" / "consistency-t1" / "parquet").glob("agent_calls/sim-*"))
    labels = tmp_path / "sim/consistency-t1/parquet/social_labels"
    assert (labels / f"sim-consistency-t1__{S.isoformat()}.parquet").is_file()
    text = format_consistency(S, rows)
    assert text.splitlines()[0] == f"=== Research consistency {S.isoformat()} (3 runs) ==="
    assert "On-demand X posts are not reproduced" in text


async def test_consistency_without_recorded_research_raises(tmp_path, no_network):
    shared = tmp_path / "shared"
    build_synthetic_universe(ParquetCache(shared))
    with pytest.raises(ValueError, match="no recorded research"):
        await run_consistency(
            shared_root=shared,
            settings=_settings(tmp_path),
            session=S,
            runs=1,
            static_tickers=["AAA"],
            client=StageScriptedLLM({}),
            max_usd=1.0,
            run_id="t2",
            clock=lambda: NOW,
        )


async def test_consistency_skips_tickers_without_a_session_bar(tmp_path, no_network):
    shared = tmp_path / "shared"
    build_synthetic_universe(ParquetCache(shared))
    _live_reports(
        shared, [{"ticker": "ZZZZ", "status": "accepted", "conviction": 0.7, "setup_type": "CAR"}]
    )
    llm = StageScriptedLLM({})
    rows = await run_consistency(
        shared_root=shared,
        settings=_settings(tmp_path),
        session=S,
        runs=2,
        static_tickers=["AAA"],
        client=llm,
        max_usd=1.0,
        run_id="t3",
        clock=lambda: NOW,
    )
    assert rows[0].labels == ("none", "none")
    assert llm.requests == []


def _yaml_copy(tmp_path: Path, **budget_eval) -> Path:
    data = yaml.safe_load((REPO / "config/settings.example.yml").read_text())
    data["budget"]["evaluation"].update(budget_eval)
    p = tmp_path / "settings.yml"
    p.write_text(yaml.safe_dump(data))
    return p


def _invoke(tmp_path: Path, cfg: Path, session: str):
    return CliRunner().invoke(
        app,
        [
            "agents",
            "consistency",
            "--session",
            session,
            "--config",
            str(cfg),
            "--data",
            str(tmp_path / "parquet"),
        ],
    )


def test_consistency_cli_refuses_without_grant_or_max_usd(tmp_path):
    out = _invoke(tmp_path, _yaml_copy(tmp_path, initial_grant_usd=0), "2023-03-01")
    assert out.exit_code == 2
    assert "pass --max-usd" in out.output


def test_consistency_cli_refuses_a_non_trading_session(tmp_path):
    out = _invoke(tmp_path, _yaml_copy(tmp_path), "2023-03-04")
    assert out.exit_code == 2
    assert "not a trading session" in out.output
