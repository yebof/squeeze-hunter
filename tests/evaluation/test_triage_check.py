"""P6 Task 13: `agents triage-check` — triage-model vs research-model labels."""

from __future__ import annotations

import math
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from squeeze_hunter.agents.schemas import PostLabel
from squeeze_hunter.cli import app
from squeeze_hunter.config import load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.evaluation.triage_check import (
    TriageAgreement,
    agreement,
    format_triage_agreement,
    run_triage_check,
    sample_posts,
)
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.trading_calendar import NY
from tests.evaluation.fixtures import seed_agent_reference
from tests.fakes.fake_social import make_post
from tests.fakes.stage_llm import StageScriptedLLM, refusal

REPO = Path(__file__).resolve().parents[2]
D = date(2026, 11, 20)
NOW = datetime(2026, 12, 12, 12, 0, tzinfo=UTC)


def _l(tickers, squeeze, stance, post_id="p") -> PostLabel:
    return PostLabel(
        post_id=post_id,
        tickers=list(tickers),
        squeeze_related=squeeze,
        stance=stance,
        claims=[],
        promo_flags=[],
    )


def test_agreement_rates():
    a = {
        "p1": _l(["GME"], True, "bullish", "p1"),
        "p2": _l(["AMC", "GME"], True, "bullish", "p2"),
        "p3": _l([], False, "neutral", "p3"),
        "p4": _l(["BB"], True, "bearish", "p4"),
    }
    b = {
        "p1": _l(["GME"], True, "bullish", "p1"),
        "p2": _l(["GME"], True, "bearish", "p2"),
        "p3": _l([], False, "neutral", "p3"),
    }
    r = agreement(a, b)
    assert r.n_sampled == 4
    assert r.n_compared == 3
    assert r.tickers_exact == pytest.approx(2 / 3)
    assert r.tickers_jaccard == pytest.approx(2.5 / 3)
    assert r.squeeze_related == 1.0
    assert r.stance == pytest.approx(2 / 3)


def test_agreement_without_overlap_is_nan():
    r = agreement({"p1": _l([], False, "neutral", "p1")}, {})
    assert r.n_compared == 0
    assert math.isnan(r.stance)
    assert math.isnan(r.tickers_jaccard)


def _posts(n: int):
    return [
        make_post(post_id=f"t3_{i:04d}", author_hash=f"{i:064d}", text=f"$ABCD squeeze {i}")
        for i in range(n)
    ]


def test_sample_posts_is_deterministic_and_capped():
    posts = _posts(300)
    first = [p.post_id for p in sample_posts(posts, 200, 20261120)]
    again = [p.post_id for p in sample_posts(list(reversed(posts)), 200, 20261120)]
    assert first == again
    assert len(set(first)) == 200
    assert len(sample_posts(posts[:50], 200, 1)) == 50


def _settings(tmp: Path):
    s = load_settings(REPO / "config/settings.example.yml")
    s.agents.simulation.root = str(tmp / "sim")
    return s


async def test_triage_check_labels_one_sample_with_the_triage_and_research_models(
    tmp_path, no_network
):
    shared = tmp_path / "shared"
    cache = ParquetCache(shared)
    seed_agent_reference(cache, ["ABCD"], [D])
    fetched = datetime(2026, 11, 20, 17, 35, tzinfo=NY).astimezone(UTC)
    posts = [
        make_post(
            post_id=f"t3_{i}",
            author_hash=f"{i:064d}",
            text=f"$ABCD squeeze {i}",
            created_at=datetime(2026, 11, 20, 18, 0, tzinfo=UTC),
            fetched_at=fetched,
        )
        for i in range(5)
    ]
    SocialArchive(cache).append(D, posts)
    llm = StageScriptedLLM({"triage": refusal})
    rep = await run_triage_check(
        shared_root=shared,
        settings=_settings(tmp_path),
        session=D,
        sample=200,
        client=llm,
        max_usd=5.0,
        run_id="t1",
        clock=lambda: NOW,
    )
    assert {q.model for q in llm.requests} == {"gpt-6-luna", "gpt-6.1-sol"}
    assert rep.n_sampled == len(posts)
    assert rep.n_compared == 0
    assert not list(shared.glob("budget/live__*"))
    assert (tmp_path / "sim/triagecheck-t1/report.txt").is_file()


async def test_triage_check_refuses_without_a_symbol_snapshot(tmp_path, no_network):
    shared = tmp_path / "shared"
    SocialArchive(ParquetCache(shared)).append(D, _posts(2))
    with pytest.raises(ValueError, match="no symbol snapshot"):
        await run_triage_check(
            shared_root=shared,
            settings=_settings(tmp_path),
            session=D,
            sample=10,
            client=StageScriptedLLM({}),
            max_usd=1.0,
            run_id="t2",
            clock=lambda: NOW,
        )


def test_format_triage_agreement_names_both_models():
    rep = TriageAgreement(10, 8, 0.875, 0.75, 0.5, 0.8)
    text = format_triage_agreement(D, ("gpt-6-luna", "gpt-6.1-sol"), rep)
    assert text.splitlines()[0] == "=== Triage check 2026-11-20: gpt-6-luna vs gpt-6.1-sol ==="
    assert "Compared: 8 of 10 sampled posts" in text
    assert "Stance: 75.0%" in text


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
            "triage-check",
            "--session",
            session,
            "--config",
            str(cfg),
            "--data",
            str(tmp_path / "parquet"),
        ],
    )


def test_triage_check_cli_refuses_without_grant_or_max_usd(tmp_path):
    out = _invoke(tmp_path, _yaml_copy(tmp_path, initial_grant_usd=0), "2026-11-20")
    assert out.exit_code == 2
    assert "pass --max-usd" in out.output


def test_triage_check_cli_refuses_a_non_trading_session(tmp_path):
    out = _invoke(tmp_path, _yaml_copy(tmp_path), "2026-11-21")
    assert out.exit_code == 2
    assert "not a trading session" in out.output
