"""P6 Task 8: AgentSource sim mode — point-in-time inputs, factor shortlist,
no live clients, no book mutation."""

from __future__ import annotations

import copy
import json
from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from squeeze_hunter.agents.sim import (
    archive_start,
    factor_shortlist,
    sim_admission_reason,
    sim_social_cutoff,
    technicals_only,
)
from squeeze_hunter.agents.source import AgentSource
from squeeze_hunter.budget.evaluation import RunCappedLedger
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.source import SourceContext
from squeeze_hunter.evaluation.sim_env import (
    SimIsolationError,
    create_sim_environment,
)
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.records import RecordStore
from squeeze_hunter.scan import run_scan
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.trading_calendar import NY
from tests.agents.fakes import seed_bars
from tests.agents.llm_script import tool_calls
from tests.backtest.synthetic_universe import TICKERS, build_synthetic_universe
from tests.evaluation.fixtures import seed_agent_reference
from tests.execution.test_agent_exits import _agent_meta
from tests.fakes.fake_social import make_post
from tests.fakes.stage_llm import StageScriptedLLM, json_text, refusal, sequence

REPO = Path(__file__).resolve().parents[2]
D = date(2023, 3, 1)
AS_OF = datetime(2023, 3, 1, 23, 59, 59, 999999, tzinfo=UTC)
NOV = date(2026, 11, 20)
NOV_AS_OF = datetime(2026, 11, 20, 23, 59, 59, 999999, tzinfo=UTC)  # 18:59 ET (EST)


def _settings(**over):
    s = load_settings(REPO / "config/settings.example.yml")
    if "source" in over:
        s.decision.source = over["source"]
    return s


def _sim(env, settings, llm, shared):
    ledger = RunCappedLedger(shared, settings.budget, clock=lambda: AS_OF, max_usd=50.0)
    return AgentSource(
        llm,
        ledger,
        RecordStore(env.cache, env.namespace),
        mode="sim",
        reddit_x=(None, None),
        run_id_factory=lambda: "sim-run-1",
    )


def _ctx(env, settings, as_of, *, tickers=(), book=None):
    return SourceContext(
        BacktestProvider(cache=env.cache, clock=Clock(now=as_of)),
        env.cache,
        settings,
        list(tickers),
        LifecycleState(positions=dict(book or {})),
        100_000.0,
        False,
    )


def _synthetic_env(tmp_path):
    shared = tmp_path / "shared"
    cache = ParquetCache(shared)
    build_synthetic_universe(cache)
    seed_agent_reference(cache, TICKERS, [D])
    env = create_sim_environment(shared, tmp_path / "sim", "r1")
    env.cache.as_of_session = D
    return shared, env


# ------------------------------------------------------------------ helpers


def test_sim_social_cutoff_includes_the_sessions_own_ingest_fetch():
    assert sim_social_cutoff(date(2026, 7, 15)) == datetime(2026, 7, 15, 22, 0, tzinfo=UTC)
    assert sim_social_cutoff(date(2026, 11, 20)) == datetime(2026, 11, 20, 23, 0, tzinfo=UTC)
    fetched = datetime(2026, 11, 20, 17, 34, tzinfo=NY).astimezone(UTC)  # the 17:30 ingest
    assert fetched <= sim_social_cutoff(date(2026, 11, 20))


def test_archive_start_is_the_earliest_social_posts_partition(tmp_path):
    cache = ParquetCache(tmp_path)
    assert archive_start(cache) is None
    for d in (date(2026, 12, 15), date(2026, 12, 14)):
        SocialArchive(cache).append(d, [make_post(post_id=f"t3_{d.day}")])
    assert archive_start(cache) == date(2026, 12, 14)


def test_technicals_only_before_the_archive_began():
    assert technicals_only(date(2026, 8, 3), date(2026, 12, 14))
    assert technicals_only(date(2026, 8, 3), None)
    assert not technicals_only(date(2026, 12, 15), date(2026, 12, 14))
    assert not technicals_only(date(2026, 12, 14), date(2026, 12, 14))


async def test_factor_shortlist_takes_top_n_eligible_static_tickers(tmp_path):
    cache = ParquetCache(tmp_path)
    tickers = build_synthetic_universe(cache)
    settings = _settings()
    provider = BacktestProvider(cache=cache, clock=Clock(now=AS_OF))
    scan = await run_scan(tickers, provider, AS_OF, settings)
    first = str(scan.sort_values("score", ascending=False).iloc[0]["ticker"])
    items = await factor_shortlist(
        BacktestProvider(cache=cache, clock=Clock(now=AS_OF)),
        tickers,
        AS_OF,
        settings,
        top_n=3,
        eligible=lambda t: t != first,
    )
    assert len(items) == 3
    assert first not in [i.ticker for i in items]
    assert items[0].reason.startswith("factor rank 2, score ")


def test_sim_admission_reason_requires_a_cached_bar_on_the_session(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "ABCD", NOV, 5)
    assert sim_admission_reason(cache, "ABCD", NOV) is None
    assert sim_admission_reason(cache, "ABCD", date(2026, 11, 23)) == "sim_missing_bars"
    assert sim_admission_reason(cache, "ZZZZ", NOV) == "sim_missing_bars"


# ------------------------------------------------------------------ AgentSource


def test_agent_source_sim_rejects_live_namespace(tmp_path):
    cache = ParquetCache(tmp_path)
    s = _settings()
    capped = RunCappedLedger(tmp_path, s.budget, clock=lambda: AS_OF, max_usd=1.0)
    with pytest.raises(ValueError, match="sim-"):
        AgentSource(
            StageScriptedLLM({}),
            capped,
            RecordStore(cache, "live"),
            mode="sim",
            reddit_x=(None, None),
            run_id_factory=lambda: "r",
        )
    plain = BudgetLedger(tmp_path, s.budget, clock=lambda: AS_OF)
    with pytest.raises(ValueError, match="RunCappedLedger"):
        AgentSource(
            StageScriptedLLM({}),
            plain,
            RecordStore(cache, "sim-x"),
            mode="sim",
            reddit_x=(None, None),
            run_id_factory=lambda: "r",
        )


def test_agent_source_sim_never_builds_live_on_demand_deps(tmp_path):
    shared, env = _synthetic_env(tmp_path)
    agent = _sim(env, _settings(), StageScriptedLLM({}), shared)
    with pytest.raises(SimIsolationError):
        _ = agent.deps


async def test_agent_source_sim_technicals_only_session_skips_triage_and_discovery(tmp_path):
    shared, env = _synthetic_env(tmp_path)
    settings = _settings()
    llm = StageScriptedLLM(
        {
            "research": refusal,
            "review": refusal,
            "portfolio": json_text({"entries": [], "position_actions": []}),
        }
    )
    agent = _sim(env, settings, llm, shared)
    out = await agent.decide(D, AS_OF, _ctx(env, settings, AS_OF, tickers=TICKERS))
    assert {r.stage for r in llm.requests} <= {"research", "review", "portfolio"}
    assert any(r.stage == "research" for r in llm.requests)
    assert out.candidates.empty
    assert not (env.root / "universe").exists()
    plan = RecordStore(env.cache, env.namespace).read_terminal_plan(D)
    assert plan is not None
    assert plan.status == "ok"
    rows = RecordStore(env.cache, env.namespace).read("agent_calls", D)
    assert not rows.empty


async def test_agent_source_sim_never_mutates_the_runner_book(tmp_path):
    shared, env = _synthetic_env(tmp_path)
    settings = _settings(source="agent")
    book = {"HTZ": _agent_meta(ticker="HTZ", report_id="2023-02-27_HTZ_r0")}
    review = {"ticker": "HTZ", "action": "exit", "conviction": 0.2, "reason": "r", "evidence": []}
    llm = StageScriptedLLM(
        {
            "research": refusal,
            "review": json_text(review),
            "portfolio": json_text({"entries": [], "position_actions": []}),
        }
    )
    agent = _sim(env, settings, llm, shared)
    ctx = _ctx(env, settings, AS_OF, tickers=TICKERS, book=book)
    before = copy.deepcopy(ctx.book.positions["HTZ"])
    out = await agent.decide(D, AS_OF, ctx)
    assert out.position_actions["HTZ"].action == "exit"
    after = dict(ctx.book.positions["HTZ"])
    # Final review A: only the review stamp lands, as live stamps it; no
    # action or score reaches the bar's book (the runner queues those).
    assert after.pop("last_review_session") == D
    assert after == before


async def test_sim_committed_review_stamp_prevents_a_stale_trim_live_would_not_make(tmp_path):
    """Final review A: report on 02-24, reviewed 03-01, review fails 03-02.
    Live anchors at 03-01 (age 1); without the stamp the sim anchored at 02-24
    and trimmed. (A risk-reducing exit commits even without evidence.)"""
    shared, env = _synthetic_env(tmp_path)
    settings = _settings(source="agent")
    book = {"HTZ": _agent_meta(ticker="HTZ", report_id="2023-02-24_HTZ_r0")}
    review = {"ticker": "HTZ", "action": "exit", "conviction": 0.2, "reason": "r", "evidence": []}
    llm = StageScriptedLLM(
        {
            "research": refusal,
            "review": sequence(json_text(review), refusal),
            "portfolio": json_text({"entries": [], "position_actions": []}),
        }
    )
    agent = _sim(env, settings, llm, shared)
    ctx = _ctx(env, settings, AS_OF, tickers=TICKERS, book=book)
    first = await agent.decide(D, AS_OF, ctx)
    assert ctx.book.positions["HTZ"].get("last_review_session") == D, first
    d2 = date(2023, 3, 2)
    as_of2 = datetime(2023, 3, 2, 23, 59, 59, 999999, tzinfo=UTC)
    env.cache.as_of_session = d2
    ctx2 = _ctx(env, settings, as_of2, tickers=TICKERS, book=ctx.book.positions)
    out = await agent.decide(d2, as_of2, ctx2)
    assert "HTZ" not in out.position_actions


async def test_agent_source_sim_spends_and_records_in_its_namespace(tmp_path):
    shared, env = _synthetic_env(tmp_path)
    settings = _settings()
    llm = StageScriptedLLM({"research": refusal})
    agent = _sim(env, settings, llm, shared)
    await agent.decide(D, AS_OF, _ctx(env, settings, AS_OF, tickers=TICKERS))
    assert agent.ledger.session_spent(D, "llm", env.namespace) > 0
    assert agent.ledger.session_spent(D, "llm", "live") == 0.0
    assert not (shared / "agent_calls").exists()


async def test_sim_deadline_window_matches_live_agent_run_window(tmp_path, monkeypatch):
    import squeeze_hunter.agents.source as source_mod

    shared, env = _synthetic_env(tmp_path)
    settings = _settings()
    seen: list[float] = []
    real = source_mod.asyncio.wait_for

    async def spy(aw, timeout):
        seen.append(timeout)
        return await real(aw, timeout)

    monkeypatch.setattr(source_mod.asyncio, "wait_for", spy)
    agent = _sim(env, settings, StageScriptedLLM({"research": refusal}), shared)
    await agent.decide(D, AS_OF, _ctx(env, settings, AS_OF, tickers=TICKERS))
    assert seen[0] == pytest.approx(3.5 * 3600)  # 18:00 -> 21:30 ET, not from as_of


async def test_sim_research_tools_use_the_sim_social_cutoff(tmp_path):
    shared = tmp_path / "shared"
    cache = ParquetCache(shared)
    seed_bars(cache, "ABCD", NOV, 60, close=10.0)
    seed_agent_reference(cache, ["ABCD"], [NOV])
    early = make_post(
        post_id="t3_early",
        text="$ABCD short squeeze early",
        created_at=datetime(2026, 11, 20, 20, 0, tzinfo=UTC),
        fetched_at=datetime(2026, 11, 20, 17, 34, tzinfo=NY).astimezone(UTC),
    )
    late = make_post(
        post_id="t3_late",
        author_hash="1" * 64,
        text="$ABCD short squeeze LATEPOST",
        created_at=datetime(2026, 11, 20, 23, 10, tzinfo=UTC),
        fetched_at=datetime(2026, 11, 20, 18, 30, tzinfo=NY).astimezone(UTC),
    )
    SocialArchive(cache).append(NOV, [early, late])
    env = create_sim_environment(shared, tmp_path / "sim", "r2")
    env.cache.as_of_session = NOV
    settings = _settings()
    label = {
        "post_id": "t3_early",
        "tickers": ["ABCD"],
        "squeeze_related": True,
        "stance": "bullish",
        "claims": [],
        "promo_flags": [],
    }
    llm = StageScriptedLLM(
        {
            "triage": json_text({"labels": [label]}),
            "discovery": json_text(
                {"shortlist": [{"ticker": "ABCD", "reason": "r"}], "dropped": []}
            ),
            "research": sequence(
                lambda rq: tool_calls(("get_social_evidence", {"ticker": "ABCD"})), refusal
            ),
        }
    )
    agent = _sim(env, settings, llm, shared)
    await agent.decide(NOV, NOV_AS_OF, _ctx(env, settings, NOV_AS_OF))
    research = [r for r in llm.requests if r.stage == "research"]
    assert len(research) >= 2  # the tool result went back to the model
    blob = json.dumps([r.messages for r in llm.requests], default=str)
    assert "t3_early" in blob or "short squeeze early" in blob
    assert "LATEPOST" not in blob
    assert "t3_late" not in blob
    assert not RecordStore(env.cache, env.namespace).read("social_labels", NOV).empty
    assert RecordStore(env.cache, "live").read("social_labels", NOV).empty
