"""Phase 4 Task 21: reviews committed first, killswitch, budget degradation."""

from __future__ import annotations

from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.agents.aggregate import aggregate_features
from squeeze_hunter.agents.research import build_research_request
from squeeze_hunter.agents.review import build_review_request
from squeeze_hunter.agents.schemas import PostLabel
from squeeze_hunter.agents.source import portfolio_hold_usd
from squeeze_hunter.budget.ledger import (
    BudgetLedger,
    estimate_input_tokens,
    llm_cost_usd,
    llm_worst_case_usd,
)
from squeeze_hunter.config import Settings
from squeeze_hunter.llm.client import LLMRequest, Usage
from squeeze_hunter.social.archive import SocialArchive
from tests.agents.fakes import seed_bars
from tests.agents.llm_script import StageRouter, final, stopped, tool_calls
from tests.agents.source_world import (
    AS_OF,
    S,
    ctx_for,
    deps_for,
    entry_json,
    labels_for_all_posts,
    seed_world,
    src,
    valid_report_json,
)
from tests.agents.test_tools import tools_for
from tests.execution.test_agent_exits import _agent_meta


def agent_meta(ticker: str, **over: Any) -> dict[str, Any]:
    return _agent_meta(ticker=ticker, **over)


def review_json(
    ticker: str, action: str, *, cite: tuple[str, str, float] | None = None, conviction: float = 0.5
) -> dict[str, Any]:
    ev = (
        []
        if cite is None
        else [{"kind": "metric", "call_id": cite[0], "field": cite[1], "value": cite[2]}]
    )
    return {
        "ticker": ticker,
        "action": action,
        "conviction": conviction,
        "reason": "r",
        "evidence": ev,
    }


def shortlist(*tickers: str) -> dict[str, Any]:
    return {"shortlist": [{"ticker": t, "reason": "r"} for t in tickers], "dropped": []}


_DEFAULT_USAGE = Usage(2000, 800)  # what tests.agents.llm_script.final() reports


def _cost(settings: Settings, usage: Usage = _DEFAULT_USAGE) -> float:
    prices = settings.budget.prices
    return max(llm_cost_usd(m, usage, prices) for m in ("gpt-6.1-sol", "gpt-6-luna"))


def _worst(rq: LLMRequest, settings: Settings) -> float:
    return llm_worst_case_usd(
        rq.model, estimate_input_tokens(rq), rq.max_tokens, settings.budget.prices
    )


def _tight_ledger(cache, settings: Settings, cap: float) -> BudgetLedger:
    settings.budget.llm_usd_per_trading_session = cap
    return BudgetLedger(cache.root, settings.budget, clock=lambda: AS_OF)


async def test_review_exit_kept_after_the_run_fails(cache, ledger, records, agent_settings) -> None:
    seed_world(cache)
    book = {"GME": agent_meta("GME", report_id="2026-12-09_GME_r0")}
    client = StageRouter(
        {
            "triage": [final(labels_for_all_posts("ABCD"))],
            "review": [
                tool_calls(("get_technicals", {"ticker": "GME"})),
                final(review_json("GME", "exit", cite=("c1", "close", 99.0))),
            ],
            "discovery": [final(shortlist("ABCD"))],
            "research": [RuntimeError("boom")],
        }
    )
    ctx = ctx_for(cache, agent_settings, book=book)
    with pytest.raises(RuntimeError):
        await src(client, ledger, records).decide(S, AS_OF, ctx)
    assert ctx.book.positions["GME"]["agent_action"]["action"] == "exit"
    assert ctx.book.positions["GME"]["last_review_session"] == S
    assert not bool(records.read("agent_reviews", S).iloc[0]["evidence_ok"])
    slot = records.read_terminal_plan(S)
    assert slot is not None
    assert slot.status == "failed:RuntimeError"


async def test_passed_review_refreshes_held_score(cache, ledger, records, agent_settings) -> None:
    seed_world(cache, posts=False)
    seed_bars(cache, "GME", S, 30, close=10.0)
    book = {"GME": agent_meta("GME", report_id="2026-12-10_GME_r0")}
    client = StageRouter(
        {
            "review": [
                tool_calls(("get_technicals", {"ticker": "GME"})),
                final(review_json("GME", "hold", cite=("c1", "close", 10.0), conviction=0.65)),
            ]
        }
    )
    ctx = ctx_for(cache, agent_settings, book=book)
    out = await src(client, ledger, records).decide(S, AS_OF, ctx)
    assert out.held_scores == {"GME": 0.65}
    assert ctx.book.positions["GME"]["current_score"] == 0.65
    assert "agent_action" not in ctx.book.positions["GME"]


async def test_shadow_mode_records_reviews_but_leaves_meta_untouched(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache, posts=False)
    agent_settings.decision.source = "factor"
    meta = agent_meta("GME", report_id="2026-12-10_GME_r0")
    before = dict(meta)
    client = StageRouter({"review": [final(review_json("GME", "exit"))]})
    ctx = ctx_for(cache, agent_settings, book={"GME": meta})
    out = await src(client, ledger, records).decide(S, AS_OF, ctx)
    assert ctx.book.positions["GME"] == before
    assert out.position_actions["GME"].action == "exit"
    assert not records.read("agent_reviews", S).empty


async def test_review_does_not_soften_a_pending_exit(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache, posts=False)
    pending = {"action": "exit", "session": "2026-12-10", "run_id": "r0"}
    book = {"GME": agent_meta("GME", report_id="2026-12-10_GME_r0", agent_action=pending)}
    client = StageRouter({"review": [final(review_json("GME", "trim"))]})
    ctx = ctx_for(cache, agent_settings, book=book)
    await src(client, ledger, records).decide(S, AS_OF, ctx)
    assert ctx.book.positions["GME"]["agent_action"]["action"] == "exit"
    assert ctx.book.positions["GME"]["agent_action"]["run_id"] == "r0"


async def test_unreviewed_stale_position_is_trimmed_with_the_stale_reason(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache, posts=False)
    book = {"GME": agent_meta("GME", report_id="2026-12-09_GME_r0")}
    client = StageRouter({"review": [stopped("refusal")]})
    ctx = ctx_for(cache, agent_settings, book=book)
    out = await src(client, ledger, records).decide(S, AS_OF, ctx)
    act = ctx.book.positions["GME"]["agent_action"]
    assert (act["action"], act["reason"]) == ("trim", "agent_review_stale")
    assert out.position_actions["GME"].reason == "agent_review_stale"


async def test_factor_and_adopted_positions_are_never_reviewed(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache, posts=False)
    book = {
        "GME": agent_meta("GME") | {"source": "factor"},
        "AMC": agent_meta("AMC") | {"source": "adopted"},
    }
    client = StageRouter({})
    out = await src(client, ledger, records).decide(
        S, AS_OF, ctx_for(cache, agent_settings, book=book)
    )
    assert client.requests == []
    assert out.position_actions == {}


async def test_killswitch_runs_reviews_only(cache, ledger, records, agent_settings) -> None:
    seed_world(cache)
    book = {"GME": agent_meta("GME", report_id="2026-12-10_GME_r0")}
    client = StageRouter(
        {
            "triage": [final(labels_for_all_posts("ABCD"))],
            "review": [final(review_json("GME", "hold"))],
        }
    )
    out = await src(client, ledger, records).decide(
        S, AS_OF, ctx_for(cache, agent_settings, book=book, kill=True)
    )
    assert out.status == "killswitch"
    assert {r.stage for r in client.requests} == {"triage", "review"}
    assert out.candidates.empty


def _features_for(cache, settings: Settings, tickers: tuple[str, ...]) -> pd.DataFrame:
    posts = SocialArchive(cache).read(S, S, cutoff=AS_OF)
    labels = [
        PostLabel(
            post_id=p.post_id,
            tickers=list(tickers),
            squeeze_related=True,
            stance="bullish",
            claims=[],
            promo_flags=[],
        )
        for p in posts
    ]
    return aggregate_features(posts, labels, session=S, history=pd.DataFrame(), settings=settings)


async def test_portfolio_hold_is_reserved_before_research(cache, records, agent_settings) -> None:
    names = ("AAAA", "BBBB", "CCCC")
    seed_world(cache, tickers=names)
    ctx = ctx_for(cache, agent_settings)
    hold = portfolio_hold_usd(list(names), ctx, agent_settings)
    tools = tools_for(
        cache,
        agent_settings,
        clock=AS_OF,
        static=frozenset(),
        features=_features_for(cache, agent_settings, names),
    )
    w1 = _worst(
        build_research_request(
            tools, ticker="AAAA", last_close=10.0, session=S, settings=agent_settings
        ),
        agent_settings,
    )
    c = _cost(agent_settings)
    before = 2 * c  # triage + discovery
    tight = _tight_ledger(cache, agent_settings, before + hold + w1 + 0.5 * c)
    nt = valid_report_json("AAAA", cite=("c1", "close", 10.0), no_trade=True)
    client = StageRouter(
        {
            "triage": [final(labels_for_all_posts(*names))],
            "discovery": [final(shortlist(*names))],
            "research": [final(nt)],
        }
    )
    out = await src(client, tight, records, deps=deps_for(*names)).decide(S, AS_OF, ctx)
    statuses = records.read("agent_reports", S).set_index("ticker")["status"].to_dict()
    assert statuses == {"AAAA": "no_trade", "BBBB": "budget", "CCCC": "skipped_budget"}
    assert out.status == "ok"
    assert tight.session_spent(S, "llm") == pytest.approx(before + c)  # hold released
    # Without the hold BBBB would have fitted.
    w2 = _worst(
        build_research_request(
            tools, ticker="BBBB", last_close=10.0, session=S, settings=agent_settings
        ),
        agent_settings,
    )
    assert hold + w1 - 0.5 * c > w2


async def test_research_overshoot_does_not_starve_the_portfolio_call(
    cache, records, agent_settings
) -> None:
    seed_world(cache)
    ctx = ctx_for(cache, agent_settings)
    hold = portfolio_hold_usd(["ABCD"], ctx, agent_settings)
    tools = tools_for(
        cache,
        agent_settings,
        clock=AS_OF,
        static=frozenset(),
        features=_features_for(cache, agent_settings, ("ABCD",)),
    )
    r = _worst(
        build_research_request(
            tools, ticker="ABCD", last_close=12.5, session=S, settings=agent_settings
        ),
        agent_settings,
    )
    c = _cost(agent_settings)
    big_usage = Usage(2000, 100_000)
    big = _cost(agent_settings, big_usage)
    assert big > 2 * r
    before = 2 * c
    # Room for the tool turn (c) and the final turn's reservation (r plus the
    # replayed tool result, well under 2r); the final turn then overshoots
    # past everything but the hold.
    tight = _tight_ledger(cache, agent_settings, before + hold + c + 2 * r + 0.001)
    report = valid_report_json("ABCD", cite=("c1", "close", 12.5))
    client = StageRouter(
        {
            "triage": [final(labels_for_all_posts("ABCD"))],
            "discovery": [final(shortlist("ABCD"))],
            "research": [
                tool_calls(("get_technicals", {"ticker": "ABCD"})),
                final(report, usage=big_usage),
            ],
            "portfolio": [
                final(
                    {
                        "entries": [
                            entry_json("ABCD", report_id="2026-12-11_ABCD_r1", target_weight=0.03)
                        ],
                        "position_actions": [],
                    }
                )
            ],
        }
    )
    out = await src(client, tight, records).decide(S, AS_OF, ctx)
    assert out.status == "ok"
    assert list(out.candidates["ticker"]) == ["ABCD"]
    rows = tight._read(f"live__{S.isoformat()}")
    assert len(rows[(rows["event"] == "reserve") & (rows["stage"] == "portfolio")]) == 1
    assert tight.session_spent(S, "llm") == pytest.approx(before + c + big + c)


async def test_no_room_for_the_portfolio_hold_is_budget_exhausted_without_research(
    cache, records, agent_settings
) -> None:
    seed_world(cache)
    book = {"GME": agent_meta("GME", report_id="2026-12-10_GME_r0")}
    ctx = ctx_for(cache, agent_settings, book=book)
    hold_floor = portfolio_hold_usd(["ABCD"], ctx, agent_settings)  # before the review joins it
    c = _cost(agent_settings)
    w_rev = _worst(
        build_review_request(
            tools_for(cache, agent_settings, clock=AS_OF, static=frozenset()),
            ticker="GME",
            meta=book["GME"],
            original=None,
            session=S,
            settings=agent_settings,
        ),
        agent_settings,
    )
    assert w_rev < c + hold_floor
    tight = _tight_ledger(cache, agent_settings, 3 * c + hold_floor - 1e-6)
    client = StageRouter(
        {
            "triage": [final(labels_for_all_posts("ABCD"))],
            "discovery": [final(shortlist("ABCD"))],
            "review": [final(review_json("GME", "exit"))],
        }
    )
    out = await src(client, tight, records).decide(S, AS_OF, ctx)
    assert out.status == "budget_exhausted"
    assert "research" not in {r.stage for r in client.requests}
    assert ctx.book.positions["GME"]["agent_action"]["action"] == "exit"
    slot = records.read_terminal_plan(S)
    assert slot is not None
    assert [(a.ticker, a.action) for a in slot.position_actions] == [("GME", "exit")]


async def test_failed_triage_still_reviews_held_positions(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache)
    book = {"GME": agent_meta("GME", report_id="2026-12-10_GME_r0")}
    client = StageRouter(
        {"triage": [stopped("refusal")], "review": [final(review_json("GME", "exit"))]}
    )
    ctx = ctx_for(cache, agent_settings, book=book)
    out = await src(client, ledger, records).decide(S, AS_OF, ctx)
    assert out.status == "failed:triage"
    assert ctx.book.positions["GME"]["agent_action"]["action"] == "exit"


async def test_stale_trim_applied_when_run_fails_before_reviews(
    cache, ledger, records, agent_settings
) -> None:
    # Review F5: a run ending before the review step skipped the stale rule.
    seed_world(cache)
    book = {"GME": agent_meta("GME", report_id="2026-12-09_GME_r0")}
    client = StageRouter({"triage": [RuntimeError("model_not_found")]})
    ctx = ctx_for(cache, agent_settings, book=book)
    with pytest.raises(RuntimeError):
        await src(client, ledger, records).decide(S, AS_OF, ctx)
    act = ctx.book.positions["GME"]["agent_action"]
    assert (act["action"], act["reason"]) == ("trim", "agent_review_stale")


async def test_stale_trim_applied_on_deadline(cache, ledger, records, agent_settings) -> None:
    seed_world(cache, posts=False)
    book = {"GME": agent_meta("GME", report_id="2026-12-09_GME_r0")}
    ctx = ctx_for(cache, agent_settings, book=book)
    late = AS_OF.replace(hour=3, day=12)  # 22:00 ET, past the 21:30 deadline
    out = await src(StageRouter({}), ledger, records).decide(S, late, ctx)
    assert out.status == "deadline"
    act = ctx.book.positions["GME"]["agent_action"]
    assert (act["action"], act["reason"]) == ("trim", "agent_review_stale")
    assert out.position_actions["GME"].reason == "agent_review_stale"


async def test_fresh_position_is_not_trimmed_on_deadline(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache, posts=False)
    book = {
        "GME": agent_meta("GME", report_id="2026-12-10_GME_r0", last_review_session="2026-12-10")
    }
    ctx = ctx_for(cache, agent_settings, book=book)
    late = AS_OF.replace(hour=3, day=12)
    await src(StageRouter({}), ledger, records).decide(S, late, ctx)
    assert "agent_action" not in ctx.book.positions["GME"]
