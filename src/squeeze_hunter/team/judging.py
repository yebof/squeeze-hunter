"""The agents' part of an evening: numbers first, then the three analysts at
once, then the manager (spec 2026-12-22 reasoning §4, §5)."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from dataclasses import replace
from datetime import date

from squeeze_hunter.budget.ledger import Reservation, llm_worst_case_usd
from squeeze_hunter.config import TeamMethodCfg
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.agents.catalyst.agent import CatalystInput, catalyst_cards
from squeeze_hunter.team.agents.portfolio.agent import Decision, DecisionInput, decide
from squeeze_hunter.team.agents.social.agent import social_cards
from squeeze_hunter.team.agents.technical.agent import technical_cards
from squeeze_hunter.team.agents.technical.facts import Facts, technical_facts, weekly_closes
from squeeze_hunter.team.book import Order
from squeeze_hunter.team.context import RunContext, TeamDeps
from squeeze_hunter.team.desk import build_desk, money_results
from squeeze_hunter.team.inputs import (
    Filings,
    catalyst_input,
    filings_reader,
    fuel_sheets,
    holding_sheets,
    limit_context,
    social_input,
    unread_filings,
)
from squeeze_hunter.team.method import REASON_UNKNOWN
from squeeze_hunter.team.sources.borrow import borrow_on
from squeeze_hunter.team.start import load_model
from squeeze_hunter.team.store import TeamStore

_MANAGER_INPUT_TOKENS = 40_000
_MANY_MISSING = 0.1  # of the pool; a normal evening misses about one name in fifty


def tonight(ctx: RunContext) -> list[Order]:
    return [o for o in ctx.stored if o.session == ctx.session]


def missing_share(ctx: RunContext) -> float:
    """The part of the pool without a price for tonight."""
    return ctx.collected.pool_missing / max(1, ctx.collected.pool_size)


async def _reserve_manager(
    ctx: RunContext, deps: TeamDeps, agents: AgentDeps
) -> Reservation | None:
    manager = agents.cfg.agents.portfolio
    worst = llm_worst_case_usd(
        manager.model,
        _MANAGER_INPUT_TOKENS,
        manager.output_token_ceiling,
        deps.settings.budget.prices,
    )
    return await agents.ledger.reserve(
        kind="llm",
        namespace=agents.records.namespace,
        session=ctx.session,
        stage="portfolio",
        usd=worst,
    )


async def judge(
    ctx: RunContext, deps: TeamDeps, store: TeamStore, agents: AgentDeps, posts_ok: bool
) -> None:
    assert ctx.state is not None
    cfg, names = agents.cfg, ctx.candidates
    filings = filings_reader(ctx, store)
    sheets = holding_sheets(ctx, cfg, store, filings)
    # Decided already: a sale that waits for a halted stock to trade, and one of
    # an earlier run tonight.
    sold = {o.ticker for o in tonight(ctx) if o.action != "buy"}
    sold |= {t for t, h in ctx.state.holdings.items() if h.sale_pending}
    held = {t: s for t, s in sheets.items() if s["open_reasons"] and t not in sold}
    # Without its filings a candidate cannot be bought. It waits for the next
    # evening: what can be judged now is judged once and stands.
    unread = unread_filings(ctx)
    ctx.rules |= {t: [*ctx.rules[t], "no_fuel_sheet"] for t in names if t in unread}
    names = ctx.candidates = [t for t in names if t not in unread]
    if not names and not held:  # nothing could follow from an opinion
        ctx.decision = Decision("ok", tonight(ctx))
        # Tried again tonight, at no cost, when something may have been missed.
        if unread & {*ctx.rules, *ctx.state.holdings}:
            ctx.status = "no_filings"
            return
        if missing_share(ctx) > _MANY_MISSING:
            ctx.status = "no_bars"
            return
        store.write_decision(ctx.session, {}, "ok", ctx.rules)
        return
    news = await _headlines(ctx, deps, filings, names)
    if not held and _deaf(ctx, store, news, names, cfg.method):
        ctx.status = "no_headlines"  # nobody is paid to guess at a reason
        ctx.decision = Decision("ok", tonight(ctx))
        return
    # The manager's worst case is set aside before anyone else spends.
    hold = await _reserve_manager(ctx, deps, agents)
    if hold is None:  # no decision possible, so no opinion is worth its price
        ctx.status = "no_budget"
        ctx.decision = Decision("failed", tonight(ctx))
        return
    try:
        x = await _views(ctx, deps, store, agents, posts_ok, names, held, news)
    finally:
        # The manager books its own calls one by one from here on.
        await agents.ledger.settle(hold, actual_usd=0.0, detail={"reason": "set aside"})
    ctx.decision = await decide(agents, x)
    ctx.cards = [
        *x.catalyst.values(),
        *x.social.values(),
        *x.technical.values(),
        *ctx.decision.cards,
    ]
    # Without any technical view no breakout can be bought: worth another try.
    blind = bool(names) and not any(
        x.technical[t].status == "ok" for t in names if t in x.technical
    )
    # The same when nothing was bought and the reason agent had no answer.
    blind = blind or (
        not any(o.action == "buy" for o in ctx.decision.orders)
        and any(REASON_UNKNOWN in c.payload.get("stopped_by", ()) for c in ctx.decision.cards)
    )
    store.write_cards(ctx.session, ctx.cards)
    if ctx.decision.status == "ok":
        kept = [o for o in tonight(ctx) if o.action != "buy"]  # of an earlier run
        ctx.decision = replace(ctx.decision, orders=[*kept, *ctx.decision.orders])
        store.write_orders(ctx.session, ctx.decision.orders)
        # Written last: from here on the decision stands.
        note = "partial" if blind else "ok"
        store.write_decision(ctx.session, ctx.decision.blocked, note, ctx.rules)
    else:
        ctx.decision = replace(ctx.decision, orders=tonight(ctx))
    if blind or ctx.decision.status != "ok":
        ctx.status = "agents_failed"


def _breakouts(ctx: RunContext, names: list[str]) -> dict[str, date]:
    rows = ctx.radar[ctx.radar["ticker"].isin(names)]
    return dict(zip(rows["ticker"], rows["breakout_session"], strict=True))


def _facts(ctx: RunContext, breakouts: Mapping[str, date], names: list[str]) -> dict[str, Facts]:
    return {
        t: technical_facts(ctx.bars[t], ctx.session, breakouts.get(t))
        for t in names
        if not ctx.bars[t].empty and ctx.bars[t]["session"].iloc[-1] >= ctx.session
    }


async def _headlines(
    ctx: RunContext,
    deps: TeamDeps,
    filings: Filings,
    names: list[str],
) -> CatalystInput:
    breakouts = _breakouts(ctx, names)
    return await catalyst_input(ctx, deps, breakouts, _facts(ctx, breakouts, names), filings)


def _deaf(
    ctx: RunContext, store: TeamStore, news: CatalystInput, names: list[str], m: TeamMethodCfg
) -> bool:
    """The headline feed answered for nobody, and no stock is hard enough to
    borrow to be bought without news."""
    fees = borrow_on(store.cache, ctx.session)
    scarce = [t for t in names if (fees.get(t, {}).get("borrow_fee_pct") or 0) >= m.scarce_fee_pct]
    return bool(names) and set(names) <= set(news.failed) and not scarce


async def _views(
    ctx: RunContext,
    deps: TeamDeps,
    store: TeamStore,
    agents: AgentDeps,
    posts_ok: bool,
    names: list[str],
    held: dict[str, dict[str, object]],
    news: CatalystInput,
) -> DecisionInput:
    """Everything the manager reads: the numbers and the analysts' cards."""
    cfg, everyone = agents.cfg, [*names, *held]
    filings = filings_reader(ctx, store)
    rows = ctx.radar[ctx.radar["ticker"].isin(names)]
    breakouts = _breakouts(ctx, names)
    facts = _facts(ctx, breakouts, everyone)
    earnings = await deps.earnings(names) if deps.earnings is not None and names else {}
    sheets = fuel_sheets(ctx, store, rows, facts, filings, earnings)
    companies = {
        str(t): (int(c), int(s))
        for t, c, s in zip(rows["ticker"], rows["cik"], rows["sic"], strict=True)
    }
    money, silent = await money_results(deps.sources.sec, companies, ctx.session)
    if silent:
        ctx.collected.failures["money"] = ", ".join(silent)
    desk = build_desk(
        store.cache,
        cfg,
        load_model(store.root),
        ctx.radar,
        names,
        facts,
        money,
        {t: sheets[t]["offerings_90d"] for t in names},
        ctx.session,
        held=held,
    )

    def lessons(agent: str) -> list[str]:
        return ctx.lessons.get(agent, [])

    news = replace(news, desk=desk, lessons=lessons("catalyst"))
    talk = social_input(ctx, deps, store, everyone, breakouts, posts_ok, desk, lessons("social"))
    closes = {t: weekly_closes(ctx.bars[t], ctx.session) for t in names}
    catalyst, social, technical = await asyncio.gather(
        catalyst_cards(agents, news),
        social_cards(agents, talk),
        technical_cards(agents, facts, desk, closes=closes, lessons=lessons("technical")),
    )
    return DecisionInput(
        candidates=rows,
        catalyst=catalyst,
        social=social,
        technical=technical,
        fuel=sheets,
        holdings=held,
        limits=limit_context(ctx, cfg, store),
        desk=desk,
        lessons=lessons("portfolio"),
    )
