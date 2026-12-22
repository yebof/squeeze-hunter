"""The agents' part of an evening: numbers first, then the three analysts at
once, then the manager (spec 2026-12-22 reasoning §4, §5)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import date

from squeeze_hunter.budget.ledger import Reservation, llm_worst_case_usd
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.agents.catalyst.agent import catalyst_cards
from squeeze_hunter.team.agents.portfolio.agent import Decision, DecisionInput, decide
from squeeze_hunter.team.agents.social.agent import social_cards
from squeeze_hunter.team.agents.technical.agent import technical_cards
from squeeze_hunter.team.agents.technical.facts import technical_facts, weekly_closes
from squeeze_hunter.team.book import Order
from squeeze_hunter.team.context import RunContext, TeamDeps
from squeeze_hunter.team.desk import build_desk, money_results
from squeeze_hunter.team.inputs import (
    catalyst_input,
    filings_reader,
    fuel_sheets,
    holding_sheets,
    limit_context,
    social_input,
    unread_filings,
)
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
    held = {
        t: sheet
        for t, sheet in sheets.items()
        # A sale that waits for a halted stock to trade is decided already.
        if sheet["open_reasons"] and not ctx.state.holdings[t].sale_pending
    }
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
    # The manager's worst case is set aside before anyone else spends.
    hold = await _reserve_manager(ctx, deps, agents)
    if hold is None:  # no decision possible, so no opinion is worth its price
        ctx.status = "no_budget"
        ctx.decision = Decision("failed", tonight(ctx))
        return
    try:
        x = await _views(ctx, deps, store, agents, posts_ok, names, held)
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
    store.write_cards(ctx.session, ctx.cards)
    if ctx.decision.status == "ok":
        # A retry must not lose a sale it was not asked about again.
        kept = [o for o in tonight(ctx) if o.action != "buy" and o.ticker not in held]
        ctx.decision = replace(ctx.decision, orders=[*kept, *ctx.decision.orders])
        store.write_orders(ctx.session, ctx.decision.orders)
        # Written last: from here on the decision stands.
        note = "partial" if blind else "ok"
        store.write_decision(ctx.session, ctx.decision.blocked, note, ctx.rules)
    else:
        ctx.decision = replace(ctx.decision, orders=tonight(ctx))
    if blind or ctx.decision.status != "ok":
        ctx.status = "agents_failed"


async def _views(
    ctx: RunContext,
    deps: TeamDeps,
    store: TeamStore,
    agents: AgentDeps,
    posts_ok: bool,
    names: list[str],
    held: dict[str, dict[str, object]],
) -> DecisionInput:
    """Everything the manager reads: the numbers and the analysts' cards."""
    cfg, everyone = agents.cfg, [*names, *held]
    filings = filings_reader(ctx, store)
    rows = ctx.radar[ctx.radar["ticker"].isin(names)]
    breakouts: dict[str, date] = dict(zip(rows["ticker"], rows["breakout_session"], strict=True))
    facts = {
        t: technical_facts(ctx.bars[t], ctx.session, breakouts.get(t))
        for t in everyone
        if not ctx.bars[t].empty and ctx.bars[t]["session"].iloc[-1] >= ctx.session
    }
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
    )

    def lessons(agent: str) -> list[str]:
        return ctx.lessons.get(agent, [])

    news = await catalyst_input(ctx, deps, breakouts, facts, filings, desk, lessons("catalyst"))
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
