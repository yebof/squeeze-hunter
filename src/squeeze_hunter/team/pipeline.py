"""One automatic evening (spec 2026-12-22 §5): collect, book, radar, analyse,
decide, report. Each step fills its own fields of the context; nothing here
waits for a person."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pandas as pd

from squeeze_hunter.budget.ledger import BudgetLedger, Reservation, llm_worst_case_usd
from squeeze_hunter.config import TeamCfg
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.agents.catalyst.agent import catalyst_cards
from squeeze_hunter.team.agents.portfolio.agent import Decision, DecisionInput, decide
from squeeze_hunter.team.agents.social.agent import social_cards
from squeeze_hunter.team.agents.technical.agent import technical_cards, technical_facts
from squeeze_hunter.team.book import Order, replay
from squeeze_hunter.team.clock import session_for
from squeeze_hunter.team.collect import build_radar, collect, find_delisted
from squeeze_hunter.team.context import RunContext, TeamDeps
from squeeze_hunter.team.inputs import (
    catalyst_input,
    filings_reader,
    fuel_sheets,
    holding_sheets,
    limit_context,
    social_input,
    unread_filings,
)
from squeeze_hunter.team.limits import blocks, candidates
from squeeze_hunter.team.owner import (
    cancelled_buys,
    effective_orders,
    owner_state,
    read_events,
    vetoed_now,
)
from squeeze_hunter.team.report import ReportInput, render, short_version
from squeeze_hunter.team.scoreboard import ScoreInputs, scoreboard
from squeeze_hunter.team.sources.bars import read_bars
from squeeze_hunter.team.sources.borrow import borrow_on
from squeeze_hunter.team.sources.posts import refresh_posts
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.trading_calendar import next_session

log = get_logger("team.pipeline")

FINAL = frozenset({"ok", "late"})  # everything else is tried again while buying is possible
MAX_RUN_S = 6600.0  # below the service's own limit, so that a record is left
_SCORED_DAYS = 220  # calendar days: a settlement's use and 126 sessions after it
_MANAGER_INPUT_TOKENS = 40_000
_MANY_MISSING = 0.1  # of the pool; a normal evening misses about one name in fifty


@dataclass(frozen=True)
class RunResult:
    session: date
    status: str
    usd: float = 0.0
    report_path: Path | None = None


# ----------------------------------------------------------------- the evening
async def run_team(now: datetime, deps: TeamDeps) -> RunResult:
    store = TeamStore(Path(deps.settings.team.data_root))
    session, can_buy = session_for(now)
    with store.lock() as mine:
        if not mine:
            return RunResult(session, "locked")
        runs = store.runs()
        before = runs.loc[runs["session"] == session, "status"].tolist()
        failed = bool(before) and str(before[0]).startswith("failed")
        if before and (before[0] in FINAL or not (can_buy or failed)):
            return RunResult(session, "already_done")
        ctx = RunContext(now, session, can_buy, f"team-{session:%Y%m%d}-{uuid4().hex[:8]}")
        ledger = BudgetLedger(store.root, deps.settings.team_budget(), clock=lambda: now)
        _record_missed(store, runs, ctx)
        try:
            async with asyncio.timeout(MAX_RUN_S):
                path = await _evening(ctx, deps, store, ledger)
        except Exception as e:
            usd = ledger.session_spent(session, "llm", "team")
            store.write_run(session, f"failed:{type(e).__name__}", ctx.run_id, usd, now.isoformat())
            await deps.notify(f"逼空猎手 {session} 运行出错：{type(e).__name__}")
            raise
        usd = ledger.session_spent(session, "llm", "team")
        store.write_run(session, ctx.status, ctx.run_id, usd, now.isoformat())
        return RunResult(session, ctx.status, usd, path)


async def _evening(ctx: RunContext, deps: TeamDeps, store: TeamStore, ledger: BudgetLedger) -> Path:
    cfg = deps.settings.team
    posts_ok = await _collect(ctx, deps, store)
    _book(ctx, cfg, store)
    _radar(ctx, cfg, store)
    # Judging a half-empty radar would waste the evening.
    no_bars = _missing_share(ctx) > 0.5
    decided = _restore(ctx, store)
    if not ctx.can_buy:
        ctx.status = "late"
    elif decided:
        pass
    elif no_bars:
        ctx.status = "no_bars"
    elif ctx.radar.empty:
        ctx.status = "no_radar"
    elif deps.client is None:
        ctx.status = "no_agents"
    else:
        agents = AgentDeps(deps.client, ledger, store.records, ctx.session, ctx.run_id, cfg)
        await _agents(ctx, deps, store, agents, posts_ok)
    return await _report(ctx, deps, store, ledger)


def _missing_share(ctx: RunContext) -> float:
    """The part of the pool without a price for tonight."""
    return ctx.collected.pool_missing / max(1, ctx.collected.pool_size)


def _restore(ctx: RunContext, store: TeamStore) -> bool:
    """A decision is made once: a run that crashed after it left it on disk."""
    note, blocked = store.decision_of(ctx.session)
    if note != "ok":
        return False
    ctx.cards = store.cards_of(ctx.session)
    ctx.decision = Decision(
        "ok",
        _tonight(ctx),
        blocked,
        cards=[c for c in ctx.cards if c.agent == "portfolio"],
    )
    return True


def _tonight(ctx: RunContext) -> list[Order]:
    return [o for o in ctx.stored if o.session == ctx.session]


def _record_missed(store: TeamStore, runs: pd.DataFrame, ctx: RunContext) -> None:
    if runs.empty:
        return
    day = next_session(max(runs["session"]))
    while day < ctx.session:
        store.write_run(day, "not_run", "", 0.0, ctx.now.isoformat())
        day = next_session(day)


# ----------------------------------------------------------------------- steps
async def _collect(ctx: RunContext, deps: TeamDeps, store: TeamStore) -> bool:
    cfg = deps.settings.team
    ctx.events = [e for e in read_events(store.owner_path) if e.at <= ctx.now]
    ctx.stored = store.orders()
    ctx.orders = effective_orders(ctx.stored, ctx.events)
    exits = store.exits()
    closed = (
        set() if exits.empty else set(zip(exits["ticker"], exits["entry_session"], strict=True))
    )
    held = {
        o.ticker
        for o in ctx.orders
        if o.action == "buy" and (o.ticker, next_session(o.session)) not in closed
    }
    seen = store.radar(since=ctx.session - timedelta(days=_SCORED_DAYS))
    scored = set() if seen.empty else set(seen["ticker"])
    scored |= {o.ticker for o in ctx.orders}
    ctx.collected = await collect(
        store.cache, deps.sources, cfg, ctx.session, also=scored - held, held=held
    )
    if deps.posts is None:
        ctx.collected.failures["posts"] = "没有配置"
        return False
    ok = await refresh_posts(store.cache, deps.posts, cfg.agents.subreddits, ctx.session, ctx.now)
    if not ok:
        ctx.collected.failures["posts"] = "服务器没有响应"
    return ok


def _book(ctx: RunContext, cfg: TeamCfg, store: TeamStore) -> None:
    names = {o.ticker for o in ctx.orders}
    ctx.bars = {t: read_bars(store.cache, t) for t in sorted(names)}
    ctx.delisted = find_delisted(store.cache, sorted(names), ctx.session)
    ctx.state = replay(ctx.orders, ctx.bars, cfg, ctx.session, delisted=ctx.delisted)
    store.write_state(ctx.state)


def _radar(ctx: RunContext, cfg: TeamCfg, store: TeamStore) -> None:
    assert ctx.state is not None
    ctx.radar = build_radar(store.cache, cfg, ctx.session, set(ctx.state.holdings))
    if not ctx.radar.empty:
        limits = limit_context(ctx, cfg, store)
        ctx.candidates = candidates(ctx.radar, limits)
        hits = ctx.radar[ctx.radar["reason"] == "breakout"]
        ctx.rules = {str(r["ticker"]): blocks(r, limits) for _, r in hits.iterrows()}
    history = store.radar()
    names = sorted(set(history["ticker"]) - set(ctx.bars)) if not history.empty else []
    ctx.bars |= {t: read_bars(store.cache, t) for t in names}
    ctx.delisted |= find_delisted(store.cache, names, ctx.session)
    ctx.board = scoreboard(
        ScoreInputs(
            radar=history,
            cards=store.opinions(),
            orders=ctx.orders,
            bars=ctx.bars,
            delisted=ctx.delisted,
            cfg=cfg,
            through=ctx.session,
            vetoed=frozenset(cancelled_buys(ctx.stored, ctx.events)),
        )
    )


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


async def _agents(
    ctx: RunContext, deps: TeamDeps, store: TeamStore, agents: AgentDeps, posts_ok: bool
) -> None:
    assert ctx.state is not None
    cfg, names = deps.settings.team, ctx.candidates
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
        ctx.decision = Decision("ok", _tonight(ctx))
        # Tried again tonight, at no cost, when something may have been missed.
        if unread & {*ctx.rules, *ctx.state.holdings}:
            ctx.status = "no_filings"
            return
        if _missing_share(ctx) > _MANY_MISSING:
            ctx.status = "no_bars"
            return
        store.write_decision(ctx.session, {}, "ok")
        return
    # The manager's worst case is set aside before anyone else spends.
    hold = await _reserve_manager(ctx, deps, agents)
    if hold is None:  # no decision possible, so no opinion is worth its price
        ctx.status = "no_budget"
        ctx.decision = Decision("failed", _tonight(ctx))
        return
    rows = ctx.radar[ctx.radar["ticker"].isin(names)]
    breakouts: dict[str, date] = dict(zip(rows["ticker"], rows["breakout_session"], strict=True))
    facts = {
        t: technical_facts(ctx.bars[t], ctx.session, breakouts.get(t))
        for t in [*names, *held]
        if not ctx.bars[t].empty and ctx.bars[t]["session"].iloc[-1] >= ctx.session
    }
    try:
        news = await catalyst_input(ctx, deps, breakouts, facts, filings)
        talk = social_input(ctx, deps, store, [*names, *held], breakouts, posts_ok)
        catalyst, social, technical = await asyncio.gather(
            catalyst_cards(agents, news),
            social_cards(agents, talk),
            technical_cards(agents, facts),
        )
        earnings = await deps.earnings(names) if deps.earnings is not None and names else {}
    except BaseException:
        await agents.ledger.settle(hold, actual_usd=0.0, detail={"reason": "not used"})
        raise
    ctx.decision = await decide(
        agents,
        DecisionInput(
            candidates=rows,
            catalyst=catalyst,
            social=social,
            technical=technical,
            fuel=fuel_sheets(ctx, store, rows, facts, filings, earnings),
            holdings=held,
            limits=limit_context(ctx, cfg, store),
        ),
        reservation=hold,
    )
    ctx.cards = [
        *catalyst.values(),
        *social.values(),
        *technical.values(),
        *ctx.decision.cards,
    ]
    # Without any technical view no breakout can be bought: worth another try.
    blind = bool(names) and not any(technical[t].status == "ok" for t in names if t in technical)
    store.write_cards(ctx.session, ctx.cards)
    if ctx.decision.status == "ok":
        # A retry must not lose a sale it was not asked about again.
        kept = [o for o in _tonight(ctx) if o.action != "buy" and o.ticker not in held]
        ctx.decision = replace(ctx.decision, orders=[*kept, *ctx.decision.orders])
        store.write_orders(ctx.session, ctx.decision.orders)
        # Written last: from here on the decision stands.
        store.write_decision(ctx.session, ctx.decision.blocked, "partial" if blind else "ok")
    else:
        ctx.decision = replace(ctx.decision, orders=_tonight(ctx))
    if blind or ctx.decision.status != "ok":
        ctx.status = "agents_failed"


def _watch(ctx: RunContext, cfg: TeamCfg) -> pd.DataFrame:
    """The names nearest to a breakout: enough short interest, no breakout yet."""
    if ctx.radar.empty:
        return ctx.radar
    quiet = (ctx.radar["reason"] == "pool") & (ctx.radar["si_pct"] >= cfg.breakout.min_si_pct)
    return ctx.radar[quiet].head(cfg.radar.watch)


async def _report(ctx: RunContext, deps: TeamDeps, store: TeamStore, ledger: BudgetLedger) -> Path:
    assert ctx.state is not None
    assert ctx.board is not None
    mine = [o for o in effective_orders(ctx.decision.orders, ctx.events) if o.reason != "owner"]
    owner = owner_state(ctx.events, ctx.now)
    x = ReportInput(
        session=ctx.session,
        status=ctx.status,
        radar=ctx.radar,
        decision=ctx.decision,
        state=ctx.state,
        board=ctx.board,
        collected=ctx.collected,
        cards=ctx.cards,
        candidates=ctx.candidates,
        rules=ctx.rules,
        watch=_watch(ctx, deps.settings.team),
        fees={t: f["borrow_fee_pct"] for t, f in borrow_on(store.cache, ctx.session).items()},
        cancelled=[o for o in ctx.decision.orders if o not in mine],
        owner=replace(
            owner,
            vetoed={
                t: d
                for t, d in owner.vetoed.items()
                if t in vetoed_now(ctx.events, ctx.session, ctx.now)
            },
        ),
        owner_sales=[o for o in ctx.orders if o.reason == "owner" and o.session == ctx.session],
        usd=ledger.session_spent(ctx.session, "llm", "team"),
        month_usd=ledger.month_spent(ctx.session.year, ctx.session.month),
    )
    path = store.write_report(ctx.session, render(x))
    await deps.notify(short_version(x))
    log.info("team_run_done", session=ctx.session.isoformat(), status=ctx.status)
    return path
