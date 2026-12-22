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

from squeeze_hunter.budget.ledger import BudgetLedger, llm_worst_case_usd
from squeeze_hunter.config import TeamCfg
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.team.agents.call import AgentDeps
from squeeze_hunter.team.agents.portfolio.agent import Decision, DecisionInput, decide
from squeeze_hunter.team.agents.social.agent import social_cards
from squeeze_hunter.team.agents.technical.agent import technical_cards, technical_facts
from squeeze_hunter.team.book import Order, replay
from squeeze_hunter.team.clock import session_for
from squeeze_hunter.team.collect import (
    build_radar,
    collect,
    find_delisted,
    short_interest_table,
)
from squeeze_hunter.team.context import RunContext, TeamDeps
from squeeze_hunter.team.evolve import Evolution, evolve
from squeeze_hunter.team.fuel import fuel_sheet
from squeeze_hunter.team.inputs import holding_sheets, limit_context, score_lines, social_input
from squeeze_hunter.team.owner import (
    cancelled_buys,
    effective_orders,
    owner_state,
    read_events,
    vetoed_now,
)
from squeeze_hunter.team.radar import score
from squeeze_hunter.team.report import ReportInput, render, short_version
from squeeze_hunter.team.scoreboard import BASE_RATE, ScoreInputs, scoreboard
from squeeze_hunter.team.sources.bars import read_bars
from squeeze_hunter.team.sources.finra import stored_settlements
from squeeze_hunter.team.sources.posts import refresh_posts
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.team.versions import Versions
from squeeze_hunter.trading_calendar import next_session

log = get_logger("team.pipeline")

OTHER_BASE_RATE = 0.09  # pool names without a breakout (spec §5.3)
FINAL = frozenset({"ok", "late"})  # everything else is tried again while buying is possible
MAX_RUN_S = 6600.0  # below the service's own limit, so that a record is left
_SCORED_DAYS = 220  # calendar days: a settlement's use and 126 sessions after it
_MANAGER_INPUT_TOKENS = 40_000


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
    # Judging a half-empty radar would waste the evening.
    no_bars = ctx.collected.pool_missing * 2 > ctx.collected.pool_size
    _radar(ctx, deps, store, compare=not no_bars)
    decided = _restore(ctx, store)
    if not ctx.can_buy:
        ctx.status = "late"
    elif decided and deps.client is not None:
        agents = AgentDeps(deps.client, ledger, store.records, ctx.session, ctx.run_id, cfg)
        await _improve(ctx, deps, store, agents)
    elif no_bars:
        ctx.status = "no_bars"
    elif ctx.radar.empty:
        ctx.status = "no_radar"
    elif deps.client is None:
        ctx.status = "no_agents"
    else:
        agents = AgentDeps(deps.client, ledger, store.records, ctx.session, ctx.run_id, cfg)
        await _agents(ctx, deps, store, agents, posts_ok)
        await _improve(ctx, deps, store, agents)
    return await _report(ctx, deps, store, ledger)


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
    # Also names that were in the pool before we first looked: their outcome
    # goes into the history that radar changes are tested on.
    recent = [d for d in stored_settlements(store.cache) if (ctx.session - d).days <= _SCORED_DAYS]
    table = short_interest_table(store.cache, recent, min_pct=cfg.pool.min_si_pct)
    scored |= set(table["ticker"])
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


def _radar(ctx: RunContext, deps: TeamDeps, store: TeamStore, *, compare: bool) -> None:
    cfg = deps.settings.team
    assert ctx.state is not None
    versions = Versions(store.root, deps.radar_file)
    active = versions.active()
    ctx.radar = build_radar(store.cache, cfg, active, ctx.session, set(ctx.state.holdings))
    if compare and not ctx.radar.empty:
        previous = versions.previous() if versions.on_trial() else None
        pool = ctx.radar[ctx.radar["si_pct"].notna()]
        store.write_shadow(
            ctx.session,
            {
                v.version: [
                    str(t)
                    for t in pool.assign(own=score(pool, v)).nlargest(v.names, "own")["ticker"]
                ]
                for v in (active, previous)
                if v is not None
            },
        )
    history = store.radar()
    names = sorted(set(history["ticker"]) - set(ctx.bars)) if not history.empty else []
    ctx.bars |= {t: read_bars(store.cache, t) for t in names}
    ctx.delisted |= find_delisted(store.cache, names, ctx.session)
    ctx.board = scoreboard(
        ScoreInputs(
            radar=history,
            cards=store.cards()[["session", "agent", "ticker", "p_double"]],
            orders=ctx.orders,
            bars=ctx.bars,
            delisted=ctx.delisted,
            cfg=cfg,
            through=ctx.session,
            vetoed=frozenset(cancelled_buys(ctx.stored, ctx.events)),
        )
    )


async def _agents(
    ctx: RunContext, deps: TeamDeps, store: TeamStore, agents: AgentDeps, posts_ok: bool
) -> None:
    assert ctx.state is not None
    assert ctx.board is not None
    cfg, cache = deps.settings.team, store.cache
    shown = ctx.radar[ctx.radar["shown"]]
    fresh = shown[shown["reason"] != "held"]
    names, held = [str(t) for t in fresh["ticker"]], list(ctx.state.holdings)
    breakout = {
        str(t): None if pd.isna(b) else b
        for t, b in zip(shown["ticker"], shown["breakout_session"], strict=True)
    }
    rates = {
        t: BASE_RATE if t in held or breakout.get(t) else OTHER_BASE_RATE for t in [*names, *held]
    }

    # The manager's worst case is set aside before anyone else spends.
    manager = cfg.agents.portfolio
    hold = await agents.ledger.reserve(
        kind="llm",
        namespace=agents.records.namespace,
        session=ctx.session,
        stage="portfolio",
        usd=llm_worst_case_usd(
            manager.model,
            _MANAGER_INPUT_TOKENS,
            manager.output_token_ceiling,
            deps.settings.budget.prices,
        ),
    )
    if hold is None:  # no decision possible, so no opinion is worth its price
        ctx.status = "agents_failed"
        ctx.decision = Decision("failed", _tonight(ctx))
        return
    ready = [
        t
        for t in [*names, *held]
        if not ctx.bars[t].empty and ctx.bars[t]["session"].iloc[-1] >= ctx.session
    ]
    facts = {t: technical_facts(ctx.bars[t], ctx.session, breakout.get(t)) for t in ready}
    try:
        social, technical = await asyncio.gather(
            social_cards(agents, social_input(ctx, deps, store, [*names, *held], rates, posts_ok)),
            technical_cards(agents, facts, rates),
        )
        earnings = await deps.earnings(names) if deps.earnings is not None and names else {}
    except BaseException:
        await agents.ledger.settle(hold, actual_usd=0.0, detail={"reason": "not used"})
        raise

    def filings(ticker: str) -> pd.DataFrame | None:
        known = cache.path_for("filings", ticker).exists()
        failed = ticker in ctx.collected.failures.get("filings", "").split(", ")
        return cache.read_partition("filings", ticker) if known and not failed else None

    ctx.decision = await decide(
        agents,
        DecisionInput(
            radar=fresh,
            social=social,
            technical=technical,
            fuel={
                str(r["ticker"]): fuel_sheet(
                    r, filings(str(r["ticker"])), ctx.session, earnings.get(str(r["ticker"]))
                )
                for _, r in fresh.iterrows()
            },
            holdings=holding_sheets(ctx, cfg, store, filings),
            base_rate=rates,
            scores=score_lines(ctx.board),
            limits=limit_context(ctx, cfg, store),
        ),
        reservation=hold,
    )
    ctx.cards = [*social.values(), *technical.values(), *ctx.decision.cards]
    # Without any technical view no breakout can be bought: worth another try.
    blind = any(breakout.get(t) for t in names) and not any(
        c.status == "ok" for c in technical.values()
    )
    store.write_cards(ctx.session, ctx.cards)
    if ctx.decision.status == "ok":
        store.write_orders(ctx.session, ctx.decision.orders)
        # Written last: from here on the decision stands.
        store.write_decision(ctx.session, ctx.decision.blocked, "partial" if blind else "ok")
    else:
        ctx.decision = replace(ctx.decision, orders=_tonight(ctx))
    if blind or ctx.decision.status != "ok":
        ctx.status = "agents_failed"


async def _improve(ctx: RunContext, deps: TeamDeps, store: TeamStore, agents: AgentDeps) -> None:
    assert ctx.board is not None
    runs = store.runs()
    month = (ctx.session.year, ctx.session.month)
    earlier = [
        s
        for s, status in zip(runs["session"], runs["status"], strict=True)
        if status == "ok" and (s.year, s.month) == month and s < ctx.session
    ]
    versions = Versions(store.root, deps.radar_file)
    proposed = [
        session_for(datetime.fromisoformat(e["at"]))[0]
        for e in versions.events()
        if e["event"] == "proposed"
    ]
    done = bool(earlier) or month in {(s.year, s.month) for s in proposed}
    ctx.notes = await evolve(
        Evolution(
            agents=agents,
            cache=store.cache,
            versions=versions,
            session=ctx.session,
            now=ctx.now,
            monthly=ctx.status == "ok" and not done,
            mode=owner_state(ctx.events, ctx.now).mode,
            adopt_events=[e.at for e in ctx.events if e.command == "adopt"],
            scores=score_lines(ctx.board),
            shadow=store.shadow(),
            bars=ctx.bars,
            delisted=ctx.delisted,
        )
    )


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
        notes=ctx.notes,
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
