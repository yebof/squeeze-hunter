"""One automatic evening (spec 2026-12-22 §5): collect, book, radar, analyse,
decide, report. Each step fills its own fields of the context; nothing here
waits for a person."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd

from squeeze_hunter.budget.ledger import BudgetLedger, llm_worst_case_usd
from squeeze_hunter.config import Settings, TeamCfg
from squeeze_hunter.llm.client import LLMClient
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.team.agents.call import AgentDeps, Card
from squeeze_hunter.team.agents.portfolio.agent import Decision, DecisionInput, decide
from squeeze_hunter.team.agents.social.agent import SocialInput, social_cards
from squeeze_hunter.team.agents.technical.agent import technical_cards, technical_facts
from squeeze_hunter.team.book import BookState, Order, replay
from squeeze_hunter.team.clock import session_for
from squeeze_hunter.team.collect import (
    CollectReport,
    Sources,
    build_radar,
    collect,
    find_delisted,
    tonight_si,
)
from squeeze_hunter.team.fuel import fuel_sheet, holding_sheet
from squeeze_hunter.team.limits import LimitContext
from squeeze_hunter.team.owner import Event, cancelled_buys, effective_orders, read_events
from squeeze_hunter.team.radar import RadarCfg
from squeeze_hunter.team.report import ReportInput, render, short_version
from squeeze_hunter.team.score import Rate, TooEarly
from squeeze_hunter.team.scoreboard import BASE_RATE, Scoreboard, ScoreInputs, scoreboard
from squeeze_hunter.team.sources.bars import read_bars
from squeeze_hunter.team.sources.heat import heat_jump
from squeeze_hunter.team.sources.posts import PostSource, new_posts, refresh_posts
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.trading_calendar import next_session

log = get_logger("team.pipeline")

OTHER_BASE_RATE = 0.09  # pool names without a breakout (spec §5.3)
DONE = frozenset({"ok", "late", "no_radar", "agents_failed"})
_SCORED_DAYS = 200  # calendar days that cover a 126-session episode
_MANAGER_INPUT_TOKENS = 40_000
_POST_RUNS = 7

Notify = Callable[[str], Awaitable[None]]
Earnings = Callable[[list[str]], Awaitable[dict[str, date]]]


@dataclass
class TeamDeps:
    settings: Settings
    sources: Sources
    posts: PostSource | None  # None without an author salt
    client: LLMClient | None  # None: no agents
    radar: RadarCfg
    notify: Notify
    earnings: Earnings | None = None


@dataclass(frozen=True)
class RunResult:
    session: date
    status: str
    usd: float = 0.0
    report_path: Path | None = None


@dataclass
class RunContext:
    """Every field is written by exactly one step."""

    now: datetime
    session: date
    can_buy: bool
    run_id: str
    events: list[Event] = field(default_factory=list)
    stored: list[Order] = field(default_factory=list)
    orders: list[Order] = field(default_factory=list)
    collected: CollectReport = field(default_factory=CollectReport)
    bars: dict[str, pd.DataFrame] = field(default_factory=dict)
    delisted: dict[str, date] = field(default_factory=dict)
    state: BookState | None = None
    radar: pd.DataFrame = field(default_factory=pd.DataFrame)
    board: Scoreboard | None = None
    cards: list[Card] = field(default_factory=list)
    decision: Decision = field(default_factory=lambda: Decision("ok"))
    status: str = "ok"


# ----------------------------------------------------------------- the evening
async def run_team(now: datetime, deps: TeamDeps) -> RunResult:
    store = TeamStore(Path(deps.settings.team.data_root))
    session, can_buy = session_for(now)
    with store.lock() as mine:
        if not mine:
            return RunResult(session, "locked")
        runs = store.runs()
        before = runs.loc[runs["session"] == session, "status"].tolist()
        if before and before[0] in DONE:
            return RunResult(session, "already_done")
        ctx = RunContext(now, session, can_buy, f"team-{session:%Y%m%d}-{uuid4().hex[:8]}")
        ledger = BudgetLedger(store.root, deps.settings.team_budget(), clock=lambda: now)
        _record_missed(store, runs, ctx)
        try:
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
    _radar(ctx, deps, store)
    if ctx.radar.empty:
        ctx.status = "no_radar"
    elif not ctx.can_buy:
        ctx.status = "late"
    elif deps.client is not None:
        agents = AgentDeps(deps.client, ledger, store.records, ctx.session, ctx.run_id, cfg)
        await _agents(ctx, deps, store, agents, posts_ok)
        if ctx.decision.status != "ok":
            ctx.status = "agents_failed"
    return await _report(ctx, deps, store, ledger)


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


def _radar(ctx: RunContext, deps: TeamDeps, store: TeamStore) -> None:
    cfg = deps.settings.team
    assert ctx.state is not None
    ctx.radar = build_radar(store.cache, cfg, deps.radar, ctx.session, set(ctx.state.holdings))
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
    ready = [
        t
        for t in [*names, *held]
        if not ctx.bars[t].empty and ctx.bars[t]["session"].iloc[-1] >= ctx.session
    ]
    facts = {t: technical_facts(ctx.bars[t], ctx.session, breakout.get(t)) for t in ready}
    social, technical = await asyncio.gather(
        social_cards(agents, _social_input(ctx, deps, store, [*names, *held], rates, posts_ok)),
        technical_cards(agents, facts, rates),
    )
    earnings = await deps.earnings(names) if deps.earnings is not None and names else {}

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
            holdings=_holding_sheets(ctx, cfg, store, filings),
            base_rate=rates,
            scores=score_lines(ctx.board),
            limits=_limits(ctx, cfg, store),
        ),
        reservation=hold,
    )
    ctx.cards = [*social.values(), *technical.values(), *ctx.decision.cards]
    store.write_cards(ctx.session, ctx.cards)
    store.write_orders(ctx.session, ctx.decision.orders)
    store.write_decision(ctx.session, ctx.decision.blocked, ctx.decision.status)


def _social_input(
    ctx: RunContext,
    deps: TeamDeps,
    store: TeamStore,
    names: list[str],
    rates: Mapping[str, float],
    posts_ok: bool,
) -> SocialInput:
    block = frozenset(deps.settings.social.reddit.ticker_blocklist)
    today = ctx.session.isoformat()
    earlier = [k for k in store.cache.list_partitions("social_posts") if k < today][-_POST_RUNS:]
    counts: dict[str, int] = dict.fromkeys(names, 0)
    for k in earlier:
        for t, ps in new_posts(store.cache, date.fromisoformat(k), names, blocklist=block).items():
            counts[t] += len(ps)
    return SocialInput(
        names=names,
        posts=new_posts(store.cache, ctx.session, names, blocklist=block),
        source_ok=posts_ok,
        usual_posts={t: round(n / len(earlier), 1) for t, n in counts.items()} if earlier else {},
        mention_jump={
            str(t): round(float(v), 1) for t, v in heat_jump(store.cache, ctx.session).items()
        },
        base_rate=rates,
    )


def _entry_row(history: pd.DataFrame, ticker: str, entry: date) -> pd.Series | None:
    """The radar row a holding was bought on."""
    rows = history[(history["ticker"] == ticker) & (history["session"] < entry)]
    return None if rows.empty else rows.sort_values("session").iloc[-1]


def _holding_sheets(
    ctx: RunContext,
    cfg: TeamCfg,
    store: TeamStore,
    filings: Callable[[str], pd.DataFrame | None],
) -> dict[str, dict[str, Any]]:
    assert ctx.state is not None
    if not ctx.state.holdings:
        return {}
    history = store.radar()
    si = tonight_si(store.cache, ctx.session, cfg)
    newest = si[si["settlement"] == si["settlement"].max()] if not si.empty else si
    now = dict(zip(newest["ticker"], newest["si_pct"], strict=True)) if not si.empty else {}
    out: dict[str, dict[str, Any]] = {}
    for t, h in ctx.state.holdings.items():
        row = _entry_row(history, t, h.entry_session)
        then = None if row is None or pd.isna(row["si_pct"]) else round(float(row["si_pct"]), 4)
        current = round(float(now[t]), 4) if t in now else None
        out[t] = holding_sheet(h, filings(t), then, current, ctx.session)
    return out


def _limits(ctx: RunContext, cfg: TeamCfg, store: TeamStore) -> LimitContext:
    assert ctx.state is not None
    history = store.radar()
    sic: dict[str, int] = {}
    for t, h in ctx.state.holdings.items():
        row = _entry_row(history, t, h.entry_session)
        if row is not None and not pd.isna(row["sic"]):
            sic[t] = int(row["sic"])
    offered = ctx.radar[ctx.radar["last_offering"].notna()]
    return LimitContext(
        session=ctx.session,
        state=ctx.state,
        sic_of=sic,
        last_offering=dict(zip(offered["ticker"], offered["last_offering"], strict=True)),
        cfg=cfg,
    )


def score_lines(board: Scoreboard) -> dict[str, str]:
    """The scoreboard as the manager reads it."""

    def line(r: Rate | TooEarly) -> str:
        if isinstance(r, TooEarly):
            return f"too early to judge ({r.n} counted, {r.running} running)"
        return f"{r.x2:.0%} doubled (90% interval {r.low:.0%}-{r.high:.0%}, n={r.n})"

    out = {"scoreboard.your_buys": line(board.portfolio), "scoreboard.all": line(board.breakouts)}
    for name, row in board.agents.items():
        out[f"scoreboard.{name}"] = line(row.picked)
        out[f"scoreboard.{name}_disliked"] = line(row.rest)
    return out


async def _report(ctx: RunContext, deps: TeamDeps, store: TeamStore, ledger: BudgetLedger) -> Path:
    assert ctx.state is not None
    assert ctx.board is not None
    x = ReportInput(
        session=ctx.session,
        status=ctx.status,
        radar=ctx.radar,
        decision=ctx.decision,
        state=ctx.state,
        board=ctx.board,
        collected=ctx.collected,
        cards=ctx.cards,
        usd=ledger.session_spent(ctx.session, "llm", "team"),
        month_usd=ledger.month_spent(ctx.session.year, ctx.session.month),
    )
    path = store.write_report(ctx.session, render(x))
    await deps.notify(short_version(x))
    log.info("team_run_done", session=ctx.session.isoformat(), status=ctx.status)
    return path
