"""Builds what the agents get to see from what is on disk."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date
from typing import Any

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.agents.social.agent import SocialInput
from squeeze_hunter.team.collect import tonight_si
from squeeze_hunter.team.context import RunContext, TeamDeps
from squeeze_hunter.team.fuel import holding_sheet
from squeeze_hunter.team.limits import LimitContext
from squeeze_hunter.team.owner import vetoed_now
from squeeze_hunter.team.score import Rate, TooEarly
from squeeze_hunter.team.scoreboard import Scoreboard
from squeeze_hunter.team.sources.heat import heat_jump
from squeeze_hunter.team.sources.posts import new_posts
from squeeze_hunter.team.store import TeamStore

_POST_RUNS = 7


def social_input(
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


def holding_sheets(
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


def limit_context(ctx: RunContext, cfg: TeamCfg, store: TeamStore) -> LimitContext:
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
        vetoed=vetoed_now(ctx.events, ctx.session, ctx.now),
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
