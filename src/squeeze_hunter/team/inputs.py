"""Builds what the agents get to see from what is on disk."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import date, timedelta
from typing import Any

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.agents.catalyst.agent import CatalystInput
from squeeze_hunter.team.agents.social.agent import SocialInput
from squeeze_hunter.team.agents.technical.agent import Facts
from squeeze_hunter.team.collect import tonight_si
from squeeze_hunter.team.context import RunContext, TeamDeps
from squeeze_hunter.team.fuel import fuel_sheet, holding_sheet, recent_filings
from squeeze_hunter.team.limits import LimitContext
from squeeze_hunter.team.owner import vetoed_now
from squeeze_hunter.team.sources.borrow import borrow_on
from squeeze_hunter.team.sources.headlines import headlines_for
from squeeze_hunter.team.sources.heat import heat_jump, mentions_on
from squeeze_hunter.team.sources.posts import new_posts
from squeeze_hunter.team.store import TeamStore

Filings = Callable[[str], pd.DataFrame | None]

_POST_RUNS = 7
_NEWS_DAYS = 10  # before the breakout
_MOVE = ("sessions_since_breakout", "breakout_day_return", "daily_volatility_60")


def filings_reader(ctx: RunContext, store: TeamStore) -> Filings:
    """The stored filings of a name; None when tonight's request failed."""
    failed = set(ctx.collected.failures.get("filings", "").split(", "))

    def read(ticker: str) -> pd.DataFrame | None:
        known = store.cache.path_for("filings", ticker).exists()
        return (
            store.cache.read_partition("filings", ticker)
            if known and ticker not in failed
            else None
        )

    return read


def _jumps(store: TeamStore, session: date) -> dict[str, float]:
    return {str(t): round(float(v), 1) for t, v in heat_jump(store.cache, session).items()}


def social_input(
    ctx: RunContext,
    deps: TeamDeps,
    store: TeamStore,
    names: list[str],
    breakouts: Mapping[str, date],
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
        mentions=mentions_on(store.cache, ctx.session),
        mention_jump=_jumps(store, ctx.session),
        breakout=breakouts,
    )


async def catalyst_input(
    ctx: RunContext,
    deps: TeamDeps,
    breakouts: Mapping[str, date],
    facts: Mapping[str, Facts],
    filings: Filings,
) -> CatalystInput:
    since = {t: day - timedelta(days=_NEWS_DAYS) for t, day in breakouts.items()}
    found: dict[str, dict[str, str]] = {}
    failed = list(since)
    if deps.headlines is not None:
        found, failed = await headlines_for(
            deps.headlines, since, ctx.now, limit=deps.settings.team.agents.headlines_per_name
        )
    if failed:
        ctx.collected.failures["headlines"] = ", ".join(failed)
    return CatalystInput(
        facts={
            t: {
                "breakout_session": day.isoformat(),
                "sessions_since_breakout": facts[t]["sessions_since_breakout"],
                "breakout_day_return": facts[t]["breakout_day_return"],
                "breakout_volume_ratio": facts[t]["breakout_volume_ratio"],
            }
            for t, day in breakouts.items()
        },
        filings={t: recent_filings(filings(t), since[t], ctx.session) for t in breakouts},
        headlines=found,
        failed=frozenset(failed),
    )


def fuel_sheets(
    ctx: RunContext,
    store: TeamStore,
    rows: pd.DataFrame,
    facts: Mapping[str, Facts],
    filings: Filings,
    earnings: Mapping[str, date],
) -> dict[str, dict[str, Any]]:
    fees = borrow_on(store.cache, ctx.session)
    mentions, jumps = mentions_on(store.cache, ctx.session), _jumps(store, ctx.session)
    return {
        str(r["ticker"]): fuel_sheet(
            r,
            filings(str(r["ticker"])),
            ctx.session,
            next_earnings=earnings.get(str(r["ticker"])),
            move={k: facts[str(r["ticker"])][k] for k in _MOVE},
            borrow=fees.get(str(r["ticker"])),
            # The source lists every name that was mentioned at all.
            mentions=mentions.get(str(r["ticker"]), 0) if mentions else None,
            mention_jump=jumps.get(str(r["ticker"])),
        )
        for _, r in rows.iterrows()
    }


def _entry_row(history: pd.DataFrame, ticker: str, entry: date) -> pd.Series | None:
    """The radar row a holding was bought on."""
    rows = history[(history["ticker"] == ticker) & (history["session"] < entry)]
    return None if rows.empty else rows.sort_values("session").iloc[-1]


def holding_sheets(
    ctx: RunContext, cfg: TeamCfg, store: TeamStore, filings: Filings
) -> dict[str, dict[str, Any]]:
    assert ctx.state is not None
    if not ctx.state.holdings:
        return {}
    history = store.radar()
    si = tonight_si(store.cache, ctx.session, cfg)
    newest = si[si["settlement"] == si["settlement"].max()] if not si.empty else si
    now = {
        str(t): (float(p), bool(a))
        for t, p, a in zip(
            newest["ticker"], newest["si_pct"], newest["average_shares"], strict=True
        )
    }
    out: dict[str, dict[str, Any]] = {}
    for t, h in ctx.state.holdings.items():
        row = _entry_row(history, t, h.entry_session)
        then = None if row is None or pd.isna(row["si_pct"]) else round(float(row["si_pct"]), 4)
        current, average = now.get(t, (None, False))
        # Two kinds of share count cannot be compared. Rows of the first evening
        # do not say which one they used; it was the count on the cover page.
        kind = None if row is None else row.get("average_shares")
        if average != (bool(kind) if pd.notna(kind) else False):
            current = None
        out[t] = holding_sheet(
            h,
            filings(t),
            ctx.bars.get(t),
            ctx.session,
            si_pct_at_entry=then,
            si_pct_now=None if current is None else round(current, 4),
        )
    return out


def limit_context(ctx: RunContext, cfg: TeamCfg, store: TeamStore) -> LimitContext:
    assert ctx.state is not None
    history = store.radar()
    sic: dict[str, int] = {}
    for t, h in ctx.state.holdings.items():
        row = _entry_row(history, t, h.entry_session)
        if row is not None and not pd.isna(row["sic"]):
            sic[t] = int(row["sic"])
    known = ctx.radar[ctx.radar["last_offering"].notna()] if not ctx.radar.empty else ctx.radar
    return LimitContext(
        session=ctx.session,
        state=ctx.state,
        sic_of=sic,
        last_offering={}
        if known.empty
        else dict(zip(known["ticker"], known["last_offering"], strict=True)),
        cfg=cfg,
        vetoed=vetoed_now(ctx.events, ctx.session, ctx.now),
    )
