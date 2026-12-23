"""Builds what the agents get to see from what is on disk."""

from __future__ import annotations

import json
from collections.abc import Callable, Container, Mapping
from dataclasses import replace
from datetime import date, timedelta
from typing import Any

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.agents.catalyst.agent import CatalystInput
from squeeze_hunter.team.agents.social.agent import SocialInput
from squeeze_hunter.team.agents.technical.facts import Facts
from squeeze_hunter.team.book import BookState, Holding
from squeeze_hunter.team.collect import tonight_si
from squeeze_hunter.team.context import RunContext, TeamDeps
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.fuel import (
    Answered,
    ShortPosition,
    fuel_sheet,
    holding_sheet,
    recent_filings,
)
from squeeze_hunter.team.limits import LimitContext
from squeeze_hunter.team.owner import vetoed_now
from squeeze_hunter.team.sources.borrow import borrow_on
from squeeze_hunter.team.sources.finra import stored_settlements, usable_settlement
from squeeze_hunter.team.sources.headlines import headlines_for
from squeeze_hunter.team.sources.heat import heat_jump, mentions_on
from squeeze_hunter.team.sources.posts import new_posts
from squeeze_hunter.team.store import TeamStore
from squeeze_hunter.trading_calendar import previous_session

Filings = Callable[[str], pd.DataFrame | None]

_POST_RUNS = 7
_NEWS_DAYS = 10  # before the breakout
_MOVE = ("sessions_since_breakout", "breakout_day_return", "daily_volatility_60")


def unread_filings(ctx: RunContext) -> set[str]:
    """Names whose filings of tonight are unknown: the request failed, or nobody
    made one for a breakout. An older table on disk proves nothing."""
    failed = set(ctx.collected.failures.get("filings", "").split(", ")) - {""}
    radar = ctx.radar
    hits = set() if radar.empty else set(radar.loc[radar["reason"] == "breakout", "ticker"])
    return failed | (hits - set(ctx.collected.filings_read))


def filings_reader(ctx: RunContext, store: TeamStore) -> Filings:
    """The stored filings of a name; None when tonight's are unknown."""
    unread = unread_filings(ctx)

    def read(ticker: str) -> pd.DataFrame | None:
        known = store.cache.path_for("filings", ticker).exists()
        return (
            store.cache.read_partition("filings", ticker)
            if known and ticker not in unread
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
    desk: Desk,
    lessons: list[str],
) -> SocialInput:
    block = frozenset(deps.settings.social.reddit.ticker_blocklist)
    today = ctx.session.isoformat()
    earlier = [k for k in store.cache.list_partitions("social_posts") if k < today][-_POST_RUNS:]
    mentions = mentions_on(store.cache, ctx.session)
    counts: dict[str, int] = dict.fromkeys(names, 0)
    for k in earlier:
        for t, ps in new_posts(store.cache, date.fromisoformat(k), names, blocklist=block).items():
            counts[t] += len(ps)
    return SocialInput(
        names=names,
        posts=new_posts(store.cache, ctx.session, names, blocklist=block),
        source_ok=posts_ok,
        usual_posts={t: round(n / len(earlier), 1) for t, n in counts.items()} if earlier else {},
        # The source lists every name that was mentioned at all.
        mentions={t: mentions.get(t, 0) for t in names} if mentions else {},
        mention_jump=_jumps(store, ctx.session),
        breakout=breakouts,
        desk=desk,
        lessons=lessons,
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
    # Right after a report the calendar may still show it.
    earnings = {t: day for t, day in earnings.items() if day >= ctx.session}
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
            mentions=mentions.get(str(r["ticker"]), 0) if mentions else None,
            mention_jump=jumps.get(str(r["ticker"])),
        )
        for _, r in rows.iterrows()
    }


def _entry_row(history: pd.DataFrame, ticker: str, entry: date) -> pd.Series | None:
    """The radar row a holding was bought on."""
    rows = history[(history["ticker"] == ticker) & (history["session"] < entry)]
    return None if rows.empty else rows.sort_values("session").iloc[-1]


def _short_shares(store: TeamStore, settlement: date) -> dict[str, float]:
    df = store.cache.read_partition("short_interest", settlement.isoformat())
    return {} if df.empty else dict(zip(df["ticker"], df["si_shares"].astype(float), strict=True))


def _short_position(
    store: TeamStore, ticker: str, bars: pd.DataFrame | None, then: date, now: date
) -> ShortPosition | None:
    """In shares and not in percent: a company that issues new shares lowers the
    percentage although nobody has covered."""
    before, after = _short_shares(store, then).get(ticker), _short_shares(store, now).get(ticker)
    if not before or after is None or bars is None:
        return None
    split = bars[(bars["session"] > then) & (bars["session"] <= now) & (bars["split"] > 0)]
    return ShortPosition(after / (before * float(split["split"].astype(float).prod())), now)


def _purchase(cards: pd.DataFrame, h: Holding) -> dict[str, Any]:
    """What a holding was bought on, from the cards of that evening. None for
    what they do not say: older versions wrote less, and a call can fail."""
    evening = previous_session(h.entry_session)
    mine = cards[
        (cards["session"] == evening) & (cards["ticker"] == h.ticker) & (cards["status"] == "ok")
    ]
    told = dict(zip(mine["agent"], map(json.loads, mine["payload"]), strict=True))
    manager, news = told.get("portfolio", {}), told.get("catalyst", {})
    return {
        "bought_on": evening.isoformat(),
        **{f"bought_{k}": manager.get(k) for k in ("route", "steps", "reason")},
        **{f"bought_{k}": news.get(k) for k in ("cause", "short_thesis")},
    }


def _answers(
    cards: pd.DataFrame, state: BookState, session: date, carried_out: Container[tuple[date, str]]
) -> dict[str, Answered]:
    """The facts the manager was shown and answered, by holding, those of an
    earlier try tonight included. An answer that a crash kept from being
    carried out is asked for again."""
    out: dict[str, Answered] = {}
    mine = cards[(cards["agent"] == "portfolio") & (cards["session"] <= session)]
    for r in mine.sort_values("session").to_dict("records"):
        t, day, holding = r["ticker"], r["session"], state.holdings.get(r["ticker"])
        shown = json.loads(r["payload"]).get("shown")
        # Before the purchase it was another position.
        if not shown or holding is None or day < holding.entry_session:
            continue
        if (day, t) not in carried_out:
            continue
        a = out.get(t, Answered())
        if "offering_filed" in shown["open_reasons"]:
            a = replace(a, offering=date.fromisoformat(shown["offering_priced_on"]))
        if "shorts_covered" in shown["open_reasons"]:
            a = replace(a, settlement=date.fromisoformat(shown["short_shares_as_of"]))
        if "blow_off" in shown["open_reasons"]:
            a = replace(a, blow_off=day)
        out[t] = a
    return out


def holding_sheets(
    ctx: RunContext, cfg: TeamCfg, store: TeamStore, filings: Filings
) -> dict[str, dict[str, Any]]:
    assert ctx.state is not None
    if not ctx.state.holdings:
        return {}
    history = store.radar()
    si = tonight_si(store.cache, ctx.session, cfg)
    newest = si[si["settlement"] == si["settlement"].max()] if not si.empty else si
    percent = dict(zip(newest["ticker"], newest["si_pct"], strict=True))
    now = usable_settlement(stored_settlements(store.cache), ctx.session, cfg.short_interest)
    cards = store.cards()
    # The record of an evening is written last, a sale just before it.
    decided = {(day, t) for day in store.evening_rules()[0] for t in ctx.state.holdings}
    sold = {(o.session, o.ticker) for o in ctx.stored if o.action != "buy"}
    answers = _answers(cards, ctx.state, ctx.session, decided | sold)
    out: dict[str, dict[str, Any]] = {}
    for t, h in ctx.state.holdings.items():
        row, bars = _entry_row(history, t, h.entry_session), ctx.bars.get(t)
        short = None
        if row is not None and now is not None and pd.notna(row["si_age_days"]):
            then = row["session"] - timedelta(days=int(row["si_age_days"]))
            short = _short_position(store, t, bars, then, now)
        out[t] = holding_sheet(
            h,
            filings(t),
            bars,
            ctx.session,
            rules=cfg.sales,
            si_pct_now=round(float(percent[t]), 4) if t in percent else None,
            short=short,
            answered=answers.get(t, Answered()),
        ) | _purchase(cards, h)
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
