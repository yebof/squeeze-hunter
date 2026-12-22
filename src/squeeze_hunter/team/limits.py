"""The hard conditions of a buy (spec 2026-12-22 §5.4). Agents choose among
names that pass; nothing an agent says changes a result here."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import BookState, Order
from squeeze_hunter.trading_calendar import nyse_holidays_dt64

BLOCK_CODES = (
    "no_breakout",
    "short_interest_low",
    "short_interest_stale",
    "offering_filed",
    "not_traded",
    "already_held",
    "book_full",
    "industry_full",
    "paused",
    "daily_limit",
    "not_on_radar",
    # Added by the portfolio step.
    "no_technical_card",
    "no_fuel_sheet",
    "no_counter_argument",
)


@dataclass(frozen=True)
class LimitContext:
    session: date
    state: BookState
    sic_of: Mapping[str, int]  # industry code of held names
    last_offering: Mapping[str, date]
    cfg: TeamCfg
    vetoed: frozenset[str] = frozenset()  # by the owner


def sessions_between(earlier: date, later: date) -> int:
    """NYSE sessions from `earlier` to `later`; 0 for the same session."""
    return int(np.busday_count(earlier, later, holidays=nyse_holidays_dt64()))


def _industry(sic: int) -> int | None:
    return sic // 100 if sic > 0 else None


def stock_blocks(row: pd.Series, ctx: LimitContext) -> list[str]:
    """What speaks against the stock itself, whatever the book looks like."""
    cfg = ctx.cfg
    out: list[str] = []
    if pd.isna(row["breakout_session"]):
        out.append("no_breakout")
    # Written so that a missing number blocks.
    if not row["si_pct"] >= cfg.breakout.min_si_pct:
        out.append("short_interest_low")
    if not row["si_age_days"] <= cfg.short_interest.max_age_days:
        out.append("short_interest_stale")
    offering = ctx.last_offering.get(str(row["ticker"]))
    if (
        offering is not None
        and sessions_between(offering, ctx.session) < cfg.offering_block_sessions
    ):
        out.append("offering_filed")
    if not row["volume"] > 0:
        out.append("not_traded")
    if row["ticker"] in ctx.state.holdings:
        out.append("already_held")
    return out


def blocks(row: pd.Series, ctx: LimitContext, *, also: Sequence[int] = ()) -> list[str]:
    """Why this radar row may not be bought; [] when it may. `also` holds the
    industry codes of buys already chosen today."""
    cfg, held = ctx.cfg, ctx.state.holdings
    out = stock_blocks(row, ctx)
    if row["ticker"] not in held:
        if len(held) + len(also) >= cfg.book.max_positions:
            out.append("book_full")
        mine = _industry(int(row["sic"]))
        codes = [_industry(ctx.sic_of.get(t, 0)) for t in held] + [_industry(s) for s in also]
        if mine is not None and codes.count(mine) >= cfg.book.max_per_industry:
            out.append("industry_full")
    if ctx.state.is_paused(ctx.session):
        out.append("paused")
    return out


def candidates(radar: pd.DataFrame, ctx: LimitContext) -> list[str]:
    """The names the agents judge tonight, in radar order. A full book or a
    pause removes nobody: every judged breakout is evidence about the agents."""
    fit = [str(r["ticker"]) for _, r in radar.iterrows() if not stock_blocks(r, ctx)]
    return fit[: ctx.cfg.radar.candidates]


def free_places(ctx: LimitContext) -> int:
    """How many names can be bought tonight."""
    if ctx.state.is_paused(ctx.session):
        return 0
    room = ctx.cfg.book.max_positions - len(ctx.state.holdings)
    return max(0, min(room, ctx.cfg.book.max_new_per_day))


def choose(
    wanted: Sequence[str], radar: pd.DataFrame, ctx: LimitContext, *, reason: str = "breakout"
) -> tuple[list[Order], dict[str, list[str]]]:
    """Orders for the wanted names that pass, in the order given, and why the
    others do not. A vetoed name gets its order too, so that the veto can be
    scored, but the order never fills and takes no place."""
    rows = {str(r["ticker"]): r for _, r in radar.iterrows()}
    orders: list[Order] = []
    chosen_codes: list[int] = []
    blocked: dict[str, list[str]] = {}
    for ticker in dict.fromkeys(wanted):
        if ticker not in rows:
            blocked[ticker] = ["not_on_radar"]
            continue
        why = blocks(rows[ticker], ctx, also=chosen_codes)
        dead = ticker in ctx.vetoed
        if not why and not dead and len(chosen_codes) >= ctx.cfg.book.max_new_per_day:
            why = ["daily_limit"]
        if why:
            blocked[ticker] = why
            continue
        orders.append(Order(ctx.session, ticker, "buy", reason))
        if not dead:
            chosen_codes.append(int(rows[ticker]["sic"]))
    return orders, blocked
