"""Weekly snapshots of the past short-interest pool, each name with what
became of it. The factor manager's tests rest on this table."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, date, datetime

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.collect import find_delisted, short_interest_table
from squeeze_hunter.team.features import features
from squeeze_hunter.team.radar import pool_on
from squeeze_hunter.team.score import evaluate
from squeeze_hunter.team.sources.bars import read_bars
from squeeze_hunter.team.sources.finra import stored_settlements
from squeeze_hunter.trading_calendar import trading_sessions

DOMAIN = "pool_history"
FIRST = date(2018, 3, 30)
_PATIENCE_DAYS = 250  # calendar days: a window of about 180 and two months more
_KEEP = [
    "session",
    "ticker",
    "si_shares",
    "si_change",
    "days_to_cover",
    "volume_ratio",
    "near_high",
    "momentum_20",
    "doubled",
]


def week_ends(first: date, last: date) -> list[date]:
    """The last session of every calendar week in [first, last]."""
    lo = datetime(first.year, first.month, first.day, tzinfo=UTC)
    hi = datetime(last.year, last.month, last.day, tzinfo=UTC)
    by_week = {d.isocalendar()[:2]: d for d in (t.date() for t in trading_sessions(lo, hi))}
    return list(by_week.values())


def read_pool_history(cache: ParquetCache) -> pd.DataFrame:
    df = cache.read_partition(DOMAIN, "all")
    return df if not df.empty else pd.DataFrame(columns=_KEEP)


def extend_pool_history(
    cache: ParquetCache,
    cfg: TeamCfg,
    first: date,
    through: date,
    *,
    say: Callable[[str], None] = lambda _: None,
) -> pd.DataFrame:
    """Add the weeks that are missing and whose 126 sessions are over."""
    old = read_pool_history(cache)
    done = set(old["session"])
    lo = datetime(first.year, first.month, first.day, tzinfo=UTC)
    hi = datetime(through.year, through.month, through.day, tzinfo=UTC)
    days = [t.date() for t in trading_sessions(lo, hi)]
    if len(days) <= cfg.score.horizon:
        return old
    # A window starts the day after its session and lasts `horizon` sessions.
    newest = days[-cfg.score.horizon - 1]
    todo = [d for d in week_ends(first, newest) if d not in done and d <= newest]
    if not todo:
        return old
    si = short_interest_table(cache, stored_settlements(cache))
    names = set(si.loc[si["si_pct"] >= cfg.pool.min_si_pct, "ticker"])
    bars = {t: read_bars(cache, t) for t in sorted(names & set(cache.list_partitions("bars")))}
    feats = {t: features(b, cfg.breakout) for t, b in bars.items() if not b.empty}
    delisted = find_delisted(cache, list(bars), through)
    parts: list[pd.DataFrame] = [] if old.empty else [old]
    for i, day in enumerate(todo):
        pool = pool_on(day, si, feats, cfg)
        if pool.empty:
            continue
        outcome = [
            evaluate(str(t), day, "other", bars[str(t)], delisted.get(str(t)), cfg, through)
            for t in pool["ticker"]
        ]
        # Bars that stop early may still be completed; after a while they will
        # not, and the name is left out instead of counted as a failure.
        young = (through - day).days <= _PATIENCE_DAYS
        if young and any(e.status == "running" for e in outcome):
            continue
        pool = pool.assign(
            session=day,
            doubled=[e.doubled for e in outcome],
            entered=[e.status == "counted" for e in outcome],
        )
        parts.append(pool.loc[pool["entered"], _KEEP])
        if i % 50 == 0:
            say(f"pool history: {i}/{len(todo)} weeks")
    out = pd.concat(parts, ignore_index=True) if parts else old
    cache.write_partition(DOMAIN, "all", out)
    return out
