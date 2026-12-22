"""History since 2018 for the study, the factor manager and the model
comparison. Every step continues where an earlier run stopped."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.collect import Sources, short_interest_table
from squeeze_hunter.team.sources.bars import BarReport, read_bars, refresh_bars
from squeeze_hunter.team.sources.finra import refresh_short_interest, stored_settlements
from squeeze_hunter.team.sources.sec import refresh_companies, refresh_shares

_ALL = 1_000_000
_CHUNK = 100
_ROUNDS = 3


async def backfill(
    cache: ParquetCache,
    sources: Sources,
    cfg: TeamCfg,
    through: date,
    *,
    first: date = date(2018, 1, 1),
    say: Callable[[str], None],
) -> BarReport:
    new = await refresh_short_interest(
        cache, sources.finra, through, cfg.short_interest, first=first
    )
    say(f"short interest: {len(new)} new settlements, {len(stored_settlements(cache))} stored")
    quarters = await refresh_shares(cache, sources.sec, through)
    say(f"share counts: {len(quarters)} quarters refreshed")
    asked = await refresh_companies(cache, sources.sec, through, max_requests=_ALL)
    say(f"companies: {asked} looked up")
    total = BarReport()
    done: set[str] = set()
    for _ in range(_ROUNDS):  # a split learned from new bars can bring new names
        table = short_interest_table(cache, stored_settlements(cache), min_pct=cfg.pool.min_si_pct)
        names = sorted(set(table["ticker"]) - done)
        if not names:
            break
        done |= set(names)
        await _bars(cache, sources, names, through, total, say)
    return total


async def _bars(
    cache: ParquetCache,
    sources: Sources,
    names: list[str],
    through: date,
    total: BarReport,
    say: Callable[[str], None],
) -> None:
    say(f"bars: {len(names)} names were in the pool at some time")
    for i in range(0, len(names), _CHUNK):
        r = await refresh_bars(cache, sources.bars, names[i : i + _CHUNK], through)
        total.updated += r.updated
        total.missing += r.missing
        total.refetched += r.refetched
        say(f"bars: {min(i + _CHUNK, len(names))}/{len(names)}, {len(total.missing)} missing")


def study_inputs(cache: ParquetCache) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """(bars by ticker, short interest of every stored settlement)."""
    si = short_interest_table(cache, stored_settlements(cache))
    names = sorted(set(si["ticker"]) & set(cache.list_partitions("bars")))
    return {t: read_bars(cache, t) for t in names}, si
