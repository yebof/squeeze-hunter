"""Brings tonight's data to disk and builds the radar (spec 2026-12-22 §5).

Each source may fail alone: the failure is reported and the evening goes on
with what is on disk. Only the short-interest pool decides whose bars are
fetched, so a run stays small."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Iterable, Set
from dataclasses import dataclass, field
from datetime import date

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.team.book import DELISTED_PAYOUT, Delisting
from squeeze_hunter.team.exits import traded
from squeeze_hunter.team.features import features
from squeeze_hunter.team.ownership import is_common_stock, si_table, without_namesakes
from squeeze_hunter.team.radar import pool_on, rank
from squeeze_hunter.team.sources.bars import BarSource, read_bars, refresh_bars
from squeeze_hunter.team.sources.borrow import BorrowSource, store_borrow
from squeeze_hunter.team.sources.finra import (
    SettlementSource,
    refresh_short_interest,
    stored_settlements,
    usable_settlement,
)
from squeeze_hunter.team.sources.heat import HeatSource, store_heat
from squeeze_hunter.team.sources.sec import (
    FilingSource,
    companies_due,
    delisted_on,
    last_offering,
    refresh_average_shares,
    refresh_companies,
    refresh_filings,
    refresh_shares,
    renamed,
    taken_over,
)
from squeeze_hunter.trading_calendar import next_session

log = get_logger("team.collect")

NAMESPACE = "team"
_RENAMED_AFTER = 20  # sessions without a bar before a renamed stock is closed
_TICKER = r"[A-Z]{1,5}"
_AVERAGE_MAX_AGE_DAYS = 230  # a quarter's average must last until the next report
_AVERAGE_MAX_STEP = 1.5  # between two reported quarters
_AVERAGE_MAX_PAUSE_DAYS = 200  # between them: few companies report a fourth quarter


@dataclass
class Sources:
    finra: SettlementSource
    sec: FilingSource
    bars: BarSource
    heat: HeatSource
    borrow: BorrowSource


@dataclass
class CollectReport:
    settlement: date | None = None
    pool_size: int = 0
    missing_bars: list[str] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    pool_missing: int = 0  # names of tonight's pool among `missing_bars`
    average_shares: int = 0  # names of the pool that rest on a quarterly average
    filings_read: list[str] = field(default_factory=list)  # tonight; older tables prove nothing


# -------------------------------------------------------------------- tables
def splits_from_bars(
    cache: ParquetCache, tickers: Iterable[str]
) -> dict[str, list[tuple[date, float]]]:
    out: dict[str, list[tuple[date, float]]] = {}
    for t in tickers:
        b = read_bars(cache, t)
        hit = b[b["split"] > 0]
        if not hit.empty:
            out[t] = list(zip(hit["session"], hit["split"].astype(float), strict=True))
    return out


def short_interest_table(
    cache: ParquetCache,
    settlements: Iterable[date],
    *,
    min_pct: float = 0.0,
    averages: bool = False,
) -> pd.DataFrame:
    """`si_table` over stored data for common stocks. Splits come from bars
    already on disk: a name in the pool is exact from its second look on. A
    reverse split of a name we never fetched can hide it until its next share
    count.

    With `averages`, names without a share count of their own use the average
    of the last reported quarter and are marked in `average_shares`. The study
    leaves this off: that table has no history on disk."""
    parts = [cache.read_partition("short_interest", d.isoformat()) for d in settlements]
    parts = [p for p in parts if not p.empty]
    shares = [cache.read_partition("shares", k) for k in cache.list_partitions("shares")]
    if not parts or not shares:
        return si_table(pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), {}).assign(
            average_shares=pd.Series(dtype=bool)
        )
    si = pd.concat(parts, ignore_index=True)
    si = si[si["ticker"].str.fullmatch(_TICKER)]
    companies = cache.read_partition("companies", "all")
    if companies.empty:
        companies = pd.DataFrame(columns=["cik", "ticker", "name", "sic"])
    have_bars = set(cache.list_partitions("bars")) & set(si["ticker"])
    splits = splits_from_bars(cache, sorted(have_bars))
    table = si_table(si, pd.concat(shares, ignore_index=True), companies, splits).assign(
        average_shares=False
    )
    if averages:
        table = _with_averages(cache, table, si, companies, splits)
    table = table.drop(columns="by_name")
    names = si.drop_duplicates(["ticker", "settlement"]).set_index(["ticker", "settlement"])["name"]
    common = [
        is_common_stock(str(names[(t, d)]), int(s))
        for t, d, s in zip(table["ticker"], table["settlement"], table["sic"], strict=True)
    ]
    return table[pd.Series(common, index=table.index, dtype=bool) & (table["si_pct"] >= min_pct)]


def _steady(averages: pd.DataFrame) -> pd.DataFrame:
    """Averages that agree with the quarter reported before; the others lose
    their number but keep their place, or an older, smaller one would be used
    for a company that has issued many shares since. The first average after a
    listing covers weeks without shares and showed 92% short interest where 4%
    was true; a jump can also be a split counted in one of the two."""
    df = averages.sort_values(["cik", "end"]).drop_duplicates(["cik", "end"], keep="last")
    before = df.groupby("cik")[["end", "shares"]].shift(1)
    step = df["shares"] / before["shares"]
    pause = pd.to_datetime(df["end"]) - pd.to_datetime(before["end"])
    fits = step.between(1 / _AVERAGE_MAX_STEP, _AVERAGE_MAX_STEP) & (
        pause <= pd.Timedelta(days=_AVERAGE_MAX_PAUSE_DAYS)
    )
    # A company without any such quarter must not make a name ambiguous either.
    return df.assign(shares=df["shares"].where(fits))[fits.groupby(df["cik"]).transform("any")]


def _with_averages(
    cache: ParquetCache,
    table: pd.DataFrame,
    si: pd.DataFrame,
    companies: pd.DataFrame,
    splits: dict[str, list[tuple[date, float]]],
) -> pd.DataFrame:
    parts = [
        cache.read_partition("shares_average", k) for k in cache.list_partitions("shares_average")
    ]
    # By settlement: a count may be young enough for one and too old for the next.
    known = pd.MultiIndex.from_frame(table[["ticker", "settlement"]])
    rest = si[~pd.MultiIndex.from_frame(si[["ticker", "settlement"]]).isin(known)]
    if not parts or rest.empty:
        return table
    # A split after the quarter may or may not be in the reported average.
    more = si_table(
        rest,
        _steady(pd.concat(parts, ignore_index=True)),
        companies,
        splits,
        share_lag_days=0,  # live use only: what is on disk was public
        max_age_days=_AVERAGE_MAX_AGE_DAYS,
        across_splits=False,
    ).assign(average_shares=True)
    if more.empty:
        return table
    both = more if table.empty else pd.concat([table, more], ignore_index=True)
    both = without_namesakes(both, companies)
    return both.sort_values(["settlement", "ticker"], ignore_index=True)


def tonight_si(cache: ParquetCache, session: date, cfg: TeamCfg) -> pd.DataFrame:
    """The usable settlement and the one before it (for the change)."""
    stored = stored_settlements(cache)
    now = usable_settlement(stored, session, cfg.short_interest)
    if now is None:
        return short_interest_table(cache, [])
    return short_interest_table(cache, [d for d in stored if d <= now][-2:], averages=True)


# ------------------------------------------------------------------- evening
async def collect(
    cache: ParquetCache,
    sources: Sources,
    cfg: TeamCfg,
    session: date,
    *,
    also: Set[str],
    held: Set[str] = frozenset(),
    live: bool = True,
) -> CollectReport:
    """`also`: names still being scored; they get bars. `held` names get bars
    and filings. Discussion counts and borrow fees exist for the present only:
    with `live` off, for an older session, they are not asked for."""
    report = CollectReport()

    async def attempt[T](name: str, job: Callable[[], Awaitable[T]], default: T) -> T:
        try:
            return await job()
        except DATA_FETCH_ERRORS as e:
            log.warning("team_source_failed", source=name, err=repr(e))
            report.failures[name] = type(e).__name__
            return default

    await attempt(
        "short_interest",
        lambda: refresh_short_interest(
            cache, sources.finra, session, cfg.short_interest, first=_recent(session)
        ),
        [],
    )
    await attempt("shares", lambda: refresh_shares(cache, sources.sec, session), [])
    await attempt("average_shares", lambda: refresh_average_shares(cache, sources.sec, session), [])
    await attempt("companies", lambda: refresh_companies(cache, sources.sec, session), 0)
    if due := companies_due(cache, session):
        report.failures["companies"] = f"还有 {len(due)} 家没查到或该更新了"

    si = tonight_si(cache, session, cfg)
    now = si[si["settlement"] == si["settlement"].max()] if not si.empty else si
    pool = now[now["si_pct"] >= cfg.pool.min_si_pct]
    if not pool.empty:
        report.settlement = pool["settlement"].iloc[0]
    report.pool_size = len(pool)
    report.average_shares = int(pool["average_shares"].sum())

    names = [*sorted(held), *pool["ticker"], *sorted(also)]  # the important ones first
    bars = await refresh_bars(cache, sources.bars, names, session)
    report.missing_bars = bars.missing
    report.pool_missing = len(set(bars.missing) & set(pool["ticker"]))

    # Computed again, as the radar will be: tonight's bars can show a split that
    # makes a breakout, and its offerings must be known.
    si = tonight_si(cache, session, cfg)
    silent = {t for t in also if session not in set(traded(read_bars(cache, t))["session"])}
    ciks = _filing_names(cache, si, session, cfg, held | silent)
    failed = await refresh_filings(cache, sources.sec, ciks)
    report.filings_read = sorted(ciks.keys() - set(failed))
    if failed:
        report.failures["filings"] = ", ".join(failed)

    async def heat() -> None:
        store_heat(cache, session, await sources.heat.fetch())

    async def borrow() -> None:
        store_borrow(cache, session, await sources.borrow.fetch())

    if live:
        await attempt("heat", heat, None)
        await attempt("borrow", borrow, None)

    return report


def _recent(session: date) -> date:
    """Nightly runs look back far enough to fill a gap; `backfill` does the rest."""
    return date(session.year - 1, session.month, 1)


def _filing_names(
    cache: ParquetCache, si: pd.DataFrame, session: date, cfg: TeamCfg, extra: Set[str]
) -> dict[str, int]:
    """Filings are read for breakouts, held names and names that lost their bars."""
    pool = pool_on(session, si, _features(cache, set(si["ticker"]), cfg), cfg)
    wanted = {
        str(t): int(c)
        for t, c in zip(pool["ticker"], pool["cik"], strict=True)
        if pd.notna(pool.loc[pool["ticker"] == t, "breakout_session"].iloc[0])
    }
    companies = cache.read_partition("companies", "all")
    known = {} if companies.empty else dict(zip(companies["ticker"], companies["cik"], strict=True))
    known |= dict(zip(si["ticker"], si["cik"], strict=True))
    for t in extra:
        if t in known:
            wanted[t] = int(known[t])
    return wanted


def find_delisted(
    cache: ParquetCache, tickers: Iterable[str], session: date
) -> dict[str, Delisting]:
    """Names that can no longer be traded under their ticker. Days without trading
    alone prove nothing: a Form 25 must say so, or FINRA's lists must have
    dropped the name. A company the SEC lists under another ticker is closed at
    its last price once that has lasted a while."""
    stored = stored_settlements(cache)
    lists: dict[date, set[str]] = {}
    out: dict[str, Delisting] = {}
    for t in tickers:
        b = traded(read_bars(cache, t))
        if b.empty or b["session"].iloc[-1] >= session:
            continue
        last = b["session"].iloc[-1]
        after_last = next_session(last)
        filings = cache.read_partition("filings", t)
        gone = delisted_on(filings)
        if gone is not None:
            payout = 1.0 if taken_over(filings, gone) else DELISTED_PAYOUT
            out[t] = Delisting(max(gone, after_last), payout)
            continue
        dropped = None  # the first of the newest lists that all leave it out
        for d in reversed([d for d in stored if d > last]):
            if d not in lists:
                table = cache.read_partition("short_interest", d.isoformat())
                lists[d] = set(table["ticker"])
            if t in lists[d]:
                break
            dropped = d
        if dropped is None:
            continue
        if not renamed(filings, t, last):
            out[t] = Delisting(max(dropped, after_last))
            continue
        # A fixed day: the books are replayed every night.
        day = last
        for _ in range(_RENAMED_AFTER):
            day = next_session(day)
        if day <= session:
            out[t] = Delisting(day, payout=1.0)
    return out


def _features(cache: ParquetCache, tickers: set[str], cfg: TeamCfg) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for t in sorted(tickers & set(cache.list_partitions("bars"))):
        b = read_bars(cache, t)
        if not b.empty:
            out[t] = features(b, cfg.breakout)
    return out


def build_radar(
    cache: ParquetCache, cfg: TeamCfg, session: date, held: set[str], *, store: bool = True
) -> pd.DataFrame:
    """Tonight's pool. With `store` it replaces the session's `team_radar` whole,
    also when it is empty."""
    si = tonight_si(cache, session, cfg)
    pool = pool_on(session, si, _features(cache, set(si["ticker"]), cfg), cfg)
    radar = rank(pool, held)
    offerings = [
        last_offering(cache.read_partition("filings", str(t)), session) for t in radar["ticker"]
    ]
    radar = radar.assign(session=session, last_offering=pd.Series(offerings, dtype=object))
    if store:
        cache.write_partition("team_radar", f"{NAMESPACE}__{session.isoformat()}", radar)
    return radar
