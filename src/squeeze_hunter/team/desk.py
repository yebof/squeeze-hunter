"""Every number the agents may ask for tonight, computed before any of them is
called (spec 2026-12-22 reasoning §5). A figure nobody has is None."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.errors import DATA_FETCH_ERRORS
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.team.collect import splits_from_bars
from squeeze_hunter.team.exits import traded
from squeeze_hunter.team.features import later_splits
from squeeze_hunter.team.library import read_library
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.sources.bars import read_bars
from squeeze_hunter.team.sources.borrow import DOMAIN as BORROW
from squeeze_hunter.team.sources.heat import DOMAIN as HEAT
from squeeze_hunter.team.sources.money import UNKNOWN, company_money
from squeeze_hunter.team.sources.sec import FilingSource
from squeeze_hunter.team.start import StartModel, chance_by_luck, similar_cases

log = get_logger("team.desk")

_SHORT_WINDOW = 60  # sessions over which the shorts are taken to have sold
_FEE_DAYS = 5
_TALK_DAYS = 10
_MIN_PEERS = 3


@dataclass
class Desk:
    """tool name -> ticker -> result. `bars` serves questions about one day."""

    results: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    bars: dict[str, pd.DataFrame] = field(default_factory=dict)
    session: date = date.min

    def get(self, tool: str, ticker: str) -> dict[str, Any]:
        return self.results.get(tool, {}).get(ticker, dict(UNKNOWN))


# --------------------------------------------------------------- calculations
def start_result(
    facts: Mapping[str, Any], model: StartModel, library: pd.DataFrame, session: date, cfg: TeamCfg
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(start_probability, similar_breakouts)."""
    luck = chance_by_luck(
        facts.get("daily_volatility_60"), sessions=cfg.score.horizon, stop=cfg.exits.stop
    )
    start = {
        "start_probability": model.probability(facts),
        "chance_by_luck": luck,
        "all_breakouts": round(model.base, 3),
        "past_cases": model.cases,
    }
    return start, similar_cases(library, facts, session) or dict(UNKNOWN)


def short_pressure(
    cache: ParquetCache, ticker: str, bars: pd.DataFrame, settlement: date, session: date
) -> dict[str, Any]:
    """Where the short sellers stand. Their selling price is not known; the
    average price of the sixty sessions before the report stands for it."""
    keys = [k for k in cache.list_partitions("short_interest") if k <= settlement.isoformat()]
    now, before = (_short_row(cache, k, ticker) for k in (keys[-1:], keys[-2:-1]))
    b = bars[bars["session"] <= session]
    sold = b[b["session"] <= settlement].tail(_SHORT_WINDOW)
    since = b[b["session"] > settlement]
    out: dict[str, Any] = {
        "short_shares_change": None,
        "shorts_loss_now": None,
        "volume_since_report_vs_short": None,
    }
    if now is None or sold.empty:
        return out
    # Bars are in today's shares, the reports in those of their own day.
    unit = float(later_splits(bars)[sold.index[-1]])
    shares = float(now["si_shares"]) * unit
    volume = float(sold["volume"].sum())
    if volume > 0:
        price = float((sold["close"] * sold["volume"]).sum()) / volume
        out["shorts_loss_now"] = round(float(b["close"].iloc[-1]) / price - 1, 3)
    if shares > 0:
        out["volume_since_report_vs_short"] = round(float(since["volume"].sum()) / shares, 1)
    if before is not None and float(before["si_shares"]) > 0:
        first, last = date.fromisoformat(keys[-2]), settlement
        split = 1.0
        for day, ratio in splits_from_bars(cache, [ticker]).get(ticker, []):
            split *= ratio if first < day <= last else 1.0
        change = float(now["si_shares"]) / (float(before["si_shares"]) * split) - 1
        out["short_shares_change"] = round(change, 3)
    return out


def _short_row(cache: ParquetCache, keys: list[str], ticker: str) -> pd.Series | None:
    if not keys:
        return None
    df = cache.read_partition("short_interest", keys[0])
    rows = df[df["ticker"] == ticker]
    return None if rows.empty else rows.iloc[0]


def fee_history(cache: ParquetCache, ticker: str, session: date) -> dict[str, Any]:
    """The borrow fee tonight and on the oldest of the last five stored days."""
    keys = [k for k in cache.list_partitions(BORROW) if k <= session.isoformat()][-_FEE_DAYS:]
    seen: list[tuple[str, float, float]] = []
    for k in keys:
        df = cache.read_partition(BORROW, k)
        rows = df[df["ticker"] == ticker]
        if not rows.empty:
            seen.append((k, float(rows["fee_pct"].iloc[0]), float(rows["available"].iloc[0])))
    if not seen or seen[-1][0] != session.isoformat() or pd.isna(seen[-1][1]):
        return {"borrow_fee_pct": None, "shares_to_borrow": None, "fee_change": None}
    _, fee, left = seen[-1]
    change = None if len(seen) < 2 or pd.isna(seen[0][1]) else round(fee - seen[0][1], 2)
    return {
        "borrow_fee_pct": round(fee, 2),
        "shares_to_borrow": None if pd.isna(left) else int(left),
        "fee_change": change,
    }


def share_growth(
    cache: ParquetCache, cik: int, session: date, splits: list[tuple[date, float]]
) -> float | None:
    """Growth of the share count over about a year, splits taken out."""
    keys = cache.list_partitions("shares")[-7:]
    parts = [cache.read_partition("shares", k) for k in keys]
    rows = pd.concat([p[p["cik"] == cik] for p in parts]) if parts else pd.DataFrame()
    if rows.empty:
        return None
    rows = rows[rows["end"] <= session].sort_values("end")
    now = rows.iloc[-1] if len(rows) else None
    if now is None:
        return None
    old = rows[
        (rows["end"] >= now["end"] - timedelta(days=430))
        & (rows["end"] <= now["end"] - timedelta(days=300))
    ]
    if old.empty:
        return None
    then, factor = old.iloc[-1], 1.0
    if not then["shares"] > 0:  # filed before it had public shares
        return None
    for day, ratio in splits:
        factor *= ratio if then["end"] < day <= now["end"] else 1.0
    return round(float(now["shares"]) / (float(then["shares"]) * factor) - 1, 3)


def industry_move(
    cache: ParquetCache, radar: pd.DataFrame, ticker: str, own: float | None, session: date
) -> dict[str, Any]:
    """The last five sessions of other heavily shorted stocks of the industry."""
    me = radar[radar["ticker"] == ticker]
    code = int(me["sic"].iloc[0]) // 100 if not me.empty else 0
    if code == 0:
        return dict(UNKNOWN)
    peers = radar[(radar["sic"] // 100 == code) & (radar["ticker"] != ticker)]["ticker"]
    moves = []
    for t in peers:
        b = traded(read_bars(cache, str(t)))
        b = b[b["session"] <= session].tail(6)
        # One that was halted meanwhile tells of older days.
        if len(b) == 6 and sessions_between(b["session"].iloc[0], session) == 5:
            c = b["close"].astype(float)
            moves.append(float(c.iloc[-1] / c.iloc[0] - 1))
    if len(moves) < _MIN_PEERS:
        return dict(UNKNOWN)
    return {
        "known": True,
        "similar_companies": len(moves),
        "their_median_return_5": round(float(pd.Series(moves).median()), 3),
        "own_return_5": own,
    }


def discussion_history(cache: ParquetCache, ticker: str, session: date) -> dict[str, Any]:
    keys = [k for k in cache.list_partitions(HEAT) if k <= session.isoformat()][-_TALK_DAYS:]
    days = {}
    for k in keys:
        df = cache.read_partition(HEAT, k)
        rows = df[df["ticker"] == ticker]
        days[k] = 0 if rows.empty else int(rows["mentions"].iloc[0])
    return {"known": bool(days), "mentions_by_day": days}


def price_on(bars: pd.DataFrame, day: date, session: date) -> dict[str, Any]:
    """The session of `day`, or the next one that traded, if it was over by tonight."""
    b = traded(bars[bars["session"] <= session]).reset_index(drop=True)
    hits = b.index[b["session"] >= day]
    if not len(hits) or hits[0] < 20:
        return dict(UNKNOWN)
    i = int(hits[0])
    usual = float(b["volume"].iloc[i - 20 : i].mean())
    return {
        "known": True,
        "session": b["session"].iloc[i].isoformat(),
        "return": round(float(b["close"].iloc[i] / b["close"].iloc[i - 1] - 1), 3),
        "volume_ratio": round(float(b["volume"].iloc[i]) / usual, 2),
    }


# --------------------------------------------------------------------- desk
async def money_results(
    source: FilingSource, companies: Mapping[str, tuple[int, int]], session: date
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """({ticker: figures}, tickers the SEC did not answer for). `companies`
    holds (cik, industry code)."""
    out: dict[str, dict[str, Any]] = {}
    failed: list[str] = []
    for ticker, (cik, sic) in companies.items():
        try:
            out[ticker] = company_money(await source.company_facts(cik), sic, session)
        except DATA_FETCH_ERRORS as e:
            log.warning("team_company_money_failed", ticker=ticker, err=type(e).__name__)
            failed.append(ticker)
            out[ticker] = dict(UNKNOWN)
    return out, failed


def build_desk(
    cache: ParquetCache,
    cfg: TeamCfg,
    model: StartModel,
    radar: pd.DataFrame,
    names: list[str],
    facts: Mapping[str, Mapping[str, Any]],
    money: Mapping[str, dict[str, Any]],
    offerings: Mapping[str, int | None],
    session: date,
    *,
    held: Iterable[str] = (),
) -> Desk:
    desk = Desk(session=session)
    library = read_library(cache)
    rows = radar[radar["ticker"].isin(names)] if not radar.empty else radar

    def put(tool: str, ticker: str, result: dict[str, Any]) -> None:
        desk.results.setdefault(tool, {})[ticker] = result

    for _, r in rows.iterrows():
        t = str(r["ticker"])
        bars = desk.bars[t] = read_bars(cache, t)
        si = round(float(r["si_pct"]), 4)
        known = {**facts[t], "si_pct": si, "as_traded_close": float(r["as_traded_close"])}
        start, alike = start_result(known, model, library, session, cfg)
        put("start_probability", t, start)
        put("similar_breakouts", t, alike)
        settlement = session - timedelta(days=int(r["si_age_days"]))
        change = r["si_change"]
        put(
            "short_pressure",
            t,
            {
                "si_pct": si,
                "si_change": None if pd.isna(change) else round(float(change), 4),
                "report_age_days": int(r["si_age_days"]),
                "share_count": "quarterly average" if r["average_shares"] else "cover page",
                **short_pressure(cache, t, bars, settlement, session),
                **fee_history(cache, t, session),
            },
        )
        splits = splits_from_bars(cache, [t]).get(t, [])
        put(
            "cash_and_dilution",
            t,
            {
                **money.get(t, UNKNOWN),
                "share_growth_1y": share_growth(cache, int(r["cik"]), session, splits),
                "offerings_90d": offerings.get(t),
            },
        )
        own = facts[t].get("return_5")
        put("industry_move", t, industry_move(cache, radar, t, own, session))
    for t in [*names, *held]:  # a holding up for a decision is talked about too
        put("discussion_history", t, discussion_history(cache, t, session))
        desk.bars.setdefault(t, read_bars(cache, t))
    return desk
