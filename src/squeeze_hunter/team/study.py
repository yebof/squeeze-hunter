"""How often do heavily shorted breakouts double? (spec 2026-12-22 §2)

Runs the live breakout rule and exits over history. `COMPAT` repeats the
settings of the 2026-12-22 study, `PRODUCTION` uses the rules as they run
today. The factor manager's tests and the model comparison start here too."""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from squeeze_hunter.config import TeamCfg, TeamExitCfg
from squeeze_hunter.team.exits import net_return, run_exit
from squeeze_hunter.team.features import features
from squeeze_hunter.team.radar import fits_company
from squeeze_hunter.team.sources.finra import published_on

CASE_COLUMNS = ["ticker", "session", "si_pct", "days_to_cover", "multiple", "wide", "old"]


@dataclass(frozen=True)
class Mode:
    calendar_lag_days: int | None  # None: FINRA's business-day publication lag
    check_company: bool  # drop tickers whose FINRA volume does not fit the bars


COMPAT = Mode(calendar_lag_days=14, check_company=False)
PRODUCTION = Mode(calendar_lag_days=None, check_company=True)


@dataclass(frozen=True)
class StudyResult:
    cases: pd.DataFrame
    n: int
    x2: float
    x3: float
    x5: float
    wide_mean: float
    wide_median: float
    old_mean: float
    by_year: pd.DataFrame


def _visible(si: pd.DataFrame, feats: pd.DataFrame, cfg: TeamCfg, mode: Mode) -> pd.DataFrame:
    """For every session the newest short interest that was public."""
    lag, max_age = mode.calendar_lag_days, cfg.short_interest.max_age_days
    from_day = [
        s + timedelta(days=lag)
        if lag is not None
        else published_on(s, cfg.short_interest.publish_lag_bdays)
        for s in si["settlement"]
    ]
    right = si.assign(_at=pd.to_datetime(pd.Series(from_day, index=si.index)))
    right["_at"] = right["_at"].astype("datetime64[ns]")
    left = pd.DataFrame({"_at": pd.to_datetime(pd.Series(feats.index)).astype("datetime64[ns]")})
    out = pd.merge_asof(left, right.sort_values("_at"), on="_at")
    age = left["_at"] - pd.to_datetime(out["settlement"])
    stale = ~(age <= timedelta(days=max_age))
    for col in ("si_pct", "days_to_cover"):
        out.loc[stale, col] = np.nan
    return out.set_index(feats.index)


def signals(
    bars: pd.DataFrame, si: pd.DataFrame, cfg: TeamCfg, mode: Mode
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(features with short interest, the rows that are buyable breakouts)."""
    feats = features(bars, cfg.breakout)
    if si.empty:
        return feats, feats.iloc[:0]
    if mode.check_company and "adv" in si:
        fits = [
            fits_company(float(a), feats, s)
            for a, s in zip(si["adv"], si["settlement"], strict=True)
        ]
        si = si[fits]
        if si.empty:
            return feats, feats.iloc[:0]
    seen = _visible(si, feats, cfg, mode)
    full = feats.assign(si_pct=seen["si_pct"], days_to_cover=seen["days_to_cover"])
    hit = (
        full["breakout_raw"]
        & (full["dollar_volume_20"] >= cfg.pool.min_dollar_volume)
        & (full["as_traded_close"] >= cfg.pool.min_price)
        & full["days_to_cover"].notna()
        & (full["si_pct"] >= cfg.breakout.min_si_pct)
    )
    return full, full[hit]


def _net(window: pd.DataFrame, rules: TeamExitCfg, cost: float) -> float:
    opened = float(window["open"].iloc[0])
    hit = run_exit(window, window["session"].iloc[0], rules)
    price = float(window["close"].iloc[-1]) if hit is None else hit.price
    return net_return(opened, price, cost)


def cases_for(
    ticker: str,
    bars: pd.DataFrame,
    si: pd.DataFrame,
    cfg: TeamCfg,
    mode: Mode,
    still_trading: date,
) -> list[dict[str, Any]]:
    """One row per breakout, at most one in 126 sessions. A window that is
    not over is left out unless the stock stopped trading."""
    _, hits = signals(bars, si, cfg, mode)
    where = {d: i for i, d in enumerate(bars["session"])}
    horizon, last, out = cfg.score.horizon, None, []
    for day, row in hits.iterrows():
        i = where[day]
        if last is not None and i - last <= horizon:
            continue
        last = i
        window = bars.iloc[i + 1 : i + 1 + horizon]
        ended = bars["session"].iloc[-1] < still_trading
        if window.empty or (len(window) < horizon and not ended):
            continue
        out.append(
            {
                "ticker": ticker,
                "session": day,
                "si_pct": float(row["si_pct"]),
                "days_to_cover": float(row["days_to_cover"]),
                "multiple": float(window["close"].max() / window["open"].iloc[0]),
                "wide": _net(window, cfg.exits, cfg.book.cost_round_trip),
                "old": _net(window, cfg.old_exits, cfg.book.cost_round_trip),
            }
        )
    return out


def run_study(
    bars: Mapping[str, pd.DataFrame],
    si: pd.DataFrame,
    cfg: TeamCfg,
    mode: Mode,
    *,
    still_trading: date,
) -> StudyResult:
    by_ticker = dict(iter(si.sort_values("settlement").groupby("ticker")))
    rows: list[dict[str, Any]] = []
    for ticker in sorted(set(bars) & set(by_ticker)):
        rows += cases_for(ticker, bars[ticker], by_ticker[ticker], cfg, mode, still_trading)
    return summarise(pd.DataFrame(rows, columns=CASE_COLUMNS))


def summarise(cases: pd.DataFrame) -> StudyResult:
    c = cases
    year = pd.Series([d.year for d in c["session"]], index=c.index, dtype="int64")
    by_year = c.groupby(year).agg(
        n=("ticker", "size"),
        x2=("multiple", lambda m: (m >= 2).mean()),
        wide=("wide", "mean"),
        old=("old", "mean"),
    )
    return StudyResult(
        cases=c,
        n=len(c),
        x2=float((c["multiple"] >= 2).mean()),
        x3=float((c["multiple"] >= 3).mean()),
        x5=float((c["multiple"] >= 5).mean()),
        wide_mean=float(c["wide"].mean()),
        wide_median=float(c["wide"].median()),
        old_mean=float(c["old"].mean()),
        by_year=by_year,
    )


def load_study_files(folder: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """The frozen inputs of the 2026-12-22 study (our own files, not in git)."""

    def load(name: str) -> Any:
        return pickle.loads((folder / name).read_bytes())

    bars = {
        str(t): pd.DataFrame(
            {
                "session": [ts.date() for ts in df.index],
                **{
                    k.lower(): df[k].to_numpy(float)
                    for k in ("Open", "High", "Low", "Close", "Volume")
                },
                "split": df["Stock Splits"].fillna(0.0).to_numpy(float),
            }
        )
        for t, df in load("bars.pkl").items()
        if not df.index.has_duplicates
    }
    si, pct = load("si.pkl"), load("pct.pkl")
    for df in (si, pct):
        df["d"] = pd.to_datetime(df["d"])
    si = si[si["dtc"] < 999].drop_duplicates(["t", "d"], keep="last")
    both = si.merge(pct, on=["t", "d"], how="left")
    table = pd.DataFrame(
        {
            "ticker": both["t"],
            "settlement": both["d"].dt.date,
            "si_pct": both["pct"],
            "days_to_cover": both["dtc"],
        }
    )
    return bars, table
