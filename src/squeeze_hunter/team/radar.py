"""The short-interest pool and tonight's breakouts (spec 2026-12-22 §5.2)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from typing import Any

import pandas as pd

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.sources.finra import usable_settlement

POOL_COLUMNS = [
    "ticker",
    "cik",
    "sic",
    "si_pct",
    "si_age_days",
    "si_change",
    "average_shares",
    "volume_ratio",
    "near_high",
    "as_traded_close",
    "close",
    "volume",
    "volatility_60",
    "breakout_session",
]
_MAX_VOLUME_MISMATCH = 2.0


# ---------------------------------------------------------------------- pool
def fits_company(adv: float, feats: pd.DataFrame, settlement: date) -> bool:
    """False when FINRA's average volume does not fit the bars, which means
    the ticker belonged to another company at the time."""
    seen = feats.loc[feats.index <= settlement, "traded_shares_10"]
    if seen.empty or not seen.iloc[-1] > 0 or not adv > 0:
        return True  # nothing to compare
    ratio = adv / seen.iloc[-1]
    return 1 / _MAX_VOLUME_MISMATCH <= ratio <= _MAX_VOLUME_MISMATCH


def _breakout(feats: pd.DataFrame, session: date, valid_sessions: int) -> date | None:
    """The newest one of the last NYSE sessions: a halt does not keep it fresh."""
    recent = feats.iloc[-valid_sessions:]
    hits = recent.index[recent["breakout_raw"]]
    fresh = len(hits) and sessions_between(hits[-1], session) < valid_sessions
    return hits[-1] if fresh else None


def _row(
    si: Mapping[str, Any], session: date, feats: pd.DataFrame, cfg: TeamCfg
) -> dict[str, Any] | None:
    feats = feats[feats.index <= session]
    if feats.empty or feats.index[-1] != session:
        return None
    now = feats.iloc[-1]
    if not (
        now["as_traded_close"] >= cfg.pool.min_price
        and now["dollar_volume_20"] >= cfg.pool.min_dollar_volume
    ):
        return None
    if not fits_company(float(si["adv"]), feats, si["settlement"]):
        return None
    heavy = si["si_pct"] >= cfg.breakout.min_si_pct
    return {
        "ticker": si["ticker"],
        "cik": si["cik"],
        "sic": si["sic"],
        "si_pct": si["si_pct"],
        "si_age_days": (session - si["settlement"]).days,
        "si_change": float(si["si_change"]),
        "average_shares": bool(si.get("average_shares", False)),
        **{
            k: float(now[k])
            for k in (
                "volume_ratio",
                "near_high",
                "as_traded_close",
                "close",
                "volume",
                "volatility_60",
            )
        },
        "breakout_session": _breakout(feats, session, cfg.breakout.valid_sessions)
        if heavy
        else None,
    }


def short_interest_on(session: date, si: pd.DataFrame, cfg: TeamCfg) -> pd.DataFrame:
    """The rows public on `session` with at least the pool's short interest,
    plus `si_change` against the same name's settlement before."""
    empty = si.iloc[:0].assign(si_change=pd.Series(dtype=float))
    if si.empty:
        return empty
    settlement = usable_settlement(sorted(set(si["settlement"])), session, cfg.short_interest)
    if settlement is None:
        return empty
    now = si[(si["settlement"] == settlement) & (si["si_pct"] >= cfg.pool.min_si_pct)]
    earlier = si[si["settlement"] < settlement].sort_values("settlement")
    before = earlier.drop_duplicates("ticker", keep="last").set_index("ticker")
    change = now["si_pct"] - now["ticker"].map(before["si_pct"])
    if "average_shares" in si:  # two kinds of share count show no change
        change = change.where(now["ticker"].map(before["average_shares"]) == now["average_shares"])
    return now.assign(si_change=change)


def pool_on(
    session: date, si: pd.DataFrame, feats: Mapping[str, pd.DataFrame], cfg: TeamCfg
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for row in short_interest_on(session, si, cfg).to_dict("records"):
        name = str(row["ticker"])
        found = _row(row, session, feats[name], cfg) if name in feats else None
        if found is not None:
            rows.append(found)
    return pd.DataFrame(rows, columns=POOL_COLUMNS)


# --------------------------------------------------------------------- radar
def rank(pool: pd.DataFrame, held: set[str]) -> pd.DataFrame:
    """The whole pool: breakouts first, newest first and then by short interest,
    the rest by how close they are to their 60-day high. `reason` is breakout,
    held or pool; the scoreboard draws its comparison names from the pool."""
    if pool.empty:
        return pool.assign(reason=pd.Series(dtype=object))
    hit = pool["breakout_session"].notna()
    reason = pd.Series("pool", index=pool.index, dtype=object).mask(hit, "breakout")
    df = pool.assign(reason=reason.mask(pool["ticker"].isin(held), "held"))
    first = df[df["reason"] == "breakout"].sort_values(
        ["breakout_session", "si_pct", "ticker"], ascending=[False, False, True]
    )
    rest = df[df["reason"] != "breakout"].sort_values(
        ["near_high", "ticker"], ascending=[False, True]
    )
    return pd.concat([first, rest], ignore_index=True)
