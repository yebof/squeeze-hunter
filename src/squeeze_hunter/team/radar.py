"""Who the agents look at tonight (spec 2026-12-22 §5.2).

`pool_on` applies the entry conditions of the short-interest pool; `rank`
orders it: breakouts, then names suddenly talked about, then the best score."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date
from pathlib import Path
from typing import Any, Literal, Self

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.sources.finra import usable_settlement

RadarColumn = Literal[
    "si_shares", "si_change", "days_to_cover", "volume_ratio", "near_high", "momentum_20"
]
POOL_COLUMNS = [
    "ticker",
    "cik",
    "sic",
    "si_pct",
    "si_age_days",
    "si_shares",
    "si_change",
    "days_to_cover",
    "volume_ratio",
    "near_high",
    "momentum_20",
    "as_traded_close",
    "close",
    "volume",
    "volatility_60",
    "breakout_session",
]
_MAX_VOLUME_MISMATCH = 2.0


class RadarCfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=1)
    names: int = Field(default=10, ge=1)
    heat_places: int = Field(default=2, ge=0)
    stored: int = Field(default=50, ge=1)
    weights: dict[RadarColumn, float]

    @model_validator(mode="after")
    def _usable_weights(self) -> Self:
        if any(w < 0 for w in self.weights.values()) or not any(self.weights.values()):
            raise ValueError("radar weights must be >= 0 with at least one above 0")
        return self


def load_radar(path: Path) -> RadarCfg:
    return RadarCfg.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ---------------------------------------------------------------------- pool
def fits_company(adv: float, feats: pd.DataFrame, settlement: date) -> bool:
    """False when FINRA's average volume does not fit the bars, which means
    the ticker belonged to another company at the time."""
    seen = feats.loc[feats.index <= settlement, "traded_shares_10"]
    if seen.empty or not seen.iloc[-1] > 0 or not adv > 0:
        return True  # nothing to compare
    ratio = adv / seen.iloc[-1]
    return 1 / _MAX_VOLUME_MISMATCH <= ratio <= _MAX_VOLUME_MISMATCH


def _breakout(feats: pd.DataFrame, valid_sessions: int) -> date | None:
    recent = feats.iloc[-valid_sessions:]
    hits = recent.index[recent["breakout_raw"]]
    return hits[-1] if len(hits) else None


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
        "si_shares": si["si_pct"],
        "si_change": float(si["si_change"]),
        "days_to_cover": si["days_to_cover"],
        **{
            k: float(now[k])
            for k in (
                "volume_ratio",
                "near_high",
                "momentum_20",
                "as_traded_close",
                "close",
                "volume",
                "volatility_60",
            )
        },
        "breakout_session": _breakout(feats, cfg.breakout.valid_sessions) if heavy else None,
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
    before = earlier.drop_duplicates("ticker", keep="last").set_index("ticker")["si_pct"]
    return now.assign(si_change=(now["si_pct"] - now["ticker"].map(before)).fillna(0.0))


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
def score(pool: pd.DataFrame, cfg: RadarCfg) -> pd.Series:
    """Weighted percentile ranks inside the pool; a missing value ranks last."""
    total = pd.Series(0.0, index=pool.index)
    for column, weight in cfg.weights.items():
        if weight:
            total += weight * pool[column].rank(pct=True).fillna(0.0)
    return total


def rank(pool: pd.DataFrame, heat: pd.Series, held: set[str], cfg: RadarCfg) -> pd.DataFrame:
    """The whole pool, shown names first. `reason` says why a name is there:
    breakout, heat, score, held, stored (top scores not shown) or pool."""
    df = pool.assign(score=score(pool, cfg)).sort_values(
        ["score", "ticker"], ascending=[False, True]
    )
    free = df[~df["ticker"].isin(held)]
    hits = free[free["breakout_session"].notna()].sort_values(
        ["breakout_session", "si_pct", "ticker"], ascending=[False, False, True]
    )
    breakouts = hits["ticker"].tolist()
    shown = {t: "breakout" for t in breakouts[: cfg.names]}
    names = set(free["ticker"])
    hot = [t for t in heat.index if t in names and t not in shown]
    for t in hot[: min(cfg.heat_places, cfg.names - len(shown))]:
        shown[t] = "heat"
    for t in free["ticker"]:
        if len(shown) >= cfg.names:
            break
        shown.setdefault(t, "score")
    shown |= dict.fromkeys(sorted(held), "held")
    rest = {t: "breakout" for t in breakouts if t not in shown}
    rest |= {t: "stored" for t in df["ticker"].head(cfg.stored) if t not in shown and t not in rest}
    # The rest of the pool is kept too: the scoreboard draws its controls from it.
    rest |= {t: "pool" for t in df["ticker"] if t not in shown and t not in rest}
    reason = shown | rest
    out = pd.DataFrame(
        {"ticker": list(reason), "reason": list(reason.values())}, dtype=object
    ).merge(df.astype({"ticker": object}), on="ticker", how="left")
    return out.assign(shown=[t in shown for t in out["ticker"]])
