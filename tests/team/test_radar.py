"""The nightly radar (spec 2026-12-22 §5.2)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.features import features
from squeeze_hunter.team.radar import RadarCfg, load_radar, pool_on, rank
from tests.team.helpers import make_bars, sessions

REPO = Path(__file__).resolve().parents[2]
RADAR = load_radar(REPO / "config" / "radar.yml")
TEAM = TeamCfg()
DAYS = sessions(80)
TODAY = DAYS[-1]


# ---------------------------------------------------------------------- pool
def si(ticker: str = "X", pct: float = 0.2, **over: Any) -> pd.DataFrame:
    row = {
        "ticker": ticker,
        "cik": 1,
        "sic": 5734,
        "settlement": DAYS[60],
        "si_shares": 1e6,
        "si_pct": pct,
        "days_to_cover": 3.0,
        "adv": 1_000_000.0,
    }
    return pd.DataFrame([row | over])


def bars(breakout_ago: int | None = None, price: float = 10.0, n: int = 80) -> pd.DataFrame:
    """Flat bars; optionally a breakout `breakout_ago` sessions before the last."""
    closes, volumes = [price] * n, [1_000_000.0] * n
    if breakout_ago is not None:
        i = n - 1 - breakout_ago
        closes[i:] = [price * 1.1] * (n - i)
        volumes[i] = 4_000_000.0
    return make_bars(closes, volumes=volumes)


def pool(table: pd.DataFrame, b: pd.DataFrame, session: date = TODAY) -> pd.DataFrame:
    return pool_on(session, table, {"X": features(b, TEAM.breakout)}, TEAM)


def test_a_pool_row_carries_every_radar_column() -> None:
    prev = si(pct=0.15, settlement=DAYS[40])
    p = pool(pd.concat([prev, si()]), bars(2))
    row = p.iloc[0]
    assert (row.ticker, row.sic, row.breakout_session) == ("X", 5734, DAYS[-3])
    assert (row.si_shares, row.si_pct) == (0.2, 0.2)  # the column ranks the ratio, not the count
    assert row.si_change == pytest.approx(0.05)
    assert row.si_age_days == (TODAY - DAYS[60]).days
    assert set(RADAR.weights) <= set(p.columns)


@pytest.mark.parametrize(("ago", "kept"), [(0, True), (4, True), (5, False), (None, False)])
def test_breakout_expires_after_five_sessions(ago: int | None, kept: bool) -> None:
    assert pool(si(), bars(ago)).breakout_session.notna().iloc[0] == kept


def test_a_breakout_needs_fifteen_percent_short_interest() -> None:
    p = pool(si(pct=0.149), bars(0))
    assert len(p) == 1
    assert p.breakout_session.isna().all()


@pytest.mark.parametrize(
    ("table", "b"),
    [
        (si(pct=0.099), bars()),
        (si(), bars(price=1.9)),  # under $2
        (si(adv=199_000.0), bars().assign(volume=199_000.0)),  # $1.99M a day
        (si(settlement=date(2020, 1, 15)), bars()),  # stale
        (si(settlement=DAYS[-1]), bars()),  # not published yet
    ],
)
def test_names_outside_the_pool(table: pd.DataFrame, b: pd.DataFrame) -> None:
    assert pool(table, b).empty


def test_the_price_floor_uses_the_price_as_traded() -> None:
    b = bars(price=5.0).assign(volume=1e7)
    later = b.assign(close=b.close / 10)
    assert pool(si(), later).empty  # really traded at $0.50
    split_after = pd.concat(
        [later, make_bars([0.5], start=date(2024, 4, 26), splits=[10.0])], ignore_index=True
    )
    assert len(pool(si(), split_after)) == 1  # traded at $5 that day, split 10:1 later


def test_a_name_without_todays_bar_is_not_in_the_pool() -> None:
    assert pool(si(), bars().iloc[:-1]).empty


def test_only_the_newest_usable_settlement_counts() -> None:
    old_high = pd.concat([si(pct=0.4, settlement=DAYS[45]), si(pct=0.05)])
    assert pool(old_high, bars()).empty


@pytest.mark.parametrize(("adv", "kept"), [(2_000_000.0, True), (2_100_000.0, False), (4e5, False)])
def test_reused_ticker_is_dropped(adv: float, kept: bool) -> None:
    # FINRA's volume for the company does not fit the bars under that ticker.
    assert (len(pool(si(adv=adv), bars())) == 1) == kept


# --------------------------------------------------------------------- radar
def ready_pool(n: int, breakouts: tuple[str, ...] = ()) -> pd.DataFrame:
    names = [*breakouts, *(f"P{i:02d}" for i in range(n - len(breakouts)))]
    k = range(len(names))
    return pd.DataFrame(
        {
            "ticker": names,
            "si_pct": [0.5 - i * 0.01 for i in k],
            "si_shares": [0.5 - i * 0.01 for i in k],
            "si_change": 0.0,
            "days_to_cover": 1.0,
            "volume_ratio": 1.0,
            "near_high": 0.9,
            "momentum_20": 0.0,
            "breakout_session": [TODAY if t in breakouts else None for t in names],
        }
    )


def heat(**jumps: float) -> pd.Series:
    return pd.Series(jumps, dtype=float).sort_values(ascending=False)


def test_breakouts_come_first_then_two_heat_places_then_score() -> None:
    p = ready_pool(30, ("B1", "B2"))
    r = rank(p, heat(P20=9, P21=5, P22=4, NOTINPOOL=99), {"P25"}, RADAR)
    shown = r[r.shown]
    assert shown.reason.value_counts().to_dict() == {
        "score": 6,
        "breakout": 2,
        "heat": 2,
        "held": 1,
    }
    assert shown.ticker.tolist()[:4] == ["B1", "B2", "P20", "P21"]
    assert shown.ticker.tolist()[4:10] == [f"P{i:02d}" for i in range(6)]


def test_without_heat_the_places_go_to_the_score() -> None:
    r = rank(ready_pool(30), heat(), set(), RADAR)
    assert r[r.shown].reason.tolist() == ["score"] * 10


def test_more_than_ten_breakouts_are_all_stored() -> None:
    names = tuple(f"B{i:02d}" for i in range(12))
    r = rank(ready_pool(80, names), heat(P40=9), set(), RADAR)
    assert (r[r.shown].reason == "breakout").sum() == 10
    assert set(names) <= set(r.ticker)
    assert r[~r.shown].reason.value_counts()["breakout"] == 2


def test_the_top_fifty_scores_are_marked_and_the_pool_is_kept_for_controls() -> None:
    r = rank(ready_pool(80), heat(), set(), RADAR)
    assert r.reason.value_counts().to_dict() == {"stored": 40, "pool": 30, "score": 10}
    assert r.ticker.is_unique


def test_newer_breakouts_first_then_higher_short_interest() -> None:
    p = ready_pool(5, ("OLD", "LOW", "HIGH"))
    p.loc[p.ticker == "OLD", "breakout_session"] = DAYS[-3]
    p.loc[p.ticker == "HIGH", "si_pct"] = 0.9
    assert rank(p, heat(), set(), RADAR).ticker.tolist()[:3] == ["HIGH", "LOW", "OLD"]


def test_a_held_name_outside_the_pool_is_still_shown() -> None:
    r = rank(ready_pool(3), heat(), {"GONE"}, RADAR)
    row = r[r.ticker == "GONE"].iloc[0]
    assert (row.reason, bool(row.shown)) == ("held", True)


def test_an_empty_pool_gives_an_empty_radar() -> None:
    assert rank(ready_pool(0), heat(), set(), RADAR).empty


# -------------------------------------------------------------------- config
def test_the_example_radar_has_the_approved_weights() -> None:
    assert (RADAR.version, RADAR.names, RADAR.heat_places, RADAR.stored) == (1, 10, 2, 50)
    assert {k: v for k, v in RADAR.weights.items() if v} == {
        "si_shares": 3,
        "volume_ratio": 1,
        "near_high": 1,
    }


@pytest.mark.parametrize("weights", [{"astrology": 1}, {"si_shares": -1}, {"si_shares": 0}, {}])
def test_unknown_negative_or_empty_weights_are_refused(weights: dict[str, float]) -> None:
    with pytest.raises(ValidationError):
        RadarCfg.model_validate({"version": 1, "weights": weights})
