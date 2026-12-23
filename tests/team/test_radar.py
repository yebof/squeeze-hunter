"""The nightly radar (spec 2026-12-22 §5.2)."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.features import features
from squeeze_hunter.team.radar import pool_on, rank
from tests.team.helpers import make_bars, sessions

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


def test_a_pool_row_carries_what_the_later_steps_need() -> None:
    prev = si(pct=0.15, settlement=DAYS[40])
    p = pool(pd.concat([prev, si()]), bars(2))
    row = p.iloc[0]
    assert (row.ticker, row.sic, row.breakout_session) == ("X", 5734, DAYS[-3])
    assert (row.si_pct, row.average_shares) == (0.2, False)
    assert row.si_change == pytest.approx(0.05)
    assert row.si_age_days == (TODAY - DAYS[60]).days


def test_a_change_nobody_knows_is_not_called_none() -> None:
    assert pd.isna(pool(si(), bars()).si_change.iloc[0])


def test_a_change_between_two_kinds_of_share_count_is_unknown() -> None:
    # Review of 2026-12-23: the switch from cover page to average read as shorts moving.
    prev = si(pct=0.25, settlement=DAYS[40], average_shares=False)
    p = pool(pd.concat([prev, si(average_shares=True)]), bars())
    assert pd.isna(p.si_change.iloc[0])
    both = pd.concat([prev.assign(average_shares=True), si(average_shares=True)])
    assert pool(both, bars()).si_change.iloc[0] == pytest.approx(-0.05)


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
def ready_pool(**near_high: float) -> pd.DataFrame:
    """Names starting with B broke out today."""
    return pd.DataFrame(
        {
            "ticker": list(near_high),
            "si_pct": 0.2,
            "near_high": list(near_high.values()),
            "breakout_session": [TODAY if t.startswith("B") else None for t in near_high],
        }
    )


def test_breakouts_come_first_then_the_names_nearest_to_one() -> None:
    r = rank(ready_pool(P1=0.7, P2=0.99, B1=0.9, P3=0.8), held=set())
    assert r.ticker.tolist() == ["B1", "P2", "P3", "P1"]
    assert r.reason.tolist() == ["breakout", "pool", "pool", "pool"]


def test_newer_breakouts_first_then_higher_short_interest() -> None:
    p = ready_pool(BOLD=1.1, BLOW=1.1, BHIGH=1.1)
    p.loc[p.ticker == "BOLD", "breakout_session"] = DAYS[-3]
    p.loc[p.ticker == "BHIGH", "si_pct"] = 0.9
    assert rank(p, set()).ticker.tolist() == ["BHIGH", "BLOW", "BOLD"]


def test_a_held_name_is_marked_and_one_outside_the_pool_is_left_out() -> None:
    r = rank(ready_pool(B1=1.1, B2=1.1, P1=0.9), held={"B1", "GONE"})
    assert dict(zip(r.ticker, r.reason, strict=True)) == {
        "B2": "breakout",
        "B1": "held",
        "P1": "pool",
    }


def test_an_empty_pool_gives_an_empty_radar() -> None:
    assert rank(ready_pool(), set()).empty
