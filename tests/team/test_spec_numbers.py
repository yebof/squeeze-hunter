"""Numbers of the design at their edges. Each case here is one that a small
fault put into the code on purpose got past every other test (2026-12-23)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t as student

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Holding
from squeeze_hunter.team.features import features
from squeeze_hunter.team.fuel import Answered, ShortPosition, holding_sheet
from squeeze_hunter.team.radar import _breakout
from squeeze_hunter.team.score import episodes, gap
from squeeze_hunter.team.sources.money import company_money
from tests.team.helpers import make_bars, sessions
from tests.team.test_money import facts, row
from tests.team.test_score import monthly_at

CFG = TeamCfg()
D = sessions(400)


# ------------------------------------------------------------------ features
def test_the_windows_of_the_features() -> None:
    rng = np.random.default_rng(1)
    closes = list(20 * np.exp(np.cumsum(rng.normal(0, 0.03, 90))))
    volumes = [float(x) for x in rng.integers(1_000_000, 9_000_000, 90)]
    got = features(make_bars(closes, volumes=volumes), CFG.breakout).iloc[-1]
    c, v = np.array(closes), np.array(volumes)
    assert got["volatility_60"] == pytest.approx(np.log(c[-60:] / c[-61:-1]).std(ddof=1))
    assert got["dollar_volume_20"] == pytest.approx(np.median((c * v)[-20:]))
    assert got["volume_ratio"] == pytest.approx(v[-1] / v[-21:-1].mean())
    assert got["traded_shares_10"] == pytest.approx(v[-10:].mean())
    assert got["near_high"] == pytest.approx(c[-1] / c[-61:-1].max())


@pytest.mark.parametrize(("ago", "fresh"), [(4, True), (5, False)])
def test_a_breakout_is_fresh_for_five_nyse_sessions(ago: int, fresh: bool) -> None:
    """Two bars are missing, so it is among the last five bars either way."""
    days = [*D[: 20 - ago], *D[18:20]]
    feats = pd.DataFrame({"breakout_raw": False}, index=pd.Index(days, name="session"))
    feats.loc[D[19 - ago], "breakout_raw"] = True
    assert _breakout(feats, D[19], 5) == (D[19 - ago] if fresh else None)


# --------------------------------------------------------------------- money
def quarters(months: float, flow: float, **more: list[Any]) -> dict[str, Any]:
    start = (date(2026, 9, 30) - timedelta(days=round(months * 30.4))).isoformat()
    tags: dict[str, list[Any]] = {
        "NetCashProvidedByUsedInOperatingActivities": [row(flow, start=start)]
    }
    return company_money(facts(**(tags | more)), 2834, date(2026, 12, 21))


def test_the_months_since_the_report_are_spent() -> None:
    got = quarters(9, -90e6)
    assert got["monthly_cash_flow_usd_m"] == pytest.approx(-10, abs=0.05)
    # 848 at 10 a month, less the 82 days since September 30.
    assert got["months_of_cash"] == pytest.approx(84.8 - 82 / 30.4, abs=0.3)
    assert got["as_of"] == "2026-09-30"


def test_securities_equal_to_the_rest_of_the_assets_are_added() -> None:
    assert quarters(9, -9e6, Assets=[row(848e6)])["cash_usd_m"] == 848.0


@pytest.mark.parametrize(("months", "known"), [(1, False), (3, True), (12, True), (14, False)])
def test_only_periods_of_a_quarter_to_a_year_give_a_flow(months: float, known: bool) -> None:
    assert quarters(months, -9e6)["known"] is known


# ------------------------------------------------------------------ holdings
def held(**over: Any) -> Holding:
    base: dict[str, Any] = {f: None for f in Holding.__dataclass_fields__}
    return Holding(
        **(
            base
            | {"ticker": "X", "entry_session": D[90], "entry_price": 10.0, "last_price": 10.0}
            | {"share_left": 1.0}
            | over
        )
    )


@pytest.mark.parametrize(
    ("left", "asked", "opens"),
    [(0.7, None, True), (0.71, None, False), (0.5, D[95], False), (0.5, D[80], True)],
)
def test_short_covering_is_asked_about_once_per_settlement(
    left: float, asked: date | None, opens: bool
) -> None:
    sheet = holding_sheet(
        held(),
        None,
        make_bars([10.0] * 100),
        D[99],
        short=ShortPosition(left, D[95]),
        answered=Answered(settlement=asked),
    )
    assert ("shorts_covered" in sheet["open_reasons"]) is opens


@pytest.mark.parametrize(
    ("closes", "session", "opens"),
    [
        ([10.0] * 95 + [11, 12, 13, 14, 15], D[99], True),  # +50% in five sessions
        ([10.0] * 95 + [11, 12, 13, 14, 14.9], D[99], False),
        ([10.0] * 93 + [11, 12, 13, 14, 15, 15, 15], D[99], False),  # most of it is older
        ([10.0] * 95 + [11, 12, 13, 14, 15], D[100], False),  # no bar tonight
    ],
)
def test_a_blow_off_is_half_as_much_again_within_five_sessions(
    closes: list[float], session: date, opens: bool
) -> None:
    sheet = holding_sheet(held(last_price=closes[-1]), None, make_bars(closes), session)
    assert ("blow_off" in sheet["open_reasons"]) is opens


# --------------------------------------------------------------------- score
@pytest.mark.parametrize(("lost", "status"), [(5, "counted"), (6, "running")])
def test_bars_may_stop_five_sessions_before_the_end(lost: int, status: str) -> None:
    bars = {"X": make_bars([10.0] * (127 - lost))}  # the window ends on D[126]
    seen = pd.DataFrame([(D[0], "X")], columns=["session", "ticker"])
    assert episodes(seen, bars, {}, CFG, D[200])[0].status == status


def test_a_month_counts_by_its_smaller_side() -> None:
    # Six months of 6 against 6 without a difference, one of 6 against 600 with a
    # difference of one half: its weight is about 6, not 3 and not 600.
    picked = [e for m in range(1, 7) for e in monthly_at(m, 3, 6)] + monthly_at(7, 6, 6)
    passed = [e for m in range(1, 7) for e in monthly_at(m, 3, 6)] + monthly_at(7, 300, 600)
    got = gap(picked, passed, CFG)
    assert got is not None
    big = 6 * 600 / 606
    assert got.points == pytest.approx(0.5 * big / (6 * 3 + big))


def test_few_months_make_the_interval_wide() -> None:
    """With equal months it is close to Student's interval of their mean."""
    wins = [2, 5, 3, 8, 4, 6]
    picked = [e for m, w in enumerate(wins, 1) for e in monthly_at(m, w, 10)]
    passed = [e for m in range(1, 7) for e in monthly_at(m, 0, 10)]
    got = gap(picked, passed, CFG)
    assert got is not None
    x = np.array(wins) / 10
    half = student.ppf(0.95, 5) * x.std(ddof=1) / np.sqrt(6)
    assert got.high - got.low == pytest.approx(2 * half, rel=0.06)
