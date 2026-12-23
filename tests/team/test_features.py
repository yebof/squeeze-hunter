"""Features and the breakout rule (spec 2026-12-22 §5.2)."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from squeeze_hunter.config import TeamBreakoutCfg
from squeeze_hunter.team.exits import traded
from squeeze_hunter.team.features import features
from tests.team.helpers import make_bars

CFG = TeamBreakoutCfg()


def last(closes: list[float], volumes: list[float]) -> dict:
    return features(make_bars(closes, volumes=volumes), CFG).iloc[-1].to_dict()


@pytest.mark.parametrize(
    ("close", "volume", "expected"),
    [
        (10.5, 300, True),
        (10.5, 299, False),  # volume under 3x
        (10.0, 300, False),  # equal to the old high is not above it
    ],
)
def test_breakout_needs_a_new_high_and_triple_volume(
    close: float, volume: float, expected: bool
) -> None:
    assert last([10.0] * 60 + [close], [100] * 60 + [volume])["breakout_raw"] is expected


def test_breakout_needs_sixty_earlier_sessions() -> None:
    assert last([10.0] * 59 + [10.5], [100] * 59 + [300])["breakout_raw"] is False


def test_as_traded_close_undoes_later_splits() -> None:
    # GameStop 2020-08-31: 1.67 in today's prices, 6.68 on the day.
    b = make_bars([1.67, 2.0, 2.0], splits=[0, 0, 4.0])
    assert features(b, CFG).as_traded_close.tolist() == pytest.approx([6.68, 8.0, 2.0])


def test_dollar_volume_is_the_twenty_day_median() -> None:
    v = last([10.0] * 25, [100.0] * 24 + [1e9])
    assert v["dollar_volume_20"] == 1000.0


def test_values_exclude_today_where_they_compare_with_the_past() -> None:
    v = last([10.0] * 60 + [20.0], [100] * 60 + [400])
    assert (v["high_60"], v["volume_ratio"], v["near_high"]) == (10.0, 4.0, 2.0)


def test_short_history_gives_no_numbers_instead_of_wrong_ones() -> None:
    v = last([10.0, 11.0], [100, 100])
    assert all(math.isnan(v[k]) for k in ("high_60", "volume_ratio", "volatility_60"))


def test_zero_average_volume_is_not_a_breakout() -> None:
    assert last([10.0] * 60 + [11.0], [0] * 60 + [300])["breakout_raw"] is False


# --------------------------------------------------------- days without trading
def halted(*days: int, n: int = 100) -> pd.DataFrame:
    """A stock that swings between 10 and 10.2 and does not trade on `days`:
    Yahoo repeats its last close with volume 0."""
    closes, volumes = [10.0 + 0.2 * (i % 2) for i in range(n)], [100.0] * n
    for i in days:
        closes[i], volumes[i] = closes[i - 1], 0.0
    return make_bars(closes, volumes=volumes)


def test_a_halt_does_not_turn_a_normal_day_into_a_breakout() -> None:
    # Audit 2026-12-23: 1.5x volume after a halt of 12 days read as 3.75x.
    b = halted(*range(87, 99))
    b.loc[99, ["close", "volume"]] = [10.5, 150.0]
    now = features(b, CFG).iloc[-1]
    assert (now["volume_ratio"], bool(now["breakout_raw"])) == (1.5, False)
    b.loc[99, "volume"] = 300.0
    assert features(b, CFG).iloc[-1]["breakout_raw"]


def test_numbers_after_a_halt_are_those_of_the_days_that_traded() -> None:
    b = halted(70, *range(87, 99), n=120)
    b.loc[60, "close"] = 11.0  # the high must be sought among 60 days that traded
    got = features(b, CFG)
    want = features(traded(b).reset_index(drop=True), CFG)
    columns = [c for c in got if c not in ("traded_shares_10", "dollar_volume_20")]
    pd.testing.assert_frame_equal(got.loc[want.index, columns], want[columns])
    # FINRA's average counts the days without trading, so the figure beside it does.
    assert got["traded_shares_10"].iloc[98] == 0


def test_a_stock_halted_tonight_keeps_its_numbers_and_is_no_breakout() -> None:
    b = halted(97, 98, 99)
    before, now = (features(b, CFG).iloc[i] for i in (96, 99))
    same = ["as_traded_close", "volatility_60"]
    assert now[same].tolist() == before[same].tolist()
    assert (now["volume"], now["volume_ratio"], bool(now["breakout_raw"])) == (0, 0, False)
    assert now["near_high"] == pytest.approx(now["close"] / 10.2)


def test_a_broken_price_is_no_day_of_trading() -> None:
    b = halted()
    b.loc[90, "low"] = 0.0
    b.loc[90, ["close", "volume"]] = [50.0, 9000.0]
    out = features(b, CFG)
    assert (out["volume"].iloc[90], bool(out["breakout_raw"].iloc[90])) == (0, False)
    assert (out["high_60"].iloc[95], out["volume_ratio"].iloc[95]) == (10.2, 1.0)


def test_a_long_halt_takes_a_stock_out_of_the_pool() -> None:
    # Review of 2026-12-23: its dollar volume of old was carried on for ever.
    halted = make_bars([10.0] * 100, volumes=[1e6] * 85 + [0.0] * 15)
    f = features(halted, CFG)["dollar_volume_20"]
    assert (f.iloc[84], f.iloc[93], f.iloc[99]) == (1e7, 1e7, 0.0)
