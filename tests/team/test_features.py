"""Features and the breakout rule (spec 2026-12-22 §5.2)."""

from __future__ import annotations

import math

import pytest

from squeeze_hunter.config import TeamBreakoutCfg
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
    assert v["momentum_20"] == pytest.approx(1.0)


def test_short_history_gives_no_numbers_instead_of_wrong_ones() -> None:
    v = last([10.0, 11.0], [100, 100])
    assert all(
        math.isnan(v[k]) for k in ("high_60", "volume_ratio", "momentum_20", "volatility_60")
    )


def test_zero_average_volume_is_not_a_breakout() -> None:
    assert last([10.0] * 60 + [11.0], [0] * 60 + [300])["breakout_raw"] is False
