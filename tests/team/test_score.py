"""Episodes, rates and matched names (spec 2026-12-22 §5.5)."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.team.book import Delisting
from squeeze_hunter.team.score import Episode, Rate, TooEarly, controls, episodes, rate
from tests.team.helpers import make_bars, sessions

CFG = TeamCfg()
D = sessions(400)


def seen(*rows: tuple[int, str, str]) -> pd.DataFrame:
    return pd.DataFrame([(D[i], t, k) for i, t, k in rows], columns=["session", "ticker", "kind"])


def one(closes: list[float], through: int, **kw: Any) -> Episode:
    bars = {"X": make_bars([closes[0], *closes], opens=kw.pop("opens", None))}
    return episodes(seen((0, "X", "breakout")), bars, kw.get("delisted", {}), CFG, D[through])[0]


def test_early_winner_is_running_not_counted() -> None:
    e = one([10, 25] + [25] * 48, 50)
    assert (e.status, e.doubled) == ("running", True)
    assert rate([e], CFG) == TooEarly(n=0, running=1, doubled_so_far=1)


def test_an_episode_counts_on_its_126th_session() -> None:
    closes = [10.0] * 300
    assert one(closes, 125).status == "running"
    e = one(closes, 126)
    assert (e.status, e.entry_session, e.doubled) == ("counted", D[1], False)


def test_a_double_after_the_window_does_not_count() -> None:
    e = one([10.0] * 126 + [30.0] * 50, 170)
    assert (e.status, e.multiple) == ("counted", 1.0)


def test_double_is_measured_on_closes_from_the_entry_open() -> None:
    b = make_bars([10, 12, 19.9, 15], opens=[10, 10, 25, 15])  # traded at 25, best close 19.9
    e = episodes(seen((0, "X", "breakout")), {"X": b}, {}, CFG, D[3])[0]
    assert (e.multiple, e.doubled) == (pytest.approx(1.99), False)


def test_levels_and_both_exit_rules_are_recorded() -> None:
    e = one([10, 9, 52] + [52] * 130, 131)
    assert (e.doubled, e.tripled, e.fivefold) == (True, True, True)
    assert e.wide_return == pytest.approx(4.19)
    e = one([10, 8.5, 52] + [52] * 130, 131)
    assert e.old_return == pytest.approx(-0.16)  # the old stop sells the later winner


def test_second_breakout_inside_126_sessions_is_not_a_new_episode() -> None:
    bars = {"X": make_bars([10.0] * 400)}
    s = seen(
        (0, "X", "breakout"), (60, "X", "breakout"), (126, "X", "breakout"), (127, "X", "breakout")
    )
    assert [e.session for e in episodes(s, bars, {}, CFG, D[399])] == [D[0], D[127]]


def test_breakout_opens_its_own_episode_inside_an_other_episode() -> None:
    bars = {"X": make_bars([10.0] * 100)}
    got = episodes(seen((0, "X", "other"), (30, "X", "breakout")), bars, {}, CFG, D[99])
    assert sorted((e.kind, e.session) for e in got) == [("breakout", D[30]), ("other", D[0])]


def test_delisted_loser_is_counted_at_half_its_last_price() -> None:
    b = make_bars([10.0] * 20 + [8.0])
    e = episodes(seen((0, "X", "breakout")), {"X": b}, {"X": Delisting(D[22])}, CFG, D[130])[0]
    assert (e.status, e.wide_return) == ("counted", pytest.approx(0.4 - 1 - 0.01))


def test_a_takeover_pays_the_last_price() -> None:
    b = make_bars([10.0] * 20 + [14.8])
    gone = {"X": Delisting(D[21], payout=1.0)}
    e = episodes(seen((0, "X", "breakout")), {"X": b}, gone, CFG, D[130])[0]
    assert (e.status, e.wide_return) == ("counted", pytest.approx(0.47))


def test_an_other_sighting_after_a_breakout_is_the_same_episode() -> None:
    bars = {"X": make_bars([10.0] * 300)}
    s = seen((0, "X", "breakout"), (6, "X", "other"), (130, "X", "other"))
    got = episodes(s, bars, {}, CFG, D[299])
    assert [(e.kind, e.session) for e in got] == [("breakout", D[0]), ("other", D[130])]


def test_missing_bars_without_a_delisting_keep_the_episode_open() -> None:
    b = make_bars([10.0] * 20)
    assert episodes(seen((0, "X", "breakout")), {"X": b}, {}, CFG, D[200])[0].status == "running"


def test_no_bar_on_the_entry_day_is_no_episode_result() -> None:
    b = make_bars([10.0] * 200).drop(index=1)
    assert episodes(seen((0, "X", "breakout")), {"X": b}, {}, CFG, D[199])[0].status == "no_entry"


def test_an_episode_seen_tonight_is_running_without_an_entry_yet() -> None:
    e = episodes(seen((5, "X", "breakout")), {"X": make_bars([10.0] * 6)}, {}, CFG, D[5])[0]
    assert (e.status, e.doubled) == ("running", False)


# --------------------------------------------------------------------- rates
def counted(i: int, multiple: float) -> Episode:
    return Episode(
        ticker=f"T{i}",
        session=D[i * 5],
        kind="breakout",
        entry_session=D[i * 5 + 1],
        status="counted",
        multiple=multiple,
        wide_return=0.0,
        old_return=0.0,
    )


def test_rate_needs_thirty_counted_episodes() -> None:
    eps = [counted(i, 2.5 if i < 6 else 1.0) for i in range(30)]
    assert rate(eps[:29], CFG) == TooEarly(n=29, running=0, doubled_so_far=0)
    r = rate(eps, CFG)
    assert isinstance(r, Rate)
    assert (r.n, r.x2, r.x3) == (30, 0.2, 0.0)
    assert 0 <= r.low < 0.2 < r.high <= 1
    assert rate(eps, CFG) == r  # same seed, same interval


def test_controls_are_the_nearest_quiet_names_of_the_month() -> None:
    pools = pd.DataFrame(
        [
            (D[0], "X", 0.05, 10.0, D[0]),
            (D[0], "NEAR", 0.05, 11.0, None),
            (D[2], "NEAR2", 0.06, 10.0, None),
            (D[0], "WILD", 0.50, 10.0, None),
            (D[0], "ALSO", 0.05, 10.0, D[0]),  # a breakout itself
            (D[40], "LATER", 0.05, 10.0, None),  # another month
        ],
        columns=["session", "ticker", "volatility_60", "as_traded_close", "breakout_session"],
    )
    bars = {t: make_bars([10.0] * 200) for t in ("X", "NEAR", "NEAR2", "WILD", "ALSO", "LATER")}
    ep = episodes(seen((0, "X", "breakout")), bars, {}, CFG, D[199])
    got = controls(ep, pools, bars, {}, CFG, D[199], n=2)
    assert sorted(e.ticker for e in got) == ["NEAR", "NEAR2"]
    assert {e.status for e in got} == {"counted"}


def test_entry_dates_are_plain_dates() -> None:
    assert isinstance(one([10.0] * 5, 3).entry_session, date)
