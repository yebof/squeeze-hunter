"""The agents' tools (spec 2026-12-22 reasoning §5)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.agents.tools import ToolLedger
from squeeze_hunter.config import TeamMethodCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.desk import (
    Desk,
    discussion_history,
    fee_history,
    industry_move,
    price_on,
    share_growth,
    short_pressure,
)
from squeeze_hunter.team.method import STEPS
from squeeze_hunter.team.toolbox import SKILLS, Toolbox, calculate, load_skill
from tests.team.helpers import make_bars, sessions

M = TeamMethodCfg()
D = sessions(120)
ALL = ("start_probability", "add_up", "calculate", "read_skill", "price_on")


def box(**over: Any) -> Toolbox:
    base: dict[str, Any] = {
        "names": ["AAA", "BBB"],
        "desk": Desk(
            {"start_probability": {"AAA": {"start_probability": 0.2}}},
            {"AAA": make_bars([10.0] * 60 + [12.0] * 20)},
            D[79],
        ),
        "method": M,
        "tools": ALL,
        "reason_known": {"AAA": True},
    }
    return Toolbox(**(base | over))


# ------------------------------------------------------------------ calculator
@pytest.mark.parametrize(
    ("text", "result"), [("(12.5 - 10) / 10", 0.25), ("-3 * 2 ** 3", -24), ("1e3 / 4", 250)]
)
def test_the_calculator_does_sums(text: str, result: float) -> None:
    assert calculate(text) == pytest.approx(result)


@pytest.mark.parametrize(
    "text",
    [
        "__import__('os').system('id')",
        "open('x')",
        "a + 1",
        "1 / 0",
        "9 ** 9 ** 9 ** 9",
        "10 ** 500",
        "(1).__class__",
        "[1, 2]",
        "True + 1",
        "'a' * 5",
        "1 +",
        "1+" * 200 + "1",
    ],
)
def test_the_calculator_does_nothing_else(text: str) -> None:
    with pytest.raises(ValueError):  # noqa: PT011 - each case has its own words
        calculate(text)


# --------------------------------------------------------------------- calls
async def test_a_lookup_returns_what_the_desk_computed() -> None:
    assert await box().call("start_probability", {"ticker": "AAA"}) == {"start_probability": 0.2}
    assert await box().call("start_probability", {"ticker": "BBB"}) == {"known": False}


async def test_wrong_calls_are_answered_and_never_raised() -> None:
    b = box()
    for name, args in (
        ("start_probability", {"ticker": "ZZZ"}),
        ("start_probability", {}),
        ("cash_and_dilution", {"ticker": "AAA"}),  # not one of its tools
        ("calculate", {"expression": "import os"}),
        ("read_skill", {"name": "../../../etc/passwd"}),
        ("price_on", {"ticker": "AAA", "day": "yesterday"}),
        ("price_on", {"ticker": "BBB", "day": "2024-03-01"}),
        ("add_up", {"ticker": "AAA"} | dict.fromkeys(STEPS, "maybe")),
    ):
        assert "error" in await b.call(name, args), name


async def test_adding_up_follows_the_rule() -> None:
    fine = dict.fromkeys(STEPS, "neutral") | {"ignition": "for"}
    out = await box().call("add_up", {"ticker": "AAA"} | fine)
    assert out == {"probability": 0.23, "route": "rerating", "action": "buy", "stopped_by": []}
    out = await box(reason_known={}).call("add_up", {"ticker": "AAA"} | fine)
    assert out["stopped_by"] == ["reason_unknown"]
    out = await box(capped={"AAA"}).call("add_up", {"ticker": "AAA"} | fine)
    assert (out["action"], out["stopped_by"]) == ("skip", ["capped"])


async def test_every_skill_is_one_readable_page() -> None:
    for name in SKILLS:
        text = (await box().call("read_skill", {"name": name}))["skill"]
        assert text == load_skill(name)
        assert text.startswith("# Skill:")
        assert len(text.split()) < 350


def test_specs_are_strict_and_name_tonights_stocks() -> None:
    for spec in box().specs():
        schema = spec["input_schema"]
        assert schema["additionalProperties"] is False
        assert schema["required"] == list(schema["properties"])
    first = box().specs()[0]
    assert first["input_schema"]["properties"]["ticker"]["enum"] == ["AAA", "BBB"]


def test_what_was_not_called_is_named() -> None:
    b = box(must=("start_probability",), need_skill=True)
    ledger = ToolLedger()
    ledger.add("start_probability", {"ticker": "AAA"}, {"start_probability": 0.2}, "a")
    ledger.add("start_probability", {"ticker": "BBB"}, {"error": "x"}, "b")  # does not count
    told = b.missing(ledger)
    assert told is not None
    assert "start_probability for BBB" in told
    assert "AAA" not in told
    assert "read_skill" in told
    ledger.add("start_probability", {"ticker": "BBB"}, {"known": False}, "c")  # an answer, if empty
    ledger.add("read_skill", {"name": "deal"}, {"skill": "x"}, "d")
    assert b.missing(ledger) is None


# ---------------------------------------------------------------- the numbers
@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    return ParquetCache(root=tmp_path)


def reports(cache: ParquetCache, **shares: float) -> None:
    for day, n in shares.items():
        table = pd.DataFrame({"ticker": ["AAA"], "si_shares": [n]})
        cache.write_partition("short_interest", day.removeprefix("d").replace("_", "-"), table)


def test_the_short_sellers_loss_is_measured_from_their_likely_price(cache: ParquetCache) -> None:
    bars = make_bars([10.0] * 90 + [13.0] * 10)
    cache.write_partition("bars", "AAA", bars)
    settled, before = D[80], D[70]
    reports(cache, **{f"d{before}": 4e6, f"d{settled}": 5e6, f"d{D[95]}": 9e6})
    p = short_pressure(cache, "AAA", bars, settled, D[99])
    assert p["shorts_loss_now"] == pytest.approx(0.3)
    assert p["short_shares_change"] == 0.25  # the later report is not looked at
    assert p["volume_since_report_vs_short"] == 3.8


def test_nobody_is_told_the_days_to_cover(cache: ParquetCache) -> None:
    # It does not work as a signal (spec 2026-12-22 §2, §5.3).
    bars = make_bars([10.0] * 100)
    reports(cache, **{f"d{D[80]}": 5e6})
    assert "days_to_cover" not in short_pressure(cache, "AAA", bars, D[80], D[99])
    told = box(tools=("short_pressure",)).specs()[0]["description"]
    assert "to cover" not in told


def test_a_split_does_not_look_like_covering(cache: ParquetCache) -> None:
    split = [0.0] * 100
    split[75] = 2.0
    bars = make_bars([10.0] * 100, splits=split)
    cache.write_partition("bars", "AAA", bars)
    reports(cache, **{f"d{D[70]}": 4e6, f"d{D[80]}": 8e6})
    assert short_pressure(cache, "AAA", bars, D[80], D[99])["short_shares_change"] == 0.0
    # The same with a split after the report: volume is in the new shares.
    late = make_bars([10.0] * 100, splits=[0.0] * 90 + [2.0] + [0.0] * 9)
    p = short_pressure(cache, "AAA", late, D[80], D[99])
    assert p["volume_since_report_vs_short"] == 1.2  # 19 of 16 million


def test_a_name_without_a_report_is_unknown(cache: ParquetCache) -> None:
    p = short_pressure(cache, "AAA", make_bars([10.0] * 100), D[80], D[99])
    assert set(p.values()) == {None}


def test_the_borrow_fee_has_a_trend_and_needs_tonights_file(cache: ParquetCache) -> None:
    for i, fee in ((10, 2.0), (11, 5.0), (12, 12.5)):
        t = pd.DataFrame({"ticker": ["AAA"], "fee_pct": [fee], "available": [1e5], "as_of": "x"})
        cache.write_partition("borrow", D[i].isoformat(), t)
    now = fee_history(cache, "AAA", D[12])
    assert now == {"borrow_fee_pct": 12.5, "shares_to_borrow": 100_000, "fee_change": 10.5}
    assert fee_history(cache, "AAA", D[13])["borrow_fee_pct"] is None
    assert fee_history(cache, "BBB", D[12])["borrow_fee_pct"] is None


def test_share_growth_takes_splits_out(cache: ParquetCache) -> None:
    for key, end, n in (("2025Q4", date(2025, 10, 30), 10e6), ("2026Q4", date(2026, 10, 30), 24e6)):
        row = pd.DataFrame({"cik": [7], "name": ["A"], "end": [end], "shares": [n]})
        cache.write_partition("shares", key, row)
    day = date(2026, 12, 21)
    assert share_growth(cache, 7, day, []) == 1.4
    assert share_growth(cache, 7, day, [(date(2026, 3, 2), 2.0)]) == 0.2
    assert share_growth(cache, 8, day, []) is None


def test_the_industry_moves_with_or_without_the_stock(cache: ParquetCache) -> None:
    for t in ("B", "C", "E"):
        cache.write_partition("bars", t, make_bars([10.0] * 95 + [11.0] * 5))
    radar = pd.DataFrame(
        {"ticker": ["A", "B", "C", "E", "F"], "sic": [2834, 2836, 2800, 2834, 7372]}
    )
    m = industry_move(cache, radar, "A", 0.5, D[99])
    assert (m["similar_companies"], m["their_median_return_5"], m["own_return_5"]) == (3, 0.1, 0.5)
    assert industry_move(cache, radar, "F", 0.5, D[99]) == {"known": False}


def test_a_day_that_is_not_over_has_no_price() -> None:
    bars = make_bars([10.0] * 50 + [12.0] * 50, volumes=[1e6] * 50 + [4e6] + [1e6] * 49)
    out = price_on(bars, D[50], D[60])
    assert (out["session"], out["return"], out["volume_ratio"]) == (D[50].isoformat(), 0.2, 4.0)
    assert price_on(bars, D[70], D[60]) == {"known": False}
    weekend = D[50] - timedelta(days=1)
    assert price_on(bars, weekend, D[60])["known"]


def test_days_without_trading_are_in_no_figure_about_a_day(cache: ParquetCache) -> None:
    # Audit 2026-12-23: 1.5x volume after a halt of ten days read as 3x.
    closes, volumes = [10.0] * 85 + [11.0] * 15, [1e6] * 88 + [0.0] * 10 + [1.5e6, 1e6]
    halted = make_bars(closes, volumes=volumes)
    assert price_on(halted, D[98], D[99])["volume_ratio"] == 1.5
    assert price_on(halted, D[90], D[99])["session"] == D[98].isoformat()  # the next that traded
    for t in ("B", "C", "E"):
        cache.write_partition("bars", t, halted)
    radar = pd.DataFrame({"ticker": ["A", "B", "C", "E"], "sic": 2834})
    # Its last five trading days are three weeks: no move of these five sessions.
    assert industry_move(cache, radar, "A", 0.1, D[99]) == {"known": False}
    calm = make_bars([10.0] * 95 + [11.0] * 5)
    for t in ("B", "C", "E"):
        cache.write_partition("bars", t, calm)
    assert industry_move(cache, radar, "A", 0.1, D[99])["their_median_return_5"] == 0.1
    assert industry_move(cache, radar, "A", 0.1, D[100]) == {"known": False}  # nothing tonight


def test_mentions_are_zero_only_when_the_list_was_read(cache: ParquetCache) -> None:
    assert discussion_history(cache, "AAA", D[5]) == {"known": False, "mentions_by_day": {}}
    for i, n in ((3, 4), (4, 9)):
        t = pd.DataFrame({"ticker": ["AAA"], "mentions": [n], "upvotes": 0, "mentions_24h_ago": 0})
        cache.write_partition("heat", D[i].isoformat(), t)
    days = {D[3].isoformat(): 4, D[4].isoformat(): 9}
    assert discussion_history(cache, "AAA", D[5])["mentions_by_day"] == days
    assert set(discussion_history(cache, "BBB", D[5])["mentions_by_day"].values()) == {0}
