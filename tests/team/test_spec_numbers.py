"""Numbers of the design at their edges. Each case here is one that a small
fault put into the code on purpose got past every other test (2026-12-23)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pydantic import TypeAdapter
from scipy.stats import t as student

from squeeze_hunter.config import TeamCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMRequest, LLMResponse
from squeeze_hunter.team import pipeline
from squeeze_hunter.team.agents.call import Short
from squeeze_hunter.team.book import Holding
from squeeze_hunter.team.collect import CollectReport
from squeeze_hunter.team.desk import short_pressure
from squeeze_hunter.team.features import features
from squeeze_hunter.team.fuel import Answered, ShortPosition, holding_sheet
from squeeze_hunter.team.inputs import _entry_row
from squeeze_hunter.team.pipeline import run_team
from squeeze_hunter.team.radar import _breakout
from squeeze_hunter.team.score import episodes, gap
from squeeze_hunter.team.sources.money import company_money
from tests.team.agent_helpers import sent
from tests.team.helpers import make_bars, sessions
from tests.team.test_collect import Bars
from tests.team.test_money import facts, row
from tests.team.test_pipeline import (
    EVENING,
    Brain,
    PartlyDeaf,
    World,
    three_weeks_later,
    two_breakouts,
)
from tests.team.test_score import monthly_at
from tests.team.test_toolbox import reports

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
        rules=TeamCfg().sales,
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
    bars, rules = make_bars(closes), TeamCfg().sales
    sheet = holding_sheet(held(last_price=closes[-1]), None, bars, session, rules=rules)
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


# ------------------------------------------------------------------ evenings
async def test_one_unread_reason_does_not_reopen_an_evening_that_bought(tmp_path: Path) -> None:
    class Partly(Brain):
        async def create(self, request: LLMRequest) -> LLMResponse:
            if request.stage == "catalyst" and "NB" in str(sent(request)):
                raise TimeoutError
            return await super().create(request)

    w = two_breakouts(tmp_path)
    w.brain = Partly()
    w.sources.sec = PartlyDeaf()  # NB without its offering
    assert (await run_team(EVENING, w.deps())).status == "ok"
    assert [o.ticker for o in w.store.orders()] == ["NA"]
    nb = w.store.cards().query("agent == 'portfolio' and ticker == 'NB'")
    assert "reason_unknown" in nb["payload"].iloc[0]
    assert (await run_team(EVENING, w.deps())).status == "already_done"


async def test_data_are_collected_first_for_what_is_held_now(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A closed position is still scored, but its missing prices freeze nothing."""
    asked: list[tuple[set[str], set[str]]] = []
    real = pipeline.collect

    async def spy(*a: Any, held: set[str], also: set[str]) -> CollectReport:
        asked.append((held, also))
        return await real(*a, held=held, also=also)

    monkeypatch.setattr(pipeline, "collect", spy)
    w = World(tmp_path, bars=Bars(three_weeks_later()))
    for day in (3, 4, 5, 8, 9):  # bought on Dec 3 at 11, stopped out on Dec 7
        at = datetime(2026, 12, day, 0, 5, tzinfo=UTC)
        # Later no agent works, or it would buy the fresh breakout again.
        await run_team(at, w.deps() if day == 3 else replace(w.deps(), client=None))
    assert ["NA" in held for held, _ in asked] == [False, True, True, True, False]
    assert "NA" in asked[-1][1]


def test_a_holding_rests_on_its_own_last_row_before_the_purchase() -> None:
    rows = [(D[1], "X", 1), (D[3], "X", 2), (D[4], "Y", 3), (D[5], "X", 4), (D[9], "X", 5)]
    history = pd.DataFrame(rows, columns=["session", "ticker", "n"])
    row = _entry_row(history, "X", D[5])
    assert row is not None
    assert row["n"] == 2
    assert _entry_row(history, "Z", D[5]) is None


def test_the_day_of_the_report_belongs_to_the_time_before_it(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    reports(cache, **{f"d{D[80]}": 1e6})
    bars = make_bars([10.0] * 80 + [30.0] + [10.0] * 19, volumes=[1.0] * 80 + [1e9] + [1e6] * 19)
    p = short_pressure(cache, "AAA", bars, D[80], D[99])
    assert p["shorts_loss_now"] == pytest.approx(-2 / 3, abs=0.001)
    assert p["volume_since_report_vs_short"] == 19.0


def test_a_long_sentence_is_cut_and_not_refused() -> None:
    assert TypeAdapter(Short).validate_python("x" * 400) == "x" * 300
