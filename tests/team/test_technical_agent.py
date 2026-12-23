"""The technical agent (spec 2026-12-22 §5.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.config import TeamAgentsCfg
from squeeze_hunter.team.agents.technical.agent import technical_cards
from squeeze_hunter.team.agents.technical.facts import technical_facts, weekly_closes
from squeeze_hunter.team.desk import Desk
from tests.fakes.fake_llm import FakeLLMClient
from tests.team.agent_helpers import Dutiful, make_deps, reply, sent, step
from tests.team.helpers import make_bars, sessions

D = sessions(300)
ASKED = TeamAgentsCfg(chart_by_script=False)


def bars() -> pd.DataFrame:
    """Flat at 10 for 270 sessions, a breakout to 12 on 4x volume, then 12."""
    return make_bars([10.0] * 270 + [12.0] * 10, volumes=[1e6] * 270 + [4e6] + [1e6] * 9)


def view(ticker: str, **steps: str) -> dict[str, Any]:
    names = ("volatility", "breakout_day", "follow_through", "extension", "shape")
    chain = {n: step(steps.get(n, "for")) for n in names}
    return {"ticker": ticker, **chain, "reason": "clean base", "cites": []}


def test_facts_are_plain_numbers_about_the_move() -> None:
    f = technical_facts(bars(), D[272], D[270])
    assert f["sessions_since_breakout"] == 2
    assert f["breakout_volume_ratio"] == 4.0
    assert f["breakout_day_return"] == 0.2
    assert f["volume_ratio_since"] == pytest.approx(1.0, abs=0.15)
    assert (f["return_5"], f["return_20"], f["return_60"]) == (0.2, 0.2, 0.2)
    assert f["range_position_252"] == 1.0
    assert f["above_average_20"] == pytest.approx(12 / 10.3 - 1, abs=0.001)
    assert 0 < f["up_volume_share_20"] < 1


def test_facts_use_only_bars_up_to_the_session() -> None:
    b = bars()
    later = b.copy()
    later.loc[later.session > D[272], ["close", "volume"]] = [99.0, 9e9]
    assert technical_facts(b, D[272], D[270]) == technical_facts(later, D[272], D[270])


def test_a_name_without_a_breakout_has_no_breakout_numbers() -> None:
    f = technical_facts(bars(), D[260], None)
    assert f["sessions_since_breakout"] is None
    assert f["breakout_volume_ratio"] is None
    assert f["breakout_day_return"] is None


def test_short_history_gives_none_not_nan() -> None:
    f = technical_facts(make_bars([10.0] * 30), D[29], None)
    assert f["return_60"] is None
    assert f["return_5"] == 0.0


def test_the_weekly_shape_has_no_price() -> None:
    w = weekly_closes(bars(), D[272])
    assert (len(w), w[-1]) == (26, 100.0)
    assert w[0] == pytest.approx(10 / 12 * 100, abs=0.1)


def test_facts_leave_out_days_without_trading() -> None:
    # Audit 2026-12-23: a halt lowered the usual volume and the volatility.
    b = bars()
    halt = b.session.isin(D[255:267])
    b.loc[halt, "volume"] = 0.0
    f, whole = technical_facts(b, D[272], D[270]), technical_facts(bars(), D[272], D[270])
    for name in ("breakout_volume_ratio", "volume_ratio_since", "daily_volatility_60"):
        assert f[name] == whole[name]
    b.loc[halt, "close"] = 99.0  # whatever stands there
    assert technical_facts(b, D[272], D[270]) == f
    assert weekly_closes(b, D[272]) == weekly_closes(bars(), D[272])
    b.loc[b.session == D[271], "volume"] = 0.0
    assert technical_facts(b, D[272], D[270])["sessions_since_breakout"] == 2  # days, not bars


async def ask(tmp_path: Path, answer: Any, names: tuple[str, ...] = ("GME", "CAR")) -> Any:
    client = Dutiful([reply({"names": answer})])
    facts = {n: technical_facts(bars(), D[272], D[270]) for n in names}
    cards = await technical_cards(make_deps(tmp_path, client, D[272], agents=ASKED), facts, Desk())
    return cards, client


async def test_one_call_for_all_names_with_the_scripts_verdicts(tmp_path: Path) -> None:
    cards, client = await ask(tmp_path, [view("GME"), view("CAR")])
    assert len(client.requests) == 1
    facts = sent(client.requests[0])["facts"]
    assert facts["GME.verdict.breakout_day"] == "for"  # +20% on the day
    assert "CAR.return_20" in facts
    assert cards["GME"].p_double is None


async def test_the_script_overrules_a_kinder_verdict_and_accepts_a_stricter_one(
    tmp_path: Path,
) -> None:
    # Under 3% a day, and the volume is gone: twice `for` cannot stand.
    cards, _ = await ask(
        tmp_path, [view("GME"), view("CAR", breakout_day="against", shape="against")]
    )
    gme, car = cards["GME"].payload, cards["CAR"].payload
    assert gme["steps"]["volatility"] == gme["steps"]["follow_through"] == "against"
    assert gme["stricter"] == {}
    assert (car["setup"], car["verdict"]) == ("weak", "against")
    assert car["stricter"] == {"breakout_day": "against"}


async def test_an_answer_without_the_compulsory_tool_is_sent_back_once(tmp_path: Path) -> None:
    answer = reply({"names": [view("GME")]})
    facts = {"GME": technical_facts(bars(), D[272], D[270])}
    lazy = FakeLLMClient([answer, answer])
    cards = await technical_cards(make_deps(tmp_path, lazy, D[272], agents=ASKED), facts, Desk())
    assert cards["GME"].status == "rejected"
    assert len(lazy.requests) == 2
    assert "similar_breakouts for GME" in lazy.requests[1].messages[-1]["content"]


async def test_a_name_left_out_of_the_answer_is_failed(tmp_path: Path) -> None:
    cards, _ = await ask(tmp_path, [view("GME")])
    assert (cards["GME"].status, cards["CAR"].status) == ("ok", "failed")


async def test_unknown_and_repeated_tickers_are_dropped(tmp_path: Path) -> None:
    twice = view("GME", shape="against")
    cards, _ = await ask(tmp_path, [view("GME"), twice, view("ZZZ"), view("CAR")])
    assert set(cards) == {"GME", "CAR"}
    assert cards["GME"].payload["steps"]["shape"] == "for"


async def test_a_rejected_answer_rejects_every_card(tmp_path: Path) -> None:
    cards, _ = await ask(tmp_path, [view("GME", shape="maybe")])
    assert {c.status for c in cards.values()} == {"rejected"}


async def test_no_names_no_call(tmp_path: Path) -> None:
    client = FakeLLMClient([])
    assert await technical_cards(make_deps(tmp_path, client), {}, Desk()) == {}


async def test_the_script_draws_the_card_unless_the_agent_is_asked_for(tmp_path: Path) -> None:
    # Blind test of 2026-12-22: three models agreed with the script on nine
    # charts of ten and ranked the winners no better, so nobody is paid for it.
    client = FakeLLMClient([])
    deps = make_deps(tmp_path, client, D[272])
    assert deps.cfg.agents.chart_by_script
    facts = {n: technical_facts(bars(), D[272], D[270]) for n in ("GME", "CAR")}
    cards = await technical_cards(deps, facts, Desk())
    assert client.requests == []
    gme = cards["GME"]
    assert (gme.status, gme.p_double) == ("ok", None)
    assert gme.payload["steps"]["breakout_day"] == "for"
    assert gme.payload["steps"]["volatility"] == "against"
    assert (gme.payload["setup"], gme.payload["verdict"]) == ("weak", "against")
    assert gme.payload["numbers"]["breakout_day_return"] == 0.2
    # The manager and the look back read the same fields from either card.
    asked, _ = await ask(tmp_path, [view("GME"), view("CAR")])
    assert gme.payload.keys() == asked["GME"].payload.keys()
    assert gme.payload["steps"].keys() == asked["GME"].payload["steps"].keys()
