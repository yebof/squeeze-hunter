"""The technical agent (spec 2026-12-22 §5.3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.team.agents.technical.agent import technical_cards, technical_facts
from tests.fakes.fake_llm import FakeLLMClient
from tests.team.agent_helpers import make_deps, reply, sent
from tests.team.helpers import make_bars, sessions

D = sessions(300)


def bars() -> pd.DataFrame:
    """Flat at 10 for 270 sessions, a breakout to 12 on 4x volume, then 12."""
    return make_bars([10.0] * 270 + [12.0] * 10, volumes=[1e6] * 270 + [4e6] + [1e6] * 9)


def view(ticker: str, p: float = 0.2) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "setup": "fair",
        "timing": "now",
        "extended": False,
        "reason": "clean base",
        "p_double": p,
        "cites": [],
    }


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


async def ask(tmp_path: Path, answer: Any, names: tuple[str, ...] = ("GME", "CAR")) -> Any:
    client = FakeLLMClient([reply({"names": answer})])
    facts = {n: technical_facts(bars(), D[272], D[270]) for n in names}
    cards = await technical_cards(make_deps(tmp_path, client, D[272]), facts)
    return cards, client


async def test_one_call_for_all_names(tmp_path: Path) -> None:
    cards, client = await ask(tmp_path, [view("GME"), view("CAR", 0.05)])
    assert len(client.requests) == 1
    assert {t: c.p_double for t, c in cards.items()} == {"GME": 0.2, "CAR": 0.05}
    assert cards["GME"].payload["timing"] == "now"
    facts = sent(client.requests[0])["facts"]
    assert facts["base_rate"] == 0.14
    assert "CAR.return_20" in facts


async def test_a_name_left_out_of_the_answer_is_failed(tmp_path: Path) -> None:
    cards, _ = await ask(tmp_path, [view("GME")])
    assert (cards["GME"].status, cards["CAR"].status) == ("ok", "failed")


async def test_unknown_and_repeated_tickers_are_dropped(tmp_path: Path) -> None:
    cards, _ = await ask(tmp_path, [view("GME"), view("GME", 0.9), view("ZZZ"), view("CAR")])
    assert set(cards) == {"GME", "CAR"}
    assert cards["GME"].p_double == 0.2


async def test_a_rejected_answer_rejects_every_card(tmp_path: Path) -> None:
    cards, _ = await ask(tmp_path, [view("GME", 7.0)])
    assert {c.status for c in cards.values()} == {"rejected"}


async def test_no_names_no_call(tmp_path: Path) -> None:
    client = FakeLLMClient([])
    assert await technical_cards(make_deps(tmp_path, client), {}) == {}
