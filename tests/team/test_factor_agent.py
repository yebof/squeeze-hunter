"""The monthly factor manager (spec 2026-12-22 §5.6)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from pydantic import ValidationError

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.agents.factor.agent import Proposal, column_report, propose_change
from squeeze_hunter.team.evolve import Evolution, evolve
from squeeze_hunter.team.history import DOMAIN
from squeeze_hunter.team.radar import load_radar
from squeeze_hunter.team.versions import Versions
from tests.fakes.fake_llm import FakeLLMClient
from tests.team.agent_helpers import REPO, make_deps, reply, sent
from tests.team.test_improve import GOOD

V1 = load_radar(REPO / "config" / "radar.yml")
NOW = datetime(2026, 12, 3, 0, 5, tzinfo=UTC)
TODAY = date(2026, 12, 2)


def answer(**over: Any) -> Any:
    return reply(
        {
            "change": "weight",
            "column": "momentum_20",
            "new_weight": 5,
            "hypothesis": "momentum helps",
            "cites": [],
        }
        | over
    )


# --------------------------------------------------------------------- agent
def test_the_report_shows_fifths_by_age() -> None:
    f = column_report(GOOD, V1, date(2026, 12, 2))
    assert f["momentum_20.weight"] == 0
    fifths = [f[f"momentum_20.fifth_{i}"] for i in range(1, 6)]
    assert fifths == sorted(fifths)
    assert f["momentum_20.years_top_beats_bottom"] == "9 of 9"
    assert f["si_shares.weight"] == 3
    assert "momentum_20.last_year_fifth_5" in f


async def test_a_proposal_names_one_new_weight(tmp_path: Path) -> None:
    client = FakeLLMClient([answer()])
    p = await propose_change(make_deps(tmp_path, client), GOOD, V1, {"scoreboard.all": "x"}, [])
    assert p is not None
    assert (p.weights["momentum_20"], p.weights["si_shares"]) == (5, 3)
    facts = sent(client.requests[0])["facts"]
    assert facts["scoreboard.all"] == "x"
    assert facts["earlier_trials"] == []


@pytest.mark.parametrize(
    "over",
    [
        {"change": "none", "column": None, "new_weight": None},
        {"column": "si_shares", "new_weight": 3},  # already so
        {"column": None},
    ],
)
async def test_no_real_change_is_a_valid_answer(tmp_path: Path, over: dict[str, Any]) -> None:
    client = FakeLLMClient([answer(**over)])
    assert await propose_change(make_deps(tmp_path, client), GOOD, V1, {}, []) is None


@pytest.mark.parametrize("over", [{"column": "max_positions"}, {"new_weight": 6}, {"stop": 0.9}])
def test_a_proposal_cannot_reach_a_limit(over: dict[str, Any]) -> None:
    base = {
        "change": "weight",
        "column": "momentum_20",
        "new_weight": 1,
        "hypothesis": "h",
        "cites": [],
    }
    with pytest.raises(ValidationError):
        Proposal.model_validate(base | over)


# -------------------------------------------------------------------- evolve
def job(tmp_path: Path, client: Any, **over: Any) -> Evolution:
    cache = ParquetCache(root=tmp_path)
    if not cache.path_for(DOMAIN, "all").exists():
        cache.write_partition(DOMAIN, "all", GOOD)
    deps = make_deps(tmp_path, client, TODAY)
    base: dict[str, Any] = {
        "agents": deps,
        "cache": cache,
        "versions": Versions(tmp_path, REPO / "config" / "radar.yml"),
        "session": TODAY,
        "now": NOW,
        "monthly": True,
        "mode": "auto",
        "adopt_events": [],
        "scores": {},
        "shadow": pd.DataFrame(columns=["session", "version", "ticker"]),
        "bars": {},
        "delisted": {},
    }
    return Evolution(**(base | over))


async def test_a_passed_change_is_adopted_without_asking(tmp_path: Path) -> None:
    j = job(tmp_path, FakeLLMClient([answer()]))
    notes = await evolve(j)
    assert j.versions.active().weights["momentum_20"] == 5
    assert [e["event"] for e in j.versions.events()] == ["proposed", "tested", "adopted"]
    assert any("第 2 版" in n and "team revert" in n for n in notes)


async def test_in_approve_mode_it_waits_for_the_owner(tmp_path: Path) -> None:
    j = job(tmp_path, FakeLLMClient([answer()]), mode="approve")
    notes = await evolve(j)
    assert j.versions.active().version == 1
    assert any("team adopt" in n for n in notes)
    later = job(tmp_path, FakeLLMClient([]), monthly=False, mode="approve", adopt_events=[NOW])
    await evolve(later)
    assert later.versions.active().version == 2


async def test_a_failed_change_leaves_the_radar_alone(tmp_path: Path) -> None:
    j = job(tmp_path, FakeLLMClient([answer(column="si_change")]))
    notes = await evolve(j)
    assert j.versions.active().version == 1
    assert [e["event"] for e in j.versions.events()] == ["proposed", "tested"]
    assert any("没有通过" in n for n in notes)


async def test_nothing_else_is_adopted_during_a_trial(tmp_path: Path) -> None:
    await evolve(job(tmp_path, FakeLLMClient([answer()])))
    j = job(tmp_path, FakeLLMClient([answer(column="near_high", new_weight=2)]))
    await evolve(j)
    assert j.versions.active().version == 2
    assert j.versions.on_trial()


async def test_an_ordinary_evening_costs_no_call(tmp_path: Path) -> None:
    client = FakeLLMClient([])
    assert await evolve(job(tmp_path, client, monthly=False)) == []
    assert client.requests == []


async def test_without_history_there_is_no_proposal(tmp_path: Path) -> None:
    ParquetCache(root=tmp_path).write_partition(DOMAIN, "all", GOOD.head(50))
    notes = await evolve(job(tmp_path, FakeLLMClient([])))
    assert any("历史数据不够" in n for n in notes)


async def test_a_failed_call_leaves_the_radar_alone(tmp_path: Path) -> None:
    j = job(tmp_path, FakeLLMClient([TimeoutError()]))
    assert await evolve(j) == []
    assert j.versions.events() == []
