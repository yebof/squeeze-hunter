"""Phase 2 Task 20: the runner applies agent decisions at the next open
(spec 2026-12-12 §6.3 item 3). Days d0..d5 are Mon 2024-06-03 to Mon
2024-06-10; the agent entry fills at the d1 open."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PositionAction, SourceOutput
from tests.backtest.test_runner_session_alignment import _bar, _run_full, _sessions, _write
from tests.backtest.test_runner_source import _agent_run
from tests.fakes.scripted_source import ScriptedSource, agent_output, agent_row


def _bars(d, day3=(104, 106, 103, 105)):
    return [_bar(t, *(day3 if i == 3 else (100, 101, 99, 100))) for i, t in enumerate(d)]


ENTRY = {date(2024, 6, 3): agent_output([agent_row()])}


def _factor(score: float, held: dict[str, float]) -> SourceOutput:
    return SourceOutput(
        source="factor",
        status="ok",
        candidates=pd.DataFrame([{"ticker": "GME", "score": score, "setup_type": "CAR"}]),
        position_actions={},
        held_scores=held,
        gate_universe=frozenset({"GME"}),
        score_threshold=3.0,
    )


async def test_runner_applies_agent_actions_at_next_open(tmp_path) -> None:
    act = PositionAction("GME", "exit", "thesis broken", "run-2", date(2024, 6, 5))
    src = ScriptedSource(
        ENTRY | {date(2024, 6, 5): agent_output([], actions={"GME": act}, held_scores={"GME": 0.8})}
    )
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    sells = res.trade_log[res.trade_log["side"] == "sell"]
    assert len(sells) == 1
    assert (sells.iloc[0]["reason"], sells.iloc[0]["ts"].date()) == ("agent_exit", date(2024, 6, 6))
    assert sells.iloc[0]["price"] == pytest.approx(104.0, rel=0.01)  # the d3 open, not the d2 close


async def test_runner_agent_scores_refreshed_at_t_plus_1_only(tmp_path) -> None:
    # 0.8 -> 0.2 is a 75% decay.
    src = ScriptedSource(ENTRY | {date(2024, 6, 5): agent_output([], held_scores={"GME": 0.2})})
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    sells = res.trade_log[res.trade_log["side"] == "sell"]
    assert (sells.iloc[0]["reason"], sells.iloc[0]["ts"].date()) == (
        "signal_decay_75",
        date(2024, 6, 6),
    )


async def test_runner_agent_trim_logged_as_partial(tmp_path) -> None:
    act = PositionAction("GME", "trim", "take profit", "run-2", date(2024, 6, 5))
    src = ScriptedSource(ENTRY | {date(2024, 6, 5): agent_output([], actions={"GME": act})})
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    sell = res.trade_log[res.trade_log["side"] == "sell"].iloc[0]
    assert (sell["reason"], bool(sell["partial"]), sell["qty"]) == ("agent_trim", True, 20)
    assert (res.final_book["GME"]["qty"], res.final_book["GME"]["agent_trimmed"]) == (20, True)


async def test_runner_ignores_agent_actions_for_factor_positions(tmp_path) -> None:
    act = PositionAction("GME", "exit", "not mine", "run-2", date(2024, 6, 5))
    src = ScriptedSource(
        {
            date(2024, 6, 3): _factor(99.0, {}),
            date(2024, 6, 5): agent_output([], actions={"GME": act}),
        }
    )
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    assert res.trade_log[res.trade_log["side"] == "sell"].empty
    assert "agent_action" not in res.final_book["GME"]


async def test_runner_factor_scores_still_refresh_same_bar(tmp_path) -> None:
    src = ScriptedSource(
        {
            date(2024, 6, 3): _factor(99.0, {"GME": 99.0}),
            date(2024, 6, 5): _factor(10.0, {"GME": 10.0}),
        }
    )
    res = await _agent_run(tmp_path, src, bars=_bars(_sessions("2024-06-03", 6)))
    sells = res.trade_log[res.trade_log["side"] == "sell"]
    assert (sells.iloc[0]["reason"], sells.iloc[0]["ts"].date()) == (
        "signal_decay_75",
        date(2024, 6, 5),
    )


async def test_runner_force_exits_agent_position_after_five_sessions_without_bars(
    tmp_path,
) -> None:
    d = _sessions("2024-06-03", 4)  # bars Mon 3 .. Thu 6 only
    bars = [_bar(t, 100, 101, 99, 100) for t in d[:3]] + [_bar(d[3], 100, 102, 99, 101)]
    res = await _agent_run(tmp_path, ScriptedSource(ENTRY), end="2024-06-14", bars=bars)
    sells = res.trade_log[res.trade_log["side"] == "sell"]
    assert len(sells) == 1
    # The 5th session without a bar.
    assert (sells.iloc[0]["reason"], sells.iloc[0]["ts"].date()) == ("no_data", date(2024, 6, 13))
    assert sells.iloc[0]["price"] == pytest.approx(101.0, rel=0.01)  # the last mark
    assert "GME" not in res.final_book


async def test_runner_keeps_factor_position_without_bars(tmp_path) -> None:
    d = _sessions("2024-06-03", 4)
    cache = ParquetCache(root=tmp_path)
    _write(cache, [_bar(t, 100, 101, 99, 100) for t in d])
    res = await _run_full(cache, "2024-06-03", "2024-06-14")
    assert res.trade_log[res.trade_log["side"] == "sell"].empty
    assert "GME" in res.final_book
