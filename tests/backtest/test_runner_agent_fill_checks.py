"""Phase 4 Task 19: the runner applies the agent fill-time checks at the next
open. The entry is decided on Mon 2024-06-03 (close 100) and fills, or not,
at the Tue 2024-06-04 open."""

from __future__ import annotations

from datetime import date

import pytest

from tests.backtest.test_runner_session_alignment import _bar, _sessions
from tests.backtest.test_runner_source import _agent_run
from tests.fakes.scripted_source import ScriptedSource, agent_output, agent_row

D0 = date(2024, 6, 3)


def _bars(day1_open: float):
    d = _sessions("2024-06-03", 4)
    return [
        _bar(
            t,
            *(
                (day1_open, day1_open + 1, day1_open - 1, day1_open)
                if i == 1
                else (100, 101, 99, 100)
            ),
        )
        for i, t in enumerate(d)
    ]


async def _buys(tmp_path, day1_open: float, **row_over):
    src = ScriptedSource({D0: agent_output([agent_row() | row_over])})
    res = await _agent_run(tmp_path, src, n=4, end="2024-06-06", bars=_bars(day1_open))
    log = res.trade_log
    return log if log.empty else log[log["side"] == "buy"]


async def test_runner_skips_agent_entry_when_open_gaps_above_15_percent(tmp_path) -> None:
    assert (await _buys(tmp_path / "a", 116.0)).empty


async def test_runner_fills_agent_entry_within_the_gap_limit(tmp_path) -> None:
    buys = await _buys(tmp_path / "b", 114.0)
    assert len(buys) == 1
    assert buys.iloc[0]["ts"].date() == date(2024, 6, 4)
    assert buys.iloc[0]["price"] == pytest.approx(114.0, rel=0.01)


async def test_runner_skips_agent_entry_at_or_below_invalidation(tmp_path) -> None:
    assert (await _buys(tmp_path / "c", 95.0, invalidation_price=95.0)).empty


async def test_runner_treats_a_non_marketable_agent_limit_as_unfilled(tmp_path) -> None:
    assert (await _buys(tmp_path / "d", 100.0, limit_price=99.0)).empty
    assert len(await _buys(tmp_path / "e", 100.0, limit_price=101.0)) == 1
