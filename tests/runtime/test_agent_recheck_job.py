"""The agent_recheck job and slot reload from the terminal record (P5 Task 10)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, date, datetime

from squeeze_hunter.backtest.cost_model import StockCostModel
from squeeze_hunter.broker.simulator import SimulatorBroker
from squeeze_hunter.decision.source import PositionAction
from tests.fakes.fake_source import (
    FakeRecheck,
    ScriptedSource,
    agent_output,
    agent_runtime,
    agent_slot,
    position,
)

TODAY, PREV = date(2026, 12, 15), date(2026, 12, 14)
AT_0745 = datetime(2026, 12, 15, 12, 45, tzinfo=UTC)


async def test_recheck_job_passes_quotes_and_stores_the_returned_slot(tmp_path):
    fake = FakeRecheck(keep={"ABC": 0.04, "DEF": 0.02})
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    broker = SimulatorBroker(initial_cash=100_000.0, cost_model=StockCostModel())
    broker.last_marks["ABC"] = 10.3
    rc.broker = broker
    rc.plan_slots["agent"] = agent_slot("ABC", "DEF", "GHI", session=PREV)
    out = await rc.agent_recheck(now=AT_0745)
    assert out is not None
    assert fake.calls[0][2] == {"ABC": 10.3, "DEF": None, "GHI": None}
    assert [(r["ticker"], r["target_weight"]) for r in out.rows] == [("ABC", 0.04), ("DEF", 0.02)]
    assert rc.plan_slots["agent"] is out
    assert rc.agent_stack is not None
    assert rc.agent_stack.run_ids.current is not None
    assert rc.agent_stack.run_ids.current.startswith("recheck-20261215-")


async def test_recheck_job_without_broker_passes_no_quotes(tmp_path):
    fake = FakeRecheck(keep={"ABC": 0.04})
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.plan_slots["agent"] = agent_slot("ABC", session=PREV)
    await rc.agent_recheck(now=AT_0745)
    assert fake.calls[0][2] == {"ABC": None}


async def test_recheck_job_fails_closed_on_backstop_and_on_error(tmp_path):
    fake = FakeRecheck(block=True)
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.plan_slots["agent"] = agent_slot("ABC", session=PREV)
    # 50 ms before 07:58 ET + 60 s
    await rc.agent_recheck(now=datetime(2026, 12, 15, 12, 58, 59, 950_000, tzinfo=UTC))
    assert rc.plan_slots["agent"].rows == []
    assert len(fake.calls) == 1
    rc.plan_slots["agent"] = agent_slot("ABC", session=PREV)
    fake.block, fake.raises = False, KeyError("bug")
    assert await rc.agent_recheck_safe(now=AT_0745) is False
    assert rc.plan_slots["agent"].rows == []


async def test_recheck_job_fails_closed_without_equity(tmp_path):
    fake = FakeRecheck(keep={"ABC": 0.04})
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.telemetry.equity_history.clear()
    rc.plan_slots["agent"] = agent_slot("ABC", session=PREV)
    out = await rc.agent_recheck(now=AT_0745)
    assert out is not None
    assert out.rows == []
    assert fake.calls == []


async def test_recheck_job_skips_holidays_and_non_ok_slots(tmp_path):
    fake = FakeRecheck(keep={"ABC": 0.04})
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.plan_slots["agent"] = agent_slot("ABC", session=PREV, status="deadline")
    out = await rc.agent_recheck(now=AT_0745)
    assert out is not None
    assert out.status == "deadline"
    assert await rc.agent_recheck(now=datetime(2026, 12, 25, 12, 45, tzinfo=UTC)) is None
    assert fake.calls == []


async def test_recheck_loads_slot_from_terminal_record_when_memory_is_stale(tmp_path):
    fake = FakeRecheck(keep={"ABC": 0.04})
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    rc.lifecycle_state.positions["B"] = position("B", source="agent", score=0.7)
    rc.plan_slots["agent"] = agent_slot("ABC", session=date(2026, 12, 11))  # stale
    assert rc.agent_stack is not None
    rc.agent_stack.records.write_terminal_plan(
        PREV,
        replace(
            agent_slot("ABC", session=PREV),
            position_actions=[
                PositionAction(
                    ticker="B",
                    action="exit",
                    reason="manual run",
                    run_id="live-20261214-cli",
                    session=PREV,
                )
            ],
        ),
    )
    await rc.agent_recheck(now=AT_0745)
    assert fake.calls[0][0].session == PREV
    assert rc.plan_slots["agent"].rows[0]["recheck"] == "keep"
    assert rc.lifecycle_state.positions["B"]["agent_action"]["action"] == "exit"


async def test_agent_run_picks_up_a_manual_run_recorded_earlier(tmp_path):
    src = ScriptedSource(output=agent_output())
    rc = agent_runtime(tmp_path, src)
    assert rc.agent_stack is not None
    rc.agent_stack.records.write_terminal_plan(PREV, agent_slot("ABC", session=PREV))
    res = await rc.agent_run(now=datetime(2026, 12, 14, 23, 0, tzinfo=UTC))
    assert res is not None
    assert src.calls == []
    assert rc.plan_slots["agent"].session == PREV
    assert rc.plan_slots["agent"].rows[0]["ticker"] == "ABC"


async def test_recheck_fail_closed_supersedes_rows_already_rechecked(tmp_path):
    """Final review D: row ABC finished its recheck ('keep') before the run
    failed closed; live enters nothing, so the replay must not buy ABC."""
    fake = FakeRecheck(raises=KeyError("bug"))
    rc = agent_runtime(tmp_path, ScriptedSource(), recheck=fake)
    assert rc.agent_stack is not None
    records = rc.agent_stack.records
    records.write(
        "agent_rechecks",
        TODAY,
        [
            {
                "run_id": "recheck-early",
                "ticker": "ABC",
                "plan_session": PREV.isoformat(),
                "trade_session": TODAY.isoformat(),
                "status": "ok",
                "decision": "keep",
                "new_weight": None,
                "reason": "fine",
                "ref_price": 10.0,
            }
        ],
        dedup_keys=["ticker", "run_id"],
    )
    rc.plan_slots["agent"] = agent_slot("ABC", "DEF", session=PREV)
    assert await rc.agent_recheck_safe(now=AT_0745) is False
    frame = records.read("agent_rechecks", TODAY)
    last = {r["ticker"]: r for r in frame.to_dict("records")}
    assert set(last) == {"ABC", "DEF"}
    for t in ("ABC", "DEF"):
        assert last[t]["decision"] == ""
        assert last[t]["status"] == "failed_closed:KeyError"
        assert last[t]["plan_session"] == PREV.isoformat()
