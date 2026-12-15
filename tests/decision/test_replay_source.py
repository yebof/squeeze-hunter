"""P6 Task 3: ReplaySource over recorded terminal plans."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.replay_source import MissingTerminalRecordError, ReplaySource
from squeeze_hunter.decision.source import PlanSlot, PositionAction, SourceContext
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.records import RecordStore
from squeeze_hunter.trading_calendar import next_session
from tests.fakes.fake_source import position

D = date(2026, 8, 3)
AS_OF = datetime(2026, 8, 3, 22, 0, tzinfo=UTC)
ROW = {
    "ticker": "AAA",
    "score": 0.72,
    "setup_type": "CAR",
    "target_weight": 0.04,
    "run_id": "r1",
    "report_id": "rep1",
    "invalidation_price": 9.0,
    "horizon_sessions": 10,
    "decision_close": 10.0,
    "limit_price": 10.3,
    "conviction": 0.72,
    "rationale": "squeeze",
}


def _ctx(cache, book=None):
    return SourceContext(
        BacktestProvider(cache=cache, clock=Clock(now=AS_OF)),
        cache,
        Settings(),
        ["AAA", "BBB"],
        LifecycleState(positions=dict(book or {})),
        100_000.0,
        False,
    )


def _slot(status="ok", rows=None, actions=(), session=D, threshold=0.6):
    return PlanSlot(
        source="agent",
        session=session,
        status=status,
        score_threshold=threshold,
        rows=list(rows or []),
        position_actions=list(actions),
    )


def _recheck(
    rs, plan_session, ticker, decision, *, new_weight=None, ref_price=None, run_id="r1", status="ok"
):
    rs.write(
        "agent_rechecks",
        next_session(plan_session),
        [
            {
                "run_id": run_id,
                "ticker": ticker,
                "plan_session": plan_session.isoformat(),
                "trade_session": next_session(plan_session).isoformat(),
                "decision": decision,
                "new_weight": new_weight,
                "reason": "",
                "ref_price": ref_price,
                "status": status,
            }
        ],
        dedup_keys=["ticker", "run_id"],
    )


async def test_replay_raises_on_session_without_terminal_record(tmp_path):
    cache = ParquetCache(root=tmp_path)
    with pytest.raises(MissingTerminalRecordError) as e:
        await ReplaySource(RecordStore(cache, "live")).decide(D, AS_OF, _ctx(cache))
    assert e.value.session == D
    assert e.value.namespace == "live"


@pytest.mark.parametrize(
    "status", ["failed:interrupted", "budget_exhausted", "killswitch", "deadline", "not_run"]
)
async def test_replay_non_ok_status_yields_no_entries_but_keeps_review_actions(tmp_path, status):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "live")
    rs.write_terminal_plan(
        D, _slot(status, actions=[PositionAction("HTZ", "exit", "review_exit", "r1", D)])
    )
    book = {"HTZ": position("HTZ", source="agent", score=0.7)}
    out = await ReplaySource(rs).decide(D, AS_OF, _ctx(cache, book))
    assert out.candidates.empty
    assert out.status == status
    assert out.source == "agent"
    assert out.position_actions["HTZ"].action == "exit"


async def test_replay_counts_sessions_per_status(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "sim-x")
    days = [date(2026, 8, 3), date(2026, 8, 4), date(2026, 8, 5)]
    rs.write_terminal_plan(days[0], _slot(session=days[0]))
    rs.write_terminal_plan(days[1], _slot(session=days[1]))
    rs.write_terminal_plan(days[2], _slot("budget_exhausted", session=days[2]))
    src = ReplaySource(rs)
    for d in days:
        await src.decide(d, AS_OF, _ctx(cache))
    assert dict(src.status_counts) == {"ok": 2, "budget_exhausted": 1}


async def test_replay_live_cancels_rows_without_completed_recheck(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "live")
    rs.write_terminal_plan(D, _slot(rows=[ROW]))
    src = ReplaySource(rs)
    out = await src.decide(D, AS_OF, _ctx(cache))
    assert out.candidates.empty
    assert src.recheck_drops == [(D, "AAA", "recheck_missing")]


async def test_replay_failed_recheck_row_drops_with_its_status(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "live")
    rs.write_terminal_plan(D, _slot(rows=[ROW]))
    _recheck(rs, D, "AAA", "", status="deadline")
    src = ReplaySource(rs)
    out = await src.decide(D, AS_OF, _ctx(cache))
    assert out.candidates.empty
    assert src.recheck_drops == [(D, "AAA", "recheck_deadline")]


async def test_replay_applies_recorded_recheck_shrink(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "live")
    rs.write_terminal_plan(D, _slot(rows=[ROW]))
    _recheck(rs, D, "AAA", "shrink", new_weight=0.02, ref_price=10.2)
    _recheck(rs, date(2026, 7, 31), "AAA", "cancel", run_id="r0")  # older plan: ignored
    src = ReplaySource(rs)
    out = await src.decide(D, AS_OF, _ctx(cache))
    assert out.candidates.iloc[0]["target_weight"] == pytest.approx(0.02)
    assert out.candidates.iloc[0]["limit_price"] == pytest.approx(10.3)
    assert src.planned[D] == ("AAA",)


async def test_replay_sim_namespace_needs_no_recheck(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "sim-x")
    rs.write_terminal_plan(D, _slot(rows=[ROW]))
    out = await ReplaySource(rs).decide(D, AS_OF, _ctx(cache))
    assert out.candidates.iloc[0]["target_weight"] == pytest.approx(0.04)


async def test_replay_held_scores_come_only_from_evidence_ok_reviews_of_agent_positions(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "sim-x")
    rs.write_terminal_plan(D, _slot())
    rs.write(
        "agent_reviews",
        D,
        [
            {"run_id": "r1", "ticker": "HTZ", "conviction": 0.55, "evidence_ok": True},
            {"run_id": "r1", "ticker": "CAR", "conviction": 0.9, "evidence_ok": False},
            {"run_id": "r1", "ticker": "GME", "conviction": 0.8, "evidence_ok": True},
        ],
        dedup_keys=["ticker", "run_id"],
    )
    book = {
        t: position(t, source="factor" if t == "GME" else "agent", score=0.7)
        for t in ("HTZ", "CAR", "GME")
    }
    out = await ReplaySource(rs).decide(D, AS_OF, _ctx(cache, book))
    assert out.held_scores == {"HTZ": 0.55}


async def test_replay_uses_recorded_threshold_and_gate_universe(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "sim-x")
    rs.write_terminal_plan(D, _slot(rows=[ROW | {"ticker": "ZZZ"}]))
    book = {"HTZ": position("HTZ", source="agent", score=0.7)}
    out = await ReplaySource(rs).decide(D, AS_OF, _ctx(cache, book))
    assert out.score_threshold == 0.6
    assert out.gate_universe == {"AAA", "BBB", "ZZZ", "HTZ"}


async def test_replay_plan_row_missing_a_required_column_is_loud(tmp_path):
    cache = ParquetCache(root=tmp_path)
    rs = RecordStore(cache, "sim-x")
    bad = {k: v for k, v in ROW.items() if k != "setup_type"}
    rs.write_terminal_plan(D, _slot(rows=[bad]))
    with pytest.raises(ValueError, match="setup_type"):
        await ReplaySource(rs).decide(D, AS_OF, _ctx(cache))
