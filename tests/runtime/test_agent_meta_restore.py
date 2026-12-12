"""Phase 2 Task 25: agent meta is validated when the snapshot is restored
(spec 2026-12-12 §6.3)."""

from __future__ import annotations

import json
from datetime import date

from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.execution.decisions import MarkSnapshot, StopParams, decide_exit
from squeeze_hunter.runtime import RuntimeContext
from tests.execution.test_agent_exits import _agent_meta
from tests.execution.test_entry_meta_parity import AGENT_D


def _rc(tmp_path) -> RuntimeContext:
    return RuntimeContext(
        cache=ParquetCache(tmp_path), settings=Settings(), tickers=["GME"], mode="sim"
    )


def _roundtrip(rc) -> dict:
    return json.loads(json.dumps(rc._snapshot(), default=str))


def test_exit_request_survives_restart(tmp_path) -> None:
    old = _rc(tmp_path)
    old.lifecycle_state.positions["GME"] = _agent_meta(
        agent_action={"action": "exit", "session": date(2026, 6, 9), "run_id": "run-2"}
    )
    new = _rc(tmp_path)
    new._restore(_roundtrip(old))
    meta = new.lifecycle_state.positions["GME"]
    assert meta["agent_action"]["session"] == date(2026, 6, 9)
    params = StopParams.from_settings(new.settings)
    assert decide_exit(meta, MarkSnapshot.from_quote(100.0), params).reason == "agent_exit"


def test_restore_drops_corrupt_agent_meta_and_stops_still_run(tmp_path) -> None:
    corrupt = {
        "agent_stop_price": "abc",
        "horizon_sessions": "x",
        "agent_action": {"action": 5},
        "current_score": "nan",
    }
    rc = _rc(tmp_path)
    rc._restore({"positions": {"GME": _agent_meta() | corrupt}})
    meta = rc.lifecycle_state.positions["GME"]
    assert not {"agent_stop_price", "horizon_sessions", "agent_action"} & meta.keys()
    params = StopParams.from_settings(rc.settings)
    assert decide_exit(meta, MarkSnapshot.from_quote(87.0), params).reason == "hard_stop"


def test_restored_planned_entry_keeps_agent_fields(tmp_path) -> None:
    old = _rc(tmp_path)
    old.planned_entries = [AGENT_D]
    new = _rc(tmp_path)
    new._restore(_roundtrip(old))
    assert new.planned_entries == [AGENT_D]
