"""Phase 2 Task 18: the namespaced, session-keyed record store (spec 2026-12-12 §9)."""

from __future__ import annotations

from datetime import date

import pytest

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.records import RecordStore
from tests.decision.test_source import ROW

D = date(2026, 6, 9)
SLOT = PlanSlot(source="agent", session=D, status="ok", score_threshold=0.6, rows=[ROW])


def test_record_store_rejects_bad_namespace_and_unknown_kind(tmp_path) -> None:
    cache = ParquetCache(tmp_path)
    for ns in ("LIVE", "sim-", "sim-../x", "prod", ""):
        with pytest.raises(ValueError, match="namespace"):
            RecordStore(cache, ns)
    store = RecordStore(cache, "sim-run1")
    with pytest.raises(ValueError, match="kind"):
        store.write("trades", D, [{"a": 1}], dedup_keys=["a"])
    with pytest.raises(ValueError, match="write_terminal_plan"):
        store.write("agent_plans", D, [{"a": 1}], dedup_keys=["a"])


def test_record_store_writes_session_keyed_partition(tmp_path) -> None:
    cache = ParquetCache(tmp_path)
    store = RecordStore(cache, "live")
    for _ in range(2):
        store.write(
            "agent_calls", D, [{"call_id": "c1", "stage": "triage"}], dedup_keys=["call_id"]
        )
    store.write("agent_calls", D, [], dedup_keys=["call_id"])
    assert (tmp_path / "agent_calls" / "live__2026-06-09.parquet").is_file()
    assert len(store.read("agent_calls", D)) == 1
    assert RecordStore(cache, "sim-run1").read("agent_calls", D).empty
    assert store.namespace == "live"
    for kind in ("social_labels", "agent_plan_drops", "agent_runs", "entry_fills"):
        store.write(kind, D, [{"k": 1}], dedup_keys=["k"])  # every later-phase kind is registered


def test_terminal_plan_is_atomic_and_write_once(tmp_path) -> None:
    store = RecordStore(ParquetCache(tmp_path), "live")
    store.write_terminal_plan(D, SLOT)
    assert store.read_terminal_plan(D) == SLOT
    with pytest.raises(FileExistsError):
        store.write_terminal_plan(D, SLOT)
    assert store.read_terminal_plan(date(2026, 6, 10)) is None
    assert not list((tmp_path / "agent_plans").glob("*.tmp"))
    with pytest.raises(ValueError, match="session"):
        store.write_terminal_plan(date(2026, 6, 10), SLOT)


def test_team_record_kinds_are_registered_under_the_team_namespace(tmp_path):
    store = RecordStore(ParquetCache(root=tmp_path), "team")
    for kind in (
        "team_radar",
        "team_cards",
        "team_decisions",
        "team_orders",
        "team_exits",
        "team_runs",
    ):
        store.write(kind, date(2026, 12, 14), [{"ticker": "GME", "v": 1}], dedup_keys=["ticker"])
        assert len(store.read(kind, date(2026, 12, 14))) == 1
