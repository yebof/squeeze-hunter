"""P6 Tasks 1-2: live entry fills and premarket decision inputs as records."""

from __future__ import annotations

from datetime import date

from squeeze_hunter.records import RecordStore
from tests.runtime.test_auto_enter import _OPEN_WINDOW, _PREMARKET, _rc


async def _rc_with_slot(tmp_path):
    return await _rc(tmp_path, auto_enter=True)


async def test_finish_entry_records_entry_fill_keyed_by_fill_session(tmp_path):
    rc = await _rc_with_slot(tmp_path)
    await rc.premarket_verify(now=_PREMARKET)  # 2026-06-10 08:00 ET
    await rc.tick(now=_OPEN_WINDOW)  # 09:36 ET
    fills = RecordStore(rc.cache, "live").read("entry_fills", date(2026, 6, 10))
    assert list(fills["ticker"]) == ["GME"]
    row = fills.iloc[0]
    assert (row["side"], row["reason"], row["source"]) == ("buy", "entry", "factor")
    assert row["qty"] == rc.lifecycle_state.positions["GME"]["qty"]
    assert row["plan_session"] == "2026-06-09"
    assert row["price"] > 0
    assert row["order_id"]


async def test_entry_fill_record_failure_never_loses_the_position(tmp_path, monkeypatch):
    rc = await _rc_with_slot(tmp_path)

    def disk_full(*a, **k):
        raise OSError("No space left on device")

    monkeypatch.setattr(rc.entries.records, "write", disk_full)
    await rc.premarket_verify(now=_PREMARKET)
    await rc.tick(now=_OPEN_WINDOW)
    assert "GME" in rc.lifecycle_state.positions


async def test_premarket_plan_records_decision_inputs_for_the_plan_session(tmp_path):
    from squeeze_hunter.execution.decision_inputs import reproduction_matches

    rc = await _rc_with_slot(tmp_path)
    await rc.premarket_verify(now=_PREMARKET)
    store = RecordStore(rc.cache, "live")
    assert store.read("decision_inputs", date(2026, 6, 9))["slot_source"].tolist() == ["factor"]
    assert reproduction_matches(store, date(2026, 6, 9)) is True
    assert reproduction_matches(store, date(2026, 6, 8)) is None


async def test_decision_inputs_write_failure_keeps_the_days_entries(tmp_path, monkeypatch):
    rc = await _rc_with_slot(tmp_path)
    real = rc.entries.records.write

    def failing(kind, *a, **k):
        if kind == "decision_inputs":
            raise OSError("No space left on device")
        return real(kind, *a, **k)

    monkeypatch.setattr(rc.entries.records, "write", failing)
    await rc.premarket_verify(now=_PREMARKET)
    assert [d.ticker for d in rc.planned_entries] == ["GME"]
