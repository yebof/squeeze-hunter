"""The owner can step in and is never needed (spec 2026-12-22 §6)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from squeeze_hunter.team.book import Order
from squeeze_hunter.team.owner import (
    Event,
    append_event,
    cancelled_buys,
    effective_orders,
    owner_state,
    read_events,
)

MON, TUE, WED = date(2026, 12, 14), date(2026, 12, 15), date(2026, 12, 16)
BUY = Order(MON, "GME", "buy", "breakout")
EXIT = Order(MON, "CAR", "exit", "story_broken")
EVENING = datetime(2026, 12, 15, 1, 0, tzinfo=UTC)  # Monday 20:00 New York
AFTER_OPEN = datetime(2026, 12, 15, 15, 0, tzinfo=UTC)  # Tuesday 10:00


def ev(command: str, ticker: str = "", at: datetime = EVENING) -> Event:
    return Event(at, command, ticker)  # type: ignore[arg-type]


def test_auto_mode_waits_for_nobody() -> None:
    assert effective_orders([BUY, EXIT], []) == [BUY, EXIT]


def test_pause_stops_buys_and_keeps_exits() -> None:
    assert effective_orders([BUY, EXIT], [ev("pause")]) == [EXIT]
    assert effective_orders([BUY], [ev("pause"), ev("resume")]) == [BUY]
    assert owner_state([ev("pause")], EVENING).paused


@pytest.mark.parametrize("command", ["pause", "veto"])
def test_a_command_after_the_open_does_not_undo_a_fill(command: str) -> None:
    assert effective_orders([BUY], [ev(command, "GME", AFTER_OPEN)]) == [BUY]


def test_veto_cancels_tomorrows_buy_and_lasts_126_sessions() -> None:
    events = [ev("veto", "GME")]
    assert effective_orders([BUY], events) == []
    assert cancelled_buys([BUY], events) == {(MON, "GME")}
    assert effective_orders([Order(MON, "CAR", "buy", "breakout")], events) != []
    late = Order(date(2027, 6, 14), "GME", "buy", "breakout")
    later = Order(date(2027, 6, 18), "GME", "buy", "breakout")
    assert effective_orders([late], events) == []
    assert effective_orders([later], events) == [later]


def test_unapproved_buys_lapse_at_the_open() -> None:
    mode = ev("mode_approve", at=datetime(2026, 12, 14, 12, 0, tzinfo=UTC))
    assert effective_orders([BUY, EXIT], [mode]) == [EXIT]
    assert effective_orders([BUY], [mode, ev("approve", "GME")]) == [BUY]
    assert effective_orders([BUY], [mode, ev("approve")]) == [BUY]  # everything
    assert effective_orders([BUY], [mode, ev("approve", "CAR")]) == []
    assert effective_orders([BUY], [mode, ev("approve", "GME", AFTER_OPEN)]) == []
    assert effective_orders([BUY], [mode, ev("mode_auto")]) == [BUY]


def test_an_old_approval_does_not_cover_a_new_order() -> None:
    mode = ev("mode_approve", at=datetime(2026, 12, 14, 12, 0, tzinfo=UTC))
    second = Order(TUE, "GME", "buy", "breakout")
    assert effective_orders([BUY, second], [mode, ev("approve", "GME")]) == [BUY]


def test_close_sells_at_the_next_open() -> None:
    assert effective_orders([], [ev("close", "GME")]) == [Order(MON, "GME", "exit", "owner")]
    assert effective_orders([], [ev("close", "GME", AFTER_OPEN)]) == [
        Order(TUE, "GME", "exit", "owner")
    ]


def test_events_survive_on_disk_in_order(tmp_path: Path) -> None:
    path = tmp_path / "owner.jsonl"
    assert read_events(path) == []
    append_event(path, ev("pause"))
    append_event(path, ev("veto", "GME", AFTER_OPEN))
    assert read_events(path) == [ev("pause"), ev("veto", "GME", AFTER_OPEN)]
