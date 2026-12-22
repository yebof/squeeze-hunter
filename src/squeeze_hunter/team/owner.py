"""Owner commands (spec 2026-12-22 §6).

Nothing here is required for a run. Commands are an append-only list of
events; what they do to an order depends only on the events given before that
order's fill, so a replay always gives the same book."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import Literal, get_args

from squeeze_hunter.team.book import Order
from squeeze_hunter.team.clock import last_completed_session
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.trading_calendar import NY, is_trading_day, next_session, previous_session

Command = Literal["pause", "resume", "veto", "close", "mode_auto", "mode_approve", "approve"]
VETO_SESSIONS = 126
_OPEN = time(9, 30)


@dataclass(frozen=True)
class Event:
    at: datetime  # UTC
    command: Command
    ticker: str = ""


@dataclass(frozen=True)
class OwnerState:
    paused: bool
    mode: Literal["auto", "approve"]
    vetoed: dict[str, date]  # ticker -> the last session before the veto


def read_events(path: Path) -> list[Event]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        raw = json.loads(line)
        out.append(
            Event(datetime.fromisoformat(raw["at"]), _command(raw["command"]), raw["ticker"])
        )
    return out


def _command(text: str) -> Command:
    for c in get_args(Command):
        if c == text:
            return c
    raise ValueError(f"unknown owner command {text!r}")


def append_event(path: Path, event: Event) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = {"at": event.at.isoformat(), "command": event.command, "ticker": event.ticker}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(raw) + "\n")


def _session_before(at: datetime) -> date:
    """The decision session whose fill is the next open after `at`."""
    et = at.astimezone(NY)
    day = et.date()
    coming = day if is_trading_day(day) and et.time() < _OPEN else next_session(day)
    return previous_session(coming)


def last_word(session: date) -> datetime:
    """The last moment at which a command still counts for the orders of
    `session`: just before the open they fill at."""
    fill = datetime.combine(next_session(session), _OPEN, tzinfo=NY).astimezone(UTC)
    return fill - timedelta(microseconds=1)


def owner_state(events: Iterable[Event], at: datetime) -> OwnerState:
    paused, mode, vetoed = False, "auto", {}
    for e in events:
        if e.at > at:
            break
        if e.command in ("pause", "resume"):
            paused = e.command == "pause"
        elif e.command in ("mode_auto", "mode_approve"):
            mode = e.command.removeprefix("mode_")
        elif e.command == "veto":
            vetoed[e.ticker] = _session_before(e.at)
    return OwnerState(paused, "approve" if mode == "approve" else "auto", vetoed)


def vetoed_now(events: Iterable[Event], session: date, at: datetime) -> frozenset[str]:
    """Names whose veto still holds for an order decided on `session`."""
    return frozenset(
        t
        for t, since in owner_state(events, at).vetoed.items()
        if sessions_between(since, session) <= VETO_SESSIONS
    )


def _allowed(order: Order, events: Sequence[Event]) -> bool:
    until = last_word(order.session)
    state = owner_state(events, until)
    if state.paused or order.ticker in vetoed_now(events, order.session, until):
        return False
    if state.mode == "auto":
        return True
    return any(
        e.command == "approve"
        and e.at <= until
        # Not before the evening of the decision: nobody approves the unseen.
        and last_completed_session(e.at) == order.session
        and e.ticker in ("", order.ticker)
        for e in events
    )


def effective_orders(orders: Iterable[Order], events: Sequence[Event]) -> list[Order]:
    """The stored orders as the owner left them, plus their own exits."""
    kept = [o for o in orders if o.action != "buy" or _allowed(o, events)]
    kept += [
        Order(_session_before(e.at), e.ticker, "exit", "owner")
        for e in events
        if e.command == "close"
    ]
    return kept


def cancelled_buys(orders: Iterable[Order], events: Sequence[Event]) -> set[tuple[date, str]]:
    return {(o.session, o.ticker) for o in orders if o.action == "buy" and not _allowed(o, events)}


def vetoed_buys(orders: Iterable[Order], events: Sequence[Event]) -> set[tuple[date, str]]:
    """The cancelled buys that a veto stopped, without those a pause or a
    missing approval stopped."""
    return {
        (day, t)
        for day, t in cancelled_buys(orders, events)
        if t in vetoed_now(events, day, last_word(day))
    }


def open_buys(orders: Iterable[Order], now: datetime) -> list[str]:
    """The buys that are decided and not filled yet."""
    session = last_completed_session(now)
    if now > last_word(session):
        return []
    return [o.ticker for o in orders if o.action == "buy" and o.session == session]
