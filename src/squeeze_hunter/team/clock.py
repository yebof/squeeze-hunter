"""Which session an evening run belongs to (spec 2026-12-22 §5)."""

from __future__ import annotations

from datetime import date, datetime, time

from squeeze_hunter.trading_calendar import NY, next_session, previous_session, session_on_or_before

DATA_READY = time(18, 0)  # New York
LAST_CALL = time(8, 0)


def last_completed_session(now: datetime) -> date:
    """The newest session whose data is ready at `now`."""
    et = now.astimezone(NY)
    day = session_on_or_before(et.date())
    return day if day < et.date() or et.time() >= DATA_READY else previous_session(day)


def session_for(now: datetime) -> tuple[date, bool]:
    """(the session a run at `now` belongs to, whether it may still buy).
    Buys need the morning in hand: until 08:00 before the next open."""
    session = last_completed_session(now)
    closes = datetime.combine(next_session(session), LAST_CALL, tzinfo=NY)
    return session, now < closes
