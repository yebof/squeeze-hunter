"""Which session an evening run belongs to (spec 2026-12-22 §5)."""

from __future__ import annotations

from datetime import date, datetime, time

from squeeze_hunter.trading_calendar import NY, previous_session, session_on_or_before

DATA_READY = time(18, 0)  # New York


def last_completed_session(now: datetime) -> date:
    """The newest session whose data is ready at `now`."""
    et = now.astimezone(NY)
    day = session_on_or_before(et.date())
    return day if day < et.date() or et.time() >= DATA_READY else previous_session(day)
