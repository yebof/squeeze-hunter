"""Round-13: the trading calendar must be NYSE, not the US federal calendar.

The federal calendar iterated Good Friday (NYSE closed → an equity point with
no marks, every year) and skipped Columbus Day and Veterans Day (NYSE open →
never scanned, never stop-checked, absent from the equity curve).
"""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

from squeeze_hunter.signals.earnings_reaction import _trading_days_between, _us_business_holidays
from squeeze_hunter.trading_calendar import is_trading_day, previous_session


def test_calendar_matches_nyse_closures() -> None:
    holidays = set(_us_business_holidays())
    assert date(2024, 3, 29) in holidays  # Good Friday
    assert date(2025, 4, 18) in holidays  # Good Friday
    assert date(2025, 1, 9) in holidays  # National day of mourning (Carter)
    assert date(2024, 6, 19) in holidays  # Juneteenth
    assert date(2024, 10, 14) not in holidays  # Columbus Day: NYSE open
    assert date(2024, 11, 11) not in holidays  # Veterans Day: NYSE open
    assert date(2025, 11, 11) not in holidays


def test_trading_days_between_skips_good_friday() -> None:
    thu = datetime(2024, 3, 28, tzinfo=UTC)
    mon = datetime(2024, 4, 1, tzinfo=UTC)
    assert _trading_days_between(thu, mon) == 1


def test_previous_session_skips_weekends_and_holidays() -> None:
    cases = {
        date(2026, 12, 7): date(2026, 12, 4),  # Mon -> Fri
        date(2026, 12, 8): date(2026, 12, 7),
        date(2026, 11, 27): date(2026, 11, 25),  # day after Thanksgiving
        date(2026, 11, 26): date(2026, 11, 25),  # holiday input
        date(2026, 12, 26): date(2026, 12, 24),  # Saturday after Christmas
        date(2026, 12, 6): date(2026, 12, 4),  # Sunday input
        date(2024, 4, 1): date(2024, 3, 28),  # over Good Friday
    }
    for d, want in cases.items():
        assert previous_session(d) == want, d
    d = date(2026, 1, 2)
    while d <= date(2026, 12, 31):  # strictly before, a session, none skipped
        p = previous_session(d)
        assert p < d
        assert is_trading_day(p)
        assert not any(is_trading_day(p + timedelta(days=k)) for k in range(1, (d - p).days))
        d += timedelta(days=1)


def test_next_session_from_non_trading_day_is_the_first_session_after_it():
    from datetime import date

    from squeeze_hunter.trading_calendar import next_session

    assert next_session(date(2026, 12, 12)) == date(2026, 12, 14)  # Sat → Mon, not Tue
    assert next_session(date(2026, 12, 13)) == date(2026, 12, 14)  # Sun → Mon
    assert next_session(date(2026, 12, 25)) == date(2026, 12, 28)  # Christmas (Fri) → Mon
    assert next_session(date(2026, 12, 11)) == date(2026, 12, 14)  # Fri → Mon (unchanged)
