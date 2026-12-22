"""Script-made facts about the short position and the company's filings
(spec 2026-12-22 §5.3). None means unknown, never zero."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd

from squeeze_hunter.team.book import Holding
from squeeze_hunter.team.sources.sec import OFFERING_FORMS, filing_session
from squeeze_hunter.trading_calendar import previous_session

_OFFERING_DAYS = 90


def _round(value: Any, digits: int = 4) -> float | None:
    return None if pd.isna(value) else round(float(value), digits)


def _offerings(filings: pd.DataFrame | None, after: date, until: date) -> int | None:
    if filings is None:
        return None
    if filings.empty:
        return 0
    when = filings.loc[filings["form"].isin(OFFERING_FORMS), "accepted"].map(filing_session)
    return sum(after < d <= until for d in when)


def fuel_sheet(
    row: pd.Series, filings: pd.DataFrame | None, session: date, next_earnings: date | None
) -> dict[str, Any]:
    return {
        "si_pct": _round(row["si_pct"]),
        "si_change": _round(row["si_change"]),
        "si_age_days": int(row["si_age_days"]),
        "days_to_cover": _round(row["days_to_cover"], 2),
        "offerings_90d": _offerings(filings, session - timedelta(days=_OFFERING_DAYS), session),
        "next_earnings": next_earnings.isoformat() if next_earnings else None,
    }


def holding_sheet(
    h: Holding,
    filings: pd.DataFrame | None,
    si_pct_at_entry: float | None,
    si_pct_now: float | None,
    session: date,
) -> dict[str, Any]:
    # Counted from the evening of the decision: what was filed between it and
    # the purchase was unknown then.
    return {
        "multiple": round(h.last_price / h.entry_price, 3),
        "sessions_held": h.sessions,
        "half_sold": h.share_left < 1,
        "si_pct_at_entry": si_pct_at_entry,
        "si_pct_now": si_pct_now,
        "offerings_since_entry": _offerings(filings, previous_session(h.entry_session), session),
    }
