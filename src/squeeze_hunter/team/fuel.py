"""Fact sheets the scripts write for the agents (spec 2026-12-22 §5.3, §5.4).
None means unknown, never zero."""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from squeeze_hunter.team.book import Holding
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.sources.sec import (
    OFFERING_FORMS,
    PRICED_OFFERINGS,
    filing_session,
)
from squeeze_hunter.trading_calendar import previous_session

_OFFERING_DAYS = 90
_COVERED = 0.7  # short interest left, against the day of the purchase
_BLOW_OFF_MULTIPLE = 1.5
_BLOW_OFF_RISE = 0.5  # within _BLOW_OFF_SESSIONS
_BLOW_OFF_SESSIONS = 5
_ITEMS = {  # what the numbers of an 8-K mean
    "1.01": "new material agreement",
    "1.02": "agreement ended",
    "1.03": "bankruptcy",
    "2.01": "completed purchase or sale of a business",
    "2.02": "results",
    "2.03": "new debt",
    "2.04": "debt due early",
    "2.05": "restructuring costs",
    "2.06": "write-down",
    "3.01": "listing warning",
    "3.02": "unregistered sale of shares",
    "3.03": "change of shareholder rights",
    "4.01": "auditor change",
    "4.02": "earlier accounts unreliable",
    "5.01": "change of control",
    "5.02": "change of directors or officers",
    "5.07": "shareholder vote",
    "7.01": "investor information",
    "8.01": "other event",
}
_FORMS = {
    "10-Q": "quarterly report",
    "10-K": "annual report",
    "SC 13D": "holder above 5% who may seek influence",
    "SCHEDULE 13D": "holder above 5% who may seek influence",
    "SC 13G": "passive holder above 5%",
    "SCHEDULE 13G": "passive holder above 5%",
    "SC TO-T": "takeover offer",
    "SC TO-I": "company offers to buy its own shares",
    "SC 14D9": "company answers a takeover offer",
    "DEFM14A": "vote on a merger",
    "PREM14A": "vote on a merger",
    "S-4": "shares issued for a merger",
    "F-4": "shares issued for a merger",
    "6-K": "report of a foreign company, content not shown",
    "20-F": "annual report",
    "425": "merger communication",
    "25": "delisting",
    "25-NSE": "delisting",
}


def _round(value: Any, digits: int = 4) -> float | None:
    return None if pd.isna(value) else round(float(value), digits)


# ------------------------------------------------------------------- filings
def _days(
    filings: pd.DataFrame | None, forms: Set[str], after: date, until: date
) -> list[date] | None:
    """When the filings of these forms in (after, until] became known."""
    if filings is None:
        return None
    if filings.empty:
        return []
    when = filings.loc[filings["form"].isin(forms), "accepted"].map(filing_session)
    return sorted(d for d in when if after < d <= until)


def recent_filings(filings: pd.DataFrame | None, since: date, until: date) -> list[str] | None:
    """Filings in [since, until] that can move a price, in words, newest first."""
    if filings is None:
        return None
    out: list[tuple[date, str]] = []
    for form, accepted, items in zip(
        filings.get("form", []), filings.get("accepted", []), filings.get("items", []), strict=True
    ):
        day, name = filing_session(accepted), str(form)
        base = name.removesuffix("/A")
        if not since <= day <= until:
            continue
        if base == "8-K":
            codes = [i.strip() for i in str(items).split(",")]
            words = "; ".join(_ITEMS[c] for c in codes if c in _ITEMS) or "no item named"
        elif name in OFFERING_FORMS:
            words = "shares being sold" if name in PRICED_OFFERINGS else "registers a share sale"
        elif base in _FORMS:
            words = _FORMS[base]
        else:
            continue
        out.append((day, f"{day.isoformat()} {name}: {words}"))
    return [text for _, text in sorted(out, key=lambda x: x[0], reverse=True)]


# -------------------------------------------------------------------- sheets
def fuel_sheet(
    row: pd.Series,
    filings: pd.DataFrame | None,
    session: date,
    *,
    next_earnings: date | None = None,
    move: Mapping[str, Any] | None = None,
    borrow: Mapping[str, Any] | None = None,
    mentions: int | None = None,
    mention_jump: float | None = None,
) -> dict[str, Any]:
    """A candidate: the move, who is short, what it costs them, what the
    company filed."""
    offered = _days(filings, OFFERING_FORMS, session - timedelta(days=_OFFERING_DAYS), session)
    return {
        **(move or {}),
        "si_pct": _round(row["si_pct"]),
        "si_change": _round(row["si_change"]),
        "si_age_days": int(row["si_age_days"]),
        "share_count": "quarterly average" if row["average_shares"] else "cover page",
        "borrow_fee_pct": None,
        "shares_to_borrow": None,
        **(borrow or {}),
        "mentions_24h": mentions,
        "mention_jump": mention_jump,
        "offerings_90d": None if offered is None else len(offered),
        "next_earnings": next_earnings.isoformat() if next_earnings else None,
    }


def _rise(bars: pd.DataFrame | None, session: date) -> float | None:
    """The change over the last five sessions; None without today's bar."""
    if bars is None or len(bars) <= _BLOW_OFF_SESSIONS or bars["session"].iloc[-1] != session:
        return None
    close = bars["close"].astype(float)
    return round(float(close.iloc[-1] / close.iloc[-1 - _BLOW_OFF_SESSIONS] - 1), 4)


@dataclass(frozen=True)
class ShortPosition:
    """The shares sold short now against the evening of the purchase."""

    left: float  # 1.0 when nothing changed; splits are taken out
    settlement: date  # of the newest figure


@dataclass(frozen=True)
class Answered:
    """The facts about a holding the manager has already been asked about."""

    offering: date | None = None  # when the newest one shown had been filed
    settlement: date | None = None  # of the short-interest figure shown
    blow_off: date | None = None  # the evening of the question


def holding_sheet(
    h: Holding,
    filings: pd.DataFrame | None,
    bars: pd.DataFrame | None,
    session: date,
    *,
    si_pct_now: float | None = None,
    short: ShortPosition | None = None,
    answered: Answered = Answered(),  # noqa: B008 - frozen
) -> dict[str, Any]:
    """A holding, with the reasons to sell that its facts allow. A fact the
    manager has already answered opens nothing: asked every evening about one
    old filing, it would sell a winner sooner or later."""
    # Counted from the evening of the decision: what was filed between it and
    # the purchase was unknown then.
    offered = _days(filings, PRICED_OFFERINGS, previous_session(h.entry_session), session)
    rise = _rise(bars, session)
    multiple = h.last_price / h.entry_price
    reasons: list[str] = []
    if offered and (answered.offering is None or offered[-1] > answered.offering):
        reasons.append("offering_filed")
    if short is not None and short.left <= _COVERED and answered.settlement != short.settlement:
        reasons.append("shorts_covered")
    if (
        h.share_left == 1
        and multiple >= _BLOW_OFF_MULTIPLE
        and (rise or 0) >= _BLOW_OFF_RISE
        and (
            answered.blow_off is None
            or sessions_between(answered.blow_off, session) >= _BLOW_OFF_SESSIONS
        )
    ):
        reasons.append("blow_off")
    return {
        "multiple": round(multiple, 3),
        "sessions_held": h.sessions,
        "half_sold": h.share_left < 1,
        "rise_5_sessions": rise,
        "si_pct_now": si_pct_now,
        "short_shares_vs_entry": None if short is None else round(short.left, 3),
        "short_shares_as_of": None if short is None else short.settlement.isoformat(),
        "offering_priced_on": offered[-1].isoformat() if offered else None,
        "open_reasons": reasons,
    }
