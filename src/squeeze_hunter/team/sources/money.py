"""How long a company's cash lasts, from the figures it filed with the SEC
(spec 2026-12-22 reasoning §5). Free and without a contact address.

A wrong number is worse than none: companies name their bonds differently, and
the first draft gave one of them 6.6 months of cash where 45 is right. What
does not add up is unknown."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import date, timedelta
from typing import Any

_MAX_AGE = timedelta(days=200)  # of the balance sheet
_CASH = (
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
)
_SECURITIES = ("AvailableForSaleSecuritiesDebtSecurities", "MarketableSecurities")  # all of them
_SHORT = (
    "AvailableForSaleSecuritiesDebtSecuritiesCurrent",
    "MarketableSecuritiesCurrent",
    "ShortTermInvestments",
    "DebtSecuritiesAvailableForSaleExcludingAccruedInterestCurrent",
)
_LONG = (  # sold as easily; a biotech often keeps most of its money here
    "AvailableForSaleSecuritiesDebtSecuritiesNoncurrent",
    "MarketableSecuritiesNoncurrent",
    "DebtSecuritiesAvailableForSaleExcludingAccruedInterestNoncurrent",
)
_CONVERTIBLE = (
    "ConvertibleDebtNoncurrent",
    "ConvertibleNotesPayableNoncurrent",
    "ConvertibleLongTermNotesPayable",
    "ConvertibleNotesPayable",
    "ConvertibleDebt",
)
_FLOW = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
UNKNOWN: dict[str, Any] = {"known": False}


def _rows(gaap: Mapping[str, Any], names: Iterable[str], session: date) -> list[dict[str, Any]]:
    """Every value in dollars that had been filed by `session`, the newest
    filing where one corrected another."""
    out: list[dict[str, Any]] = []
    for name in names:
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        for x in gaap.get(name, {}).get("units", {}).get("USD", []):
            key = (x.get("start", ""), x["end"])
            if x["filed"] <= session.isoformat() and (
                key not in latest or x["filed"] >= latest[key]["filed"]
            ):
                latest[key] = x
        out += latest.values()
    return out


def _balance(rows: list[dict[str, Any]], day: str) -> float | None:
    """The largest of the values for one day: a total holds its parts."""
    values = [float(x["val"]) for x in rows if x["end"] == day and "start" not in x]
    return max(values, default=None)


def company_money(facts: Mapping[str, Any] | None, sic: int, session: date) -> dict[str, Any]:
    """Cash, cash flow a month and months left as known on `session`."""
    gaap = (facts or {}).get("facts", {}).get("us-gaap", {})
    if not gaap or 6000 <= sic < 7000:  # a bank's cash says nothing about its need
        return UNKNOWN
    cash_rows = [x for x in _rows(gaap, _CASH, session) if "start" not in x]
    if not cash_rows:
        return UNKNOWN
    day = max(x["end"] for x in cash_rows)
    if session - date.fromisoformat(day) > _MAX_AGE:
        return UNKNOWN
    cash = _balance(cash_rows, day) or 0.0

    def held(names: Iterable[str]) -> float:
        return _balance(_rows(gaap, names, session), day) or 0.0

    liquid = cash + max(held(_SECURITIES), held(_SHORT) + held(_LONG))
    assets = _balance(_rows(gaap, ("Assets",), session), day)
    if assets is None or liquid > assets:
        return UNKNOWN
    flow = _monthly_flow(_rows(gaap, _FLOW, session), day)
    if flow is None:
        return UNKNOWN
    return {
        "known": True,
        "as_of": day,
        "cash_usd_m": round(liquid / 1e6, 1),
        "monthly_cash_flow_usd_m": round(flow / 1e6, 2),
        "cash_flow_positive": flow >= 0,
        # Counted from tonight: the money of the months since then is spent.
        "months_of_cash": None
        if flow >= 0
        else round(max(0.0, liquid / -flow - (session - date.fromisoformat(day)).days / 30.4), 1),
        "convertible_debt_usd_m": round(
            (_balance(_rows(gaap, _CONVERTIBLE, session), day) or 0.0) / 1e6, 1
        ),
    }


def _monthly_flow(rows: list[dict[str, Any]], day: str) -> float | None:
    """Of the longest period that ends with the balance sheet, so that one
    seasonal quarter does not decide."""
    spans = [
        ((date.fromisoformat(day) - date.fromisoformat(x["start"])).days / 30.4, float(x["val"]))
        for x in rows
        if x["end"] == day and "start" in x
    ]
    spans = [(m, v) for m, v in spans if 2 <= m <= 12.5]
    if not spans:
        return None
    months, value = max(spans, key=lambda s: s[0])
    return value / months
