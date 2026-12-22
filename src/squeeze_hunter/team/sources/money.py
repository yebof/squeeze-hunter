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
_SLACK = 10  # days by which the ends of fiscal periods move
_CORRECTION = 0.10  # a period filed anew with a larger change is another company's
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
_CONVERTIBLE = ("ConvertibleNotesPayable", "ConvertibleDebt")  # all of it
_CONVERTIBLE_SHORT = ("ConvertibleNotesPayableCurrent", "ConvertibleDebtCurrent")
_CONVERTIBLE_LONG = (
    "ConvertibleDebtNoncurrent",
    "ConvertibleNotesPayableNoncurrent",
    "ConvertibleLongTermNotesPayable",
)
_FLOW = (
    "NetCashProvidedByUsedInOperatingActivities",
    "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
)
UNKNOWN: dict[str, Any] = {"known": False}


def _rows(gaap: Mapping[str, Any], names: Iterable[str], session: date) -> list[dict[str, Any]]:
    """Every value in dollars that had been filed by `session`, the newest
    filing where one corrected another, with the `first` one beside it."""
    out: list[dict[str, Any]] = []
    for name in names:
        latest: dict[tuple[str, str], dict[str, Any]] = {}
        filed = gaap.get(name, {}).get("units", {}).get("USD", [])
        for x in sorted(filed, key=lambda x: x["filed"]):
            key = (x.get("start", ""), x["end"])
            if x["filed"] <= session.isoformat():
                latest[key] = x | {"first": latest.get(key, {}).get("first", x)}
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

    def on_day(names: Iterable[str]) -> float | None:
        return _balance(_rows(gaap, names, session), day)

    def held(names: Iterable[str]) -> float:
        return on_day(names) or 0.0

    securities = max(held(_SECURITIES), held(_SHORT) + held(_LONG))
    assets = on_day(("Assets",))
    liquid = cash + securities
    if assets is not None and liquid > assets:
        liquid = max(cash, securities)  # one of the figures holds the other
    if assets is None or liquid > assets:
        return UNKNOWN
    # One kind of cash flow at a time: with and without sold parts do not mix.
    flows = (_monthly_flow(_rows(gaap, (tag,), session), day) for tag in _FLOW)
    flow = next((f for f in flows if f is not None), None)
    if flow is None:
        return UNKNOWN
    # Few companies report a zero here, so no figure means unknown.
    convertible = None
    if on_day((*_CONVERTIBLE, *_CONVERTIBLE_SHORT, *_CONVERTIBLE_LONG)) is not None:
        convertible = max(held(_CONVERTIBLE), held(_CONVERTIBLE_SHORT) + held(_CONVERTIBLE_LONG))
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
        "convertible_debt_usd_m": None if convertible is None else round(convertible / 1e6, 1),
    }


def _monthly_flow(rows: list[dict[str, Any]], day: str) -> float | None:
    """Over the last twelve months where the reports allow it, so that a season
    does not look like a trend; else over the longest period up to `day`."""
    spans = [
        (date.fromisoformat(x["start"]), date.fromisoformat(x["end"]), x)
        for x in rows
        if "start" in x
    ]

    def find(start: date, end: date) -> dict[str, Any] | None:
        for s, e, x in spans:
            if abs((s - start).days) <= _SLACK and abs((e - end).days) <= _SLACK:
                return x
        return None

    end = date.fromisoformat(day)
    mine = [(s, (end - s).days / 30.4, float(x["val"])) for s, e, x in spans if e == end]
    mine = [x for x in mine if 2 <= x[1] <= 12.5]
    if not mine:
        return None
    start, months, value = max(mine, key=lambda x: x[1])
    if months < 11.5:
        year = timedelta(days=365)
        last = find(start - year, start - timedelta(days=1))
        same = find(start - year, end - year)
        if last is not None and same is not None and _one_company(last, same):
            return (float(last["val"]) + value - float(same["val"])) / 12
    return value / months


def _one_company(last: Mapping[str, Any], same: Mapping[str, Any]) -> bool:
    """Whether last year and the part of it reported now belong together. After a
    merger with a shell the part is the new company's, the year still the shell's."""
    first, now = same["first"], float(same["val"])
    return first["filed"] <= last["filed"] and abs(now - float(first["val"])) <= (
        _CORRECTION * abs(float(first["val"]))
    )
