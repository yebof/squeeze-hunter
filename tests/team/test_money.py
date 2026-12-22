"""Months of cash from filed figures (spec 2026-12-22 reasoning §5)."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from squeeze_hunter.team.sources.money import company_money

S = date(2026, 12, 21)


def row(val: float, end: str = "2026-09-30", filed: str = "2026-11-04", **more: str) -> Any:
    return {"end": end, "val": val, "filed": filed, **more}


def facts(**tags: list[Any]) -> dict[str, Any]:
    base = {
        "CashAndCashEquivalentsAtCarryingValue": [row(124e6)],
        "AvailableForSaleSecuritiesDebtSecurities": [row(724e6)],
        "Assets": [row(900e6)],
        "NetCashProvidedByUsedInOperatingActivities": [
            row(-64e6, start="2026-07-01"),
            row(-169e6, start="2026-01-01"),
        ],
    }
    return {"facts": {"us-gaap": {k: {"units": {"USD": v}} for k, v in (base | tags).items()}}}


def test_bonds_count_as_cash() -> None:
    # The first draft gave this company 6.6 months, because its bonds are filed
    # under another name than the cash.
    m = company_money(facts(), 2834, S)
    assert (m["cash_usd_m"], m["cash_flow_positive"]) == (848.0, False)
    assert m["months_of_cash"] == pytest.approx(42, abs=1)  # 45, of which 2.7 are gone


def test_a_season_does_not_make_a_shop_poor() -> None:
    # Found on 2026-12-22: retailers that burn cash until Christmas were called
    # short of it. A year is last year, plus this year so far, less the same part
    # of last year.
    year = [
        row(120e6, end="2026-01-31", filed="2026-03-20", start="2025-02-01"),
        row(-90e6, end="2025-10-31", filed="2025-12-05", start="2025-02-01"),
        row(-60e6, end="2026-10-31", filed="2026-12-04", start="2026-02-01"),
    ]
    now = {"end": "2026-10-31", "filed": "2026-12-04"}
    m = company_money(
        facts(
            CashAndCashEquivalentsAtCarryingValue=[row(100e6, **now)],
            AvailableForSaleSecuritiesDebtSecurities=[],
            Assets=[row(900e6, **now)],
            NetCashProvidedByUsedInOperatingActivities=year,
        ),
        5651,
        S,
    )
    assert m["cash_flow_positive"] is True  # 120 - 60 + 90 = 150 in twelve months
    assert m["monthly_cash_flow_usd_m"] == 12.5


def merged(*same: Any) -> dict[str, Any]:
    """Nine months of this year at -90, after a last year of -1.5."""
    return company_money(
        facts(
            CashAndCashEquivalentsAtCarryingValue=[row(60e6)],
            AvailableForSaleSecuritiesDebtSecurities=[],
            NetCashProvidedByUsedInOperatingActivities=[
                row(-1.5e6, end="2025-12-31", filed="2026-03-20", start="2025-01-01"),
                *same,
                row(-90e6, start="2026-01-01"),
            ],
        ),
        3711,
        S,
    )


NINE = {"start": "2025-01-01", "end": "2025-09-30"}


@pytest.mark.parametrize(
    "same",
    [
        [row(-1e6, filed="2025-11-10", **NINE), row(-95e6, **NINE)],  # filed anew
        [row(-95e6, **NINE)],  # the shell never filed that period
    ],
)
def test_the_year_of_an_empty_shell_is_not_the_company_s(same: list[Any]) -> None:
    # After a merger the old year is still the shell's while the same part of it
    # is the new company's: -1.5 - 90 + 95 would call a burning company rich.
    m = merged(*same)
    assert m["monthly_cash_flow_usd_m"] == pytest.approx(-10, abs=0.2)
    assert m["months_of_cash"] < 12


def test_a_small_correction_does_not_stop_the_twelve_months() -> None:
    m = merged(row(-1.2e6, filed="2025-11-10", **NINE), row(-1.25e6, **NINE))
    assert m["monthly_cash_flow_usd_m"] == pytest.approx((-1.5 - 90 + 1.25) / 12, abs=0.01)


def test_periods_of_two_kinds_of_cash_flow_are_not_mixed() -> None:
    # Found in GOGO, May 2021: a total with sold parts, less a figure without them.
    whole = "NetCashProvidedByUsedInOperatingActivities"
    parts = [
        row(50e6, end="2025-12-31", filed="2026-03-01", start="2025-01-01"),
        row(24e6, filed="2025-11-10", **NINE),
        row(-20e6, start="2026-01-01"),
    ]
    tags = {whole: [row(38e6, filed="2025-11-10", **NINE)], whole + "ContinuingOperations": parts}
    m = company_money(facts(**tags), 4899, S)
    assert m["monthly_cash_flow_usd_m"] == 0.5  # (50 - 20 - 24) / 12


def test_securities_that_hold_the_cash_are_not_added_to_it() -> None:
    m = company_money(facts(Assets=[row(800e6)]), 2834, S)  # 124 + 724 is more than all assets
    assert m["cash_usd_m"] == 724.0


def test_the_longest_period_decides_the_flow_without_last_year() -> None:
    m = company_money(facts(), 2834, S)
    assert m["monthly_cash_flow_usd_m"] == pytest.approx(-18.9, abs=0.2)


def test_a_company_that_earns_money_has_no_end_date() -> None:
    m = company_money(
        facts(NetCashProvidedByUsedInOperatingActivities=[row(90e6, start="2026-01-01")]), 5000, S
    )
    assert (m["cash_flow_positive"], m["months_of_cash"]) == (True, None)


@pytest.mark.parametrize(
    ("body", "sic"),
    [
        (None, 2834),
        ({}, 2834),
        (facts(Assets=[row(500e6)]), 2834),  # more securities than assets
        (facts(Assets=[]), 2834),
        (facts(NetCashProvidedByUsedInOperatingActivities=[]), 2834),
        (facts(CashAndCashEquivalentsAtCarryingValue=[row(1e6, end="2026-03-31")]), 2834),  # old
        (facts(), 6022),  # a bank
    ],
)
def test_what_does_not_add_up_is_unknown(body: Any, sic: int) -> None:
    assert company_money(body, sic, S) == {"known": False}


def test_a_report_filed_later_is_not_known_yet() -> None:
    earlier = [row(50e6, end="2026-06-30", filed="2026-08-06"), row(124e6)]
    old = facts(
        CashAndCashEquivalentsAtCarryingValue=earlier,
        AvailableForSaleSecuritiesDebtSecurities=[],
        Assets=[row(90e6, end="2026-06-30", filed="2026-08-06")],
        NetCashProvidedByUsedInOperatingActivities=[
            row(-30e6, end="2026-06-30", filed="2026-08-06", start="2026-01-01")
        ],
    )
    m = company_money(old, 2834, date(2026, 10, 1))
    assert (m["as_of"], m["cash_usd_m"]) == ("2026-06-30", 50.0)


def test_bonds_that_run_longer_than_a_year_count_too() -> None:
    # Review finding: 130M of 480M were seen, and a rich company looked poor.
    m = company_money(
        facts(
            CashAndCashEquivalentsAtCarryingValue=[row(30e6)],
            AvailableForSaleSecuritiesDebtSecurities=[],
            MarketableSecuritiesCurrent=[row(100e6)],
            MarketableSecuritiesNoncurrent=[row(350e6)],
        ),
        2834,
        S,
    )
    assert m["cash_usd_m"] == 480.0


def test_a_corrected_report_replaces_the_first_one() -> None:
    m = company_money(
        facts(
            CashAndCashEquivalentsAtCarryingValue=[row(200e6), row(110e6, filed="2026-12-01")],
            AvailableForSaleSecuritiesDebtSecurities=[],
        ),
        2834,
        S,
    )
    assert m["cash_usd_m"] == 110.0
