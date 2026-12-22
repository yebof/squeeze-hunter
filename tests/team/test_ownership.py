"""Short interest per share outstanding, as known at the time (spec 2026-12-22 §5.1)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from squeeze_hunter.team.ownership import normalise_name, si_table

NO_COMPANIES = pd.DataFrame(columns=["cik", "ticker", "name", "sic"])


def si(
    ticker: str, day: str, shares: int, name: str = "GameStop Corporation Class A"
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": [ticker],
            "name": [name],
            "si_shares": [float(shares)],
            "adv": [1e6],
            "days_to_cover": [2.0],
            "settlement": [date.fromisoformat(day)],
        }
    )


def shares(*rows: tuple[int, str, int], name: str = "GameStop Corp.") -> pd.DataFrame:
    return pd.DataFrame(
        [(c, name, date.fromisoformat(e), n) for c, e, n in rows],
        columns=["cik", "name", "end", "shares"],
    )


def company(cik: int, ticker: str, sic: int = 5734) -> pd.DataFrame:
    return pd.DataFrame({"cik": [cik], "ticker": [ticker], "name": ["x"], "sic": [sic]})


@pytest.mark.parametrize(
    ("finra", "sec"),
    [
        ("GameStop Corporation Class A", "GameStop Corp."),
        ("Avis Budget Group, Inc. Common Stock", "AVIS BUDGET GROUP, INC."),
        ("Bloom Energy Corporation Class A Common Stock", "Bloom Energy Corp"),
        ("Oklo Inc. Class A common stock", "Oklo Inc./DE/"),
    ],
)
def test_the_same_company_has_one_normalised_name(finra: str, sec: str) -> None:
    assert normalise_name(finra) == normalise_name(sec) != ""


def test_gme_january_2021_is_above_85_percent() -> None:
    t = si_table(
        si("GME", "2021-01-15", 61_782_730),
        shares((1326380, "2020-12-01", 69_746_960)),
        company(1326380, "GME"),
        {},
    )
    assert t.si_pct.iloc[0] == pytest.approx(0.886, abs=0.001)
    assert (t.cik.iloc[0], t.sic.iloc[0]) == (1326380, 5734)


def test_split_between_share_date_and_settlement_is_applied() -> None:
    # The study admitted SEZL at 64.7%; after its 6-for-1 split it was 10.8%.
    t = si_table(
        si("SEZL", "2025-04-15", 3_600_000, "Sezzle Inc."),
        shares((1, "2025-02-20", 5_600_000), name="Sezzle Inc."),
        company(1, "SEZL"),
        {"SEZL": [(date(2025, 3, 31), 6.0), (date(2025, 5, 1), 2.0)]},  # the later one is not known
    )
    assert t.si_pct.iloc[0] == pytest.approx(0.107, abs=0.001)


def test_a_future_share_count_is_never_used() -> None:
    late = shares((1326380, "2021-01-12", 70_000_000))  # 5-day lag: usable from Jan 17
    args = (si("GME", "2021-01-15", 61_782_730), late, company(1326380, "GME"), {})
    assert si_table(*args).empty


def test_a_share_count_older_than_200_days_is_not_used() -> None:
    old = shares((1326380, "2020-06-01", 65_000_000))
    assert si_table(si("GME", "2021-01-15", 6e7), old, company(1326380, "GME"), {}).empty


def test_the_newest_usable_share_count_wins() -> None:
    s = shares((1326380, "2020-09-01", 1), (1326380, "2020-12-01", 80_000_000))
    t = si_table(si("GME", "2021-01-15", 40_000_000), s, company(1326380, "GME"), {})
    assert t.si_pct.iloc[0] == pytest.approx(0.5)


def test_an_unlisted_company_is_matched_by_its_name() -> None:
    t = si_table(
        si("TUP", "2021-01-15", 5_000_000, "Tupperware Brands Corporation Common Stock"),
        shares((1008654, "2020-11-01", 50_000_000), name="TUPPERWARE BRANDS CORP"),
        NO_COMPANIES,
        {},
    )
    assert (t.si_pct.iloc[0], t.cik.iloc[0], t.sic.iloc[0]) == (pytest.approx(0.1), 1008654, 0)


@pytest.mark.parametrize(
    "cut", ["Axon Enterprise, Inc. Common S", "Axon Enterprise, Inc. - Common"]
)
def test_a_name_finra_cut_at_thirty_characters_still_matches(cut: str) -> None:
    assert len(cut) == 30
    t = si_table(
        si("AXON", "2021-01-15", 5e6, cut),
        shares((9, "2020-11-01", 50_000_000), name="AXON ENTERPRISE, INC."),
        NO_COMPANIES,
        {},
    )
    assert t.cik.tolist() == [9]


def test_ambiguous_names_are_not_matched() -> None:
    two = pd.concat(
        [
            shares((1, "2020-11-01", 50_000_000), name="ACME CORP"),
            shares((2, "2020-11-01", 90_000_000), name="Acme Inc."),
        ]
    )
    assert si_table(si("ACM", "2021-01-15", 5e6, "Acme Corp"), two, NO_COMPANIES, {}).empty


def test_an_old_ticker_is_not_given_to_the_company_that_uses_it_today() -> None:
    # In 2018 "P" was Pandora Media; the directory of 2026 says Everpure.
    both = pd.concat(
        [
            shares((1230276, "2018-02-10", 250_000_000), name="PANDORA MEDIA, INC."),
            shares((1474432, "2018-02-10", 220_000_000), name="Pure Storage, Inc."),
        ]
    )
    t = si_table(
        si("P", "2018-04-30", 75_000_000, "Pandora Media, Inc. Common Stock"),
        both,
        company(1474432, "P"),
        {},
    )
    assert (t.cik.iloc[0], t.si_pct.iloc[0]) == (1230276, pytest.approx(0.3))


def test_the_directory_decides_when_the_name_is_ambiguous_or_unknown() -> None:
    three = pd.concat(
        [
            shares((1, "2020-11-01", 10_000_000), name="ACME CORP"),
            shares((2, "2020-11-01", 50_000_000), name="Acme Inc."),
        ]
    )
    for name in ("Acme Corp", "Renamed Since Plc"):
        t = si_table(si("ACM", "2021-01-15", 5e6, name), three, company(2, "ACM"), {})
        assert t.cik.iloc[0] == 2


@pytest.mark.parametrize("n", [0, 150_000_000])
def test_impossible_ratios_are_dropped(n: int) -> None:
    s = shares((1326380, "2020-12-01", 100_000_000))
    assert si_table(si("GME", "2021-01-15", n), s, company(1326380, "GME"), {}).empty


def test_a_later_name_does_not_take_another_company_s_past() -> None:
    # Found on 2026-12-22: Black Rifle Coffee ("BRC Inc.") got the figures of
    # B. Riley, which took the name BRC Group Holdings years later.
    names = pd.concat(
        [
            shares((1464790, "2024-01-31", 30_000_000), name="B. Riley Financial, Inc."),
            shares((1464790, "2025-11-05", 31_000_000), name="BRC Group Holdings, Inc."),
        ]
    )
    both = pd.concat(
        [
            si("BRCC", "2024-02-15", 7_500_000, "BRC Inc."),
            si("RILY", "2024-02-15", 6_000_000, "B. Riley Financial, Inc. Commo"),
        ]
    )
    t = si_table(both, names, company(1464790, "RILY"), {})
    assert t.set_index("ticker").si_pct.to_dict() == {"RILY": 0.2}


def test_a_name_first_seen_in_a_later_quarter_still_counts() -> None:
    # Share counts of old quarters often bear today's name (Overstock, 2018-2020).
    counts = pd.concat(
        [
            shares((7, "2018-05-01", 10_000_000), name="Beyond, Inc."),
            shares((7, "2021-02-20", 10_000_000), name="Overstock.com, Inc."),
        ]
    )
    old = si("OSTK", "2018-05-15", 3_000_000, "Overstock.com, Inc.")
    assert si_table(old, counts, company(7, "BBBY"), {}).si_pct.tolist() == [0.3]


def test_two_companies_with_one_name_do_not_share_the_figures() -> None:
    # Found on 2026-12-22 in the live list: Blue Owl Capital Inc. (OWL) showed 19%
    # short interest, its short shares over the shares of Blue Owl Capital Corp. (OBDC).
    both = pd.concat(
        [
            si("OWL", "2026-11-30", 90_000_000, "Blue Owl Capital Inc. Class A"),
            si("OBDC", "2026-11-30", 10_000_000, "Blue Owl Capital Corporation"),
        ]
    )
    fund = shares((1655888, "2026-11-03", 500_000_000), name="Blue Owl Capital Corp")
    t = si_table(both, fund, company(1655888, "OBDC"), {})
    assert t.set_index("ticker").si_pct.to_dict() == {"OBDC": 0.02}


def test_both_listed_classes_of_a_company_stay() -> None:
    both = pd.concat(
        [
            si("AAA", "2026-11-30", 1_000_000, "Aaa Inc. Class A"),
            si("AAB", "2026-11-30", 2_000_000, "Aaa Inc. Class B"),
        ]
    )
    listed = pd.concat([company(5, "AAA"), company(5, "AAB")])
    t = si_table(both, shares((5, "2026-11-03", 10_000_000), name="Aaa Inc."), listed, {})
    assert t.ticker.tolist() == ["AAA", "AAB"]


def test_a_ticker_that_changed_hands_does_not_push_out_the_real_company() -> None:
    # 2018: Axon traded as AAXN, and AXON was another company. Today's directory
    # gives AXON to Axon.
    both = pd.concat(
        [
            si("AAXN", "2018-06-15", 7_000_000, "Axon Enterprise, Inc."),
            si("AXON", "2018-06-15", 4_000_000, "Axovant Sciences Ltd. Common S"),
        ]
    )
    axon = shares((1069183, "2018-05-04", 70_000_000), name="Axon Enterprise, Inc.")
    t = si_table(both, axon, company(1069183, "AXON"), {}).set_index("ticker")
    assert t.si_pct["AAXN"] == 0.1


def test_a_renamed_stock_stays_beside_its_old_notes() -> None:
    # The directory is refreshed every 90 days: it still lists RILYG, not BRCG.
    both = pd.concat(
        [
            si("BRCG", "2026-11-30", 6_000_000, "BRC Group Holdings, Inc. Commo"),
            si("RILYG", "2026-11-30", 10_000, "B. Riley 5.00% Senior Notes due 2026"),
        ]
    )
    count = shares((1464790, "2026-11-05", 30_000_000), name="BRC Group Holdings, Inc.")
    t = si_table(both, count, company(1464790, "RILYG"), {}).set_index("ticker")
    assert t.si_pct["BRCG"] == 0.2
