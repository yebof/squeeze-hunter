"""Phase 3 Task 3: dated NYSE/NASDAQ symbol snapshots (Review Focus P3-c)."""

from __future__ import annotations

from datetime import date

import httpx
import pytest

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.social.symbols import (
    NASDAQ_LISTED_URL,
    OTHER_LISTED_URL,
    SymbolDirectory,
    fetch_symbol_files,
)

FOOTER = "File Creation Time: 1211202617:31|||||||\n"
NASDAQ = (
    "Symbol|Security Name|Market Category|Test Issue|Financial Status|Round Lot Size|ETF|NextShares\n"
    "AAPL|Apple Inc. - Common Stock|Q|N|N|100|N|N\n"
    "QQQ|Invesco QQQ Trust, Series 1|G|N|N|100|Y|N\n"
    "ZXZZT|NASDAQ TEST STOCK|G|Y|N|100|N|N\n"
    "ABCDW|Abcd Corp - Warrant|S|N|N|100|N|N\n"
    "ABCDU|Abcd Corp - Units|S|N|N|100|N|N\n"
    "ABCDR|Abcd Corp - Rights|S|N|N|100|N|N\n"
    "ABCD|Abcd Corp - Class A Common Stock|S|N|N|100|N|N\n" + FOOTER
)
OTHER = (
    "ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Round Lot Size|Test Issue|NASDAQ Symbol\n"
    "GME|GameStop Corporation Common Stock|N|GME|N|100|N|GME\n"
    "BRK.B|Berkshire Hathaway Inc. Class B|N|BRK.B|N|100|N|BRK.B\n"
    "SPY|SPDR S&P 500 ETF Trust|P|SPY|Y|100|N|SPY\n"
    "ABR$D|Arbor Realty Trust 6.375% Series D Preferred|N|ABRpD|N|100|N|ABR-D\n"
    "XYZ.U|XYZ Acquisition Corp Units|N|XYZ.U|N|100|N|XYZ=\n"
    "IMO|Imperial Oil Limited Common Stock|A|IMO|N|100|N|IMO\n"
    "ARCX|Arca Listed Corp Common Stock|P|ARCX|N|100|N|ARCX\n"
    "CBOX|Cboe Listed Corp Common Stock|Z|CBOX|N|100|N|CBOX\n" + FOOTER
)


def test_symbol_snapshot_keeps_common_nyse_nasdaq_only(tmp_path):
    d = SymbolDirectory(ParquetCache(root=tmp_path))
    assert d.refresh(date(2026, 12, 14), NASDAQ, OTHER) == 6
    assert d.as_of(date(2026, 12, 14)) == {"AAPL", "ABCD", "GME", "BRK.B", "IMO", "ARCX"}
    assert (d.exchange("GME", date(2026, 12, 14)), d.exchange("AAPL", date(2026, 12, 14))) == (
        "NYSE",
        "NASDAQ",
    )
    assert d.exchange("SPY", date(2026, 12, 14)) is None


def test_symbol_snapshot_keeps_nyse_american_and_arca_common_stock(tmp_path):
    """Owner decision 2026-12-13: small caps listed on NYSE American (code A)
    and NYSE Arca (code P) are eligible; Cboe (Z) and IEX (V) stay out."""
    d = SymbolDirectory(ParquetCache(root=tmp_path))
    d.refresh(date(2026, 12, 14), NASDAQ, OTHER)
    s = date(2026, 12, 14)
    assert (d.exchange("IMO", s), d.exchange("ARCX", s)) == ("NYSE American", "NYSE Arca")
    assert d.exchange("CBOX", s) is None


def test_symbol_as_of_uses_latest_snapshot_on_or_before_session(tmp_path):
    d = SymbolDirectory(ParquetCache(root=tmp_path))
    d.refresh(date(2026, 12, 7), NASDAQ, OTHER)
    d.refresh(
        date(2026, 12, 14),
        NASDAQ,
        OTHER.replace("GME|GameStop Corporation Common Stock|N|GME|N|100|N|GME\n", ""),
    )
    assert "GME" in d.as_of(date(2026, 12, 11))
    assert "GME" not in d.as_of(date(2026, 12, 14))
    assert d.as_of(date(2026, 12, 4)) == frozenset()


def test_symbol_refresh_rejects_truncated_file_and_keeps_previous_snapshot(tmp_path):
    d = SymbolDirectory(ParquetCache(root=tmp_path))
    d.refresh(date(2026, 12, 7), NASDAQ, OTHER)
    truncated = NASDAQ.rsplit("File Creation Time", 1)[0]
    for nasdaq, other in [
        (truncated, OTHER),
        ("<html><body>Error</body></html>", OTHER),
        (NASDAQ, ""),
    ]:
        with pytest.raises(ValueError, match="symbol file"):
            d.refresh(date(2026, 12, 14), nasdaq, other)
    assert not (tmp_path / "reference" / "symbols__2026-12-14.parquet").exists()
    assert d.as_of(date(2026, 12, 14)) == d.as_of(date(2026, 12, 7)) != frozenset()


async def test_fetch_symbol_files_reads_both_nasdaq_trader_urls():
    seen = []

    def handler(req):
        seen.append(str(req.url))
        return httpx.Response(200, text=NASDAQ if "nasdaqlisted" in str(req.url) else OTHER)

    assert await fetch_symbol_files(transport=httpx.MockTransport(handler)) == (NASDAQ, OTHER)
    assert seen == [NASDAQ_LISTED_URL, OTHER_LISTED_URL]
    with pytest.raises(httpx.HTTPStatusError):
        await fetch_symbol_files(transport=httpx.MockTransport(lambda r: httpx.Response(500)))


def test_symbol_directory_names_reads_security_name(tmp_path):
    d = SymbolDirectory(ParquetCache(root=tmp_path))
    d.refresh(date(2026, 12, 14), NASDAQ, OTHER)
    names = d.names(date(2026, 12, 15))
    assert names["GME"] == "GameStop Corporation Common Stock"
    assert names["ABCD"] == "Abcd Corp - Class A Common Stock"
    assert "SPY" not in names
    assert d.names(date(2026, 12, 13)) == {}
