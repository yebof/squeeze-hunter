"""Borrow fees from Interactive Brokers' public file (spec 2026-12-22 §5.1)."""

from __future__ import annotations

import ftplib
import math
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.sources import borrow
from squeeze_hunter.team.sources.borrow import BorrowFile, borrow_on, parse_borrow, store_borrow

TEXT = """#BOF|2026.12.21|19:03:19
#SYM|CUR|NAME|CON|ISIN|REBATERATE|FEERATE|AVAILABLE|FIGI|
BYND|USD|BEYOND MEAT INC|1|X|-61.6898|65.8198|25000|B1|
GME|USD|GAMESTOP CORP-CLASS A|2|X|3.8016|0.3284|>10000000|B2|
NONE|USD|NO FEE INC|3|X|NA|NA|0|B3|
GME|CAD|ANOTHER MARKET|4|X|1|9.9|5|B4|
049323AB4|USD|A BOND 06.625% 27|5|X|3.88|0.25|45000|B5|
#EOF|5
"""


def test_the_file_becomes_fee_and_available_shares_per_ticker() -> None:
    t = parse_borrow(TEXT).set_index("ticker")
    assert sorted(t.index) == ["BYND", "GME", "NONE"]
    assert (t.fee_pct["BYND"], t.available["BYND"]) == (65.8198, 25_000)
    assert t.available["GME"] == 10_000_000  # "more than ten million"
    assert math.isnan(t.fee_pct["NONE"])
    assert set(t.as_of) == {"2026.12.21 19:03:19"}


@pytest.mark.parametrize("bad", ["", TEXT.replace("#EOF|5\n", ""), TEXT.replace("|5\n", "|6\n")])
def test_a_file_that_was_cut_off_is_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="incomplete"):
        parse_borrow(bad)


def test_a_day_without_a_file_is_unknown_and_an_unlisted_name_too(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    day = date(2026, 12, 21)
    assert borrow_on(cache, day) == {}
    store_borrow(cache, day, parse_borrow(TEXT))
    known = borrow_on(cache, day)
    assert known["BYND"] == {"borrow_fee_pct": 65.82, "shares_to_borrow": 25_000}
    assert known["NONE"] == {"borrow_fee_pct": None, "shares_to_borrow": 0}
    assert "ZZZ" not in known


async def test_a_refusal_by_the_server_is_an_ordinary_outage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Refuses:
        def __init__(self, *_: Any, **__: Any) -> None:
            raise ftplib.error_temp("421 too many connections")

    monkeypatch.setattr(borrow.ftplib, "FTP", Refuses)
    with pytest.raises(ConnectionError):
        await BorrowFile().fetch()


async def test_the_file_is_read_over_ftp(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[Any] = []

    class Server:
        def __init__(self, host: str, timeout: float) -> None:
            asked.append(host)

        def __enter__(self) -> Server:
            return self

        def __exit__(self, *_: object) -> None: ...

        def login(self, user: str, passwd: str) -> None:
            asked.append((user, passwd))  # the public account of the file, not a person

        def retrbinary(self, command: str, callback: Any) -> None:
            asked.append(command)
            callback(TEXT.encode("latin-1"))

    monkeypatch.setattr(borrow.ftplib, "FTP", Server)
    df = await BorrowFile().fetch()
    assert isinstance(df, pd.DataFrame)
    assert len(df) == 3
    assert asked == ["ftp2.interactivebrokers.com", ("shortstock", ""), "RETR usa.txt"]
