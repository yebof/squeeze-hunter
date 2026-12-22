"""What it costs to borrow a stock, from Interactive Brokers' public
short-stock file (spec 2026-12-22 §5.1).

The file shows this moment only, so our own history starts on the day we
first store it. It is one broker's view, not the whole market's."""

from __future__ import annotations

import asyncio
import ftplib
from dataclasses import dataclass
from datetime import date
from typing import Any, Protocol

import pandas as pd

from squeeze_hunter.data.cache import ParquetCache

HOST = "ftp2.interactivebrokers.com"
USER = "shortstock"  # the public login of this file; it has no password
FILE = "usa.txt"
DOMAIN = "borrow"
COLUMNS = ["ticker", "fee_pct", "available", "as_of"]
_FIELDS = 8


class BorrowSource(Protocol):
    async def fetch(self) -> pd.DataFrame: ...


@dataclass
class BorrowFile:
    timeout_s: float = 60.0

    async def fetch(self) -> pd.DataFrame:
        return parse_borrow(await asyncio.to_thread(self._download))

    def _download(self) -> str:
        parts: list[bytes] = []
        try:
            with ftplib.FTP(HOST, timeout=self.timeout_s) as ftp:
                ftp.login(USER, "")
                ftp.retrbinary(f"RETR {FILE}", parts.append)
        except (ftplib.Error, EOFError) as e:
            raise ConnectionError(f"borrow file: {e}") from e
        return b"".join(parts).decode("latin-1")


def _number(text: str) -> float:
    return float(pd.to_numeric(text.lstrip(">"), errors="coerce"))


def parse_borrow(text: str) -> pd.DataFrame:
    """US-dollar rows with a plain ticker. The last line holds the number of
    rows; without a match the file was cut off."""
    lines = text.splitlines()
    rows = [line for line in lines if not line.startswith("#")]
    if not lines or lines[-1] != f"#EOF|{len(rows)}":
        raise ValueError("incomplete borrow file")
    as_of = " ".join(lines[0].split("|")[1:3])
    out = []
    for line in rows:
        f = line.split("|")
        if len(f) >= _FIELDS and f[1] == "USD" and f[0].isalpha() and f[0].isupper():
            out.append((f[0], _number(f[6]), _number(f[7]), as_of))
    return pd.DataFrame(out, columns=COLUMNS).drop_duplicates("ticker", ignore_index=True)


def store_borrow(cache: ParquetCache, session: date, df: pd.DataFrame) -> None:
    cache.write_partition(DOMAIN, session.isoformat(), df)


def borrow_on(cache: ParquetCache, session: date) -> dict[str, dict[str, Any]]:
    """Facts by ticker; a name that is missing is unknown."""
    df = cache.read_partition(DOMAIN, session.isoformat())
    if df.empty:
        return {}
    return {
        str(t): {
            "borrow_fee_pct": None if pd.isna(fee) else round(float(fee), 2),
            "shares_to_borrow": None if pd.isna(n) else int(n),
        }
        for t, fee, n in zip(df["ticker"], df["fee_pct"], df["available"], strict=True)
    }
