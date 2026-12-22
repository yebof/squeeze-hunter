"""Short interest as a share of shares outstanding, using only what was known
at each settlement (spec 2026-12-22 §2, §5.1).

Today's share count is never applied to the past: the old pipeline did that
and showed GameStop at 62% in December 2020, when it was near 100%."""

from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date, timedelta

import pandas as pd

COLUMNS = ["ticker", "cik", "sic", "settlement", "si_shares", "si_pct", "days_to_cover", "adv"]
_NAMED = "by_name"  # whether the name or only the ticker led to the company
MAX_SHARE_AGE_DAYS = 200
MAX_RATIO = 1.5  # above this the two sources describe different things

Splits = Mapping[str, list[tuple[date, float]]]

_NOISE = re.compile(
    r"\b(COMMON|STOCKS?|SHARES?|CLASS [A-C]|CL [A-C]|ORDINARY|INCORPORATED|INC|CORPORATION|CORP|"
    r"COMPANY|CO|LIMITED|LTD|PLC|N ?V|S ?A|LLC|L ?P|HOLDINGS?|HLDGS?|GROUP|THE|NEW|DE|NEVADA|"
    r"DELAWARE|AMERICAN DEPOSITARY.*|ADS|ADR|EACH.*|PAR VALUE.*|VOTING|TRUST)\b"
)


# Whole words only: "United" and "Bright" are companies.
_NOT_COMMON = re.compile(
    r"\b(ETFS?|ETNS?|FUNDS?|WARRANTS?|PREFERRED|PFD|RIGHTS?|UNITS?|NOTES?|DEBENTURES?|"
    r"DEPOSITARY SHARES EACH|ISHARES|PROSHARES|DIREXION|SPDR|VANGUARD)\b"
)
_COMMODITY_POOL = 6221


_CUT = 30  # FINRA ends every name here, often inside a word
_NOT_COMMON_WORDS = ("WARRANTS", "PREFERRED", "RIGHTS", "DEBENTURES")


def is_common_stock(name: str, sic: int) -> bool:
    x = name.upper()
    last = x.rpartition(" ")[2] if len(x) >= _CUT else ""
    if len(last) >= 4 and any(w.startswith(last) for w in _NOT_COMMON_WORDS):
        return False
    return sic != _COMMODITY_POOL and _NOT_COMMON.search(x) is None


def normalise_name(raw: str) -> str:
    """A key that is equal for FINRA's and the SEC's spelling of one company."""
    x = raw.upper().replace("&AMP;", "&").replace(".COM", "COM")
    x = re.sub(r"/[A-Z ]+/?$", " ", x)  # state suffix, "/DE/"
    x = re.sub(r"[^A-Z0-9& ]", " ", x)
    return re.sub(r"\s+", "", _NOISE.sub(" ", x))


_NOISE_WORDS = ("COMMON", "STOCK", "SHARES", "CLASS", "ORDINARY", "INCORPORATED", "CORPORATION")


def _without_cut_word(raw: str) -> str:
    """Drop a last word that is only the start of a noise word."""
    if len(raw) < _CUT:
        return raw
    head, _, tail = raw.rpartition(" ")
    tail = tail.upper()
    return head if tail and any(w.startswith(tail) for w in _NOISE_WORDS) else raw


def without_namesakes(df: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    """Two companies can bear one name, at once (Blue Owl Capital Inc. and Corp.)
    or years apart. Dates do not tell them apart: share counts often show a name
    only in later quarters than the first that used it. So where a company is
    present by its name and under the ticker of the directory, a ticker the
    directory does not give to it belongs to the other one. A row found by its
    ticker alone proves nothing: tickers change hands."""
    own = set(zip(companies["ticker"], companies["cik"], strict=True))
    mine = pd.Series(
        [pair in own for pair in zip(df["ticker"], df["cik"], strict=True)],
        index=df.index,
        dtype=bool,
    )
    sure = mine & df[_NAMED].astype(bool)
    return df[mine | ~sure.groupby([df["settlement"], df["cik"]]).transform("any")]


def _match(si: pd.DataFrame, shares: pd.DataFrame, companies: pd.DataFrame) -> pd.DataFrame:
    """Add `cik` and `sic`: by a name only one company has, else by ticker.

    The name goes first because the ticker directory is today's: in 2018 the
    ticker P belonged to Pandora, not to the company that uses it now."""
    names = shares[["cik", "name"]].drop_duplicates()
    names = names.assign(key=names["name"].map(normalise_name))[["cik", "key"]].drop_duplicates()
    names = names[(names["key"] != "") & ~names["key"].duplicated(keep=False)]
    listed = companies[companies["ticker"] != ""].drop_duplicates("ticker", keep="last")
    key_to_cik = names.set_index("key")["cik"]
    by_name = si["name"].map(normalise_name).map(key_to_cik)
    by_name = by_name.fillna(si["name"].map(_without_cut_word).map(normalise_name).map(key_to_cik))
    by_ticker = si["ticker"].map(listed.set_index("ticker")["cik"])
    out = si.assign(cik=by_name.fillna(by_ticker), **{_NAMED: by_name.notna()})
    out = out[out["cik"].notna()].assign(cik=lambda d: d["cik"].astype("int64"))
    out = without_namesakes(out, companies)
    industry = companies.drop_duplicates("cik", keep="last").set_index("cik")["sic"]
    sic = pd.to_numeric(out["cik"].map(industry), errors="coerce")
    return out.assign(sic=sic.fillna(0).astype("int64"))


def _split_factor(splits: list[tuple[date, float]], after: date, until: date) -> float:
    factor = 1.0
    for day, ratio in splits:
        if after < day <= until:
            factor *= ratio
    return factor


def si_table(
    si: pd.DataFrame,
    shares: pd.DataFrame,
    companies: pd.DataFrame,
    splits: Splits,
    *,
    share_lag_days: int = 5,
    max_age_days: int = MAX_SHARE_AGE_DAYS,
    across_splits: bool = True,
) -> pd.DataFrame:
    """One row per (ticker, settlement) whose share count is known."""
    columns = [*COLUMNS, _NAMED]
    if si.empty or shares.empty:
        return pd.DataFrame(columns=columns)
    left = _match(si, shares, companies)
    left = left.assign(_at=pd.to_datetime(left["settlement"]).astype("datetime64[ns]"))
    end = pd.to_datetime(shares["end"]).astype("datetime64[ns]")
    right = shares.assign(_at=end + pd.Timedelta(days=share_lag_days))[
        ["cik", "end", "shares", "_at"]
    ]
    right = right.assign(cik=right["cik"].astype("int64"))
    df = pd.merge_asof(
        left.sort_values("_at"),
        right.sort_values(["_at", "end"]),
        on="_at",
        by="cik",
        tolerance=timedelta(days=max_age_days - share_lag_days),
    )
    df = df[df["shares"].notna()]
    if df.empty:
        return pd.DataFrame(columns=columns)
    factor = [
        _split_factor(splits.get(t, []), e, s)
        for t, e, s in zip(df["ticker"], df["end"], df["settlement"], strict=True)
    ]
    df = df.assign(si_pct=df["si_shares"] / (df["shares"] * factor))
    if not across_splits:
        df = df[pd.Series(factor, index=df.index) == 1.0]
    df = df[(df["si_pct"] > 0) & (df["si_pct"] < MAX_RATIO)]
    return df.sort_values(["settlement", "ticker"]).reset_index(drop=True)[columns]
