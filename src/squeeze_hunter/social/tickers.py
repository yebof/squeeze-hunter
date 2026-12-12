"""Ticker strings from social text (spec 2026-12-12 §5.2, index RF4).

A cashtag (`$GME`) is a strong signal and bypasses the blocklist; a bare
upper-case word is only a candidate and is dropped when it is a common word
or acronym. Every accepted ticker fully matches TICKER_RE, so nothing odd
(paths, control characters, non-ASCII) reaches a partition key or a prompt."""

from __future__ import annotations

import re
from collections.abc import Iterable

TICKER_RE = re.compile(r"^[A-Z]{1,5}(\.[A-Z])?$")
_TRAILING = ".,!?;:)]}'\""
_CASHTAG_RE = re.compile(r"(?<![A-Za-z0-9$])\$([A-Za-z]{1,5}(?:\.[A-Za-z])?)(?![A-Za-z0-9])")
_BARE_RE = re.compile(r"(?<![A-Za-z0-9$.])([A-Z]{2,5}(?:\.[A-Z])?)(?![A-Za-z0-9])")


def make_blocklist(words: Iterable[str]) -> frozenset[str]:
    return frozenset(w.strip().upper() for w in words if w.strip())


def normalise_ticker(raw: str, *, cashtag: bool, blocklist: frozenset[str]) -> str | None:
    s = raw.strip()
    cashtag = cashtag or raw.lstrip().startswith("$")
    if s.startswith("$"):
        s = s[1:]
    s = s.rstrip(_TRAILING).upper()
    # fullmatch, never match: "$" also matches before a trailing newline.
    if not TICKER_RE.fullmatch(s):
        return None
    if not cashtag and s in blocklist:
        return None
    return s


def extract_candidates(text: str, *, blocklist: frozenset[str]) -> dict[str, bool]:
    """ticker -> whether it was seen as a cashtag."""
    found: dict[str, bool] = {}
    for m in _CASHTAG_RE.finditer(text):
        t = normalise_ticker(m.group(1), cashtag=True, blocklist=blocklist)
        if t is not None:
            found[t] = True
    for m in _BARE_RE.finditer(text):
        t = normalise_ticker(m.group(1), cashtag=False, blocklist=blocklist)
        if t is not None:
            found.setdefault(t, False)
    return found
