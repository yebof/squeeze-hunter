"""Failure types a market-data fetch may raise for one ticker.

yfinance re-raises its own exceptions (YFRateLimitError on HTTP 429, for
example), which subclass plain Exception; they are transient data failures,
not programming errors, so per-ticker handlers must catch them too."""

from __future__ import annotations

import httpx
from yfinance.exceptions import YFException

# Programming errors (AttributeError, TypeError, ...) are deliberately absent.
DATA_FETCH_ERRORS: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
    KeyError,
    ValueError,
    httpx.HTTPError,
    YFException,
)
