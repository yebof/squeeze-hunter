"""Bar storage: slow fetching, split repair, partial failures (spec 2026-12-22 §5.1)."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.team.sources import bars as bars_module
from squeeze_hunter.team.sources.bars import YahooBars, refresh_bars, with_official_close
from tests.team.helpers import make_bars, sessions

DAYS = sessions(40)


class FakeSource:
    """Serves full histories; raises for the names in `down`."""

    def __init__(self, data: dict[str, pd.DataFrame], down: dict[str, Exception] | None = None):
        self.data, self.down = data, down or {}
        self.calls: list[tuple[str, date]] = []

    async def fetch(self, ticker: str, start: date, end: date) -> pd.DataFrame:
        self.calls.append((ticker, start))
        if ticker in self.down:
            raise self.down[ticker]
        df = self.data.get(ticker, make_bars([]))
        return df[(df.session >= start) & (df.session <= end)].reset_index(drop=True)


@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    return ParquetCache(root=tmp_path)


async def test_new_sessions_are_appended_with_a_small_request(cache: ParquetCache) -> None:
    full = make_bars([10.0 + i for i in range(40)])
    cache.write_partition("bars", "X", full.iloc[:38])
    src = FakeSource({"X": full})
    r = await refresh_bars(cache, src, ["X"], DAYS[-1])
    assert (r.updated, r.missing, r.refetched) == (["X"], [], [])
    assert src.calls == [("X", DAYS[28])]  # ten sessions back from the last stored one
    pd.testing.assert_frame_equal(cache.read_partition("bars", "X"), full, check_dtype=False)


async def test_a_day_yahoo_forgets_is_kept(cache: ParquetCache) -> None:
    # Review finding: a lost entry day made a bought position disappear.
    cache.write_partition("bars", "X", make_bars([10.0] * 39))
    now = make_bars([10.0] * 40).drop(index=35)
    r = await refresh_bars(cache, FakeSource({"X": now}), ["X"], DAYS[-1])
    assert r.updated == ["X"]
    assert cache.read_partition("bars", "X").session.tolist() == DAYS


async def test_a_day_missing_from_a_new_history_is_carried_over_in_its_units(
    cache: ParquetCache,
) -> None:
    cache.write_partition("bars", "X", make_bars([100.0] * 39))
    split = make_bars([25.0] * 41, splits=[0.0] * 39 + [4.0, 0.0], start=DAYS[0])
    split = split.drop(index=5)
    r = await refresh_bars(cache, FakeSource({"X": split}), ["X"], sessions(41)[-1])
    assert r.refetched == ["X"]
    b = cache.read_partition("bars", "X")
    assert b.session.tolist() == sessions(41)
    assert set(b.close) == {25.0}
    assert b.volume.iloc[5] == 4_000_000


async def test_a_name_that_is_up_to_date_is_not_asked_again(cache: ParquetCache) -> None:
    cache.write_partition("bars", "X", make_bars([10.0] * 40))
    src = FakeSource({})
    r = await refresh_bars(cache, src, ["X"], DAYS[-1])
    assert (src.calls, r.missing) == ([], [])


async def test_a_split_triggers_a_full_refetch(cache: ParquetCache) -> None:
    cache.write_partition("bars", "X", make_bars([100.0] * 39))
    now = make_bars([25.0] * 40, splits=[0.0] * 39 + [4.0])
    src = FakeSource({"X": now})
    r = await refresh_bars(cache, src, ["X"], DAYS[-1])
    assert r.refetched == ["X"]
    assert set(cache.read_partition("bars", "X").close) == {25.0}


async def test_partial_fetch_keeps_old_bars_and_lists_the_missing(cache: ParquetCache) -> None:
    old = make_bars([10.0] * 30)
    for t in "ABCD":
        cache.write_partition("bars", t, old)
    src = FakeSource({t: make_bars([10.0] * 40) for t in "ABCD"}, down={"C": YFRateLimitError()})
    r = await refresh_bars(cache, src, list("ABCD"), DAYS[-1])
    assert (r.updated, r.missing) == (["A", "B"], ["C", "D"])
    assert [t for t, _ in src.calls] == ["A", "B", "C"]  # throttled: stop asking
    assert len(cache.read_partition("bars", "C")) == 30


async def test_other_failures_skip_only_that_name(cache: ParquetCache) -> None:
    src = FakeSource({"B": make_bars([10.0] * 40)}, down={"A": ConnectionError("x")})
    r = await refresh_bars(cache, src, ["A", "B"], DAYS[-1])
    assert (r.updated, r.missing) == (["B"], ["A"])


async def test_a_name_without_the_newest_session_is_missing(cache: ParquetCache) -> None:
    src = FakeSource({"X": make_bars([10.0] * 39)})  # stored, but halted or late today
    r = await refresh_bars(cache, src, ["X"], DAYS[-1])
    assert (r.updated, r.missing) == ([], ["X"])
    assert len(cache.read_partition("bars", "X")) == 39


async def test_programming_errors_are_not_swallowed(cache: ParquetCache) -> None:
    with pytest.raises(TypeError):
        await refresh_bars(cache, FakeSource({}, down={"X": TypeError("bug")}), ["X"], DAYS[-1])


def _yahoo(monkeypatch: pytest.MonkeyPatch, answer: Callable[[], pd.DataFrame]) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(bars_module, "_history", lambda ticker, start, end: answer())
    return slept


async def test_yahoo_waits_longer_each_time_it_is_throttled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def throttled() -> pd.DataFrame:
        raise YFRateLimitError()

    slept = _yahoo(monkeypatch, throttled)

    async def sleep(s: float) -> None:
        slept.append(s)

    with pytest.raises(YFRateLimitError):
        await YahooBars(sleep=sleep, pause_s=0.25).fetch("X", DAYS[0], DAYS[-1])
    assert slept == [60, 120, 240]


async def test_yahoo_frame_becomes_session_bars(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = pd.DataFrame(
        {
            "Open": [1.0, 2.0],
            "High": [1.5, float("nan")],
            "Low": [0.5, 1.0],
            "Close": [1.2, float("nan")],
            "Volume": [10, 20],
            "Stock Splits": [4.0, 0.0],
        },
        index=pd.DatetimeIndex(["2024-01-02", "2024-01-03"], tz="America/New_York"),
    )
    slept = _yahoo(monkeypatch, lambda: raw)

    async def sleep(s: float) -> None:
        slept.append(s)

    df = await YahooBars(sleep=sleep, pause_s=0.25).fetch("X", DAYS[0], DAYS[1])
    assert df.to_dict("records") == [  # the unfinished row without a close is dropped
        {
            "session": date(2024, 1, 2),
            "open": 1.0,
            "high": 1.5,
            "low": 0.5,
            "close": 1.2,
            "volume": 10.0,
            "split": 4.0,
        }
    ]
    assert slept == [0.25]


def _evening(closed: str) -> tuple[pd.DataFrame, dict[str, object]]:
    """What Yahoo sends on some evenings: the day's row without a close."""
    days = pd.DatetimeIndex(["2026-12-18", "2026-12-21"], tz="America/New_York")
    raw = pd.DataFrame(
        {
            "Open": [21.0, 21.33],
            "High": [22.0, 21.538],
            "Low": [20.0, 20.265],
            "Close": [21.5, float("nan")],
            "Volume": [7e6, 7_535_489],
            "Stock Splits": [0.0, 0.0],
        },
        index=days,
    )
    at = pd.Timestamp(closed, tz="America/New_York").timestamp()
    return raw, {"regularMarketPrice": 20.32, "regularMarketTime": int(at)}


def test_a_close_yahoo_left_out_comes_from_the_quote_beside_it() -> None:
    # First real evening, 2026-12-21: many live names had no close for hours.
    raw, quote = _evening("2026-12-21 16:00:03")
    assert with_official_close(raw, quote)["Close"].tolist() == [21.5, 20.32]


def test_a_quote_from_another_day_is_not_a_close() -> None:
    raw, quote = _evening("2026-12-18 16:00:00")
    assert with_official_close(raw, quote)["Close"].isna().tolist() == [False, True]


def test_a_quote_outside_the_days_range_is_not_a_close() -> None:
    raw, quote = _evening("2026-12-21 16:00:03")
    out = with_official_close(raw, quote | {"regularMarketPrice": 203.2})
    assert out["Close"].isna().tolist() == [False, True]
    assert with_official_close(raw, {})["Close"].isna().any()


def test_one_answer_from_yahoo_is_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    """yfinance's own metadata property sends a second request for each name."""
    raw, quote = _evening("2026-12-21 16:00:03")

    class Ticker:
        asked = 0

        def __init__(self, _: str) -> None:
            self._price_history = SimpleNamespace(_history_metadata=quote)

        def history(self, **_: object) -> pd.DataFrame:
            Ticker.asked += 1
            return raw

        @property
        def history_metadata(self) -> object:
            raise YFRateLimitError

    monkeypatch.setattr(bars_module.yf, "Ticker", Ticker)
    out = bars_module._history("GME", date(2026, 12, 18), date(2026, 12, 21))
    assert (Ticker.asked, out["Close"].iloc[-1]) == (1, 20.32)
