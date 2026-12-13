"""Phase 4 Task 7: the ingest_eod agent hook (agent bars, split re-backfill,
reference snapshots and option snapshots)."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from squeeze_hunter.agents.reference import market_cap
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.ingest.eod import AgentIngest, ingest_eod
from tests.agents.fakes import (
    FakeOptions,
    FakeShareCounts,
    FakeSplits,
    bars_for,
    chain,
    seed_bars,
)
from tests.ingest.test_eod import _FakeYahoo

NOW = datetime(2026, 12, 10, 22, 0, tzinfo=UTC)  # 17:00 ET Thursday
S = date(2026, 12, 10)


@pytest.fixture(autouse=True)
def _no_finra_or_earnings(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.delenv("FINNHUB_KEY", raising=False)
    with patch("squeeze_hunter.ingest.eod.backfill_finra", AsyncMock()):
        yield


async def test_eod_writes_option_snapshots_only_for_agent_tickers(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    for t in ("GME", "ABCD"):
        seed_bars(cache, t, S, 30)
    hook = AgentIngest(
        bar_tickers=["ABCD"],
        option_tickers=["ABCD"],
        reference_tickers=["GME", "ABCD"],
        options=FakeOptions({"ABCD": chain("ABCD", spot=10.0), "GME": chain("GME", spot=10.0)}),
        shares=FakeShareCounts(
            {"GME": (300_000_000, 250_000_000), "ABCD": (40_000_000, 30_000_000)}
        ),
        splits=FakeSplits({}),
    )
    rep = await ingest_eod(["GME"], cache, Settings(), NOW, yahoo=_FakeYahoo({}), agent=hook)
    assert rep.options_written == ["ABCD"]
    assert cache.read_partition("options", f"GME__{S}").empty  # f5 for static names unchanged
    assert market_cap(cache, "GME", S) == pytest.approx(3e8 * 10.0)
    assert rep.ok


async def test_split_on_agent_ticker_rebackfills_full_history_in_one_unit(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    seed_bars(cache, "ABCD", date(2026, 12, 9), 30, close=100.0)  # pre-split units
    adjusted = bars_for("ABCD", S, 31, close=25.0)  # Yahoo returns split-adjusted history
    yahoo = _FakeYahoo({"ABCD": adjusted})
    hook = AgentIngest(
        bar_tickers=["ABCD"],
        option_tickers=[],
        reference_tickers=[],
        options=FakeOptions({}),
        shares=FakeShareCounts({}),
        splits=FakeSplits({"ABCD": [(S, 4.0)]}),
    )
    rep = await ingest_eod([], cache, Settings(), NOW, yahoo=yahoo, agent=hook)
    closes = cache.read_partition("bars", "ABCD")["close"]
    assert rep.splits_rebackfilled == ["ABCD"]
    assert rep.splits_new == {"ABCD": [(S, 4.0)]}
    assert len(closes) == 31
    assert closes.max() < 30.0
    n_calls = len(yahoo.calls)
    rep2 = await ingest_eod([], cache, Settings(), NOW, yahoo=yahoo, agent=hook)
    assert rep2.splits_rebackfilled == []
    assert rep2.splits_new == {}
    assert len(yahoo.calls) == n_calls  # split already recorded, bars current


async def test_split_rebackfill_failure_keeps_the_cached_bars(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    seed_bars(cache, "ABCD", S, 30, close=100.0)
    yahoo = _FakeYahoo({}, fail={"ABCD"})
    hook = AgentIngest(
        bar_tickers=["ABCD"],
        option_tickers=[],
        reference_tickers=[],
        options=FakeOptions({}),
        shares=FakeShareCounts({}),
        splits=FakeSplits({"ABCD": [(S, 4.0)]}),
    )
    rep = await ingest_eod([], cache, Settings(), NOW, yahoo=yahoo, agent=hook)
    assert rep.splits_rebackfilled == []
    assert rep.splits_new == {}
    assert len(cache.read_partition("bars", "ABCD")) == 30


async def test_option_fetch_failure_is_reported(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    seed_bars(cache, "ABCD", S, 30)
    hook = AgentIngest(
        bar_tickers=["ABCD"],
        option_tickers=["ABCD"],
        reference_tickers=[],
        options=FakeOptions({}, fail={"ABCD": IndexError("empty")}),
        shares=FakeShareCounts({}),
        splits=FakeSplits({}),
    )
    rep = await ingest_eod([], cache, Settings(), NOW, yahoo=_FakeYahoo({}), agent=hook)
    assert rep.options_failed == ["ABCD"]
    assert not rep.ok


async def test_eod_without_agent_hook_writes_no_agent_partitions(tmp_path: Path) -> None:
    cache = ParquetCache(root=tmp_path)
    seed_bars(cache, "GME", S, 30)
    rep = await ingest_eod(["GME"], cache, Settings(), NOW, yahoo=_FakeYahoo({}))
    assert cache.list_partitions("reference") == []
    assert cache.list_partitions("options") == []
    assert (rep.options_written, rep.options_failed, rep.reference_failed) == ([], [], {})
    assert rep.splits_rebackfilled == []
