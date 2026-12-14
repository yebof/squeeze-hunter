"""P6 Task 14: backfilled reference snapshots for the simulation window."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from squeeze_hunter.agents.eligibility import check_eligibility
from squeeze_hunter.agents.reference import is_backfilled
from squeeze_hunter.config import load_settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.schema import Bar
from squeeze_hunter.evaluation.backfill_reference import backfill_reference, reference_note
from squeeze_hunter.social.symbols import SymbolDirectory
from tests.agents.fakes import seed_bars

REPO = Path(__file__).resolve().parents[2]
D = date(2026, 8, 3)
TOL = 0.01  # agents config data.bars_readjust_tolerance


@dataclass
class FakeShares:
    """Yahoo as of now. fetch_bars echoes the cached bars (so they agree)
    times `rescale[t]`, the factor a split after caching would apply."""

    cache: ParquetCache
    history: dict[str, list[tuple[date, int]]]
    splits: dict[str, list[tuple[date, float]]] = field(default_factory=dict)
    fail: dict[str, Exception] = field(default_factory=dict)
    rescale: dict[str, float] = field(default_factory=dict)
    no_bars: frozenset[str] = frozenset()
    bars_fail: dict[str, Exception] = field(default_factory=dict)
    flat_close: dict[str, float] = field(default_factory=dict)

    async def fetch_bars(
        self, ticker: str, start: datetime, end: datetime, resolution: str = "1d"
    ) -> list[Bar]:
        if ticker in self.bars_fail:
            raise self.bars_fail[ticker]
        if ticker in self.no_bars:
            return []
        df = self.cache.read_partition("bars", ticker)
        k = self.rescale.get(ticker, 1.0)
        out = []
        for r in df.to_dict("records"):
            ts = pd.Timestamp(r["ts"]).to_pydatetime()
            if start <= ts < end:
                c = self.flat_close.get(ticker, float(r["close"]) * k)
                out.append(Bar(ticker=ticker, ts=ts, open=c, high=c, low=c, close=c, volume=1))
        return out

    async def shares_history(self, ticker: str, start: date, end: date) -> list[tuple[date, int]]:
        if ticker in self.fail:
            raise self.fail[ticker]
        return [(d, n) for d, n in self.history.get(ticker, []) if start <= d <= end]

    async def get_split_ratios(self, ticker: str) -> list[tuple[date, float]]:
        return self.splits.get(ticker, [])


def _real_symbols(cache: ParquetCache, session: date, tickers: list[str]) -> None:
    cache.write_partition(
        "reference",
        f"symbols__{session.isoformat()}",
        pd.DataFrame(
            {
                "ticker": tickers,
                "exchange": ["NASDAQ"] * len(tickers),
                "security_name": [f"{t} Inc" for t in tickers],
            }
        ),
    )


async def test_backfill_writes_point_in_time_market_cap_from_shares_and_close(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=10.0)
    shares = FakeShares(
        cache, {"AAA": [(date(2026, 6, 30), 50_000_000), (date(2026, 8, 10), 60_000_000)]}
    )
    rep = await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    row = cache.read_partition("reference", "market_cap__2026-08-03").iloc[0]
    assert row["market_cap"] == 500_000_000  # the August 10 count is not visible yet
    assert row["shares_outstanding"] == 50_000_000
    assert row["close"] == 10.0
    assert bool(row["backfilled"])
    assert row["ticker"] == "AAA"
    assert rep.written_sessions == 1
    assert rep.missing == {}
    assert rep.symbols_source is None
    assert is_backfilled(cache, "market_cap__2026-08-03")


async def test_backfill_adjusts_for_a_reverse_split_after_the_share_date(tmp_path):
    """Cached closes are split-adjusted, share counts are as reported: a
    1-for-10 reverse split on 09-01 makes the cached 08-03 close 100 for a
    real close of 10."""
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=100.0)
    shares = FakeShares(
        cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]}, splits={"AAA": [(date(2026, 9, 1), 0.1)]}
    )
    await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    row = cache.read_partition("reference", "market_cap__2026-08-03").iloc[0]
    assert row["market_cap"] == pytest.approx(500_000_000)


async def test_backfill_ignores_splits_before_the_share_date(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=10.0)
    shares = FakeShares(
        cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]}, splits={"AAA": [(date(2026, 1, 5), 4.0)]}
    )
    await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    assert cache.read_partition("reference", "market_cap__2026-08-03").iloc[0][
        "market_cap"
    ] == pytest.approx(500_000_000)


async def test_backfill_never_overwrites_or_reaches_into_real_snapshot_dates(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", date(2026, 12, 15), 40, close=10.0)
    _real_symbols(cache, date(2026, 12, 14), ["AAA"])
    cache.write_partition(
        "reference",
        "market_cap__2026-12-14",
        pd.DataFrame({"ticker": ["AAA"], "market_cap": [1.0]}),
    )
    shares = FakeShares(cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]})
    with pytest.raises(ValueError, match="2026-12-14"):
        await backfill_reference(
            cache, ["AAA"], date(2026, 12, 1), date(2026, 12, 15), shares, tolerance=TOL
        )
    assert not cache.read_partition("reference", "market_cap__2026-12-01").shape[0]
    assert cache.read_partition("reference", "market_cap__2026-12-14")["market_cap"].tolist() == [
        1.0
    ]


async def test_backfill_skips_sessions_that_already_have_a_snapshot(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=10.0)
    shares = FakeShares(cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]})
    await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    shares.history["AAA"] = [(date(2026, 6, 30), 1)]
    rep = await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    assert rep.written_sessions == 0
    assert (
        cache.read_partition("reference", "market_cap__2026-08-03").iloc[0]["market_cap"]
        == 500_000_000
    )


async def test_backfill_missing_shares_leaves_ticker_ineligible(tmp_path):
    cache = ParquetCache(tmp_path)
    for t in ("AAA", "BBB"):
        seed_bars(cache, t, D, 60, close=10.0)
    _real_symbols(cache, date(2026, 12, 14), ["AAA", "BBB"])
    shares = FakeShares(cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]})
    rep = await backfill_reference(cache, ["AAA", "BBB", "CCC"], D, D, shares, tolerance=TOL)
    assert rep.missing == {"BBB": "no_shares", "CCC": "no_bar"}
    assert rep.symbols_source == date(2026, 12, 14)
    listed = SymbolDirectory(cache).as_of(D)
    assert listed == {"AAA", "BBB"}
    assert is_backfilled(cache, f"symbols__{D.isoformat()}")
    cfg = load_settings(REPO / "config/settings.example.yml").universe
    result = check_eligibility("BBB", D, cache=cache, listed=listed, cfg=cfg)
    assert result.reason == "missing_market_cap"
    assert check_eligibility("AAA", D, cache=cache, listed=listed, cfg=cfg).eligible


async def test_backfill_fetch_error_is_recorded_per_ticker(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=10.0)
    rep = await backfill_reference(
        cache,
        ["AAA"],
        D,
        D,
        FakeShares(cache, {}, fail={"AAA": ConnectionError("down")}),
        tolerance=TOL,
    )
    assert rep.missing == {"AAA": "fetch_error"}


async def test_reference_note_counts_backfilled_sessions(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 60, close=10.0)
    _real_symbols(cache, date(2026, 12, 14), ["AAA"])
    shares = FakeShares(cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]})
    await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    note = reference_note(cache, [D, date(2026, 12, 14)])  # 12-14 uses the real list
    assert note == (
        "Reference snapshots: 1/2 sessions backfilled (shares x close; symbol list from "
        "2026-12-14, survivorship caveat; float not backfilled)"
    )
    assert reference_note(cache, [date(2026, 8, 4)]).startswith(
        "Reference snapshots: 1/1"
    )  # falls back to the backfilled symbol list
    assert reference_note(ParquetCache(tmp_path / "empty"), [D]) is None


def test_real_market_cap_rows_carry_backfilled_false(tmp_path):
    import asyncio

    from squeeze_hunter.agents.reference import refresh_reference
    from tests.agents.fakes import FakeShareCounts

    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 5, close=10.0)
    asyncio.run(
        refresh_reference(
            ["AAA"],
            D,
            cache,
            FakeShareCounts({"AAA": (1_000_000, None)}),
            now=datetime(2026, 8, 3, 22, tzinfo=UTC),
        )
    )
    row = cache.read_partition("reference", "market_cap__2026-08-03").iloc[0]
    assert not bool(row["backfilled"])
    assert not is_backfilled(cache, "market_cap__2026-08-03")


def test_backfill_cli_refuses_today_or_later_and_real_snapshot_dates(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import squeeze_hunter.agents.cli as agents_cli
    from squeeze_hunter.cli import app

    monkeypatch.setattr(agents_cli, "_utcnow", lambda: datetime(2026, 12, 14, 15, tzinfo=UTC))
    cache = ParquetCache(tmp_path / "parquet")
    _real_symbols(cache, date(2026, 12, 10), ["AAA"])
    tickers = tmp_path / "u.txt"
    tickers.write_text("AAA\n")
    base = ["agents", "backfill-reference", "--data", str(cache.root), "--tickers", str(tickers)]
    today = CliRunner().invoke(app, [*base, "--start", "2026-12-01", "--end", "2026-12-14"])
    assert today.exit_code == 2
    assert "before today" in today.output
    real = CliRunner().invoke(app, [*base, "--start", "2026-12-01", "--end", "2026-12-11"])
    assert real.exit_code == 2
    assert "2026-12-10" in real.output


async def test_backfill_with_unadjusted_cached_bars_across_later_split(tmp_path):
    """P6 review minor: the cached 08-03 close (10) predates a later 1-for-10
    reverse split, while Yahoo now says 100. The cached history is in old
    units, so the ticker gets no market cap (fail closed) rather than a cap
    10x too small, and the sim does not trade it on mixed-unit bars."""
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=10.0)
    seed_bars(cache, "BBB", D, 40, close=10.0)
    shares = FakeShares(
        cache,
        {"AAA": [(date(2026, 6, 30), 50_000_000)], "BBB": [(date(2026, 6, 30), 50_000_000)]},
        splits={"AAA": [(date(2026, 9, 1), 0.1)]},
        rescale={"AAA": 10.0},
    )
    rep = await backfill_reference(cache, ["AAA", "BBB"], D, D, shares, tolerance=TOL)
    assert rep.missing == {"AAA": "bars_stale_units"}
    rows = cache.read_partition("reference", "market_cap__2026-08-03")
    assert list(rows["ticker"]) == ["BBB"]


async def test_backfill_without_fresh_bars_fails_closed(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=10.0)
    shares = FakeShares(
        cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]}, no_bars=frozenset({"AAA"})
    )
    rep = await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    assert rep.missing == {"AAA": "bars_unverified"}
    assert rep.written_sessions == 0


def test_backfill_cli_names_stale_tickers_and_the_refetch(tmp_path, monkeypatch):
    from typer.testing import CliRunner

    import squeeze_hunter.agents.cli as agents_cli
    import squeeze_hunter.data.providers.yahoo as yahoo
    from squeeze_hunter.cli import app

    monkeypatch.setattr(agents_cli, "_utcnow", lambda: datetime(2026, 12, 14, 15, tzinfo=UTC))
    cache = ParquetCache(tmp_path / "parquet")
    seed_bars(cache, "AAA", D, 40, close=10.0)
    fake = FakeShares(cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]}, rescale={"AAA": 10.0})
    monkeypatch.setattr(yahoo, "YahooProvider", lambda: fake)
    tickers = tmp_path / "u.txt"
    tickers.write_text("AAA\n")
    out = CliRunner().invoke(
        app,
        [
            "agents",
            "backfill-reference",
            "--data",
            str(cache.root),
            "--tickers",
            str(tickers),
            "--start",
            D.isoformat(),
            "--end",
            D.isoformat(),
        ],
    )
    assert out.exit_code == 0, out.output
    assert "AAA: bars_stale_units" in out.output
    assert "cached bars predate a split for: AAA" in out.output
    assert "ingest bars" in out.output


async def test_backfill_rerun_adds_a_ticker_after_its_bars_were_reingested(tmp_path):
    """Split review I2: following the hint (re-ingest, run again) must add
    the ticker to the sessions the first run backfilled without it."""
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=10.0)
    seed_bars(cache, "BBB", D, 40, close=10.0)
    history = {"AAA": [(date(2026, 6, 30), 50_000_000)], "BBB": [(date(2026, 6, 30), 50_000_000)]}
    first = await backfill_reference(
        cache,
        ["AAA", "BBB"],
        D,
        D,
        FakeShares(cache, history, rescale={"AAA": 10.0}),
        tolerance=TOL,
    )
    assert first.missing == {"AAA": "bars_stale_units"}
    seed_bars(cache, "AAA", D, 40, close=100.0)  # `ingest bars` re-fetched AAA
    again = await backfill_reference(
        cache, ["AAA", "BBB"], D, D, FakeShares(cache, history), tolerance=TOL
    )
    assert again.missing == {}
    assert again.written_sessions == 1
    rows = cache.read_partition("reference", "market_cap__2026-08-03").set_index("ticker")
    assert sorted(rows.index) == ["AAA", "BBB"]
    assert rows.loc["AAA", "market_cap"] == pytest.approx(5_000_000_000)
    assert bool(rows.loc["AAA", "backfilled"])


async def test_backfill_checks_cached_history_before_the_window(tmp_path):
    """Split review minor: the sim reads bars before the window (lookbacks),
    so old-unit closes there fail the ticker too."""
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=[10.0] * 30 + [1.0] * 10)
    shares = FakeShares(cache, {"AAA": [(date(2026, 6, 30), 50_000_000)]}, flat_close={"AAA": 1.0})
    rep = await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    assert rep.missing == {"AAA": "bars_stale_units"}


async def test_backfill_bar_fetch_error_writes_no_market_cap(tmp_path):
    cache = ParquetCache(tmp_path)
    seed_bars(cache, "AAA", D, 40, close=10.0)
    shares = FakeShares(
        cache,
        {"AAA": [(date(2026, 6, 30), 50_000_000)]},
        bars_fail={"AAA": ConnectionError("down")},
    )
    rep = await backfill_reference(cache, ["AAA"], D, D, shares, tolerance=TOL)
    assert rep.missing == {"AAA": "fetch_error"}
    assert rep.written_sessions == 0
