"""Phase 4 Task 6: on-demand data for shortlisted tickers."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest
from yfinance.exceptions import YFRateLimitError

from squeeze_hunter.agents.ondemand import OnDemandDeps, admit_and_fetch, si_since
from squeeze_hunter.agents.universe import DynamicUniverse
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from tests.agents.fakes import (
    FakeBars,
    FakeFinra,
    FakeOptions,
    FakeShareCounts,
    FakeSplits,
    bars_for,
    chain,
    seed_bars,
    si_row,
)

S = date(2026, 12, 11)
NOW = datetime(2026, 12, 11, 23, 0, tzinfo=UTC)


def _deps(**over: Any) -> OnDemandDeps:
    base: dict[str, Any] = dict(
        bars=FakeBars(
            {
                "ABCD": bars_for("ABCD", S, 300, close=12.5),
                "EFGH": bars_for("EFGH", S, 300, close=20.0),
            }
        ),
        shares=FakeShareCounts(
            {"ABCD": (40_000_000, 30_000_000), "EFGH": (50_000_000, 45_000_000)}
        ),
        finra=FakeFinra(
            {"ABCD": [si_row("ABCD", date(2026, 11, 13), 5_000_000, 800_000)]},
        ),
        options=FakeOptions({"ABCD": chain("ABCD", spot=12.5)}),
        splits=FakeSplits({}),
        earnings=None,
    )
    return OnDemandDeps(**{**base, **over})


async def _admit(
    cache: ParquetCache,
    settings: Settings,
    deps: OnDemandDeps,
    tickers: list[str],
    *,
    static: frozenset[str] = frozenset(),
    universe: DynamicUniverse | None = None,
    session: date = S,
    now: datetime = NOW,
):
    return await admit_and_fetch(
        tickers,
        session,
        now=now,
        cache=cache,
        settings=settings,
        listed=frozenset({"ABCD", "EFGH"}),
        static=static,
        universe=universe or DynamicUniverse(cache),
        deps=deps,
        run_id="r1",
    )


def test_si_since_covers_eight_months() -> None:
    assert si_since(S, 8) == date(2026, 5, 1)
    assert si_since(date(2026, 3, 2), 8) == date(2025, 8, 1)


async def test_new_ticker_is_backfilled_checked_and_admitted(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    u = DynamicUniverse(cache)
    deps = _deps()
    rep = await _admit(cache, agent_settings, deps, ["ABCD"], universe=u)
    assert rep.admitted == ["ABCD"]
    assert rep.eligibility["ABCD"].eligible
    assert rep.si_status == "updated"
    assert len(cache.read_partition("bars", "ABCD")) == 300
    assert list(u.events()["event"]) == ["admitted"]
    si = cache.read_partition("short_interest", "dynamic")
    assert len(si) == 1
    assert set(si.columns) == {"ticker", "settlement_date", "si_shares", "avg_daily_volume_20d"}
    assert cache.read_partition("short_interest", "all").empty
    assert deps.finra.calls == [(["ABCD"], date(2026, 5, 1))]
    assert not cache.read_partition("options", f"ABCD__{S.isoformat()}").empty


async def test_ineligible_ticker_is_not_admitted_and_fetches_no_si(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    deps = _deps(shares=FakeShareCounts({"ABCD": (4_000_000, 3_000_000)}))  # 50M market cap
    rep = await _admit(cache, agent_settings, deps, ["ABCD"])
    assert rep.eligibility["ABCD"].reason == "market_cap_below_floor"
    assert rep.admitted == []
    assert deps.finra.calls == []


async def test_si_for_all_new_tickers_is_one_batched_call(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    deps = _deps()
    rep = await _admit(cache, agent_settings, deps, ["ABCD", "EFGH"])
    assert rep.admitted == ["ABCD", "EFGH"]
    assert len(deps.finra.calls) == 1
    assert sorted(deps.finra.calls[0][0]) == ["ABCD", "EFGH"]


async def test_finra_blocked_leaves_si_missing_and_admission_proceeds(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    deps = _deps(finra=FakeFinra({}, fail=RuntimeError("all 16 files failed: 403")))
    rep = await _admit(cache, agent_settings, deps, ["ABCD"])
    assert rep.si_status.startswith("missing")
    assert "403" in rep.si_status
    assert rep.admitted == ["ABCD"]
    assert cache.read_partition("short_interest", "dynamic").empty


async def test_static_ticker_is_checked_but_not_logged_or_refetched(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    seed_bars(cache, "ABCD", S, 60, close=12.5)
    cache.append_partition(
        "reference",
        f"market_cap__{S.isoformat()}",
        pd.DataFrame([{"ticker": "ABCD", "session": S, "market_cap": 5e8}]),
        dedup_keys=["ticker"],
    )
    u = DynamicUniverse(cache)
    deps = _deps()
    rep = await _admit(
        cache, agent_settings, deps, ["ABCD"], static=frozenset({"ABCD"}), universe=u
    )
    assert rep.eligibility["ABCD"].eligible
    assert rep.admitted == []
    assert u.events().empty
    assert deps.bars.calls == []
    assert deps.shares.calls == []
    assert deps.finra.calls == []


async def test_known_dynamic_ticker_is_reshortlisted_without_refetching_si(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    u = DynamicUniverse(cache)
    first = _deps()
    await _admit(
        cache,
        agent_settings,
        first,
        ["ABCD"],
        universe=u,
        session=date(2026, 12, 10),
        now=datetime(2026, 12, 10, 23, 0, tzinfo=UTC),
    )
    deps = _deps()
    rep = await _admit(cache, agent_settings, deps, ["ABCD"], universe=u)
    assert rep.reshortlisted == ["ABCD"]
    assert rep.admitted == []
    assert deps.finra.calls == []
    assert list(u.events()["event"]) == ["admitted", "reshortlisted"]


async def test_unsafe_ticker_string_never_reaches_the_cache(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    deps = _deps()
    rep = await _admit(cache, agent_settings, deps, ["../etc"])
    assert rep.failed == {"../etc": "invalid_ticker"}
    assert list(tmp_path.rglob("*")) == []
    assert deps.bars.calls == []


async def test_split_and_option_fetch_failures_do_not_undo_admission(
    tmp_path: Path, agent_settings: Settings
) -> None:
    """Pre-flight ruling (T6): steps 7 and 9 are isolated per ticker."""
    cache = ParquetCache(root=tmp_path)
    deps = _deps(
        splits=FakeSplits({}, fail={"ABCD": ConnectionError("down")}),
        options=FakeOptions({}, fail={"ABCD": IndexError("empty history")}),
    )
    rep = await _admit(cache, agent_settings, deps, ["ABCD"])
    assert rep.admitted == ["ABCD"]
    assert rep.failed == {"ABCD": "splits_fetch_failed,options_fetch_failed"}


async def test_bars_fetch_failure_is_recorded_and_not_admitted(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    deps = _deps(bars=FakeBars({}, fail={"ABCD": TimeoutError()}))
    rep = await _admit(cache, agent_settings, deps, ["ABCD"])
    assert rep.failed == {"ABCD": "bars_fetch_failed"}
    assert rep.eligibility["ABCD"].reason == "no_bars"
    assert rep.admitted == []


async def test_live_finra_falls_back_to_the_anonymous_api_without_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On-demand SI mirrors backfill_finra's CDN -> API fallback. The dataset is
    public, so the API is used with or without credentials."""
    from squeeze_hunter.agents import ondemand
    from squeeze_hunter.data.providers import finra_api

    cdn = FakeFinra({}, fail=RuntimeError("403"))
    source = ondemand._FinraWithApiFallback(cdn)
    seen: list[tuple[str, list[str], date | None]] = []

    async def fake_api(self, tickers, since=None):
        seen.append((self.client_id, list(tickers), since))
        return {"ABCD": [si_row("ABCD", date(2026, 11, 13), 1, 1)]}

    monkeypatch.setattr(finra_api.FinraApiClient, "fetch_short_interest", fake_api)
    monkeypatch.setattr(finra_api, "api_credentials_from_env", lambda: None)
    out = await source.fetch_short_interest_bulk(["ABCD"], since=date(2026, 5, 1))
    assert len(out["ABCD"]) == 1
    monkeypatch.setattr(finra_api, "api_credentials_from_env", lambda: ("id", "secret"))
    await source.fetch_short_interest_bulk(["ABCD"], since=date(2026, 5, 1))
    assert seen == [
        ("", ["ABCD"], date(2026, 5, 1)),
        ("id", ["ABCD"], date(2026, 5, 1)),
    ]


@pytest.mark.parametrize(
    "exc",
    [
        httpx.HTTPStatusError(
            "403", request=httpx.Request("POST", "https://x"), response=httpx.Response(403)
        ),
        httpx.ConnectError("down"),
        ValueError("bad json"),
    ],
)
async def test_finra_api_fallback_failure_leaves_si_missing(
    tmp_path: Path, agent_settings: Settings, exc: Exception
) -> None:
    # Review F10: the API fallback's errors are not RuntimeError and used to
    # abort the whole agent run before reviews.
    cache = ParquetCache(root=tmp_path)
    rep = await _admit(cache, agent_settings, _deps(finra=FakeFinra({}, fail=exc)), ["ABCD"])
    assert rep.si_status.startswith("missing")
    assert rep.admitted == ["ABCD"]


async def test_yahoo_rate_limit_fails_one_ticker_not_the_run(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    deps = _deps(
        splits=FakeSplits({}, fail={"ABCD": YFRateLimitError()}),
        options=FakeOptions({}, fail={"ABCD": YFRateLimitError()}),
        bars=FakeBars(
            {"ABCD": bars_for("ABCD", S, 300, close=12.5)}, fail={"EFGH": YFRateLimitError()}
        ),
    )
    rep = await _admit(cache, agent_settings, deps, ["ABCD", "EFGH"])
    assert rep.admitted == ["ABCD"]
    assert rep.failed == {
        "ABCD": "splits_fetch_failed,options_fetch_failed",
        "EFGH": "bars_fetch_failed",
    }


async def test_reshortlisted_ticker_refreshes_si_after_the_refresh_window(
    tmp_path: Path, agent_settings: Settings
) -> None:
    # Review F11: dynamic SI was fetched only on first admission.
    cache = ParquetCache(root=tmp_path)
    u = DynamicUniverse(cache)
    first = date(2026, 12, 1)
    await _admit(
        cache,
        agent_settings,
        _deps(),
        ["ABCD"],
        universe=u,
        session=first,
        now=datetime(2026, 12, 1, 23, 0, tzinfo=UTC),
    )
    assert (S - first).days >= agent_settings.data.finra_refresh_days
    deps = _deps()
    rep = await _admit(cache, agent_settings, deps, ["ABCD"], universe=u)
    assert rep.reshortlisted == ["ABCD"]
    assert [c[0] for c in deps.finra.calls] == [["ABCD"]]
    assert rep.si_status == "updated"


async def test_failed_si_fetch_is_retried_at_the_next_shortlisting(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    u = DynamicUniverse(cache)
    blocked = _deps(finra=FakeFinra({}, fail=RuntimeError("403")))
    await _admit(
        cache,
        agent_settings,
        blocked,
        ["ABCD"],
        universe=u,
        session=date(2026, 12, 10),
        now=datetime(2026, 12, 10, 23, 0, tzinfo=UTC),
    )
    deps = _deps()
    await _admit(cache, agent_settings, deps, ["ABCD"], universe=u)
    assert [c[0] for c in deps.finra.calls] == [["ABCD"]]
    assert not cache.read_partition("short_interest", "dynamic").empty
