"""Phase 4 Task 8: point-in-time research tools and the tool ledger."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from squeeze_hunter.agents.tools import ResearchTools, ToolLedger, resolve_field
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.trading_calendar import NY
from tests.agents.fakes import chain, seed_bars
from tests.fakes.fake_social import make_post

CLOCK = datetime(2026, 12, 11, 23, 0, tzinfo=UTC)


def tools_for(
    cache: ParquetCache,
    settings: Settings,
    *,
    clock: datetime,
    static: frozenset[str],
    features: pd.DataFrame | None = None,
    archive: SocialArchive | None = None,
    namespace: str = "live",
    extra_posts: dict | None = None,
) -> ResearchTools:
    return ResearchTools(
        provider=BacktestProvider(
            cache=cache,
            clock=Clock(now=clock),
            finra_publication_lag_bdays=settings.data.finra_publication_lag_bdays,
        ),
        cache=cache,
        session=clock.astimezone(NY).date(),
        cutoff=clock,
        settings=settings,
        static_tickers=static,
        archive=archive or SocialArchive(cache),
        features=features if features is not None else pd.DataFrame(),
        namespace=namespace,
        extra_posts=extra_posts or {},
    )


async def test_tools_reject_unsafe_or_unknown_arguments(
    tmp_path: Path, agent_settings: Settings
) -> None:
    tools = tools_for(ParquetCache(root=tmp_path), agent_settings, clock=CLOCK, static=frozenset())
    assert await tools.call("get_price_history", {"ticker": "../../etc", "days": 5}) == {
        "error": "invalid_ticker"
    }
    assert await tools.call("get_price_history", {"ticker": "gme", "days": 5}) == {
        "error": "invalid_ticker"
    }
    assert await tools.call("get_price_history", {"ticker": "GME", "days": 5, "x": 1}) == {
        "error": "invalid_arguments"
    }
    assert await tools.call("get_price_history", {"ticker": "GME", "days": True}) == {
        "error": "invalid_arguments"
    }
    assert await tools.call("rm_rf", {"ticker": "GME"}) == {"error": "unknown_tool"}
    assert list(tmp_path.rglob("*.parquet")) == []


def test_specs_are_strict_function_tools(tmp_path: Path, agent_settings: Settings) -> None:
    specs = tools_for(
        ParquetCache(root=tmp_path), agent_settings, clock=CLOCK, static=frozenset()
    ).specs()
    assert [s["name"] for s in specs] == [
        "get_price_history",
        "get_technicals",
        "get_short_interest",
        "get_options_summary",
        "get_earnings",
        "get_factor_profile",
        "get_social_evidence",
    ]
    for s in specs:
        schema = s["input_schema"]
        assert s["strict"] is True
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"])


async def test_price_history_is_point_in_time_and_capped(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    seed_bars(cache, "GME", date(2026, 12, 15), 200)  # two bars after the clock
    out = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset()).call(
        "get_price_history", {"ticker": "GME", "days": 500}
    )
    assert len(out["rows"]) == 120
    assert out["rows"][-1]["date"] == "2026-12-11"
    assert set(out["rows"][-1]) == {"date", "open", "high", "low", "close", "volume"}


async def test_price_history_without_bars_is_missing(
    tmp_path: Path, agent_settings: Settings
) -> None:
    out = await tools_for(
        ParquetCache(root=tmp_path), agent_settings, clock=CLOCK, static=frozenset()
    ).call("get_price_history", {"ticker": "GME", "days": 5})
    assert out == {"ticker": "GME", "missing": True, "reason": "no_bars"}


async def test_technicals_follow_the_pinned_formulas(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    closes = [10.0 + 0.1 * i for i in range(60)]
    seed_bars(cache, "GME", date(2026, 12, 11), 60, close=closes)
    out = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset()).call(
        "get_technicals", {"ticker": "GME"}
    )
    last = closes[-1]
    assert out["as_of_date"] == "2026-12-11"
    assert out["ret_1d"] == pytest.approx(last / closes[-2] - 1)
    assert out["ret_20d"] == pytest.approx(last / closes[-21] - 1)
    assert out["rsi14"] == pytest.approx(100.0)  # only gains
    assert out["volume_vs_20d"] == pytest.approx(1.0)
    assert out["gap_today"] == pytest.approx(last / closes[-2] - 1)  # open == close in seed
    assert out["dist_high_20d"] == pytest.approx(last / (last * 1.01) - 1)
    window = pd.Series(closes[-20:])
    sd = window.std(ddof=0)
    assert out["bb_width"] == pytest.approx(4 * sd / window.mean())
    assert out["missing_fields"] == []


async def test_short_interest_missing_is_explicit_not_zero(
    tmp_path: Path, agent_settings: Settings
) -> None:
    out = await tools_for(
        ParquetCache(root=tmp_path), agent_settings, clock=CLOCK, static=frozenset()
    ).call("get_short_interest", {"ticker": "ABCD"})
    assert out == {"ticker": "ABCD", "missing": True, "reason": "no_published_short_interest"}


def _dynamic_si(cache: ParquetCache) -> None:
    cache.append_partition(
        "short_interest",
        "dynamic",
        pd.DataFrame(
            [
                {
                    "ticker": "ABCD",
                    "settlement_date": date(2026, 11, 13),
                    "si_shares": 5_000_000,
                    "avg_daily_volume_20d": 1_000_000,
                },
                {
                    "ticker": "ABCD",
                    "settlement_date": date(2026, 11, 30),
                    "si_shares": 6_000_000,
                    "avg_daily_volume_20d": 1_000_000,
                },
            ]
        ),
        dedup_keys=["ticker", "settlement_date"],
    )


async def test_dynamic_short_interest_respects_publication_lag_and_session_float(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    _dynamic_si(cache)
    clock = datetime(2026, 12, 9, 23, tzinfo=UTC)
    tools = tools_for(cache, agent_settings, clock=clock, static=frozenset())
    no_float = await tools.call("get_short_interest", {"ticker": "ABCD"})
    assert no_float["latest"]["si_pct_float"] is None
    assert "latest.si_pct_float" in no_float["missing_fields"]
    cache.append_partition(
        "reference",
        "float__2026-12-09",
        pd.DataFrame(
            [{"ticker": "ABCD", "session": date(2026, 12, 9), "float_shares": 30_000_000}]
        ),
        dedup_keys=["ticker"],
    )
    out = await tools.call("get_short_interest", {"ticker": "ABCD"})
    assert out["source"] == "dynamic"
    assert out["latest"]["settlement_date"] == "2026-11-13"
    assert out["latest"]["si_pct_float"] == pytest.approx(5_000_000 / 30_000_000)
    assert out["latest"]["days_to_cover"] == pytest.approx(5.0)
    assert len(out["settlements"]) == 1


async def test_dynamic_short_interest_scales_pre_split_shares(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    _dynamic_si(cache)
    cache.append_partition(
        "reference",
        "float__2026-12-11",
        pd.DataFrame(
            [{"ticker": "ABCD", "session": date(2026, 12, 11), "float_shares": 30_000_000}]
        ),
        dedup_keys=["ticker"],
    )
    from squeeze_hunter.agents.reference import record_splits

    record_splits(cache, "ABCD", [(date(2026, 12, 1), 0.5)], detected=date(2026, 12, 1))
    out = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset()).call(
        "get_short_interest", {"ticker": "ABCD"}
    )
    latest, older = out["settlements"]
    assert latest["settlement_date"] == "2026-11-30"
    assert latest["si_pct_float"] == pytest.approx(6_000_000 * 0.5 / 30_000_000)
    assert older["si_pct_float"] == pytest.approx(5_000_000 * 0.5 / 30_000_000)


async def test_sim_dynamic_si_ignores_split_after_session(
    tmp_path: Path, agent_settings: Settings
) -> None:
    """P6 review minor: only splits between the settlement and the session
    rescale short interest; a later split must not (sim sees the whole log)."""
    cache = ParquetCache(root=tmp_path)
    _dynamic_si(cache)
    cache.append_partition(
        "reference",
        "float__2026-12-11",
        pd.DataFrame(
            [{"ticker": "ABCD", "session": date(2026, 12, 11), "float_shares": 30_000_000}]
        ),
        dedup_keys=["ticker"],
    )
    from squeeze_hunter.agents.reference import record_splits

    record_splits(cache, "ABCD", [(date(2026, 12, 15), 0.1)], detected=date(2026, 12, 15))
    out = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset()).call(
        "get_short_interest", {"ticker": "ABCD"}
    )
    assert out["latest"]["si_pct_float"] == pytest.approx(6_000_000 / 30_000_000)


async def test_static_short_interest_zero_float_is_none_not_zero(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    cache.append_partition(
        "short_interest",
        "all",
        pd.DataFrame(
            [
                {
                    "ticker": "GME",
                    "settlement_date": date(2026, 11, 13),
                    "si_shares": 5_000_000,
                    "si_pct_float": 0.0,
                    "avg_daily_volume_20d": 0,
                }
            ]
        ),
    )
    out = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset({"GME"})).call(
        "get_short_interest", {"ticker": "GME"}
    )
    assert out["source"] == "static"
    assert out["latest"]["si_pct_float"] is None
    assert out["latest"]["days_to_cover"] is None
    assert out["latest"]["avg_daily_volume"] is None
    assert {"latest.si_pct_float", "latest.days_to_cover"} <= set(out["missing_fields"])
    json.dumps(out, allow_nan=False)


def _snapshot(cache: ParquetCache, session: date, call_oi_scale: float) -> None:
    c = chain("GME", spot=10.0)
    quotes = [
        q.model_copy(update={"open_interest": int(q.open_interest * call_oi_scale)})
        if q.right == "C"
        else q
        for q in c.quotes
    ]
    rows = [
        {
            "strike": q.strike,
            "expiry": q.expiry.isoformat(),
            "right": q.right,
            "open_interest": q.open_interest,
            "volume": q.volume,
            "implied_vol": q.implied_vol,
            "bid": q.bid,
            "ask": q.ask,
            "spot": 10.0,
        }
        for q in quotes
    ]
    cache.write_partition("options", f"GME__{session.isoformat()}", pd.DataFrame(rows))


async def test_options_summary_change_vs_five_sessions_earlier(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    _snapshot(cache, date(2026, 12, 4), 0.25)  # call OI 500
    _snapshot(cache, date(2026, 12, 11), 1.0)  # call OI 2000
    out = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset()).call(
        "get_options_summary", {"ticker": "GME"}
    )
    assert out["snapshot_session"] == "2026-12-11"
    assert out["call_oi"] == 2000
    assert out["put_oi"] == 400
    assert out["near_money_call_oi"] == 1200
    assert out["call_oi_change"] == 1500
    assert out["near_money_call_oi_change"] == 900
    assert out["put_call_oi_ratio"] == pytest.approx(0.2)
    missing = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset()).call(
        "get_options_summary", {"ticker": "AMC"}
    )
    assert missing == {"ticker": "AMC", "missing": True, "reason": "no_option_snapshot"}


async def test_earnings_reveals_only_the_next_date(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    cache.write_partition(
        "earnings",
        "all",
        pd.DataFrame(
            [
                {
                    "ticker": "GME",
                    "report_at": datetime(2026, 9, 9, 20, tzinfo=UTC),
                    "actual_eps": 0.5,
                    "estimate_eps": 0.4,
                },
                {
                    "ticker": "GME",
                    "report_at": datetime(2027, 1, 20, 21, tzinfo=UTC),
                    "actual_eps": None,
                    "estimate_eps": 1.23,
                },
            ]
        ),
    )
    out = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset()).call(
        "get_earnings", {"ticker": "GME"}
    )
    assert "1.23" not in json.dumps(out)
    assert out["next_report_date"] == "2027-01-20"
    assert out["report_date"] == "2026-09-09"
    assert out["surprise_pct"] == pytest.approx(0.25)


def _volume_spike_bars(cache: ParquetCache, ticker: str, spike: float) -> None:
    seed_bars(cache, ticker, date(2026, 12, 11), 30)
    df = cache.read_partition("bars", ticker)
    df.loc[df.index[-1], "volume"] = int(1_000_000 * spike)
    cache.write_partition("bars", ticker, df)


async def test_factor_profile_percentile_is_against_static_universe_only(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    for t, spike in (("AAAA", 1.0), ("BBBB", 2.0), ("CCCC", 3.0), ("DDDD", 2.5)):
        _volume_spike_bars(cache, t, spike)
    tools = tools_for(
        cache, agent_settings, clock=CLOCK, static=frozenset({"AAAA", "BBBB", "CCCC"})
    )
    prof = await tools.call("get_factor_profile", {"ticker": "DDDD"})
    assert prof["universe_size"] == 3
    assert prof["factors"]["f7_volume_spike"]["raw"] == pytest.approx(2.5)
    assert prof["factors"]["f7_volume_spike"]["percentile"] == pytest.approx(2 / 3)
    assert prof["factors"]["f1_si_pct"] == {"raw": None, "percentile": None}
    assert "factors.f1_si_pct.raw" in prof["missing_fields"]
    assert "factors.f1_si_pct.percentile" in prof["missing_fields"]
    assert "factors.f5_call_oi_velocity.raw" in prof["missing_fields"]
    assert "factors.f7_volume_spike.raw" not in prof["missing_fields"]
    again = await tools.call("get_factor_profile", {"ticker": "BBBB"})
    assert again["factors"]["f7_volume_spike"]["percentile"] == pytest.approx(2 / 3)


async def test_factor_profile_sees_evening_et_option_snapshot(
    tmp_path: Path, agent_settings: Settings
) -> None:
    """The 2026-12-11 snapshot (written 18:30 ET) is keyed by the ET session;
    at 19:30 ET the clock's UTC date is already 12-12, so a UTC-date key misses it."""
    cache = ParquetCache(root=tmp_path)
    _volume_spike_bars(cache, "GME", 1.0)
    _snapshot(cache, date(2026, 12, 11), 1.0)
    clock = datetime(2026, 12, 12, 0, 30, tzinfo=UTC)
    prof = await tools_for(cache, agent_settings, clock=clock, static=frozenset({"GME"})).call(
        "get_factor_profile", {"ticker": "GME"}
    )
    assert "factors.f5_call_oi_velocity.raw" not in prof["missing_fields"]


async def test_social_evidence_reads_the_real_archive_within_lookback(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    archive = SocialArchive(cache)
    # sessions back from 2026-12-11: 10, 9, 8, 7, 4, 3 (6 back), 2 (7 back)
    plain = {"title": None, "text": "squeeze soon"}
    old = make_post(
        post_id="p_old",
        created_at=datetime(2026, 12, 2, 15, tzinfo=UTC),
        fetched_at=datetime(2026, 12, 2, 22, 31, tzinfo=UTC),
        **plain,
    )
    inside = make_post(
        post_id="p_in",
        created_at=datetime(2026, 12, 3, 15, tzinfo=UTC),
        fetched_at=datetime(2026, 12, 3, 22, 31, tzinfo=UTC),
        **plain,
    )
    late = make_post(
        post_id="p_late",
        created_at=datetime(2026, 12, 11, 15, tzinfo=UTC),
        fetched_at=datetime(2026, 12, 12, 1, tzinfo=UTC),
        **plain,
    )
    for session, post in (
        (date(2026, 12, 2), old),
        (date(2026, 12, 3), inside),
        (date(2026, 12, 11), late),
    ):
        archive.append(session, [post])
        cache.append_partition(
            "social_labels",
            f"sim-r1__{session.isoformat()}",
            pd.DataFrame([{"platform": "reddit", "post_id": post.post_id, "ticker": "GME"}]),
        )
    features = pd.DataFrame([{"ticker": "GME", "mentions_total": 3}])
    tools = tools_for(
        cache,
        agent_settings,
        clock=CLOCK,
        static=frozenset(),
        archive=archive,
        namespace="sim-r1",
        features=features,
    )
    out = await tools.call("get_social_evidence", {"ticker": "GME", "limit": 20})
    assert [p["post_id"] for p in out["posts"]] == ["p_in"]
    assert set(out["posts"][0]) == {
        "post_id",
        "platform",
        "source",
        "created_at",
        "score",
        "excerpt",
    }
    assert out["features"] == {"ticker": "GME", "mentions_total": 3}


async def test_social_evidence_merges_candidate_posts_and_respects_cutoff(
    tmp_path: Path, agent_settings: Settings
) -> None:
    cache = ParquetCache(root=tmp_path)
    archive = SocialArchive(cache)
    archived = make_post(
        post_id="p_arch", score=50, created_at=datetime(2026, 12, 11, 14, tzinfo=UTC)
    )
    archive.append(date(2026, 12, 11), [archived])
    extra = {
        "GME": [
            make_post(
                post_id="p_cand",
                fetched_by="run-1",
                score=5,
                created_at=datetime(2026, 12, 11, 20, tzinfo=UTC),
                fetched_at=datetime(2026, 12, 11, 22, 50, tzinfo=UTC),
            ),
            make_post(
                post_id="p_future",
                fetched_by="run-1",
                score=99,
                fetched_at=datetime(2026, 12, 12, 2, tzinfo=UTC),
            ),
            make_post(post_id="p_arch", fetched_by="run-1", score=50),
            make_post(
                post_id="p_low",
                fetched_by="run-1",
                score=1,
                created_at=datetime(2026, 12, 11, 21, tzinfo=UTC),
            ),
        ]
    }
    tools = tools_for(
        cache, agent_settings, clock=CLOCK, static=frozenset(), archive=archive, extra_posts=extra
    )
    out = await tools.call("get_social_evidence", {"ticker": "GME", "limit": 2})
    # top 2 by score among posts visible at the cutoff, shown newest first
    assert [p["post_id"] for p in out["posts"]] == ["p_cand", "p_arch"]
    assert out["features"] is None


def test_ledger_assigns_sequential_call_ids_and_resolve_field_paths() -> None:
    led = ToolLedger()
    rec = led.add(
        "get_price_history",
        {"ticker": "GME", "days": 2},
        {"rows": [{"close": 9.0}, {"close": 10.0}]},
        "call_1",
    )
    assert rec.call_id == "c1"
    assert rec.result["call_id"] == "c1"
    assert led.add("get_technicals", {"ticker": "GME"}, {}, "call_2").call_id == "c2"
    assert len(led.loop_id) == 12
    assert resolve_field(rec.result, "rows.-1.close") == 10.0
    assert resolve_field(rec.result, "rows.5.close") is None
    assert resolve_field({"x": True}, "x") is None
    assert resolve_field({"x": float("nan")}, "x") is None
    assert resolve_field({"x": {"y": 3}}, "x.y") == 3


async def test_factor_profile_carries_no_true_false_flags_to_cite(
    tmp_path: Path, agent_settings: Settings
) -> None:
    """Full sim 2026-12-14: reports cited `factors.f4_wsb_mention.missing`, a
    boolean the evidence check cannot match, and were dropped. A missing factor
    is a null value listed by its full path in `missing_fields`, as in the other
    tools."""
    cache = ParquetCache(root=tmp_path)
    _volume_spike_bars(cache, "AAAA", 1.0)
    prof = await tools_for(cache, agent_settings, clock=CLOCK, static=frozenset({"AAAA"})).call(
        "get_factor_profile", {"ticker": "AAAA"}
    )
    for name, entry in prof["factors"].items():
        assert set(entry) == {"raw", "percentile"}, name
    assert "factors.f4_wsb_mention.raw" in prof["missing_fields"]
