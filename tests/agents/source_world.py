"""Shared world for the AgentSource tests (Phase 4 Tasks 20-21)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

import pandas as pd

from squeeze_hunter.agents.source import AgentSource
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.source import SourceContext
from squeeze_hunter.execution.lifecycle import LifecycleState
from squeeze_hunter.social.archive import SocialArchive
from tests.agents.test_ondemand import _deps
from tests.fakes.fake_social import make_post

S = date(2026, 12, 11)
AS_OF = datetime(2026, 12, 11, 23, 0, tzinfo=UTC)  # 18:00 ET
POST_IDS = ("p1", "p2", "p3")


def seed_world(cache: ParquetCache, *, posts: bool = True) -> None:
    cache.write_partition(
        "reference",
        "symbols__2026-12-01",
        pd.DataFrame(
            {
                "ticker": ["ABCD", "EFGH"],
                "exchange": ["NASDAQ", "NASDAQ"],
                "security_name": ["Abcd Inc", "Efgh Inc"],
            }
        ),
    )
    if posts:
        SocialArchive(cache).append(
            S,
            [
                make_post(
                    post_id=pid,
                    author_hash=f"{i:064d}",
                    title=None,
                    text=f"$ABCD short squeeze {i} $EFGH",
                )
                for i, pid in enumerate(POST_IDS)
            ],
        )


def labels_for_all_posts(*tickers: str) -> dict[str, Any]:
    return {
        "labels": [
            {
                "post_id": pid,
                "tickers": list(tickers),
                "squeeze_related": True,
                "stance": "bullish",
                "claims": [],
                "promo_flags": [],
            }
            for pid in POST_IDS
        ]
    }


def valid_report_json(
    ticker: str, *, cite: tuple[str, str, float], no_trade: bool = False
) -> dict[str, Any]:
    call_id, fld, value = cite
    if no_trade:
        return {
            "ticker": ticker,
            "no_trade": True,
            "setup_type": None,
            "conviction": 0.2,
            "thesis": "weak",
            "bull_points": [],
            "bear_points": [],
            "catalysts": [],
            "invalidation_price": None,
            "horizon_sessions": None,
            "evidence": [],
        }
    return {
        "ticker": ticker,
        "no_trade": False,
        "setup_type": "CAR",
        "conviction": 0.7,
        "thesis": "crowded short",
        "bull_points": [],
        "bear_points": [],
        "catalysts": [],
        "invalidation_price": 11.0,
        "horizon_sessions": 10,
        "evidence": [{"kind": "metric", "call_id": call_id, "field": fld, "value": value}],
    }


def entry_json(ticker: str, *, report_id: str, target_weight: float) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "report_id": report_id,
        "setup_type": "CAR",
        "conviction": 0.7,
        "target_weight": target_weight,
        "limit_price": None,
        "invalidation_price": 11.0,
        "horizon_sessions": 10,
        "rationale": "r",
    }


def ctx_for(
    cache: ParquetCache,
    settings: Settings,
    *,
    book: dict[str, dict] | None = None,
    kill: bool = False,
    as_of: datetime = AS_OF,
) -> SourceContext:
    return SourceContext(
        provider=BacktestProvider(
            cache=cache,
            clock=Clock(now=as_of),
            finra_publication_lag_bdays=settings.data.finra_publication_lag_bdays,
        ),
        cache=cache,
        settings=settings,
        static_tickers=[],
        book=LifecycleState(positions=book or {}),
        equity_usd=100_000.0,
        kill_active=kill,
    )


def src(client, ledger, records, *, x=None, deps=None) -> AgentSource:
    return AgentSource(
        client,
        ledger,
        records,
        mode="live",
        reddit_x=(None, x),
        run_id_factory=lambda: "r1",
        deps=deps or _deps(),
    )
