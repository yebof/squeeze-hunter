"""Phase 2 Task 17: FactorModelSource wraps run_scan unchanged."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any, cast

import pandas as pd

from squeeze_hunter.config import Settings
from squeeze_hunter.decision.factor_source import FactorModelSource
from squeeze_hunter.decision.source import SourceContext
from squeeze_hunter.execution.lifecycle import LifecycleState
from tests.execution.test_agent_exits import _agent_meta, _factor_meta

D = date(2026, 6, 9)


async def test_factor_source_returns_run_scan_frame_unchanged() -> None:
    ranked = pd.DataFrame(
        [
            {"ticker": "GME", "score": 9.0, "setup_type": "CAR"},
            {"ticker": "AMC", "score": 7.0, "setup_type": "Mixed"},
        ]
    )
    calls = []

    async def scan(tickers, provider, clock, settings):
        calls.append((list(tickers), clock))
        return ranked

    book = LifecycleState(
        positions={
            "AMC": _factor_meta(),
            "GME": _agent_meta(),
            "BB": _factor_meta() | {"source": "adopted"},
        }
    )
    ctx = SourceContext(
        provider=cast(Any, object()),
        cache=cast(Any, object()),
        settings=Settings(),
        static_tickers=["GME", "AMC"],
        book=book,
        equity_usd=100_000.0,
        kill_active=False,
    )
    as_of = datetime(2026, 6, 9, 22, tzinfo=UTC)
    out = await FactorModelSource(scan=scan).decide(D, as_of, ctx)
    assert out.candidates is ranked
    assert (out.source, out.status) == ("factor", "ok")
    assert out.held_scores == {"AMC": 7.0}  # GME is agent-owned, BB is adopted
    assert out.position_actions == {}
    assert out.gate_universe == frozenset({"GME", "AMC"})
    assert out.score_threshold == Settings().score.threshold
    assert calls == [(["GME", "AMC"], as_of)]
    out3 = await FactorModelSource(score_threshold=3.0, scan=scan).decide(D, as_of, ctx)
    assert out3.score_threshold == 3.0
