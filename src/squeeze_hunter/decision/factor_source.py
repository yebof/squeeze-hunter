"""FactorModelSource (spec 2026-12-12 §6.1, Contract Note 1): the existing
factor scan behind the DecisionSource seam, unchanged."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING

import pandas as pd

from squeeze_hunter.decision.source import SourceContext, SourceOutput
from squeeze_hunter.execution.agent_meta import position_source
from squeeze_hunter.scan import run_scan

if TYPE_CHECKING:
    from squeeze_hunter.config import Settings
    from squeeze_hunter.data.protocol import DataProvider

ScanFn = Callable[[list[str], "DataProvider", datetime, "Settings"], Awaitable[pd.DataFrame]]


@dataclass(frozen=True)
class FactorModelSource:
    score_threshold: float | None = None
    scan: ScanFn = run_scan

    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput:
        ranked = await self.scan(ctx.static_tickers, ctx.provider, as_of, ctx.settings)
        held_scores: dict[str, float] = {}
        if not ranked.empty:
            for ticker, score in zip(ranked["ticker"], ranked["score"], strict=True):
                meta = ctx.book.positions.get(ticker)
                if meta is not None and position_source(meta) == "factor":
                    held_scores[str(ticker)] = float(score)
        threshold = (
            ctx.settings.score.threshold if self.score_threshold is None else self.score_threshold
        )
        return SourceOutput(
            source="factor",
            status="ok",
            candidates=ranked,
            position_actions={},
            held_scores=held_scores,
            gate_universe=frozenset(ctx.static_tickers),
            score_threshold=float(threshold),
        )
