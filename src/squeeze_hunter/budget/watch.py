"""A `BudgetLedger` that remembers denials and meters X reads and LLM overshoots
(spec 2026-12-12 §8 and §9). Every X read and LLM call in the daemon goes through one
instance, so `sh_x_reads_total` has a single source."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from squeeze_hunter.budget.ledger import BudgetLedger, Reservation
from squeeze_hunter.config import BudgetCfg
from squeeze_hunter.logging_setup import get_logger

if TYPE_CHECKING:
    from squeeze_hunter.monitor.metrics import MetricsRegistry

log = get_logger("budget")


@dataclass(frozen=True)
class BudgetDenial:
    kind: Literal["llm", "x"]
    namespace: str
    session: date
    stage: str
    usd: float


class WatchedBudgetLedger(BudgetLedger):
    def __init__(
        self,
        root: Path,
        cfg: BudgetCfg,
        *,
        clock: Callable[[], datetime],
        metrics: MetricsRegistry | None = None,
    ) -> None:
        super().__init__(root, cfg, clock=clock)
        self.metrics = metrics
        self._denials: list[BudgetDenial] = []

    async def reserve(
        self,
        *,
        kind: Literal["llm", "x"],
        namespace: str,
        session: date,
        stage: str,
        usd: float,
        evaluation: bool = False,
    ) -> Reservation | None:
        res = await super().reserve(
            kind=kind,
            namespace=namespace,
            session=session,
            stage=stage,
            usd=usd,
            evaluation=evaluation,
        )
        if res is None:
            self._denials.append(
                BudgetDenial(kind=kind, namespace=namespace, session=session, stage=stage, usd=usd)
            )
            log.warning(
                "budget_reservation_denied",
                kind=kind,
                namespace=namespace,
                session=session.isoformat(),
                stage=stage,
                usd=usd,
            )
        return res

    async def settle(self, res: Reservation, *, actual_usd: float, detail: dict[str, Any]) -> None:
        await super().settle(res, actual_usd=actual_usd, detail=detail)
        if self.metrics is None:
            return
        if res.kind == "x":
            returned = detail.get("returned")
            if isinstance(returned, int) and not isinstance(returned, bool):
                self.metrics.add_x_reads(returned)
        elif actual_usd > res.usd:
            self.metrics.add_over_reservation(res.stage)

    def drain_denials(self) -> list[BudgetDenial]:
        out, self._denials = self._denials, []
        return out
