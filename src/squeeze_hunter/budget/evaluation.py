"""Evaluation spend (spec 2026-12-12 §8): every sim, consistency and
triage-check call goes through a `RunCappedLedger` over the shared budget
root, flagged `evaluation` (the $300 grant first, then the monthly cap, by
the month the money is spent in) and capped per run."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from squeeze_hunter.budget.ledger import BudgetLedger, Reservation
from squeeze_hunter.config import BudgetCfg
from squeeze_hunter.logging_setup import get_logger

log = get_logger("budget.evaluation")


class EvaluationNamespaceError(ValueError):
    """Evaluation spend outside a `sim-` namespace."""


class RunCappedLedger(BudgetLedger):
    def __init__(
        self, root: Path, cfg: BudgetCfg, *, clock: Callable[[], datetime], max_usd: float
    ) -> None:
        super().__init__(root, cfg, clock=clock)
        self.max_usd = float(max_usd)
        self._run_usd = 0.0

    @property
    def run_usd(self) -> float:
        """Open worst-case reservations plus settled actuals of this run."""
        return self._run_usd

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
        if not namespace.startswith("sim-"):
            raise EvaluationNamespaceError(
                f"evaluation spend needs a sim- namespace, got {namespace!r}"
            )
        if self._run_usd + usd > self.max_usd:
            log.warning(
                "evaluation_run_cap_reached",
                stage=stage,
                usd=usd,
                run_usd=self._run_usd,
                max_usd=self.max_usd,
            )
            return None
        # Booked before the await so concurrent reserves cannot both pass.
        self._run_usd += usd
        try:
            res = await super().reserve(
                kind=kind,
                namespace=namespace,
                session=session,
                stage=stage,
                usd=usd,
                evaluation=True,
            )
        except BaseException:
            self._run_usd -= usd
            raise
        if res is None:
            self._run_usd -= usd
        return res

    async def settle(self, res: Reservation, *, actual_usd: float, detail: dict[str, Any]) -> None:
        await super().settle(res, actual_usd=actual_usd, detail=detail)
        self._run_usd += actual_usd - res.usd


def default_run_cap(ledger: BudgetLedger, max_usd: float | None) -> float | None:
    """The explicit `--max-usd`; else what is left of the grant while it is
    > 0; else None (the command exits 2 without spending)."""
    if max_usd is not None:
        return max_usd
    left = ledger.grant_remaining()
    return left if left > 0 else None
