"""What the runtime needs to run the agent layer (spec 2026-12-12 §5, §6.1):
the decision source, its records and ledger, the run-id issuer shared with
`AgentSource`, and the recheck entry point."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

if TYPE_CHECKING:
    from squeeze_hunter.budget.watch import WatchedBudgetLedger
    from squeeze_hunter.decision.source import DecisionSource, PlanSlot, SourceContext
    from squeeze_hunter.records import RecordStore


class RecheckPlanFn(Protocol):
    """P4's `AgentSource.recheck_plan`."""

    async def __call__(
        self,
        slot: PlanSlot,
        now: datetime,
        ctx: SourceContext,
        *,
        ref_prices: Mapping[str, float | None],
    ) -> PlanSlot: ...


@dataclass
class RunIdIssuer:
    """Issues the run id before `decide`/`recheck_plan` start, so markers,
    the terminal record and P4's records share one id. Passed to
    `AgentSource` as its `run_id_factory`."""

    current: str | None = None

    def issue(self, session: date, *, prefix: str = "live") -> str:
        self.current = f"{prefix}-{session:%Y%m%d}-{uuid4().hex[:8]}"
        return self.current

    def __call__(self) -> str:
        if self.current is None:
            raise RuntimeError("no agent run id issued yet")
        return self.current


@dataclass
class AgentStack:
    source: DecisionSource
    records: RecordStore
    ledger: WatchedBudgetLedger
    run_ids: RunIdIssuer
    recheck: RecheckPlanFn
