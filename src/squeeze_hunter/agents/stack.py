"""What the runtime needs to run the agent layer (spec 2026-12-12 §5, §6.1):
the decision source, its records and ledger, the run-id issuer shared with
`AgentSource`, and the recheck entry point."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

if TYPE_CHECKING:
    from squeeze_hunter.agents.ondemand import OnDemandDeps
    from squeeze_hunter.budget.watch import WatchedBudgetLedger
    from squeeze_hunter.config import Settings
    from squeeze_hunter.data.cache import ParquetCache
    from squeeze_hunter.decision.source import DecisionSource, PlanSlot, SourceContext
    from squeeze_hunter.llm.openai_client import OpenAIResponsesClient
    from squeeze_hunter.monitor.metrics import MetricsRegistry
    from squeeze_hunter.records import RecordStore
    from squeeze_hunter.social.protocol import SocialSource
    from squeeze_hunter.social.x_posts import XPostsSource


class AgentStackConfigError(RuntimeError):
    """The live agent stack cannot be built (missing key or extra). Raised
    at startup so the daemon fails then, not at 18:00. Never carries a
    secret value."""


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
    aclose: Callable[[], Awaitable[None]] | None = None


def build_live_llm_client(
    settings: Settings, *, timeout_s: float | None = None
) -> OpenAIResponsesClient:
    """The OpenAI Responses client (key and base URL from the environment),
    shared by the live stack and `agents simulate`. Close it with aclose."""
    from squeeze_hunter.llm.openai_client import LLMConfigError, OpenAIResponsesClient

    try:
        return OpenAIResponsesClient.from_env(
            timeout_s=settings.agents.client.timeout_s if timeout_s is None else timeout_s,
            verbosity=settings.agents.client.verbosity,
        )
    except LLMConfigError as e:
        raise AgentStackConfigError(str(e)) from e
    except ImportError as e:
        raise AgentStackConfigError(
            "the agent layer needs the 'agents' extra: uv sync --extra agents"
        ) from e


def build_live_agent_stack(
    cache: ParquetCache,
    settings: Settings,
    *,
    ledger: WatchedBudgetLedger,
    social: tuple[SocialSource | None, XPostsSource | None],
    metrics: MetricsRegistry | None,
    deps: OnDemandDeps | None = None,
) -> AgentStack:
    """The production stack: a metered OpenAI Responses client (key and base
    URL from the environment), live records, and `AgentSource`."""
    from squeeze_hunter.agents.source import AgentSource
    from squeeze_hunter.llm.metered import MeteredLLMClient
    from squeeze_hunter.records import RecordStore

    llm = build_live_llm_client(settings)
    records = RecordStore(cache, "live")
    run_ids = RunIdIssuer()
    source = AgentSource(
        MeteredLLMClient(llm, metrics),
        ledger,
        records,
        mode="live",
        reddit_x=social,
        run_id_factory=run_ids,
        deps=deps,
    )
    return AgentStack(
        source=source,
        records=records,
        ledger=ledger,
        run_ids=run_ids,
        recheck=source.recheck_plan,
        aclose=llm.aclose,
    )
