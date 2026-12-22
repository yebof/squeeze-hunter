"""The one way an agent calls a model (spec 2026-12-22 §5.3).

A script builds the packet; the model may cite only what is in it. Whatever
goes wrong at the provider becomes a status, never an exception, so one bad
call cannot end an evening."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field, replace
from datetime import date
from importlib.resources import files
from typing import Annotated, Any, Literal

import openai
from pydantic import BaseModel, BeforeValidator, ConfigDict, ValidationError

from squeeze_hunter.agents.prompts import UNTRUSTED_SENTENCE, data_block
from squeeze_hunter.agents.schemas import api_schema
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.config import TeamCfg
from squeeze_hunter.llm.client import LLMClient, LLMRequest
from squeeze_hunter.llm.tool_loop import ToolLoopResult, run_tool_loop, structured_call
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore
from squeeze_hunter.team.method import Verdict
from squeeze_hunter.team.toolbox import Toolbox

log = get_logger("team.agent")

Stage = Literal["catalyst", "social", "technical", "portfolio", "reviewer"]
CallStatus = Literal["ok", "failed", "rejected"]
CardStatus = Literal["ok", "no_data", "failed", "rejected"]
PROMPT_STAGES: tuple[Stage, ...] = (
    "catalyst",
    "social",
    "technical",
    "portfolio",
    "reviewer",
)
_CITES = "cites"
_MAX_TURNS = 16  # of one tool loop; calls of one turn go out together
NOTHING_PUBLISHED = "nothing published"


def Cut(limit: int) -> BeforeValidator:  # noqa: N802 - reads as a type
    """Shortens a text instead of refusing a whole answer for its length."""
    return BeforeValidator(lambda v: v[:limit] if isinstance(v, str) else v)


Short = Annotated[str, Cut(300)]
Text = Annotated[str, Cut(800)]


class Step(BaseModel):
    """One link of a chain. The sentence comes first, so that the verdict is
    written after its reason."""

    model_config = ConfigDict(extra="forbid")

    why: Short
    verdict: Verdict


@dataclass(frozen=True)
class Packet:
    """Everything one call may know. Fact keys look like `GME.si_pct`."""

    stage: Stage
    facts: dict[str, Any]
    posts: dict[str, str] = field(default_factory=dict)  # post id -> text
    headlines: dict[str, str] = field(default_factory=dict)  # headline id -> text

    def keys(self) -> frozenset[str]:
        return frozenset(self.facts) | frozenset(self.posts) | frozenset(self.headlines)


@dataclass(frozen=True)
class Card:
    """One agent's view of one stock, stored and scored. `payload["verdict"]`
    says for, neutral or against; only the manager has a probability."""

    agent: Stage
    ticker: str
    status: CardStatus
    p_double: float | None = None
    payload: dict[str, Any] = field(default_factory=dict)
    cited: list[str] = field(default_factory=list)


@dataclass
class AgentDeps:
    client: LLMClient
    ledger: BudgetLedger
    records: RecordStore
    session: date
    run_id: str
    cfg: TeamCfg
    slots: asyncio.Semaphore = field(init=False)

    def __post_init__(self) -> None:
        self.slots = asyncio.Semaphore(self.cfg.agents.in_flight)


def load_team_prompt(stage: Stage) -> str:
    text = (files(__package__) / stage / "prompt.md").read_text(encoding="utf-8")
    if UNTRUSTED_SENTENCE not in text:
        raise ValueError(f"the {stage} prompt must contain: {UNTRUSTED_SENTENCE}")
    return text


def _limit_citations(node: Any, keys: list[str]) -> Any:
    """Every `cites` list may hold only the packet's keys."""
    if isinstance(node, list):
        return [_limit_citations(v, keys) for v in node]
    if not isinstance(node, dict):
        return node
    out = {k: _limit_citations(v, keys) for k, v in node.items()}
    props = out.get("properties")
    if isinstance(props, dict) and _CITES in props:
        allowed = {"type": "string", "enum": keys} if keys else {"type": "string"}
        out["properties"] = props | {_CITES: {"type": "array", "items": allowed}}
    return out


def _cited(node: Any) -> set[str]:
    if isinstance(node, list):
        return set().union(*map(_cited, node)) if node else set()
    if not isinstance(node, dict):
        return set()
    here = {str(c) for c in node.get(_CITES, [])}
    return here.union(*(_cited(v) for k, v in node.items() if k != _CITES))


def request_for(
    deps: AgentDeps, prompt: str, packet: Packet, schema: type[BaseModel]
) -> LLMRequest:
    agent = getattr(deps.cfg.agents, packet.stage)
    body: dict[str, Any] = {"facts": packet.facts}
    if packet.posts:
        body["posts"] = packet.posts
    if packet.headlines:
        body["headlines"] = packet.headlines
    return LLMRequest(
        stage=packet.stage,
        model=agent.model,
        system=prompt,
        messages=[{"role": "user", "content": data_block(body)}],
        max_tokens=agent.output_token_ceiling,
        effort=agent.effort,
        output_schema=_limit_citations(api_schema(schema), sorted(packet.keys())),
    )


async def _ask(deps: AgentDeps, request: LLMRequest, tools: Toolbox | None) -> ToolLoopResult:
    if tools is None:
        return await structured_call(
            deps.client,
            deps.ledger,
            request,
            namespace=deps.records.namespace,
            session=deps.session,
            records=deps.records,
            run_id=deps.run_id,
        )
    return await run_tool_loop(
        deps.client,
        deps.ledger,
        replace(request, tools=tools.specs()),
        tools,
        max_tool_calls=deps.cfg.agents.tool_calls,
        namespace=deps.records.namespace,
        session=deps.session,
        records=deps.records,
        run_id=deps.run_id,
        reminder=tools.missing,
        owed=tools.owed,
        max_turns=_MAX_TURNS,
    )


async def call_agent[M: BaseModel](
    deps: AgentDeps,
    prompt: str,
    packet: Packet,
    schema: type[M],
    *,
    tools: Toolbox | None = None,
) -> tuple[M | None, CallStatus]:
    """With `tools`, an answer that skipped a compulsory one, or the page of its
    cause, is sent back once and then rejected."""
    request = request_for(deps, prompt, packet, schema)
    async with deps.slots:
        try:
            result = await _ask(deps, request, tools)
        except openai.OpenAIError as e:  # a permanent one: wrong key, model or schema
            log.error("team_call_refused", stage=packet.stage, err=type(e).__name__)
            return None, "failed"
    if result.output is None:
        bad_answer = result.status in ("invalid_output", "truncated", "refused")
        log.warning("team_call_without_answer", stage=packet.stage, status=result.status)
        return None, "rejected" if bad_answer else "failed"
    try:
        report = schema.model_validate(result.output)
    except ValidationError as e:
        log.warning("team_answer_rejected", stage=packet.stage, errors=e.error_count())
        return None, "rejected"
    if tools is not None and tools.missing(result.tool_ledger, result.output) is not None:
        log.warning("team_answer_skipped_tools", stage=packet.stage)
        return None, "rejected"
    unknown = _cited(result.output) - packet.keys()
    if unknown:
        log.warning("team_answer_cites_unknown", stage=packet.stage, n=len(unknown))
        return None, "rejected"
    return report, "ok"
