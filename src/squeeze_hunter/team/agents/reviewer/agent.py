"""The reviewer: looks back at missed chances and proposes at most one change
(spec 2026-12-22 reasoning §7). It never sees a post, a headline or a sentence
another agent wrote about them, so outside text cannot become a lesson."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from squeeze_hunter.config import TeamMethodCfg
from squeeze_hunter.team.agents.call import (
    AgentDeps,
    CallStatus,
    Packet,
    Short,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.learning import LessonAgent, LimitName, read_evidence
from squeeze_hunter.team.limits import sessions_between
from squeeze_hunter.team.method import replay, scripted_steps, stricter, success_facts
from squeeze_hunter.team.misses import Case, Reflection

MOST_CASES = 6


class MissReview(BaseModel):
    """The chain in the order it has to be written."""

    model_config = ConfigDict(extra="forbid")

    ticker: str
    known: Short
    decided_by: Short
    price: Short
    kind: Literal["misread", "limit", "no_data", "luck"]
    why: Short


class ReviewReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    misses: list[MissReview]
    change: Literal["none", "lesson", "limit"]
    lesson_agent: LessonAgent | None
    lesson_step: Short | None
    lesson: Short | None
    limit: LimitName | None
    limit_value: float | None


def _case(c: Case, m: TeamMethodCfg) -> dict[str, Any]:
    told: dict[str, Any] = {}
    if c.evidence is not None:
        e = read_evidence(c.evidence)
        steps = scripted_steps(e, m)
        steps |= {k: stricter(steps[k], v) for k, v in e.stricter.items()}
        told = {"verdicts": steps, "probability": replay(e, m).probability}
    return told | {
        "evening": c.session.isoformat(),
        "stopped_by": c.stopped_by,
        "evidence": c.evidence or "not judged by the agents",
        "highest_multiple": c.multiple,
        "sessions_until_double": None
        if c.decided_on is None
        else sessions_between(c.session, c.decided_on),
        "return_under_our_exits": c.scripted_return,
    }


async def review_misses(
    deps: AgentDeps,
    misses: Sequence[Case],
    r: Reflection,
    method: TeamMethodCfg,
    lessons: Sequence[dict[str, Any]],
) -> tuple[ReviewReport | None, CallStatus]:
    facts: dict[str, Any] = {
        "misses": [c.ticker for c in misses[:MOST_CASES]],
        "breakouts_that_succeeded": r.succeeded,
        "of_these_bought": r.caught,
        "limits": method.model_dump(),
        **success_facts(deps.cfg),
        "lessons": [{k: e[k] for k in ("agent", "step", "text")} for e in lessons],
    }
    facts |= {f"{c.ticker}.miss": _case(c, method) for c in misses[:MOST_CASES]}
    facts |= {f"step_records.{k}": asdict(v) for k, v in r.steps.items()}
    facts |= {f"alone.{k}": asdict(v) for k, v in r.alone.items()}
    return await call_agent(
        deps, load_team_prompt("reviewer"), Packet("reviewer", facts), ReviewReport
    )
