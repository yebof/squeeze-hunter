"""The social agent: one call per stock that has new posts."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.team.agents.call import AgentDeps, Card, Packet, call_agent, load_team_prompt

_URL = re.compile(r"https?://\S+")


class SocialReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stage: Literal["early", "spreading", "euphoric", "fading", "none"]
    origin: Literal["organic", "coordinated", "unclear"]
    bull_claim: str = Field(max_length=300)
    bear_claim: str = Field(max_length=300)
    summary: str = Field(max_length=500)
    p_double: float = Field(ge=0, le=1)
    cites: list[str]


@dataclass(frozen=True)
class SocialInput:
    names: Sequence[str]  # most important first
    posts: Mapping[str, Sequence[SocialPost]]
    source_ok: bool
    usual_posts: Mapping[str, float]  # new posts a run, over the last stored runs
    mention_jump: Mapping[str, float]
    base_rate: Mapping[str, float]


def _plain(p: SocialPost) -> str:
    return " ".join(_URL.sub("", f"{p.title or ''} {p.text}").lower().split())[:200]


def _packet(ticker: str, x: SocialInput, deps: AgentDeps) -> Packet:
    posts = x.posts[ticker]
    facts: dict[str, Any] = {
        "new_posts": len(posts),
        "new_authors": len({p.author_hash for p in posts if p.author_hash}),
        "duplicate_share": round(1 - len({_plain(p) for p in posts}) / len(posts), 3),
        "usual_posts": x.usual_posts.get(ticker, 0.0),
        "mention_jump": x.mention_jump.get(ticker),
        "base_rate": x.base_rate[ticker],
    }
    best = sorted(posts, key=lambda p: (p.score + p.num_comments, p.created_at), reverse=True)
    cfg = deps.cfg.agents
    return Packet(
        "social",
        facts={f"{ticker}.{k}": v for k, v in facts.items()},
        posts={
            p.post_id: f"{p.title or ''} {p.text}".strip()[: cfg.post_chars]
            for p in best[: cfg.posts_per_name]
        },
    )


async def social_cards(deps: AgentDeps, x: SocialInput) -> dict[str, Card]:
    prompt = load_team_prompt("social")
    asked = [t for t in x.names if x.posts.get(t)]
    chosen = asked[: deps.cfg.agents.social_calls_per_day]

    async def one(ticker: str) -> Card:
        report, status = await call_agent(deps, prompt, _packet(ticker, x, deps), SocialReport)
        if report is None:
            return Card("social", ticker, status)
        payload = report.model_dump(exclude={"p_double", "cites"})
        return Card("social", ticker, "ok", report.p_double, payload, report.cites)

    done = dict(zip(chosen, await asyncio.gather(*map(one, chosen)), strict=True))
    out: dict[str, Card] = {}
    for t in x.names:
        if t in done:
            out[t] = done[t]
            continue
        why = "daily call limit" if t in asked else "no new posts"
        if t not in asked and not x.source_ok:
            why = "source unavailable"
        out[t] = Card("social", t, "no_data", payload={"why": why})
    return out
