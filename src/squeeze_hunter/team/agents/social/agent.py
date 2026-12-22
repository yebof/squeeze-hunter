"""The social agent: one call per stock that has new posts."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.team.agents.call import (
    AgentDeps,
    Card,
    Packet,
    Short,
    Text,
    call_agent,
    load_team_prompt,
)
from squeeze_hunter.team.desk import Desk
from squeeze_hunter.team.method import demand
from squeeze_hunter.team.toolbox import Toolbox
from squeeze_hunter.trading_calendar import NY

TOOLS = ("discussion_history", "short_pressure", "read_skill", "calculate")
MUST = ("discussion_history",)
_URL = re.compile(r"https?://\S+")


class SocialReport(BaseModel):
    """The chain in the order it has to be written."""

    model_config = ConfigDict(extra="forbid")

    timing: Short
    breadth: Short
    argument: Short
    stage: Literal["early", "spreading", "euphoric", "fading", "none"]
    origin: Literal["organic", "coordinated", "unclear"]
    bull_claim: Short
    bear_claim: Short
    summary: Text
    cites: list[str]


@dataclass(frozen=True)
class SocialInput:
    names: Sequence[str]  # most important first
    posts: Mapping[str, Sequence[SocialPost]]
    source_ok: bool
    usual_posts: Mapping[str, float]  # new posts a run, over the last stored runs
    mentions: Mapping[str, int]  # on all of Reddit's stock forums, last 24 hours
    mention_jump: Mapping[str, float]
    breakout: Mapping[str, date]  # the session of the breakout, for candidates
    desk: Desk = field(default_factory=Desk)
    lessons: Sequence[str] = ()


def _plain(p: SocialPost) -> str:
    return " ".join(_URL.sub("", f"{p.title or ''} {p.text}").lower().split())[:200]


def _packet(ticker: str, x: SocialInput, deps: AgentDeps) -> Packet:
    posts = x.posts[ticker]
    facts: dict[str, Any] = {
        "new_posts": len(posts),
        "new_authors": len({p.author_hash for p in posts if p.author_hash}),
        "duplicate_share": round(1 - len({_plain(p) for p in posts}) / len(posts), 3),
        "usual_posts": x.usual_posts.get(ticker, 0.0),
        "mentions_24h": x.mentions.get(ticker),
        "mention_jump": x.mention_jump.get(ticker),
    }
    if ticker in x.breakout:
        # The archive is a day or two behind, so most posts can be older.
        opened = datetime.combine(x.breakout[ticker], time(9, 30), tzinfo=NY)
        facts["posts_after_breakout"] = sum(p.created_at >= opened for p in posts)
    best = sorted(posts, key=lambda p: (p.score + p.num_comments, p.created_at), reverse=True)
    cfg = deps.cfg.agents
    keyed: dict[str, Any] = {f"{ticker}.{k}": v for k, v in facts.items()}
    if x.lessons:
        keyed["lessons"] = list(x.lessons)
    return Packet(
        "social",
        facts=keyed,
        posts={
            p.post_id: f"{p.title or ''} {p.text}".strip()[: cfg.post_chars]
            for p in best[: cfg.posts_per_name]
        },
    )


async def social_cards(deps: AgentDeps, x: SocialInput) -> dict[str, Card]:
    prompt = load_team_prompt("social")
    asked = [t for t in x.names if x.posts.get(t)]
    chosen = asked[: deps.cfg.agents.social_calls_per_day]

    method = deps.cfg.method

    async def one(ticker: str) -> Card:
        report, status = await call_agent(
            deps,
            prompt,
            _packet(ticker, x, deps),
            SocialReport,
            tools=Toolbox([ticker], x.desk, method, TOOLS, MUST),
        )
        if report is None:
            return Card("social", ticker, status)
        payload = report.model_dump(exclude={"cites"})
        payload["verdict"] = demand(payload, x.mention_jump.get(ticker), method)
        return Card("social", ticker, "ok", None, payload, report.cites)

    done = dict(zip(chosen, await asyncio.gather(*map(one, chosen)), strict=True))
    out: dict[str, Card] = {}
    for t in x.names:
        if t in done:
            out[t] = done[t]
            continue
        why = "daily call limit" if t in asked else "no new posts"
        if t not in asked and not x.source_ok:
            why = "source unavailable"
        verdict = demand(None, x.mention_jump.get(t), method)
        out[t] = Card("social", t, "no_data", payload={"why": why, "verdict": verdict})
    return out
