"""What one evening carries from step to step."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import date, datetime

import pandas as pd

from squeeze_hunter.config import Settings
from squeeze_hunter.llm.client import LLMClient
from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.agents.portfolio.agent import Decision
from squeeze_hunter.team.book import BookState, Delisting, Order
from squeeze_hunter.team.collect import CollectReport, Sources
from squeeze_hunter.team.misses import Reflection
from squeeze_hunter.team.owner import Event
from squeeze_hunter.team.scoreboard import Scoreboard
from squeeze_hunter.team.sources.headlines import HeadlineSource
from squeeze_hunter.team.sources.posts import PostSource

Notify = Callable[[str], Awaitable[None]]
Earnings = Callable[[list[str]], Awaitable[dict[str, date]]]


@dataclass
class TeamDeps:
    settings: Settings
    sources: Sources
    posts: PostSource | None  # None without an author salt
    client: LLMClient | None  # None: no agents
    headlines: HeadlineSource | None
    notify: Notify
    earnings: Earnings | None = None
    without_agents: str = "no_agents"  # the status of an evening without a client


@dataclass
class RunContext:
    """Every field is written by exactly one step."""

    now: datetime
    session: date
    can_buy: bool
    run_id: str
    events: list[Event] = field(default_factory=list)
    stored: list[Order] = field(default_factory=list)
    orders: list[Order] = field(default_factory=list)
    collected: CollectReport = field(default_factory=CollectReport)
    bars: dict[str, pd.DataFrame] = field(default_factory=dict)
    delisted: dict[str, Delisting] = field(default_factory=dict)
    state: BookState | None = None
    radar: pd.DataFrame = field(default_factory=pd.DataFrame)
    candidates: list[str] = field(default_factory=list)  # breakouts the agents judge
    rules: dict[str, list[str]] = field(default_factory=dict)  # every breakout and its blocks
    board: Scoreboard | None = None
    cards: list[Card] = field(default_factory=list)
    decision: Decision = field(default_factory=lambda: Decision("ok"))
    reflection: Reflection | None = None
    lessons: dict[str, list[str]] = field(default_factory=dict)  # by agent
    notes: list[str] = field(default_factory=list)  # what was learned tonight
    status: str = "ok"
