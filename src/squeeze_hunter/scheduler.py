"""APScheduler job graph for the daily run loop (spec Section 7)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

# Times are ET. APScheduler stores its tz name on each trigger.
_TZ = "America/New_York"


def list_job_specs() -> list[dict[str, Any]]:
    return [
        {
            "id": "ingest_eod",
            "trigger": "cron",
            "hour": 17,
            "minute": 0,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "Backfill bars + sentiment for the day just closed",
        },
        {
            "id": "nightly_scan",
            "trigger": "cron",
            "hour": 22,
            "minute": 0,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "Full-universe scan, persist candidate ranking, push alert",
        },
        {
            "id": "premarket_data",
            "trigger": "cron",
            "hour": 4,
            "minute": 0,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "Overnight news + halt list ingest",
        },
        {
            "id": "premarket_verify",
            "trigger": "cron",
            "hour": 8,
            "minute": 0,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "Sanity check candidate list against overnight info",
        },
        {
            "id": "intraday_loop",
            "trigger": "interval",
            "seconds": 60,
            "doc": "Position lifecycle + risk gate (manage_positions, killswitch)",
        },
        {
            "id": "moc_decision",
            "trigger": "cron",
            "hour": 15,
            "minute": 55,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "MoC: which positions stay overnight",
        },
        {
            "id": "eod_close",
            "trigger": "cron",
            "hour": 16,
            "minute": 30,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "Close cleanup, daily metrics snapshot",
        },
        {
            "id": "social_ingest",
            "trigger": "cron",
            "hour": 17,
            "minute": 30,
            "tz": _TZ,
            "day_of_week": "mon-sun",
            "doc": "Reddit (every day) + X discovery (trading days) into social_posts/{session}",
        },
        {
            "id": "agent_run",
            "trigger": "cron",
            "hour": 18,
            "minute": 0,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "Agent pipeline; wired in P5",
        },
        {
            "id": "social_premarket",
            "trigger": "cron",
            "hour": 7,
            "minute": 30,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "Overnight Reddit + X delta for planned tickers; wired in P5",
        },
        {
            "id": "agent_recheck",
            "trigger": "cron",
            "hour": 7,
            "minute": 45,
            "tz": _TZ,
            "day_of_week": "mon-fri",
            "doc": "Pre-market recheck of planned entries; wired in P5",
        },
    ]


def build_scheduler(
    callbacks: dict[str, Callable[[], Any] | None],
) -> AsyncIOScheduler:
    sched = AsyncIOScheduler()
    for spec in list_job_specs():
        cb = callbacks.get(spec["id"])
        if cb is None:
            continue
        if spec["trigger"] == "cron":
            trigger = CronTrigger(
                hour=spec.get("hour"),
                minute=spec.get("minute"),
                day_of_week=spec.get("day_of_week", "mon-fri"),
                timezone=spec.get("tz"),
            )
        elif spec["trigger"] == "interval":
            trigger = IntervalTrigger(seconds=spec["seconds"])
        else:
            # R6.M4: explicit fail-loud rather than the prior else-branch
            # that silently fell through to IntervalTrigger and then
            # KeyError'd on spec["seconds"].
            raise ValueError(
                f"build_scheduler: unknown trigger type {spec['trigger']!r} for job {spec['id']!r}"
            )
        # Round-12: APScheduler's default misfire_grace_time is 1 s — a cron
        # fire (eod_close, nightly_scan) coinciding with a >1 s event-loop stall
        # was silently dropped. 60 s grace + coalesce keeps one late run.
        sched.add_job(cb, trigger=trigger, id=spec["id"], misfire_grace_time=60, coalesce=True)
    return sched
