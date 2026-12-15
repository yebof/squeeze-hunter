"""The agent session runner (spec 2026-12-12 §5, §6.1; P5 CONTRACT NOTE 1).

`AgentSource.decide` writes the terminal record for every status it returns.
The runner owns what it cannot write itself: the cross-process run lock, the
`started`/`finished` markers, a backstop past the agent deadline, and the
failure records for a run that raised, was cancelled, or never started."""

from __future__ import annotations

import asyncio
import contextlib
import fcntl
import json
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from squeeze_hunter.agents.binder import more_severe
from squeeze_hunter.decision.source import (
    PlanSlot,
    PositionAction,
    SourceContext,
    SourceOutput,
    _plain,
    slot_from_output,
)
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.trading_calendar import NY, previous_session

if TYPE_CHECKING:
    from squeeze_hunter.agents.stack import AgentStack
    from squeeze_hunter.config import Settings
    from squeeze_hunter.records import RecordStore

log = get_logger("agents.run")

RUNS_KIND = "agent_runs"
DEADLINE_GRACE = timedelta(seconds=60)
SKIPPED_BUSY = "skipped:busy"
SKIPPED_RECORDED = "skipped:already_recorded"
INTERRUPTED = "failed:interrupted"


class RunLock:
    """A non-blocking `flock` on `{cache.root}/agent_runs/live.lock`, shared by
    the daemon and `squeeze-hunter agents run`."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fd: int | None = None

    @property
    def held(self) -> bool:
        return self._fd is not None

    def try_acquire(self) -> bool:
        if self._fd is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return False
        self._fd = fd
        return True

    def release(self) -> None:
        if self._fd is None:
            return
        fd, self._fd = self._fd, None
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


@dataclass(frozen=True)
class AgentRunResult:
    session: date
    run_id: str | None
    status: str
    slot: PlanSlot | None
    output: SourceOutput | None = None
    closed: list[date] = field(default_factory=list)  # sessions closed as failed:interrupted
    error: Exception | None = None


def agent_deadline(session: date, hhmm_et: str) -> datetime:
    """The ET wall-clock deadline on `session`, in UTC."""
    return datetime.combine(session, time.fromisoformat(hhmm_et), tzinfo=NY).astimezone(UTC)


def _plain_value(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {str(k): _plain_value(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain_value(x) for x in v]
    if isinstance(v, np.datetime64):
        ts = pd.Timestamp(v)
        return None if pd.isna(ts) else ts.isoformat()
    if isinstance(v, (datetime, date)):  # pd.Timestamp is a datetime
        return None if v is pd.NaT else v.isoformat()
    return _plain(v)


def plain_rows(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Rows as plain JSON builtins (numpy scalars to Python, NaN to None,
    timestamps to ISO strings), so a JSON round trip returns them unchanged."""
    return [{str(k): _plain_value(v) for k, v in r.items()} for r in rows]


def _review_reason(row: Mapping[str, Any]) -> str:
    raw = row.get("review_json")
    if isinstance(raw, str):
        try:
            reason = json.loads(raw).get("reason")
        except (ValueError, AttributeError):
            reason = None
        if isinstance(reason, str) and reason:
            return f"review: {reason}"
    reason = row.get("reason")
    return f"review: {reason}" if isinstance(reason, str) and reason else "review"


def committed_review_actions(records: RecordStore, session: date) -> list[PositionAction]:
    """The session's committed trim/exit reviews, most severe per ticker."""
    df = records.read("agent_reviews", session)
    if df.empty or not {"ticker", "action", "run_id"} <= set(df.columns):
        return []
    out: dict[str, PositionAction] = {}
    for row in df.to_dict("records"):
        action = row.get("action")
        if action not in ("trim", "exit"):
            continue
        t = str(row["ticker"])
        pa = PositionAction(
            ticker=t,
            action=action,
            reason=_review_reason(row),
            run_id=str(row["run_id"]),
            session=session,
        )
        merged = more_severe(out.get(t), pa)
        if merged is not None:
            out[t] = merged
    return [out[t] for t in sorted(out)]


def failure_slot(session: date, status: str, records: RecordStore, settings: Settings) -> PlanSlot:
    return PlanSlot(
        source="agent",
        session=session,
        status=status,
        score_threshold=settings.agents.min_conviction,
        rows=[],
        position_actions=committed_review_actions(records, session),
    )


def close_interrupted_sessions(
    records: RecordStore, current: date, settings: Settings
) -> list[date]:
    """Close every session in P4's backfill window (the
    `agents.not_run_lookback_sessions` sessions before `current`) that has a
    `started` marker but no terminal record, as `failed:interrupted`. Runs
    before `decide`, so P4's `not_run` backfill sees these sessions as
    recorded."""
    closed: list[date] = []
    d = current
    window: list[date] = []
    for _ in range(settings.agents.not_run_lookback_sessions):
        d = previous_session(d)
        window.append(d)
    for s in sorted(window):
        marks = records.read(RUNS_KIND, s)
        if marks.empty or "event" not in marks.columns:
            continue
        if not (marks["event"] == "started").any():
            continue
        if records.read_terminal_plan(s) is not None:
            continue
        records.write_terminal_plan(s, failure_slot(s, INTERRUPTED, records, settings))
        log.warning("agent_session_closed_interrupted", session=s.isoformat())
        closed.append(s)
    return closed


def _mark(
    records: RecordStore, session: date, run_id: str, event: str, status: str | None, ts: datetime
) -> None:
    records.write(
        RUNS_KIND,
        session,
        [
            {
                "run_id": run_id,
                "session": session.isoformat(),
                "event": event,
                "status": status,
                "ts": ts.astimezone(UTC).isoformat(),
            }
        ],
        dedup_keys=["run_id", "event"],
    )


def _persist(
    stack: AgentStack,
    ctx: SourceContext,
    session: date,
    status: str,
    out: SourceOutput | None,
) -> PlanSlot:
    """Write the terminal record unless one exists, then read it back."""
    records = stack.records
    if records.read_terminal_plan(session) is None:
        if out is not None:
            slot = slot_from_output(out, session)
        else:
            slot = failure_slot(session, status, records, ctx.settings)
        # Another process may have closed this session between the check and
        # the write (a restart closing an interrupted run); its record stands.
        with contextlib.suppress(FileExistsError):
            records.write_terminal_plan(session, replace(slot, rows=plain_rows(slot.rows)))
    record = records.read_terminal_plan(session)
    assert record is not None
    return replace(record, rows=plain_rows(record.rows))


async def run_agent_session(
    stack: AgentStack,
    ctx: SourceContext,
    *,
    session: date,
    now: datetime,
    backstop: datetime,
    lock: RunLock,
    precheck_failure: str | None = None,
) -> AgentRunResult:
    if not lock.try_acquire():
        log.info("agent_run_skipped", session=session.isoformat(), reason="busy")
        return AgentRunResult(session=session, run_id=None, status=SKIPPED_BUSY, slot=None)
    try:
        records = stack.records
        if records.read_terminal_plan(session) is not None:
            return AgentRunResult(session=session, run_id=None, status=SKIPPED_RECORDED, slot=None)
        closed = close_interrupted_sessions(records, session, ctx.settings)
        run_id = stack.run_ids.issue(session)
        _mark(records, session, run_id, "started", None, now)
        out: SourceOutput | None = None
        error: Exception | None = None
        if precheck_failure is not None:
            status = precheck_failure
        else:
            timeout = max(0.0, (backstop - now).total_seconds())
            try:
                async with asyncio.timeout(timeout) as cm:
                    out = await stack.source.decide(session, now, ctx)
                status = out.status
            except TimeoutError as exc:
                if cm.expired():
                    status = "deadline"
                else:
                    status, error = f"failed:{type(exc).__name__}", exc
            except asyncio.CancelledError:
                slot = _persist(stack, ctx, session, INTERRUPTED, None)
                _mark(records, session, run_id, "finished", slot.status, datetime.now(UTC))
                log.warning("agent_run_interrupted", session=session.isoformat(), run_id=run_id)
                raise
            except Exception as exc:
                status, error = f"failed:{type(exc).__name__}", exc
        slot = _persist(stack, ctx, session, status, out)
        _mark(records, session, run_id, "finished", slot.status, datetime.now(UTC))
        log.info(
            "agent_session_finished",
            session=session.isoformat(),
            run_id=run_id,
            status=slot.status,
            rows=len(slot.rows),
        )
        return AgentRunResult(
            session=session,
            run_id=run_id,
            status=slot.status,
            slot=slot,
            output=out,
            closed=closed,
            error=error,
        )
    finally:
        lock.release()
