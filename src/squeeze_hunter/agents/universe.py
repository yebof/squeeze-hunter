"""Append-only event log of agent-admitted tickers (spec 2026-12-12 §5.5 step
5). The active set is derived from the log at a session, so it is point in
time: events recorded for later sessions are invisible."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.trading_calendar import nyse_holidays_dt64

UniverseEvent = Literal["admitted", "reshortlisted", "expired", "held"]
DOMAIN, KEY = "universe", "dynamic"
_COLUMNS = ["ticker", "event", "session", "run_id", "recorded_at"]
_SHORTLIST_EVENTS = ("admitted", "reshortlisted")


def sessions_after(start: date, end: date) -> int:
    """Number of NYSE sessions in (start, end]; 0 when end <= start."""
    if end <= start:
        return 0
    return int(
        np.busday_count(
            start + timedelta(days=1), end + timedelta(days=1), holidays=nyse_holidays_dt64()
        )
    )


def _session_plus(start: date, n: int) -> date:
    """The session `n` NYSE sessions after `start` (start itself when n <= 0)."""
    if n <= 0:
        return start
    d = np.busday_offset(
        np.datetime64(start, "D"), n, roll="forward", holidays=nyse_holidays_dt64()
    )
    return date.fromisoformat(str(d))


@dataclass
class DynamicUniverse:
    cache: ParquetCache

    def record(self, ticker: str, event: UniverseEvent, session: date, run_id: str) -> None:
        """Append one event. An existing (ticker, event, session) row is never
        rewritten, so the first run_id is kept."""
        existing = self.events()
        iso = session.isoformat()
        if (
            not existing.empty
            and (
                (existing["ticker"] == ticker)
                & (existing["event"] == event)
                & (existing["session"] == iso)
            ).any()
        ):
            return
        row = pd.DataFrame(
            [
                {
                    "ticker": ticker,
                    "event": event,
                    "session": iso,
                    "run_id": run_id,
                    "recorded_at": datetime.now(UTC),
                }
            ],
            columns=_COLUMNS,
        )
        self.cache.append_partition(DOMAIN, KEY, row, dedup_keys=["ticker", "event", "session"])

    def events(self, until: date | None = None) -> pd.DataFrame:
        df = self.cache.read_partition(DOMAIN, KEY)
        if df.empty:
            return pd.DataFrame(columns=_COLUMNS)
        if until is not None:
            df = df[df["session"] <= until.isoformat()]
        return df.reset_index(drop=True)

    def _last(self, ticker: str, until: date, events: tuple[str, ...]) -> date | None:
        ev = self.events(until)
        hit = ev.loc[(ev["ticker"] == ticker) & ev["event"].isin(events), "session"]
        return None if hit.empty else date.fromisoformat(str(hit.max()))

    def last_shortlisted(self, ticker: str, until: date) -> date | None:
        return self._last(ticker, until, _SHORTLIST_EVENTS)

    def _tickers(self, until: date) -> list[str]:
        return sorted(set(self.events(until)["ticker"]))

    def active(self, session: date, *, held: set[str], ttl_sessions: int) -> frozenset[str]:
        out = set(held)
        for t in self._tickers(session):
            last = self.last_shortlisted(t, session)
            if last is not None and sessions_after(last, session) < ttl_sessions:
                out.add(t)
        return frozenset(out)

    def ingest_set(
        self, session: date, *, held: set[str], ttl_sessions: int, keep_sessions: int
    ) -> frozenset[str]:
        """Active tickers plus those last active or held within `keep_sessions`."""
        out = set(self.active(session, held=held, ttl_sessions=ttl_sessions))
        for t in self._tickers(session):
            anchors: list[date] = []
            last = self.last_shortlisted(t, session)
            if last is not None:
                anchors.append(_session_plus(last, ttl_sessions - 1))
            held_at = self._last(t, session, ("held",))
            if held_at is not None:
                anchors.append(held_at)
            if anchors and sessions_after(max(anchors), session) <= keep_sessions:
                out.add(t)
        return frozenset(out)

    def expire(self, session: date, *, held: set[str], ttl_sessions: int, run_id: str) -> list[str]:
        """Write one `expired` event per ticker that is no longer active and has
        not expired since its last shortlisting."""
        active = self.active(session, held=held, ttl_sessions=ttl_sessions)
        expired: list[str] = []
        for t in self._tickers(session):
            last = self.last_shortlisted(t, session)
            if last is None or t in active:
                continue
            gone = self._last(t, session, ("expired",))
            if gone is not None and gone >= last:
                continue
            self.record(t, "expired", session, run_id)
            expired.append(t)
        return expired
