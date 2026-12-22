"""Where the team keeps its records, under `team.data_root`."""

from __future__ import annotations

import fcntl
import json
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.records import RecordStore
from squeeze_hunter.team.agents.call import Card
from squeeze_hunter.team.book import BookState, Order
from squeeze_hunter.team.collect import NAMESPACE

_CARD_COLUMNS = ["session", "agent", "ticker", "status", "p_double", "payload", "cited"]
_RUN_COLUMNS = ["session", "status", "run_id", "usd", "at"]


class TeamStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.cache = ParquetCache(root=root)
        self.records = RecordStore(self.cache, NAMESPACE)

    @property
    def owner_path(self) -> Path:
        return self.root / "owner.jsonl"

    @contextmanager
    def lock(self) -> Iterator[bool]:
        """True when this process holds the run lock."""
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "run.lock").open("w") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True

    # ------------------------------------------------------------------- reads
    def _all(self, kind: str, since: date | None = None) -> pd.DataFrame:
        prefix = f"{NAMESPACE}__"
        parts = []
        for key in self.cache.list_partitions(kind):
            if not key.startswith(prefix):
                continue
            if since is not None and key.removeprefix(prefix) < since.isoformat():
                continue
            parts.append(self.cache.read_partition(kind, key))
        parts = [p for p in parts if not p.empty]
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def radar(self, since: date | None = None) -> pd.DataFrame:
        return self._all("team_radar", since)

    def runs(self) -> pd.DataFrame:
        df = self._all("team_runs")
        return df if not df.empty else pd.DataFrame(columns=_RUN_COLUMNS)

    def cards(self) -> pd.DataFrame:
        df = self._all("team_cards")
        return df if not df.empty else pd.DataFrame(columns=_CARD_COLUMNS)

    def exits(self) -> pd.DataFrame:
        return self.cache.read_partition("team_exits", f"{NAMESPACE}__all")

    def orders(self) -> list[Order]:
        df = self._all("team_orders")
        if df.empty:
            return []
        rows = df.sort_values(["session", "place"]).to_dict("records")
        return [Order(r["session"], r["ticker"], r["action"], r["reason"]) for r in rows]

    def decision_of(self, session: date) -> tuple[str, dict[str, list[str]]]:
        """(note, blocked) of a session; an empty note when there is none."""
        df = self.cache.read_partition("team_decisions", f"{NAMESPACE}__{session.isoformat()}")
        if df.empty:
            return "", {}
        return str(df["note"].iloc[-1]), json.loads(df["blocked"].iloc[-1])

    def cards_of(self, session: date) -> list[Card]:
        df = self.cache.read_partition("team_cards", f"{NAMESPACE}__{session.isoformat()}")
        return [
            Card(
                r["agent"],
                r["ticker"],
                r["status"],
                None if pd.isna(r["p_double"]) else float(r["p_double"]),
                json.loads(r["payload"]),
                json.loads(r["cited"]),
            )
            for r in df.to_dict("records")
        ]

    def shadow(self) -> pd.DataFrame:
        df = self._all("team_shadow")
        return df if not df.empty else pd.DataFrame(columns=["session", "version", "ticker"])

    def last_state(self) -> dict[str, Any]:
        path = self.root / "state.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    # ------------------------------------------------------------------ writes
    def _replace(self, kind: str, session: date, rows: list[dict[str, Any]]) -> None:
        key = f"{NAMESPACE}__{session.isoformat()}"
        self.cache.write_partition(kind, key, pd.DataFrame(rows))

    def write_run(self, session: date, status: str, run_id: str, usd: float, at: str) -> None:
        row = {"session": session, "status": status, "run_id": run_id, "usd": usd, "at": at}
        self.records.write("team_runs", session, [row], dedup_keys=["session"])

    def write_cards(self, session: date, cards: Iterable[Card]) -> None:
        """A retry that failed does not replace a view that was given."""
        given = {(c.agent, c.ticker) for c in self.cards_of(session) if c.status == "ok"}
        rows = [
            {
                "session": session,
                "agent": c.agent,
                "ticker": c.ticker,
                "status": c.status,
                "p_double": float("nan") if c.p_double is None else c.p_double,
                "payload": json.dumps(c.payload, ensure_ascii=False),
                "cited": json.dumps(c.cited),
            }
            for c in cards
            if c.status == "ok" or (c.agent, c.ticker) not in given
        ]
        self.records.write("team_cards", session, rows, dedup_keys=["agent", "ticker"])

    def write_orders(self, session: date, orders: Iterable[Order]) -> None:
        """Replaces the session's orders: a rerun that decides anew."""
        self._replace(
            "team_orders", session, [asdict(o) | {"place": i} for i, o in enumerate(orders)]
        )

    def write_decision(self, session: date, blocked: Mapping[str, list[str]], note: str) -> None:
        row = {"session": session, "blocked": json.dumps(blocked), "note": note}
        self.records.write("team_decisions", session, [row], dedup_keys=["session"])

    def write_shadow(self, session: date, lists: Mapping[int, list[str]]) -> None:
        """Each version's own list, so that both are scored over the same nights."""
        rows = [
            {"session": session, "version": v, "ticker": t} for v, ts in lists.items() for t in ts
        ]
        self._replace("team_shadow", session, rows)

    def write_state(self, state: BookState) -> None:
        """A readable copy of the book; the orders stay the truth."""
        if state.closed:
            trades = pd.DataFrame([asdict(t) for t in state.closed])
            self.cache.write_partition("team_exits", f"{NAMESPACE}__all", trades)
        view = {
            "session": state.session,
            "equity": round(state.equity, 2),
            "cash": round(state.cash, 2),
            "holdings": [asdict(h) for h in state.holdings.values()],
        }
        path = self.root / "state.json"
        path.write_text(json.dumps(view, default=str, indent=1), encoding="utf-8")

    def write_report(self, session: date, text: str) -> Path:
        path = self.root / "reports" / f"{session.isoformat()}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return path
