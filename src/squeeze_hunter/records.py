"""Namespaced, session-keyed agent records (spec 2026-12-12 §9).

Every record lives under `{kind}/{namespace}__{YYYY-MM-DD}` with namespace
`live`, `team` or `sim-<run_id>`, so simulations never touch live records. The
terminal plan of a session is written once, atomically, and only through
`write_terminal_plan`."""

from __future__ import annotations

import json
import os
from datetime import date
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from squeeze_hunter.budget.ledger import NAMESPACE_RE
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.decision.source import PlanSlot

PLAN_KIND = "agent_plans"

# The single registry of record kinds. A later phase adds its kind here, in
# its own task, with a test that writes it.
RECORD_KINDS = frozenset(
    {
        "agent_calls",
        "agent_tool_calls",
        "agent_reports",
        "agent_reviews",
        PLAN_KIND,
        "agent_rechecks",
        "social_features",
        "decision_inputs",
        "social_labels",
        "agent_plan_drops",
        "agent_runs",
        "entry_fills",
        # Agent team (spec 2026-12-22), namespace `team`.
        "team_radar",
        "team_cards",
        "team_decisions",
        "team_orders",
        "team_exits",
        "team_runs",
        "team_shadow",
    }
)


class RecordStore:
    def __init__(self, cache: ParquetCache, namespace: str) -> None:
        if not NAMESPACE_RE.match(namespace):
            raise ValueError(f"invalid record namespace {namespace!r}")
        self._cache = cache
        self._namespace = namespace

    @property
    def namespace(self) -> str:
        return self._namespace

    @property
    def cache(self) -> ParquetCache:
        """Read-only: for layouts that are not record kinds (`exit_decisions`)."""
        return self._cache

    def _key(self, session: date) -> str:
        return f"{self._namespace}__{session.isoformat()}"

    @staticmethod
    def _check_kind(kind: str) -> None:
        if kind not in RECORD_KINDS:
            raise ValueError(f"unknown record kind {kind!r}")

    def write(
        self, kind: str, session: date, rows: list[dict[str, Any]], *, dedup_keys: list[str]
    ) -> None:
        self._check_kind(kind)
        if kind == PLAN_KIND:
            raise ValueError("agent_plans is written only through write_terminal_plan")
        if not rows:
            return
        self._cache.append_partition(
            kind, self._key(session), pd.DataFrame(rows), dedup_keys=dedup_keys
        )

    def read(self, kind: str, session: date) -> pd.DataFrame:
        self._check_kind(kind)
        return self._cache.read_partition(kind, self._key(session))

    def write_terminal_plan(self, session: date, plan: PlanSlot) -> None:
        if plan.session != session:
            raise ValueError(f"plan session {plan.session} does not match session {session}")
        path = self._cache.path_for(PLAN_KIND, self._key(session))
        if path.exists():
            raise FileExistsError(f"terminal plan already written: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        table = pa.table(
            {
                "source": [plan.source],
                "session": [session.isoformat()],
                "status": [plan.status],
                "plan_json": [json.dumps(plan.to_dict())],
            }
        )
        tmp = path.with_name(path.name + ".tmp")
        try:
            pq.write_table(table, tmp)
            if path.exists():
                raise FileExistsError(f"terminal plan already written: {path}")
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)

    def read_terminal_plan(self, session: date) -> PlanSlot | None:
        df = self._cache.read_partition(PLAN_KIND, self._key(session))
        if df.empty:
            return None
        return PlanSlot.from_dict(json.loads(str(df["plan_json"].iloc[0])))
