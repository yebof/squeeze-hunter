"""Budget: LLM and X cost functions and the spend ledger (spec 2026-12-12 §8;
provider amendment 2026-12-13).

Prices come from `budget.prices` (USD per million tokens; OpenAI list prices
as a proxy, the relay publishes none). `llm_worst_case_usd` keeps its name but
is the reservation *estimate*: the relay ignores `max_output_tokens`, so an
actual cost can exceed it, and the ledger books the actual cost.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import math
import os
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal
from uuid import uuid4

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from squeeze_hunter.config import BudgetCfg, ModelPriceCfg, PricesCfg
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.llm.client import LLMClient, LLMRequest, LLMResponse, Usage
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.trading_calendar import NY, is_trading_day

log = get_logger("budget")


_SNAPSHOT_SUFFIX = re.compile(r"-(\d{4})-(\d{2})-(\d{2})$")


def priced_model(model: str, prices: PricesCfg) -> str | None:
    """The price-table key for `model`: itself, or the base of a dated
    snapshot id (`gpt-6.1-sol-2026-11-01` -> `gpt-6.1-sol`) that the official
    API reports for an alias (review F1). None when neither is priced."""
    if model in prices.models:
        return model
    m = _SNAPSHOT_SUFFIX.search(model)
    if m is None:
        return None
    try:
        date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None
    base = model[: m.start()]
    return base if base in prices.models else None


def _rates(model: str, prices: PricesCfg) -> ModelPriceCfg:
    table = prices.models
    if not table:
        raise ValueError("empty price table")
    key = priced_model(model, prices)
    if key is not None:
        return table[key]
    rows = list(table.values())
    log.warning("budget_unknown_model_priced_at_max", model=model)
    return ModelPriceCfg(
        input=max(r.input for r in rows),
        output=max(r.output for r in rows),
        cache_read=max(r.cache_read for r in rows),
        cache_write=max(r.cache_write for r in rows),
    )


def llm_cost_usd(model: str, usage: Usage, prices: PricesCfg) -> float:
    """Actual cost. `Usage` counts are inclusive totals: input includes cache
    reads and writes, output includes reasoning."""
    r = _rates(model, prices)
    written = usage.cache_creation_input_tokens
    cached = usage.cache_read_input_tokens
    uncached = max(usage.input_tokens - written - cached, 0)
    return (
        uncached * r.input
        + written * r.cache_write
        + cached * r.cache_read
        + usage.output_tokens * r.output
    ) / 1e6


def llm_worst_case_usd(
    model: str, est_input_tokens: int, max_tokens: int, prices: PricesCfg
) -> float:
    """Reservation estimate: every input token at the dearer of the input and
    cache-write rates, plus the stage's output ceiling."""
    r = _rates(model, prices)
    return (est_input_tokens * max(r.input, r.cache_write) + max_tokens * r.output) / 1e6


def estimate_input_tokens(request: LLMRequest) -> int:
    """Conservative: two UTF-8 bytes per token."""
    payload = {
        "system": request.system,
        "messages": request.messages,
        "tools": request.tools,
        "schema": request.output_schema,
    }
    return math.ceil(len(json.dumps(payload, default=str).encode()) / 2)


def x_reads_usd(n_reads: int, prices: PricesCfg) -> float:
    return n_reads * prices.x_post_read_usd


# ------------------------------------------------------------------- ledger
BUDGET_DOMAIN = "budget"
NAMESPACE_RE = re.compile(r"^(live|team|sim-[A-Za-z0-9._-]+)$")
_ROW_COLUMNS = [
    "event",
    "reservation_id",
    "kind",
    "namespace",
    "session",
    "stage",
    "usd",
    "funding",
    "evaluation",
    "reason",
    "detail",
    "ts",
    "spend_month",
]


class LedgerCorruptError(RuntimeError):
    """A budget partition cannot be read; the ledger fails closed."""


@dataclass(frozen=True)
class Reservation:
    id: str
    kind: Literal["llm", "x"]
    namespace: str
    session: date
    stage: str
    usd: float


def _amounts(frame: pd.DataFrame) -> pd.DataFrame:
    """One row per reservation: its reserve row with `usd` replaced by the
    settle amount when one exists (kept and unsettled count as reserved)."""
    if frame.empty:
        return frame
    reserves = frame[frame["event"] == "reserve"].set_index("reservation_id")
    settles = frame[frame["event"] == "settle"].groupby("reservation_id")["usd"].last()
    out = reserves.copy()
    hit = out.index.isin(settles.index)
    out.loc[hit, "usd"] = settles.reindex(out.index[hit]).to_numpy()
    return out.reset_index()


class BudgetLedger:
    """Session-keyed budget partitions are the only source of truth. Every
    write recomputes totals under an asyncio lock plus an fcntl file lock, so
    the daemon and CLI runs on one root cannot overspend together."""

    def __init__(self, root: Path, cfg: BudgetCfg, *, clock: Callable[[], datetime]) -> None:
        self.root = Path(root)
        self.cfg = cfg
        self._clock = clock
        self._cache = ParquetCache(root=self.root)
        self._lock = asyncio.Lock()

    # ---------------------------------------------------------------- reads
    def _read(self, partition_key: str) -> pd.DataFrame:
        path = self._cache.path_for(BUDGET_DOMAIN, partition_key)
        if not path.exists():
            return pd.DataFrame(columns=_ROW_COLUMNS)
        try:
            return pq.read_table(path).to_pandas()
        except (pa.ArrowInvalid, OSError) as e:
            raise LedgerCorruptError(str(path)) from e

    def _all(self) -> pd.DataFrame:
        frames = [self._read(k) for k in self._cache.list_partitions(BUDGET_DOMAIN)]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return pd.DataFrame(columns=_ROW_COLUMNS)
        return pd.concat(frames, ignore_index=True)

    def session_spent(
        self, session: date, kind: Literal["llm", "x"], namespace: str = "live"
    ) -> float:
        rows = _amounts(self._read(f"{namespace}__{session.isoformat()}"))
        if rows.empty:
            return 0.0
        return float(rows.loc[rows["kind"] == kind, "usd"].sum())

    def month_spent(self, year: int, month: int) -> float:
        """Cap-funded spend by the ET month the money was spent in."""
        rows = _amounts(self._all())
        if rows.empty:
            return 0.0
        key = f"{year:04d}-{month:02d}"
        mask = (rows["funding"] == "cap") & (rows["spend_month"] == key)
        return float(rows.loc[mask, "usd"].sum())

    def grant_remaining(self) -> float:
        rows = _amounts(self._all())
        used = 0.0 if rows.empty else float(rows.loc[rows["funding"] == "grant", "usd"].sum())
        return max(0.0, self.cfg.evaluation.initial_grant_usd - used)

    # --------------------------------------------------------------- writes
    def _append(self, partition_key: str, row: dict[str, Any]) -> None:
        path = self._cache.path_for(BUDGET_DOMAIN, partition_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        new = pd.DataFrame([row], columns=_ROW_COLUMNS)
        old = self._read(partition_key)
        frame = new if old.empty else pd.concat([old, new], ignore_index=True)
        tmp = path.with_name(path.name + ".tmp")
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), tmp)
        os.replace(tmp, path)

    def _locked(self, fn: Callable[[], Any]) -> Any:
        lock_path = self.root / BUDGET_DOMAIN / ".lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            try:
                return fn()
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    def _now(self) -> datetime:
        return self._clock().astimezone(UTC)

    def _refuse(self, reason: str, *, kind: str, stage: str, usd: float, session: date) -> None:
        log.warning(
            "budget_reservation_refused",
            reason=reason,
            kind=kind,
            stage=stage,
            usd=usd,
            session=session.isoformat(),
        )

    async def reserve(
        self,
        *,
        kind: Literal["llm", "x"],
        namespace: str,
        session: date,
        stage: str,
        usd: float,
        evaluation: bool = False,
    ) -> Reservation | None:
        if not math.isfinite(usd) or usd <= 0:
            raise ValueError(f"reservation usd must be finite and > 0, got {usd!r}")
        if kind not in ("llm", "x"):
            raise ValueError(f"unknown budget kind {kind!r}")
        if not is_trading_day(session):
            self._refuse("non_trading_session", kind=kind, stage=stage, usd=usd, session=session)
            return None
        if not NAMESPACE_RE.match(namespace):
            raise ValueError(f"invalid budget namespace {namespace!r}")
        if evaluation and not namespace.startswith("sim-"):
            raise ValueError(f"evaluation spend cannot use the {namespace} namespace")
        evaluation = namespace.startswith("sim-")

        def locked() -> Reservation | None:
            if evaluation:
                funding = "grant" if self.grant_remaining() >= usd else "cap"
            else:
                cap = (
                    self.cfg.llm_usd_per_trading_session
                    if kind == "llm"
                    else self.cfg.x_usd_per_trading_session
                )
                if self.session_spent(session, kind, namespace) + usd > cap:
                    self._refuse("session_cap", kind=kind, stage=stage, usd=usd, session=session)
                    return None
                funding = "cap"
            now = self._now()
            spend_month = now.astimezone(NY).strftime("%Y-%m")
            if funding == "cap":
                year, month = (int(x) for x in spend_month.split("-"))
                if self.month_spent(year, month) + usd > self.cfg.monthly_usd:
                    self._refuse("monthly_cap", kind=kind, stage=stage, usd=usd, session=session)
                    return None
            res = Reservation(
                id=uuid4().hex,
                kind=kind,
                namespace=namespace,
                session=session,
                stage=stage,
                usd=float(usd),
            )
            self._append(
                f"{namespace}__{session.isoformat()}",
                {
                    "event": "reserve",
                    "reservation_id": res.id,
                    "kind": kind,
                    "namespace": namespace,
                    "session": session.isoformat(),
                    "stage": stage,
                    "usd": float(usd),
                    "funding": funding,
                    "evaluation": evaluation,
                    "reason": "",
                    "detail": "{}",
                    "ts": now.isoformat(),
                    "spend_month": spend_month,
                },
            )
            return res

        async with self._lock:
            return await asyncio.to_thread(self._locked, locked)

    async def _close(
        self, res: Reservation, *, event: str, usd: float, reason: str, detail: dict[str, Any]
    ) -> None:
        key = f"{res.namespace}__{res.session.isoformat()}"

        def locked() -> None:
            frame = self._read(key)
            mine = frame[frame["reservation_id"] == res.id]
            reserve = mine[mine["event"] == "reserve"]
            if reserve.empty:
                raise ValueError(f"reservation {res.id} not found in {key}")
            if (mine["event"] != "reserve").any():
                raise ValueError(f"reservation {res.id} already settled")
            first = reserve.iloc[0]
            self._append(
                key,
                {
                    "event": event,
                    "reservation_id": res.id,
                    "kind": res.kind,
                    "namespace": res.namespace,
                    "session": res.session.isoformat(),
                    "stage": res.stage,
                    "usd": float(usd),
                    "funding": first["funding"],
                    "evaluation": bool(first["evaluation"]),
                    "reason": reason,
                    "detail": json.dumps(detail, default=str, sort_keys=True),
                    "ts": self._now().isoformat(),
                    "spend_month": first["spend_month"],
                },
            )

        async with self._lock:
            await asyncio.to_thread(self._locked, locked)

    async def settle(self, res: Reservation, *, actual_usd: float, detail: dict[str, Any]) -> None:
        if not math.isfinite(actual_usd) or actual_usd < 0:
            raise ValueError(f"actual_usd must be finite and >= 0, got {actual_usd!r}")
        detail = dict(detail)
        if actual_usd > res.usd:
            # The relay ignores max_output_tokens, so this happens now and then;
            # the actual cost is booked in full.
            detail["over_reservation_usd"] = actual_usd - res.usd
            log.warning(
                "budget_settle_above_reservation",
                stage=res.stage,
                model=detail.get("model"),
                reserved_usd=res.usd,
                actual_usd=actual_usd,
            )
        await self._close(res, event="settle", usd=actual_usd, reason="", detail=detail)

    async def keep_reserved(self, res: Reservation, *, reason: str) -> None:
        await self._close(res, event="keep", usd=res.usd, reason=reason, detail={})


# ---------------------------------------------------------- charged calls
def settle_cost_usd(
    request_model: str, resp: LLMResponse, prices: PricesCfg, *, reserved_usd: float
) -> float:
    """The one settle rule every LLM path uses: the dearer of the requested and
    the served model's cost; the reservation when usage is missing. A served
    model missing from the price table (after mapping a dated snapshot id to
    its base, `priced_model`) is priced at the table's maximum rates
    (`_rates`) and never books less than the reservation (review I4: the
    relay ignores max_output_tokens, so the reservation is no upper bound)."""
    if not resp.usage.reported:
        return reserved_usd
    cost = max(
        llm_cost_usd(request_model, resp.usage, prices),
        llm_cost_usd(resp.model, resp.usage, prices),
    )
    if priced_model(resp.model, prices) is None:
        return max(reserved_usd, cost)
    return cost


async def charged_create(
    client: LLMClient,
    ledger: BudgetLedger,
    request: LLMRequest,
    *,
    namespace: str,
    session: date,
    prices: PricesCfg,
) -> LLMResponse | None:
    """Reserve, send, settle. `None` means the reservation was refused and
    nothing was sent. A call that does not complete (error, timeout or
    cancellation after it was sent) keeps its reservation as spend."""
    usd = llm_worst_case_usd(
        request.model, estimate_input_tokens(request), request.max_tokens, prices
    )
    res = await ledger.reserve(
        kind="llm", namespace=namespace, session=session, stage=request.stage, usd=usd
    )
    if res is None:
        return None
    resp: LLMResponse | None = None
    try:
        resp = await client.create(request)
    finally:
        if resp is None:
            await asyncio.shield(ledger.keep_reserved(res, reason="call_not_completed"))
    await ledger.settle(
        res,
        actual_usd=settle_cost_usd(request.model, resp, prices, reserved_usd=res.usd),
        detail={
            "model": resp.model,
            "request_id": resp.request_id,
            "stop_reason": resp.stop_reason,
            "usage": asdict(resp.usage),
        },
    )
    return resp
