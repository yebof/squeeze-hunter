"""Tests that verify the CLI wires all critical scheduler callbacks.

R10 wiring regression: paper/live commands only wired intraday_loop;
nightly_scan, premarket_verify, and eod_close had no callbacks.
"""

from __future__ import annotations

import asyncio
import sys
from datetime import UTC, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from squeeze_hunter.agents.source import AgentSource
from squeeze_hunter.agents.stack import AgentStackConfigError, build_live_agent_stack
from squeeze_hunter.budget.watch import WatchedBudgetLedger
from squeeze_hunter.cli import _build_runtime_callbacks
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.monitor.metrics import MetricsRegistry
from squeeze_hunter.runtime import RuntimeContext
from tests.fakes.fake_source import NOW, ScriptedSource, agent_runtime, agent_settings


def _seed(cache: ParquetCache) -> None:
    from datetime import datetime

    base = datetime(2026, 5, 14, tzinfo=UTC)
    rows = [
        {
            "ticker": "GME",
            "ts": base + timedelta(days=i),
            "open": 18.0,
            "high": 18.5,
            "low": 17.5,
            "close": 18.0,
            "volume": 1_000_000,
        }
        for i in range(30)
    ]
    cache.write_partition("bars", "GME", pd.DataFrame(rows))
    cache.write_partition(
        "short_interest",
        "all",
        pd.DataFrame(
            columns=[
                "ticker",
                "settlement_date",
                "si_shares",
                "si_pct_float",
                "avg_daily_volume_20d",
            ]
        ),
    )
    cache.write_partition(
        "earnings",
        "all",
        pd.DataFrame(columns=["ticker", "report_at", "actual_eps", "estimate_eps"]),
    )


def test_runtime_callbacks_wires_critical_jobs(tmp_path: Path) -> None:
    """_build_runtime_callbacks must provide callables for the four Phase 3 jobs."""
    cache = ParquetCache(root=tmp_path)
    _seed(cache)
    rc = RuntimeContext(
        cache=cache,
        settings=Settings(),
        tickers=["GME"],
        mode="sim",
    )
    cbs = _build_runtime_callbacks(rc)

    # Phase 3: critical callbacks must be present and callable
    assert "intraday_loop" in cbs
    assert callable(cbs["intraday_loop"])

    assert "nightly_scan" in cbs
    assert callable(cbs["nightly_scan"])

    assert "eod_close" in cbs
    assert callable(cbs["eod_close"])

    assert "premarket_verify" in cbs
    assert callable(cbs["premarket_verify"])

    # Phase 4 follow-ups: explicitly None with comments in source
    assert cbs.get("ingest_eod") is not None  # P6: the EOD ingest is wired
    assert cbs.get("premarket_data") is None
    assert cbs.get("moc_decision") is None

    # P3 wires social_ingest; P5 wires the agent jobs.
    assert callable(cbs["social_ingest"])
    assert cbs["social_premarket"] is None
    assert cbs["agent_run"] is None
    assert cbs["agent_recheck"] is None


async def test_social_ingest_callback_awaits_social_ingest_safe() -> None:
    rc = MagicMock()
    rc.social_ingest_safe = AsyncMock(return_value=True)
    pending: set[asyncio.Task[Any]] = set()
    await _build_runtime_callbacks(rc, pending)["social_ingest"]()
    await asyncio.gather(*list(pending))
    rc.social_ingest_safe.assert_awaited_once()


def test_runtime_callbacks_covers_all_scheduler_job_ids(tmp_path: Path) -> None:
    """_build_runtime_callbacks must return a key for every job the scheduler knows about."""
    from squeeze_hunter.scheduler import list_job_specs

    cache = ParquetCache(root=tmp_path)
    _seed(cache)
    rc = RuntimeContext(
        cache=cache,
        settings=Settings(),
        tickers=["GME"],
        mode="sim",
    )
    cbs = _build_runtime_callbacks(rc)
    job_ids = {spec["id"] for spec in list_job_specs()}
    # Every known scheduler job must have an explicit entry (even if the value is None)
    assert job_ids.issubset(set(cbs.keys()))


GATED = ("social_premarket", "agent_run", "agent_recheck")


def test_agent_jobs_are_unwired_when_agents_are_disabled(tmp_path):
    rc = RuntimeContext(
        cache=ParquetCache(root=tmp_path), settings=Settings(), tickers=["GME"], mode="sim"
    )
    cbs = _build_runtime_callbacks(rc)
    assert all(job in cbs and cbs[job] is None for job in GATED)
    assert callable(cbs["social_ingest"])


def test_agent_jobs_are_wired_when_agents_are_enabled(tmp_path):
    cbs = _build_runtime_callbacks(agent_runtime(tmp_path, ScriptedSource(), mode="sim"))
    assert all(callable(cbs[job]) for job in (*GATED, "social_ingest"))


def test_build_live_agent_stack_without_social_credentials(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    # never contacted: building sends nothing
    monkeypatch.setenv("OPENAI_BASE_URL", "https://relay.invalid/v1")
    s = agent_settings()
    ledger = WatchedBudgetLedger(tmp_path, s.budget, clock=lambda: NOW)
    stack = build_live_agent_stack(
        ParquetCache(root=tmp_path),
        s,
        ledger=ledger,
        social=(None, None),
        metrics=MetricsRegistry(),
    )
    assert isinstance(stack.source, AgentSource)
    assert stack.ledger is ledger
    assert stack.recheck == stack.source.recheck_plan
    assert stack.aclose is not None


def test_build_live_agent_stack_without_openai_key_fails_at_startup(tmp_path, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    s = agent_settings()
    ledger = WatchedBudgetLedger(tmp_path, s.budget, clock=lambda: NOW)
    with pytest.raises(AgentStackConfigError, match="OPENAI_API_KEY"):
        build_live_agent_stack(
            ParquetCache(root=tmp_path), s, ledger=ledger, social=(None, None), metrics=None
        )


def test_build_live_agent_stack_without_the_openai_extra_fails_at_startup(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setitem(sys.modules, "openai", None)  # `import openai` raises ImportError
    s = agent_settings()
    ledger = WatchedBudgetLedger(tmp_path, s.budget, clock=lambda: NOW)
    with pytest.raises(AgentStackConfigError, match="uv sync --extra agents"):
        build_live_agent_stack(
            ParquetCache(root=tmp_path), s, ledger=ledger, social=(None, None), metrics=None
        )


async def test_setup_keeps_an_injected_agent_stack_and_shares_its_ledger(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(), mode="sim")
    stack = rc.agent_stack
    assert stack is not None
    rc.budget_ledger = None
    await rc.setup()
    assert rc.agent_stack is stack
    assert rc._budget() is stack.ledger
    assert stack.ledger.metrics is rc.metrics_registry


async def test_shutdown_closes_the_agent_llm_client(tmp_path):
    rc = agent_runtime(tmp_path, ScriptedSource(), mode="sim")
    closed: list[bool] = []

    async def aclose() -> None:
        closed.append(True)

    assert rc.agent_stack is not None
    rc.agent_stack.aclose = aclose
    await rc.shutdown()
    assert closed == [True]
