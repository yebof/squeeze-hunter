"""Phase 4 Task 16: portfolio decision with hard-cap headroom and trade history."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from typing import Any

import pandas as pd
import pytest

from squeeze_hunter.agents.portfolio import build_portfolio_request, decide_portfolio, headroom
from squeeze_hunter.agents.schemas import ResearchReport
from squeeze_hunter.config import Settings
from squeeze_hunter.execution.exit_log import ExitLog, exit_row
from squeeze_hunter.llm.client import LLMRequest
from tests.agents.llm_script import StageRouter, final

S = date(2026, 12, 11)


def closed_trade_row(i: int, *, source: str) -> dict[str, Any]:
    meta = {
        "entry_price": 10.0,
        "entry_commission_per_share": 0.0,
        "current_score": 1.0,
        "setup_type": "CAR",
        "source": source,
        "run_id": f"r{i}",
    }
    return exit_row(
        meta,
        ts=datetime(2026, 11, 2, 15, tzinfo=UTC) + timedelta(days=i % 28, minutes=i),
        ticker=f"T{i:02d}",
        qty=10,
        price=11.0,
        reason="agent_exit",
        partial=False,
    )


def _report() -> ResearchReport:
    return ResearchReport.model_validate(
        {
            "ticker": "GME",
            "no_trade": False,
            "setup_type": "CAR",
            "conviction": 0.7,
            "thesis": "t",
            "bull_points": [],
            "bear_points": [],
            "catalysts": [],
            "invalidation_price": 9.0,
            "horizon_sessions": 10,
            "evidence": [],
            "report_id": "2026-12-11_GME_r1",
            "session": S,
        }
    )


def _data(rq: LLMRequest) -> dict[str, Any]:
    return json.loads(rq.messages[0]["content"].removeprefix("<data>\n").removesuffix("\n</data>"))


def test_headroom_reports_hard_cap_room(agent_settings: Settings) -> None:
    book = {
        "GME": {"qty": 100, "entry_price": 20.0, "source": "agent"},
        "AMC": {"qty": 500, "entry_price": 4.0, "source": "factor", "last_mark": 5.0},
    }
    h = headroom(book, 100_000.0, agent_settings)
    assert h["open_positions"] == 2
    assert h["max_positions"] == 6
    assert h["open_slots"] == 4
    assert h["max_new_per_day"] == 3
    assert h["max_gross_exposure"] == 0.90
    assert h["agent_max_position_weight"] == 0.04
    assert h["gross_exposure_pct"] == pytest.approx((2000 + 2500) / 100_000)
    marked = headroom(book, 100_000.0, agent_settings, marks={"GME": 30.0})
    assert marked["gross_exposure_pct"] == pytest.approx((3000 + 2500) / 100_000)


def test_portfolio_request_uses_sol_high_effort_and_the_32000_ceiling(
    agent_settings: Settings,
) -> None:
    rq = build_portfolio_request(
        reports=[_report()],
        reviews=[],
        book={},
        equity_usd=1e5,
        kill_active=False,
        closed_trades=pd.DataFrame(),
        session=S,
        settings=agent_settings,
    )
    assert (rq.stage, rq.model, rq.effort, rq.max_tokens, rq.tools) == (
        "portfolio",
        "gpt-6.1-sol",
        "high",
        32000,
        [],
    )


async def test_portfolio_input_has_reports_reviews_and_last_twenty_agent_trades(
    cache, ledger, records, agent_settings
) -> None:
    elog = ExitLog(cache, "live")
    for i in range(25):
        elog.record(closed_trade_row(i, source="agent"))
    elog.record(closed_trade_row(99, source="factor"))
    closed = elog.read_closed(agent_settings.agents.portfolio.closed_trades, source="agent")
    rep = _report()
    client = StageRouter({"portfolio": [final({"entries": [], "position_actions": []})]})
    book = {
        "AMC": {
            "qty": 5,
            "entry_price": 4.0,
            "source": "factor",
            "setup_type": "GME",
            "current_score": 0.9,
            "secret": "x",
        }
    }
    res = await decide_portfolio(
        client,
        ledger,
        records,
        reports=[rep],
        reviews=[],
        book=book,
        equity_usd=1e5,
        kill_active=True,
        closed_trades=closed,
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
    )
    data = _data(client.requests[0])
    assert res.status == "ok"
    assert res.plan is not None
    assert len(data["closed_trades"]) == 20
    assert {t["source"] for t in data["closed_trades"]} == {"agent"}
    assert data["reports"][0]["report_id"] == rep.report_id
    assert data["kill_active"] is True
    assert data["book"] == [
        {
            "ticker": "AMC",
            "source": "factor",
            "qty": 5,
            "entry_price": 4.0,
            "setup_type": "GME",
            "current_score": 0.9,
        }
    ]
    assert data["headroom"]["open_slots"] == 5


async def test_invalid_plan_json_is_invalid_output(cache, ledger, records, agent_settings) -> None:
    bad = {
        "entries": [
            {
                "ticker": "GME",
                "report_id": "x",
                "setup_type": "CAR",
                "conviction": 0.7,
                "target_weight": "big",
                "limit_price": None,
                "invalidation_price": 9.0,
                "horizon_sessions": 5,
                "rationale": "r",
            }
        ],
        "position_actions": [],
    }
    res = await decide_portfolio(
        StageRouter({"portfolio": [final(bad)]}),
        ledger,
        records,
        reports=[_report()],
        reviews=[],
        book={},
        equity_usd=1e5,
        kill_active=False,
        closed_trades=pd.DataFrame(),
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
    )
    assert (res.status, res.plan) == ("invalid_output", None)
