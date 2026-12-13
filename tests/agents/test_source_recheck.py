"""Phase 4 Task 22: recheck planned entries before 07:58 ET, fail closed."""

from __future__ import annotations

from datetime import UTC, date, datetime
from typing import Any

from squeeze_hunter.agents.source import agent_run_start
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.trading_calendar import NY
from tests.agents.llm_script import StageRouter, final, stopped
from tests.agents.source_world import ctx_for, src
from tests.fakes.fake_social import make_post

PLAN_S, TRADE_S = date(2026, 12, 11), date(2026, 12, 14)  # Friday plan, Monday trade
NOW = datetime(2026, 12, 14, 12, 45, tzinfo=UTC)  # 07:45 ET


def row(ticker: str, weight: float) -> dict[str, Any]:
    return {
        "ticker": ticker,
        "score": 0.7,
        "conviction": 0.7,
        "setup_type": "CAR",
        "target_weight": weight,
        "run_id": "r0",
        "report_id": f"2026-12-11_{ticker}_r0",
        "invalidation_price": 11.0,
        "horizon_sessions": 10,
        "limit_price": None,
        "decision_close": 12.5,
        "rationale": "r",
    }


def ok_slot(session: date, rows: list[dict[str, Any]]) -> PlanSlot:
    return PlanSlot(source="agent", session=session, status="ok", score_threshold=0.6, rows=rows)


def keep(t: str) -> dict[str, Any]:
    return {"ticker": t, "decision": "keep", "new_weight": None, "reason": "fine"}


def shrink(t: str, w: float) -> dict[str, Any]:
    return {"ticker": t, "decision": "shrink", "new_weight": w, "reason": "news"}


async def test_recheck_failure_cancels_the_entry(cache, ledger, records, agent_settings) -> None:
    slot = ok_slot(PLAN_S, rows=[row("ABCD", 0.04), row("WXYZ", 0.04)])
    client = StageRouter({"recheck": [final(keep("ABCD")), stopped("refusal")]})
    out = await src(client, ledger, records).recheck_plan(
        slot,
        NOW,
        ctx_for(cache, agent_settings, as_of=NOW),
        ref_prices={"ABCD": 12.6, "WXYZ": None},
    )
    assert [(r["ticker"], r["recheck"]) for r in out.rows] == [("ABCD", "keep")]
    rechecks = records.read("agent_rechecks", TRADE_S)
    assert set(rechecks["plan_session"]) == {PLAN_S.isoformat()}
    assert set(rechecks["run_id"]) == {"r0"}
    assert ledger.session_spent(TRADE_S, "llm") > 0
    assert ledger.session_spent(PLAN_S, "llm") == 0
    assert out.session == PLAN_S


async def test_recheck_gap_beyond_limit_cancels_even_on_keep(
    cache, ledger, records, agent_settings
) -> None:
    slot = ok_slot(PLAN_S, rows=[row("ABCD", 0.04)])
    client = StageRouter({"recheck": [final(keep("ABCD"))]})
    out = await src(client, ledger, records).recheck_plan(
        slot, NOW, ctx_for(cache, agent_settings, as_of=NOW), ref_prices={"ABCD": 15.0}
    )
    assert out.rows == []


async def test_recheck_not_finished_by_0758_cancels_remaining_rows(
    cache, ledger, records, agent_settings
) -> None:
    slot = ok_slot(PLAN_S, rows=[row("ABCD", 0.04), row("WXYZ", 0.04)])
    client = StageRouter({"recheck": [final(keep("ABCD")), final(keep("WXYZ"))]}, delay=5.0)
    now = datetime(2026, 12, 14, 12, 57, 59, 900000, tzinfo=UTC)  # 07:57:59.9 ET
    out = await src(client, ledger, records).recheck_plan(
        slot, now, ctx_for(cache, agent_settings, as_of=now), ref_prices={}
    )
    assert out.rows == []
    rechecks = records.read("agent_rechecks", TRADE_S).set_index("ticker")["status"].to_dict()
    assert rechecks == {"ABCD": "deadline", "WXYZ": "deadline"}
    assert ledger.session_spent(TRADE_S, "llm") > 0  # the cancelled call stays booked


async def test_recheck_after_the_deadline_cancels_everything_without_calls(
    cache, ledger, records, agent_settings
) -> None:
    client = StageRouter({})
    now = datetime(2026, 12, 14, 13, 0, tzinfo=UTC)  # 08:00 ET
    out = await src(client, ledger, records).recheck_plan(
        ok_slot(PLAN_S, rows=[row("ABCD", 0.04)]),
        now,
        ctx_for(cache, agent_settings, as_of=now),
        ref_prices={},
    )
    assert out.rows == []
    assert client.requests == []
    assert records.read("agent_rechecks", TRADE_S).iloc[0]["status"] == "deadline"


async def test_recheck_shrink_lowers_weight_and_cannot_raise_it(
    cache, ledger, records, agent_settings
) -> None:
    slot = ok_slot(PLAN_S, rows=[row("ABCD", 0.04), row("EFGH", 0.04)])
    client = StageRouter({"recheck": [final(shrink("ABCD", 0.02)), final(shrink("EFGH", 0.08))]})
    out = await src(client, ledger, records).recheck_plan(
        slot, NOW, ctx_for(cache, agent_settings, as_of=NOW), ref_prices={}
    )
    assert [(r["ticker"], r["target_weight"], r["recheck"]) for r in out.rows] == [
        ("ABCD", 0.02, "shrink"),
        ("EFGH", 0.04, "keep"),
    ]


async def test_non_ok_slot_is_returned_unchanged_without_calls(
    cache, ledger, records, agent_settings
) -> None:
    client = StageRouter({})
    slot = PlanSlot(source="agent", session=PLAN_S, status="deadline", score_threshold=0.6, rows=[])
    out = await src(client, ledger, records).recheck_plan(
        slot, NOW, ctx_for(cache, agent_settings, as_of=NOW), ref_prices={}
    )
    assert out is slot
    assert client.requests == []
    empty = ok_slot(PLAN_S, rows=[])
    assert (
        await src(client, ledger, records).recheck_plan(
            empty, NOW, ctx_for(cache, agent_settings, as_of=NOW), ref_prices={}
        )
        is empty
    )


async def test_overnight_posts_after_the_agent_run_reach_the_recheck(
    cache, ledger, records, agent_settings
) -> None:
    assert agent_run_start(PLAN_S) == datetime(2026, 12, 11, 18, 0, tzinfo=NY)
    SocialArchive(cache).append(
        PLAN_S,
        [
            make_post(
                post_id="before",
                text="$ABCD old",
                created_at=datetime(2026, 12, 11, 22, 0, tzinfo=UTC),
                fetched_at=datetime(2026, 12, 11, 22, 30, tzinfo=UTC),
            ),
            make_post(
                post_id="after",
                text="$ABCD halted",
                created_at=datetime(2026, 12, 12, 1, 0, tzinfo=UTC),
                fetched_at=datetime(2026, 12, 12, 2, 0, tzinfo=UTC),
            ),
        ],
    )
    client = StageRouter({"recheck": [final(keep("ABCD"))]})
    await src(client, ledger, records).recheck_plan(
        ok_slot(PLAN_S, rows=[row("ABCD", 0.04)]),
        NOW,
        ctx_for(cache, agent_settings, as_of=NOW),
        ref_prices={},
    )
    content = client.requests[0].messages[0]["content"]
    assert '"after"' in content
    assert '"before"' not in content
