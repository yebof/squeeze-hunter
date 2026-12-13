"""Phase 4 Task 18: fail-closed recheck rules and the fill-time check."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime
from typing import Any

import pytest

from squeeze_hunter.agents.recheck import (
    apply_recheck_rules,
    build_recheck_request,
    fill_time_check,
    overnight_posts_for,
    recheck_entry,
)
from squeeze_hunter.agents.schemas import RecheckResult
from squeeze_hunter.config import RecheckCfg, Settings
from squeeze_hunter.social.archive import SocialArchive
from tests.agents.llm_script import StageRouter, final, stopped
from tests.fakes.fake_social import make_post

S = date(2026, 12, 11)
T = date(2026, 12, 14)
ROW: dict[str, Any] = {
    "ticker": "GME",
    "target_weight": 0.04,
    "invalidation_price": 9.5,
    "source": "agent",
    "decision_close": 10.0,
}


@pytest.mark.parametrize(
    ("ref", "close", "reason"),
    [
        (9.5, 10.0, "invalidation_breached"),
        (11.6, 10.0, "gap_up_exceeded"),
        (11.5, 10.0, None),
        (float("nan"), 10.0, "no_reference_price"),
        (0.0, 10.0, "no_reference_price"),
        (10.0, 0.0, "no_decision_close"),
        (10.0, float("inf"), "no_decision_close"),
    ],
)
def test_fill_time_check(ref: float, close: float, reason: str | None) -> None:
    assert fill_time_check(ROW, ref, close, 0.15) == reason


def test_fill_time_check_without_invalidation_only_checks_the_gap() -> None:
    assert fill_time_check({"ticker": "GME"}, 1.0, 10.0, 0.15) is None


@pytest.mark.parametrize(
    ("result", "expected"),
    [
        (None, None),
        (RecheckResult(ticker="GME", decision="cancel", new_weight=None, reason="r"), None),
        (
            RecheckResult(ticker="GME", decision="shrink", new_weight=0.02, reason="r"),
            (0.02, "shrink"),
        ),
        (
            RecheckResult(ticker="GME", decision="shrink", new_weight=0.06, reason="r"),
            (0.04, "keep"),
        ),
        (RecheckResult(ticker="GME", decision="shrink", new_weight=0.0, reason="r"), None),
        (RecheckResult(ticker="GME", decision="shrink", new_weight=None, reason="r"), None),
        (
            RecheckResult.model_construct(
                ticker="GME", decision="shrink", new_weight=float("nan"), reason="r"
            ),
            None,
        ),
        (RecheckResult(ticker="GME", decision="keep", new_weight=None, reason="r"), (0.04, "keep")),
        (RecheckResult(ticker="AMC", decision="keep", new_weight=None, reason="r"), None),
    ],
)
def test_recheck_rules_only_lower_or_cancel(
    result: RecheckResult | None, expected: tuple[float, str] | None
) -> None:
    out = apply_recheck_rules(ROW, result, ref_price=None, decision_close=10.0, cfg=RecheckCfg())
    assert (None if out is None else (out["target_weight"], out["recheck"])) == expected
    assert "recheck" not in ROW
    assert ROW["target_weight"] == 0.04


def test_recheck_rules_apply_gap_rule_when_quote_known() -> None:
    keep = RecheckResult(ticker="GME", decision="keep", new_weight=None, reason="r")
    assert (
        apply_recheck_rules(ROW, keep, ref_price=12.0, decision_close=10.0, cfg=RecheckCfg())
        is None
    )
    assert (
        apply_recheck_rules(ROW, keep, ref_price=10.5, decision_close=10.0, cfg=RecheckCfg())
        is not None
    )


def test_recheck_request_uses_sol_medium_effort_and_the_8000_ceiling(
    agent_settings: Settings,
) -> None:
    rq = build_recheck_request(
        row=ROW, report=None, overnight_posts=[make_post()], ref_price=10.1, settings=agent_settings
    )
    assert (rq.stage, rq.model, rq.effort, rq.max_tokens, rq.tools) == (
        "recheck",
        "gpt-6.1-sol",
        "medium",
        8000,
        [],
    )
    data = json.loads(rq.messages[0]["content"].removeprefix("<data>\n").removesuffix("\n</data>"))
    assert set(data["overnight_posts"][0]) == {"post_id", "created_at", "score", "excerpt"}
    assert data["ref_price"] == 10.1


async def _recheck(client, ledger, records, settings):
    return await recheck_entry(
        client,
        ledger,
        records,
        row=ROW,
        report=None,
        overnight_posts=[],
        ref_price=10.1,
        plan_session=S,
        trade_session=T,
        run_id="r1",
        namespace="live",
        settings=settings,
    )


async def test_recheck_failure_returns_none_and_is_recorded(
    cache, ledger, records, agent_settings
) -> None:
    assert (
        await _recheck(
            StageRouter({"recheck": [stopped("refusal")]}), ledger, records, agent_settings
        )
        is None
    )
    row = records.read("agent_rechecks", T).iloc[0]
    assert row["status"] == "refused"
    assert row["plan_session"] == S.isoformat()
    assert row["trade_session"] == T.isoformat()
    assert ledger.session_spent(T, "llm") > 0
    assert ledger.session_spent(S, "llm") == 0


async def test_recheck_ok_and_ticker_mismatch(cache, ledger, records, agent_settings) -> None:
    ok = {"ticker": "GME", "decision": "shrink", "new_weight": 0.02, "reason": "news"}
    res = await _recheck(StageRouter({"recheck": [final(ok)]}), ledger, records, agent_settings)
    assert res == RecheckResult(**ok)
    assert records.read("agent_rechecks", T).iloc[0]["decision"] == "shrink"
    other = {**ok, "ticker": "AMC"}
    assert (
        await _recheck(StageRouter({"recheck": [final(other)]}), ledger, records, agent_settings)
        is None
    )


async def test_overnight_posts_only_after_the_decision_cutoff(cache) -> None:
    archive = SocialArchive(cache)
    after = datetime(2026, 12, 11, 23, 0, tzinfo=UTC)
    archive.append(
        S,
        [
            make_post(
                post_id="early",
                created_at=datetime(2026, 12, 11, 22, 0, tzinfo=UTC),
                fetched_at=datetime(2026, 12, 11, 22, 30, tzinfo=UTC),
            ),
            make_post(
                post_id="late",
                created_at=datetime(2026, 12, 12, 1, 0, tzinfo=UTC),
                fetched_at=datetime(2026, 12, 12, 2, 0, tzinfo=UTC),
                fetched_by="r0",
                score=5,
            ),
            make_post(
                post_id="best",
                created_at=datetime(2026, 12, 12, 2, 0, tzinfo=UTC),
                fetched_at=datetime(2026, 12, 12, 3, 0, tzinfo=UTC),
                score=50,
            ),
            make_post(
                post_id="other",
                title="AMC",
                text="$AMCX only",
                created_at=datetime(2026, 12, 12, 2, 0, tzinfo=UTC),
                fetched_at=datetime(2026, 12, 12, 3, 0, tzinfo=UTC),
            ),
        ],
    )
    posts = overnight_posts_for(
        archive,
        "GME",
        plan_session=S,
        trade_session=T,
        after=after,
        now=datetime(2026, 12, 14, 12, 0, tzinfo=UTC),
        limit=10,
    )
    assert [p.post_id for p in posts] == ["best", "late"]
