"""Phase 4 Task 20: AgentSource live mode, terminal record, deadline, not_run."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest

from squeeze_hunter.agents.source import AgentSource
from squeeze_hunter.decision.source import PlanSlot
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.protocol import SocialFetchIncomplete
from tests.agents.llm_script import StageRouter, final, stopped, tool_calls
from tests.agents.source_world import (
    AS_OF,
    S,
    ctx_for,
    entry_json,
    labels_for_all_posts,
    seed_world,
    src,
    valid_report_json,
)
from tests.fakes.fake_social import make_post

SHORTLIST_ABCD = {"shortlist": [{"ticker": "ABCD", "reason": "r"}], "dropped": []}


def _happy_client(**kw) -> StageRouter:
    return StageRouter(
        {
            "triage": [final(labels_for_all_posts("ABCD"))],
            "discovery": [final(SHORTLIST_ABCD)],
            "research": [
                tool_calls(("get_technicals", {"ticker": "ABCD"})),
                final(valid_report_json("ABCD", cite=("c1", "close", 12.5))),
            ],
            "portfolio": [
                final(
                    {
                        "entries": [
                            entry_json("ABCD", report_id="2026-12-11_ABCD_r1", target_weight=0.03)
                        ],
                        "position_actions": [],
                    }
                )
            ],
        },
        **kw,
    )


async def test_happy_path_writes_one_ok_terminal_plan_with_bound_rows(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache)
    out = await src(_happy_client(), ledger, records).decide(
        S, AS_OF, ctx_for(cache, agent_settings)
    )
    slot = records.read_terminal_plan(S)
    assert slot is not None
    assert out.status == slot.status == "ok"
    assert out.score_threshold == 0.6
    assert [r["ticker"] for r in slot.rows] == ["ABCD"]
    assert slot.rows[0]["target_weight"] == 0.03
    assert slot.rows[0]["decision_close"] == 12.5
    assert list(out.candidates["ticker"]) == ["ABCD"]
    assert "ABCD" in out.gate_universe
    assert set(records.read("social_features", S)["ticker"]) == {"ABCD"}
    assert records.read("agent_reports", S).iloc[0]["status"] == "accepted"


async def test_plan_drops_are_recorded(cache, ledger, records, agent_settings) -> None:
    seed_world(cache)
    client = _happy_client()
    client.scripts["portfolio"] = [
        final(
            {
                "entries": [entry_json("ABCD", report_id="nope", target_weight=0.03)],
                "position_actions": [],
            }
        )
    ]
    out = await src(client, ledger, records).decide(S, AS_OF, ctx_for(cache, agent_settings))
    assert out.status == "ok"
    assert out.candidates.empty
    drops = records.read("agent_plan_drops", S)
    assert list(drops["reason"]) == ["unknown_report"]


async def test_winter_2030_et_run_is_keyed_to_its_et_session(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache)
    as_of = datetime(2026, 12, 12, 1, 30, tzinfo=UTC)  # 20:30 ET on 12-11
    await src(_happy_client(), ledger, records).decide(
        S, as_of, ctx_for(cache, agent_settings, as_of=as_of)
    )
    assert records.read_terminal_plan(S) is not None
    assert records.read_terminal_plan(date(2026, 12, 12)) is None
    assert not records.read("agent_calls", S).empty
    assert records.read("agent_calls", date(2026, 12, 12)).empty


async def test_deadline_mid_run_writes_deadline_status_and_keeps_inflight_spend(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache)
    as_of = datetime(2026, 12, 12, 2, 29, 59, 900000, tzinfo=UTC)  # 0.1 s before 21:30 ET
    out = await src(_happy_client(delay=5.0), ledger, records).decide(
        S, as_of, ctx_for(cache, agent_settings, as_of=as_of)
    )
    assert out.status == "deadline"
    slot = records.read_terminal_plan(S)
    assert slot is not None
    assert slot.rows == []
    assert ledger.session_spent(S, "llm") > 0


async def test_run_after_the_deadline_makes_no_calls(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache)
    client = _happy_client()
    as_of = datetime(2026, 12, 12, 2, 31, tzinfo=UTC)
    out = await src(client, ledger, records).decide(
        S, as_of, ctx_for(cache, agent_settings, as_of=as_of)
    )
    assert out.status == "deadline"
    assert client.requests == []


async def test_discovery_refusal_is_failed_status_with_no_rows(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache)
    client = _happy_client()
    client.scripts["discovery"] = [stopped("refusal")]
    out = await src(client, ledger, records).decide(S, AS_OF, ctx_for(cache, agent_settings))
    assert out.status == "failed:discovery_refused"
    slot = records.read_terminal_plan(S)
    assert slot is not None
    assert (slot.status, slot.rows) == ("failed:discovery_refused", [])


async def test_all_triage_batches_failing_is_failed_triage(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache)
    client = _happy_client()
    client.scripts["triage"] = [stopped("refusal")]
    out = await src(client, ledger, records).decide(S, AS_OF, ctx_for(cache, agent_settings))
    assert out.status == "failed:triage"
    assert [r.stage for r in client.requests] == ["triage"]


async def test_empty_archive_is_ok_with_no_calls(cache, ledger, records, agent_settings) -> None:
    seed_world(cache, posts=False)
    client = StageRouter({})
    out = await src(client, ledger, records).decide(S, AS_OF, ctx_for(cache, agent_settings))
    assert out.status == "ok"
    assert client.requests == []
    slot = records.read_terminal_plan(S)
    assert slot is not None
    assert slot.rows == []


async def test_missed_sessions_are_backfilled_as_not_run(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache, posts=False)
    records.write_terminal_plan(
        date(2026, 12, 8),
        PlanSlot(
            source="agent", session=date(2026, 12, 8), status="ok", score_threshold=0.6, rows=[]
        ),
    )
    await src(StageRouter({}), ledger, records).decide(S, AS_OF, ctx_for(cache, agent_settings))
    for d in (date(2026, 12, 9), date(2026, 12, 10)):
        slot = records.read_terminal_plan(d)
        assert slot is not None
        assert slot.status == "not_run"


async def test_first_deployment_writes_no_not_run_records(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache, posts=False)
    await src(StageRouter({}), ledger, records).decide(S, AS_OF, ctx_for(cache, agent_settings))
    assert records.read_terminal_plan(date(2026, 12, 10)) is None


async def test_sim_mode_is_not_implemented_in_phase_4(
    cache, ledger, records, agent_settings
) -> None:
    sim = AgentSource(
        StageRouter({}),
        ledger,
        records,
        mode="sim",
        reddit_x=(None, None),
        run_id_factory=lambda: "r1",
    )
    with pytest.raises(NotImplementedError):
        await sim.decide(S, AS_OF, ctx_for(cache, agent_settings))


async def test_non_trading_session_is_rejected(cache, ledger, records, agent_settings) -> None:
    with pytest.raises(ValueError, match="trading"):
        await src(StageRouter({}), ledger, records).decide(
            date(2026, 12, 12), AS_OF, ctx_for(cache, agent_settings)
        )


class _RateLimitedX:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def search(self, query, session, max_reads, fetched_by, **kw):
        self.calls.append(query)
        post = make_post(
            post_id="x1",
            platform="x",
            source="x",
            title=None,
            text="$ABCD",
            fetched_by=fetched_by,
            url="https://x.com/i/status/1",
        )
        raise SocialFetchIncomplete([post], ["x:429"])


async def test_x_rate_limit_stops_candidate_checks_but_run_stays_ok(
    cache, ledger, records, agent_settings
) -> None:
    seed_world(cache)
    agent_settings.social.x.enabled = True
    x = _RateLimitedX()
    nt = valid_report_json("ABCD", cite=("c1", "close", 12.5), no_trade=True)
    client = StageRouter(
        {
            "triage": [final(labels_for_all_posts("ABCD", "EFGH"))],
            "discovery": [
                final(
                    {
                        "shortlist": [
                            {"ticker": "ABCD", "reason": "r"},
                            {"ticker": "EFGH", "reason": "r"},
                        ],
                        "dropped": [],
                    }
                )
            ],
            "research": [final(nt), final({**nt, "ticker": "EFGH"})],
        }
    )
    out = await src(client, ledger, records, x=x).decide(S, AS_OF, ctx_for(cache, agent_settings))
    assert out.status == "ok"
    assert len(x.calls) == 1
    archived = SocialArchive(cache).read(
        S, S, cutoff=datetime(2027, 1, 1, tzinfo=UTC), fetched_by=None
    )
    assert [p.fetched_by for p in archived if p.post_id == "x1"] == ["r1"]
