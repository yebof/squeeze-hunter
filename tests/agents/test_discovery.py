"""Phase 4 Task 12: discovery bounded by the aggregated input table."""

from __future__ import annotations

import json
from datetime import date

import pandas as pd

from squeeze_hunter.agents.discovery import discover
from squeeze_hunter.agents.prompts import load_prompt
from tests.agents.llm_script import StageRouter, final, stopped

S = date(2026, 12, 11)


def _table(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"ticker": f"T{i:02d}", "mentions_total": 10 - i % 3, "rank_score": 1.0 - i / 100}
            for i in range(n)
        ]
    )


async def _discover(client, ledger, records, settings, table):
    return await discover(
        client,
        ledger,
        records,
        table=table,
        excerpts={"T00": [{"post_id": "p1", "source": "r/x", "score": 3, "excerpt": "hi"}]},
        session=S,
        run_id="r1",
        namespace="live",
        settings=settings,
    )


async def test_discovery_keeps_at_most_ten_tickers_from_the_input_table(
    cache, ledger, records, agent_settings
) -> None:
    shortlist = [{"ticker": f"T{i:02d}", "reason": "r"} for i in range(12)]
    shortlist += [{"ticker": "ZZZZ", "reason": "r"}, {"ticker": "T00", "reason": "again"}]
    client = StageRouter(
        {
            "discovery": [
                final({"shortlist": shortlist, "dropped": [{"ticker": "T99", "reason": "weak"}]})
            ]
        }
    )
    res = await _discover(client, ledger, records, agent_settings, _table(12))
    assert [s.ticker for s in res.shortlist] == [f"T{i:02d}" for i in range(10)]
    reasons = {d["ticker"]: d["reason"] for d in res.dropped}
    assert reasons["ZZZZ"] == "not_in_input"
    assert reasons["T10"] == reasons["T11"] == "over_max_candidates"
    assert reasons["T99"] == "weak"
    assert "duplicate" in {d["reason"] for d in res.dropped}
    rq = client.requests[0]
    assert (rq.model, rq.effort, rq.max_tokens, rq.tools) == ("gpt-6.1-sol", "medium", 16000, [])
    assert rq.system == load_prompt("discovery")
    data = json.loads(rq.messages[0]["content"].removeprefix("<data>\n").removesuffix("\n</data>"))
    assert data["max_candidates"] == 10
    assert data["table"][0]["mentions_total"] == 10  # native int, not "10"
    assert res.status == "ok"


async def test_empty_table_makes_no_call(cache, ledger, records, agent_settings) -> None:
    client = StageRouter({})
    res = await _discover(client, ledger, records, agent_settings, pd.DataFrame())
    assert client.requests == []
    assert (res.shortlist, res.dropped, res.status) == ([], [], "ok")


async def test_discovery_failure_returns_status(cache, ledger, records, agent_settings) -> None:
    res = await _discover(
        StageRouter({"discovery": [stopped("refusal")]}), ledger, records, agent_settings, _table(3)
    )
    assert res.shortlist == []
    assert res.status == "refused"


async def test_schema_failing_discovery_is_invalid_output(
    cache, ledger, records, agent_settings
) -> None:
    res = await _discover(
        StageRouter({"discovery": [final({"shortlist": "T00"})]}),
        ledger,
        records,
        agent_settings,
        _table(3),
    )
    assert res.status == "invalid_output"
    assert res.shortlist == []
