"""Phase 4 Task 10: batched luna triage writing validated social labels."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta

from squeeze_hunter.agents.prompts import load_prompt
from squeeze_hunter.agents.triage import triage_posts
from squeeze_hunter.llm.client import LLMRequest
from tests.agents.llm_script import StageRouter, final, stopped
from tests.fakes.fake_social import make_post

S = date(2026, 12, 11)


def _posts_in(request: LLMRequest) -> list[dict]:
    body = request.messages[0]["content"].removeprefix("<data>\n").removesuffix("\n</data>")
    return json.loads(body)["posts"]


def _label(post_id: str, tickers: list[str]) -> dict:
    return {
        "post_id": post_id,
        "tickers": tickers,
        "squeeze_related": True,
        "stance": "bullish",
        "claims": [{"kind": "si_pct", "value_text": "40%"}],
        "promo_flags": [],
    }


async def test_triage_batches_posts_in_twenties(cache, ledger, records, agent_settings) -> None:
    t0 = datetime(2026, 12, 11, 14, tzinfo=UTC)
    posts = [
        make_post(post_id=f"p{i:02d}", created_at=t0 + timedelta(minutes=45 - i)) for i in range(45)
    ]
    client = StageRouter({"triage": [final({"labels": []}) for _ in range(3)]})
    res = await triage_posts(
        client,
        ledger,
        records,
        posts=posts,
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
        listed=frozenset({"GME"}),
    )
    assert [len(_posts_in(r)) for r in client.requests] == [20, 20, 5]
    assert all(
        r.model == "gpt-6-luna"
        and r.effort == "low"
        and r.system == load_prompt("triage")
        and r.max_tokens == 8000
        for r in client.requests
    )
    first = _posts_in(client.requests[0])
    assert first[0]["post_id"] == "p44"  # oldest first
    assert set(first[0]) == {"post_id", "platform", "source", "title", "text"}
    assert res.batches == 3
    assert res.failed == []


async def test_triage_ticker_filters_case_dots_blocklist_and_inventions(
    cache, ledger, records, agent_settings
) -> None:
    agent_settings.social.reddit.ticker_blocklist = ["YOLO", "CEO"]
    post = make_post(post_id="p1", title=None, text="YOLO on $gme, CEO likes BRK.B and $AMC!")
    label = _label("p1", ["gme", "YOLO", "CEO", "BRK.B", "AMC", "TSLA"])
    res = await triage_posts(
        StageRouter({"triage": [final({"labels": [label]})]}),
        ledger,
        records,
        posts=[post],
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
        listed=frozenset({"GME", "AMC", "BRK.B", "CEO", "TSLA"}),
    )
    assert res.labels[0].tickers == ["GME", "BRK.B", "AMC"]
    rows = records.read("social_labels", S)
    assert set(rows["ticker"]) == {"GME", "BRK.B", "AMC"}
    assert set(rows["platform"]) == {"reddit"}
    assert json.loads(rows.iloc[0]["claims_json"]) == [{"kind": "si_pct", "value_text": "40%"}]


async def test_label_with_no_surviving_ticker_writes_one_empty_row(
    cache, ledger, records, agent_settings
) -> None:
    post = make_post(post_id="p1", title=None, text="the market is wild")
    await triage_posts(
        StageRouter({"triage": [final({"labels": [_label("p1", ["XYZ"])]})]}),
        ledger,
        records,
        posts=[post],
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
        listed=frozenset({"XYZ"}),
    )
    rows = records.read("social_labels", S)
    assert list(rows["ticker"]) == [""]


async def test_failed_triage_batch_does_not_stop_the_next(
    cache, ledger, records, agent_settings
) -> None:
    agent_settings.agents.triage.batch_size = 1
    posts = [
        make_post(post_id="p1", created_at=datetime(2026, 12, 11, 14, tzinfo=UTC)),
        make_post(post_id="p2", created_at=datetime(2026, 12, 11, 15, tzinfo=UTC)),
    ]
    client = StageRouter(
        {"triage": [stopped("refusal"), final({"labels": [_label("p2", ["GME"])]})]}
    )
    res = await triage_posts(
        client,
        ledger,
        records,
        posts=posts,
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
        listed=frozenset({"GME"}),
    )
    assert res.failed == ["refused"]
    assert list(records.read("social_labels", S)["post_id"]) == ["p2"]


async def test_schema_failing_batch_is_invalid_output(
    cache, ledger, records, agent_settings
) -> None:
    bad = {"labels": [{"post_id": "p1", "tickers": "GME"}]}
    res = await triage_posts(
        StageRouter({"triage": [final(bad)]}),
        ledger,
        records,
        posts=[make_post(post_id="p1")],
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
        listed=frozenset({"GME"}),
    )
    assert res.failed == ["invalid_output"]
    assert res.labels == []


async def test_labels_for_unknown_post_ids_are_dropped(
    cache, ledger, records, agent_settings
) -> None:
    labels = [_label("p1", ["GME"]), _label("ghost", ["GME"]), _label("p1", ["AMC"])]
    res = await triage_posts(
        StageRouter({"triage": [final({"labels": labels})]}),
        ledger,
        records,
        posts=[make_post(post_id="p1", text="$GME and $AMC")],
        session=S,
        run_id="r1",
        namespace="live",
        settings=agent_settings,
        listed=frozenset({"GME", "AMC"}),
    )
    assert [(lb.post_id, lb.tickers) for lb in res.labels] == [("p1", ["GME"])]
