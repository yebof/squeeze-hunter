"""The social agent (spec 2026-12-22 §5.3). All posts are invented."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest

from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.team.agents.social.agent import SocialInput, social_cards
from tests.fakes.fake_llm import FakeLLMClient
from tests.team.agent_helpers import NOW, make_deps, reply, sent


def post(i: int, text: str = "squeeze soon", author: str = "a", title: str = "") -> SocialPost:
    return SocialPost(
        post_id=f"p{i}",
        platform="reddit",
        source="r/wallstreetbets",
        parent_id=None,
        created_at=NOW - timedelta(hours=i),
        fetched_at=NOW,
        fetched_by="ingest",
        author_hash=(author * 64)[:64] if author in "abcdef" else "",
        title=title,
        text=text,
        url="https://x",
        score=i,
        num_comments=0,
    )


def report(**over: Any) -> Any:
    return reply(
        {
            "stage": "spreading",
            "origin": "organic",
            "bull_claim": "claimed high short interest",
            "bear_claim": "none",
            "summary": "Several people discuss it.",
            "p_double": 0.18,
            "cites": ["p1"],
        }
        | over
    )


def inputs(
    names: list[str],
    posts: dict[str, list[SocialPost]],
    ok: bool = True,
    breakout: dict[str, date] | None = None,
) -> SocialInput:
    return SocialInput(
        names=names,
        posts=posts,
        source_ok=ok,
        usual_posts={"GME": 2.0},
        mentions={"GME": 120},
        mention_jump={"GME": 4.0},
        breakout=breakout or {},
    )


async def test_names_without_new_posts_cost_no_call(tmp_path: Path) -> None:
    client = FakeLLMClient([report()])
    cards = await social_cards(
        make_deps(tmp_path, client), inputs(["GME", "CAR"], {"GME": [post(1)]})
    )
    assert (cards["GME"].status, cards["GME"].p_double) == ("ok", 0.18)
    assert (cards["CAR"].status, cards["CAR"].p_double) == ("no_data", None)
    assert len(client.requests) == 1


async def test_a_broken_source_is_told_apart_from_silence(tmp_path: Path) -> None:
    d = make_deps(tmp_path, FakeLLMClient([]))
    silent = await social_cards(d, inputs(["GME"], {}))
    broken = await social_cards(d, inputs(["GME"], {}, ok=False))
    assert silent["GME"].payload == {"why": "no new posts"}
    assert broken["GME"].payload == {"why": "source unavailable"}


async def test_at_most_twelve_calls_in_the_order_given(tmp_path: Path) -> None:
    names = [f"T{i}" for i in range(15)]
    client = FakeLLMClient([report() for _ in names])
    d = make_deps(tmp_path, client, usd_per_session=50.0, usd_per_month=99.0)
    cards = await social_cards(d, inputs(names, {n: [post(1)] for n in names}))
    assert len(client.requests) == 12
    assert [n for n in names if cards[n].status == "ok"] == names[:12]
    assert cards["T14"].payload == {"why": "daily call limit"}


async def test_each_call_sees_one_tickers_posts(tmp_path: Path) -> None:
    client = FakeLLMClient([report(), report()])
    posts = {"GME": [post(1, "about gme")], "CAR": [post(2, "about car")]}
    await social_cards(make_deps(tmp_path, client), inputs(["GME", "CAR"], posts))
    seen = [list(sent(r)["posts"]) for r in client.requests]
    assert sorted(seen) == [["p1"], ["p2"]]


async def test_facts_are_counted_by_script(tmp_path: Path) -> None:
    client = FakeLLMClient([report()])
    posts = [post(1, "BUY now http://a"), post(2, "buy  NOW http://b", "b"), post(3, "why", "a")]
    await social_cards(make_deps(tmp_path, client), inputs(["GME"], {"GME": posts}))
    f = sent(client.requests[0])["facts"]
    assert f == {
        "GME.base_rate": 0.14,
        "GME.duplicate_share": pytest.approx(1 / 3, abs=0.001),
        "GME.mention_jump": 4.0,
        "GME.mentions_24h": 120,
        "GME.new_authors": 2,
        "GME.new_posts": 3,
        "GME.usual_posts": 2.0,
    }


async def test_only_the_top_posts_are_sent_and_cut(tmp_path: Path) -> None:
    client = FakeLLMClient([report(cites=[])])
    many = [post(i, "x" * 1000) for i in range(1, 60)]
    await social_cards(make_deps(tmp_path, client), inputs(["GME"], {"GME": many}))
    posts = sent(client.requests[0])["posts"]
    assert len(posts) == 40
    assert "p59" in posts  # highest score
    assert max(map(len, posts.values())) <= 400


async def test_card_leaves_out_raw_post_text(tmp_path: Path) -> None:
    client = FakeLLMClient([report()])
    cards = await social_cards(
        make_deps(tmp_path, client), inputs(["GME"], {"GME": [post(1, "SECRET PHRASE")]})
    )
    card = cards["GME"]
    assert set(card.payload) == {"stage", "origin", "bull_claim", "bear_claim", "summary"}
    assert "SECRET PHRASE" not in str(card)
    assert card.cited == ["p1"]


async def test_a_failed_call_is_a_failed_card(tmp_path: Path) -> None:
    client = FakeLLMClient([TimeoutError(), report()])
    posts = {"GME": [post(1)], "CAR": [post(1)]}
    cards = await social_cards(make_deps(tmp_path, client), inputs(["GME", "CAR"], posts))
    assert sorted(c.status for c in cards.values()) == ["failed", "ok"]


async def test_the_agent_learns_whether_posts_are_older_than_the_breakout(tmp_path: Path) -> None:
    # Logic review 2026-12-22: the archive is late, and the card did not say so.
    client = FakeLLMClient([report()])
    posts = {"GME": [post(1), post(5), post(40)]}  # hours before 19:10 New York on Dec 14
    x = inputs(["GME"], posts, breakout={"GME": date(2026, 12, 14)})
    await social_cards(make_deps(tmp_path, client), x)
    assert sent(client.requests[0])["facts"]["GME.posts_after_breakout"] == 2
