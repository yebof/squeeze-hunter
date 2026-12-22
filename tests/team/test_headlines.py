"""Headlines around a breakout (spec 2026-12-22 §5.1). All are invented."""

from __future__ import annotations

from datetime import UTC, date, datetime

import httpx
import pytest

from squeeze_hunter.team.sources.headlines import YahooHeadlines, headlines_for

NOW = datetime(2026, 12, 22, 0, 5, tzinfo=UTC)


def item(when: str, title: str, text: str = "", link: str = "https://www.example.com/a") -> str:
    return (
        f"<item><title>{title}</title><description>{text}</description>"
        f"<link>{link}</link><pubDate>{when}</pubDate></item>"
    )


def feed(*items: str) -> str:
    return f'<?xml version="1.0"?><rss version="2.0"><channel>{"".join(items)}</channel></rss>'


class Yahoo:
    def __init__(self, **answers: str | int) -> None:
        self.answers, self.requests = answers, []

    def source(self) -> YahooHeadlines:
        def handler(request: httpx.Request) -> httpx.Response:
            self.requests.append(request)
            body = self.answers[request.url.params["s"]]
            return httpx.Response(body) if isinstance(body, int) else httpx.Response(200, text=body)

        async def sleep(_: float) -> None: ...

        return YahooHeadlines(transport=httpx.MockTransport(handler), sleep=sleep)


async def ask(
    y: Yahoo, limit: int = 20, **since: date
) -> tuple[dict[str, dict[str, str]], list[str]]:
    return await headlines_for(y.source(), since, NOW, limit=limit)


async def test_headlines_carry_time_site_and_text_newest_first() -> None:
    y = Yahoo(
        AAA=feed(
            item("Mon, 14 Dec 2026 21:00:00 +0000", "AAA wins a contract", "Worth &amp; more"),
            item("Tue, 15 Dec 2026 12:33:49 +0000", "Why AAA jumped", link="https://news.test/x"),
        )
    )
    found, failed = await ask(y, AAA=date(2026, 12, 5))
    assert failed == []
    assert found == {
        "AAA": {
            "AAA.h1": "2026-12-15 07:33 New York, news.test: Why AAA jumped",
            "AAA.h2": "2026-12-14 16:00 New York, www.example.com: AAA wins a contract. "
            "Worth & more",
        }
    }
    assert y.requests[0].headers["User-Agent"] == "research-client/1.0"


async def test_only_the_days_around_the_breakout_and_nothing_from_the_future() -> None:
    y = Yahoo(
        AAA=feed(
            item("Fri, 04 Dec 2026 12:00:00 +0000", "old"),
            item("Sat, 05 Dec 2026 12:00:00 +0000", "in time"),
            item("Tue, 22 Dec 2026 00:06:00 +0000", "after this run started"),
            item("no date", "undated"),
        )
    )
    found, _ = await ask(y, AAA=date(2026, 12, 5))
    assert len(found["AAA"]) == 1
    assert "in time" in found["AAA"]["AAA.h1"]


async def test_long_texts_and_long_lists_are_cut() -> None:
    many = [item("Mon, 14 Dec 2026 21:00:00 +0000", f"t{i}", "x" * 5000) for i in range(30)]
    found, _ = await ask(Yahoo(AAA=feed(*many)), limit=5, AAA=date(2026, 12, 5))
    assert len(found["AAA"]) == 5
    assert max(map(len, found["AAA"].values())) < 500


@pytest.mark.parametrize("answer", [500, 429, "<html>not a feed", "<html/>", feed()[:40]])
async def test_a_failure_is_told_apart_from_silence(answer: str | int) -> None:
    y = Yahoo(BAD=answer, QUIET=feed())
    found, failed = await ask(y, BAD=date(2026, 12, 5), QUIET=date(2026, 12, 5))
    assert (found, failed) == ({"QUIET": {}}, ["BAD"])


async def test_a_feed_with_entity_tricks_is_refused() -> None:
    bomb = '<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa">]><rss><channel/></rss>'
    assert await ask(Yahoo(BAD=bomb), BAD=date(2026, 12, 5)) == ({}, ["BAD"])
