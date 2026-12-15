"""Recent X posts (spec 2026-12-12 §5.1, §8).

Every request first reserves `max_results * price` in the budget ledger and
settles at the reads actually returned; a failed request keeps its
reservation. X is never called and nothing is reserved unless the source's
clock is on an NYSE trading day."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import KW_ONLY, dataclass, field
from datetime import UTC, date, datetime
from typing import Any

import httpx

from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.social.protocol import SocialFetchIncomplete
from squeeze_hunter.social.schema import SocialPost, author_hash, utc_now
from squeeze_hunter.social.tickers import TICKER_RE
from squeeze_hunter.trading_calendar import NY, is_trading_day

log = get_logger("social.x")

X_SEARCH_URL = "https://api.x.com/2/tweets/search/recent"
X_MAX_RESULTS, X_MIN_RESULTS = 100, 10  # API limits, not tunables
_TWEET_FIELDS = "created_at,author_id,public_metrics,referenced_tweets"


def cashtag_query(ticker: str, *, use_operator: bool) -> str:
    if not TICKER_RE.fullmatch(ticker):
        raise ValueError(f"invalid ticker {ticker!r}")
    if use_operator and "." not in ticker:
        return f"${ticker} -is:retweet"
    # Spec §5.1: without the operator, the plain $TICKER keyword. Never the
    # bare word: "ON", "IT", "NOW" would buy reads about something else.
    return f'"${ticker}" -is:retweet'


def _failure(e: Exception) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        return f"HTTPStatusError:{e.response.status_code}"
    return type(e).__name__


@dataclass
class XPostsSource:
    bearer_token: str = field(repr=False)
    ledger: BudgetLedger
    namespace: str
    _: KW_ONLY
    price_per_read: float
    author_salt: str = field(repr=False)
    transport: httpx.AsyncBaseTransport | None = None
    clock: Callable[[], datetime] = utc_now
    timeout_s: float = 30.0
    name: str = "x"

    def _post(self, t: dict[str, Any], fetched_by: str, fetched_at: datetime) -> SocialPost:
        metrics = t.get("public_metrics") or {}
        parent = next(
            (
                r.get("id")
                for r in t.get("referenced_tweets") or []
                if r.get("type") == "replied_to"
            ),
            None,
        )
        return SocialPost(
            post_id=str(t["id"]),
            platform="x",
            source="x",
            parent_id=None if parent is None else str(parent),
            created_at=datetime.fromisoformat(str(t["created_at"]).replace("Z", "+00:00")),
            fetched_at=fetched_at,
            fetched_by=fetched_by,
            author_hash=author_hash("x", t.get("author_id"), self.author_salt),
            title=None,
            text=str(t.get("text", "")),
            url=f"https://x.com/i/web/status/{t['id']}",
            score=int(metrics.get("like_count", 0)),
            num_comments=int(metrics.get("reply_count", 0)),
        )

    async def search(
        self,
        query: str,
        session: date,
        max_reads: int,
        fetched_by: str,
        *,
        since: datetime | None = None,
        stage: str = "x_search",
    ) -> list[SocialPost]:
        if not is_trading_day(self.clock().astimezone(NY).date()):
            log.info("x_search_skipped_non_trading_day", query=query)
            return []
        posts: list[SocialPost] = []
        seen: set[str] = set()
        remaining = max_reads
        next_token: str | None = None
        headers = {"Authorization": f"Bearer {self.bearer_token}"}
        async with httpx.AsyncClient(transport=self.transport, timeout=self.timeout_s) as client:
            while remaining >= X_MIN_RESULTS:
                n = min(X_MAX_RESULTS, remaining)
                res = await self.ledger.reserve(
                    kind="x",
                    namespace=self.namespace,
                    session=session,
                    stage=stage,
                    usd=n * self.price_per_read,
                )
                if res is None:
                    raise SocialFetchIncomplete(posts, ["budget_exhausted"])
                params: dict[str, Any] = {
                    "query": query,
                    "max_results": n,
                    "tweet.fields": _TWEET_FIELDS,
                    "sort_order": "recency",
                }
                if since is not None:
                    params["start_time"] = since.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
                if next_token is not None:
                    params["next_token"] = next_token
                try:
                    resp = await client.get(X_SEARCH_URL, params=params, headers=headers)
                    resp.raise_for_status()
                    body = resp.json()
                except (httpx.HTTPError, ValueError) as e:
                    await self.ledger.keep_reserved(res, reason=_failure(e))
                    raise SocialFetchIncomplete(posts, [_failure(e)]) from e
                data = body.get("data") or []
                await self.ledger.settle(
                    res,
                    actual_usd=len(data) * self.price_per_read,
                    detail={"query": query, "requested": n, "returned": len(data)},
                )
                fetched_at = self.clock()
                for t in data:
                    p = self._post(t, fetched_by, fetched_at)
                    if p.post_id not in seen:
                        seen.add(p.post_id)
                        posts.append(p)
                # The requested count, never the returned one: endless empty
                # pages still end within ceil(max_reads / 10) requests.
                remaining -= n
                next_token = (body.get("meta") or {}).get("next_token")
                if not next_token:
                    break
        return posts
