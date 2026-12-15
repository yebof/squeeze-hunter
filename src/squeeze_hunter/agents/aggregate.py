"""Aggregation (spec 2026-12-12 §5.3): per ticker per session social features
from triaged posts, and the weighted rank that orders discovery's input. Only
posts fetched by the scheduled ingest count, so candidate-check posts of an
earlier run cannot leak which tickers were shortlisted."""

from __future__ import annotations

import math
import re
from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from squeeze_hunter.agents.schemas import PostLabel
from squeeze_hunter.agents.tools import excerpt
from squeeze_hunter.config import NUMERIC_FEATURES, Settings
from squeeze_hunter.records import RecordStore
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.trading_calendar import nyse_holidays_dt64

__all__ = [
    "NUMERIC_FEATURES",
    "aggregate_features",
    "excerpts_for",
    "load_history",
    "top_rows",
]

_COLUMNS = ["ticker", "session", *NUMERIC_FEATURES, "rank_score"]
_URL = re.compile(r"https?://\S+")


def _norm_text(post: SocialPost) -> str:
    text = _URL.sub("", f"{post.title or ''} {post.text}".lower())
    return " ".join(text.split())[:200]


def _by_ticker(
    posts: list[SocialPost], labels: list[PostLabel]
) -> dict[str, list[tuple[SocialPost, PostLabel]]]:
    label_of: dict[str, PostLabel] = {}
    for lb in labels:
        label_of.setdefault(lb.post_id, lb)
    out: dict[str, list[tuple[SocialPost, PostLabel]]] = {}
    seen: set[tuple[str, str]] = set()
    for post in posts:
        if post.fetched_by != "ingest" or (post.platform, post.post_id) in seen:
            continue
        seen.add((post.platform, post.post_id))
        lb = label_of.get(post.post_id)
        if lb is None:
            continue
        for t in dict.fromkeys(lb.tickers):
            out.setdefault(t, []).append((post, lb))
    return out


def _velocity(history: pd.DataFrame, ticker: str, today: float, k: int) -> float:
    if history.empty or "session" not in history.columns:
        return math.nan
    sessions = sorted(set(history["session"].astype(str)))
    if len(sessions) < k:
        return math.nan
    window = sessions[-k:]
    hist = history[(history["ticker"] == ticker) & history["session"].astype(str).isin(window)]
    per = hist.groupby(hist["session"].astype(str))["mentions_total"].sum()
    mean = float(sum(per.get(s, 0) for s in window)) / k
    return (today + 1) / (mean + 1)


def aggregate_features(
    posts: list[SocialPost],
    labels: list[PostLabel],
    *,
    session: date,
    history: pd.DataFrame,
    settings: Settings,
) -> pd.DataFrame:
    tier1 = set(settings.social.reddit.tier1)
    rows: list[dict[str, Any]] = []
    for ticker, items in sorted(_by_ticker(posts, labels).items()):
        n = len(items)
        ps = [p for p, _ in items]
        x = sum(p.platform == "x" for p in ps)
        t1 = sum(p.platform == "reddit" and p.source.removeprefix("r/") in tier1 for p in ps)
        texts = [_norm_text(p) for p in ps]
        row: dict[str, Any] = {
            "ticker": ticker,
            "session": session.isoformat(),
            "mentions_t1": t1,
            "mentions_t2": n - x - t1,
            "mentions_x": x,
            "mentions_total": n,
            "unique_authors": len({p.author_hash for p in ps}),
            "score_weighted": float(sum(math.log1p(max(p.score, 0)) for p in ps)),
            "squeeze_share": sum(lb.squeeze_related for _, lb in items) / n,
            "bullish_share": sum(lb.stance == "bullish" for _, lb in items) / n,
            "dup_text_ratio": 1 - len(set(texts)) / n,
            "promo_share": sum(bool(lb.promo_flags) for _, lb in items) / n,
        }
        row["velocity_7"] = _velocity(history, ticker, n, 7)
        row["velocity_30"] = _velocity(history, ticker, n, 30)
        rows.append(row)
    frame = pd.DataFrame(rows, columns=_COLUMNS[:-1])
    score = pd.Series(0.0, index=frame.index)
    for feature, weight in settings.agents.aggregate.sort_weights.items():
        if not frame.empty:
            score += weight * frame[feature].astype(float).rank(pct=True).fillna(0.0)
    frame["rank_score"] = score
    return frame[_COLUMNS]


def load_history(records: RecordStore, session: date, sessions: int) -> pd.DataFrame:
    """`social_features` rows of the `sessions` NYSE sessions before `session`."""
    frames = []
    d = np.datetime64(session, "D")
    hol = nyse_holidays_dt64()
    for i in range(1, sessions + 1):
        prev = date.fromisoformat(str(np.busday_offset(d, -i, roll="backward", holidays=hol)))
        df = records.read("social_features", prev)
        if not df.empty:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def top_rows(features: pd.DataFrame, n: int, *, exclude: set[str]) -> pd.DataFrame:
    if features.empty:
        return features
    kept = features[~features["ticker"].isin(exclude)]
    return kept.sort_values(["rank_score", "ticker"], ascending=[False, True]).head(n)


def excerpts_for(
    posts: list[SocialPost],
    labels: list[PostLabel],
    tickers: list[str],
    *,
    per_ticker: int,
    chars: int,
) -> dict[str, list[dict[str, Any]]]:
    grouped = _by_ticker(posts, labels)
    out: dict[str, list[dict[str, Any]]] = {}
    for t in tickers:
        best = sorted(
            grouped.get(t, []), key=lambda it: (it[0].score, it[0].created_at), reverse=True
        )[:per_ticker]
        out[t] = [
            {
                "post_id": p.post_id,
                "source": p.source,
                "score": int(p.score),
                "excerpt": excerpt(p, chars),
            }
            for p, _ in best
        ]
    return out
