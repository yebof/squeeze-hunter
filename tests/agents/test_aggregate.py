"""Phase 4 Task 11: aggregation of triaged posts into per-ticker features."""

from __future__ import annotations

import math
from datetime import date

import pandas as pd
import pytest
from pydantic import ValidationError

from squeeze_hunter.agents.aggregate import (
    NUMERIC_FEATURES,
    aggregate_features,
    excerpts_for,
    load_history,
    top_rows,
)
from squeeze_hunter.agents.schemas import PostLabel
from squeeze_hunter.config import Settings
from tests.fakes.fake_social import make_post

S = date(2026, 12, 11)


def _label(
    post_id: str,
    tickers: list[str],
    *,
    promo: bool = False,
    stance: str = "bullish",
    squeeze: bool = True,
) -> PostLabel:
    return PostLabel(
        post_id=post_id,
        tickers=tickers,
        squeeze_related=squeeze,
        stance=stance,
        claims=[],
        promo_flags=["pump_language"] if promo else [],
    )


def _small_example() -> tuple[list, list[PostLabel]]:
    posts = [
        make_post(post_id="p1", author_hash="a" * 64, score=0, text="GME to the moon http://x.y/1"),
        make_post(post_id="p2", author_hash="a" * 64, score=9, text="gme   to the MOON http://z/2"),
        make_post(
            post_id="p3",
            author_hash="b" * 64,
            score=99,
            source="r/stocks",
            text="short interest is huge",
        ),
        make_post(
            post_id="p4",
            platform="x",
            source="x",
            author_hash="c" * 64,
            score=20,
            title=None,
            text="$GME squeeze",
        ),
        make_post(post_id="p5", fetched_by="r0", author_hash="d" * 64, score=500, text="candidate"),
    ]
    labels = [
        _label("p1", ["GME"]),
        _label("p2", ["GME"], promo=True),
        _label("p3", ["GME"], stance="neutral", squeeze=False),
        _label("p4", ["GME"]),
        _label("p5", ["GME"]),
    ]
    return posts, labels


def test_features_on_a_small_example(agent_settings: Settings) -> None:
    posts, labels = _small_example()
    f = aggregate_features(
        posts, labels, session=S, history=pd.DataFrame(), settings=agent_settings
    ).set_index("ticker")
    assert f.loc["GME", "mentions_total"] == 4
    assert f.loc["GME", "mentions_x"] == 1
    assert f.loc["GME", "mentions_t1"] == 2  # r/wallstreetbets
    assert f.loc["GME", "mentions_t2"] == 1  # r/stocks
    assert f.loc["GME", "unique_authors"] == 3
    assert f.loc["GME", "score_weighted"] == pytest.approx(
        math.log1p(0) + math.log1p(9) + math.log1p(99) + math.log1p(20)
    )
    assert f.loc["GME", "dup_text_ratio"] == pytest.approx(1 - 3 / 4)
    assert f.loc["GME", "promo_share"] == pytest.approx(1 / 4)
    assert f.loc["GME", "squeeze_share"] == pytest.approx(3 / 4)
    assert f.loc["GME", "bullish_share"] == pytest.approx(3 / 4)
    assert math.isnan(f.loc["GME", "velocity_7"])  # history shorter than 7 sessions
    assert list(f.reset_index().columns) == ["ticker", "session", *NUMERIC_FEATURES, "rank_score"]


def _history(n_sessions: int, mentions: int = 1) -> pd.DataFrame:
    sessions = pd.bdate_range(end="2026-12-10", periods=n_sessions + 2)
    sessions = [d.date() for d in sessions if d.date() != date(2026, 11, 26)][-n_sessions:]
    return pd.DataFrame(
        [{"ticker": "GME", "session": d.isoformat(), "mentions_total": mentions} for d in sessions]
    )


def test_velocity_uses_trailing_sessions_once_deep_enough(agent_settings: Settings) -> None:
    posts = [make_post(post_id=f"p{i}", author_hash=f"{i:064d}", text=f"GME {i}") for i in range(9)]
    labels = [_label(f"p{i}", ["GME"]) for i in range(9)]
    f = aggregate_features(
        posts, labels, session=S, history=_history(7), settings=agent_settings
    ).set_index("ticker")
    assert f.loc["GME", "velocity_7"] == pytest.approx((9 + 1) / (1 + 1))
    assert math.isnan(f.loc["GME", "velocity_30"])


def test_top_rows_orders_by_rank_and_excludes_held(agent_settings: Settings) -> None:
    features = pd.DataFrame(
        [
            {"ticker": "AAA", "rank_score": 1.0},
            {"ticker": "BBB", "rank_score": 3.0},
            {"ticker": "CCC", "rank_score": 3.0},
            {"ticker": "DDD", "rank_score": 2.0},
        ]
    )
    out = top_rows(features, 2, exclude={"BBB"})
    assert list(out["ticker"]) == ["CCC", "DDD"]


def test_rank_score_prefers_broad_discussion(agent_settings: Settings) -> None:
    posts = [make_post(post_id=f"g{i}", author_hash=f"{i:064d}", text=f"GME {i}") for i in range(5)]
    posts.append(make_post(post_id="a1", author_hash="f" * 64, text="AMC"))
    labels = [_label(f"g{i}", ["GME"]) for i in range(5)] + [_label("a1", ["AMC"], promo=True)]
    f = aggregate_features(
        posts, labels, session=S, history=pd.DataFrame(), settings=agent_settings
    )
    assert list(top_rows(f, 2, exclude=set())["ticker"]) == ["GME", "AMC"]


def test_excerpts_are_highest_score_first(agent_settings: Settings) -> None:
    posts, labels = _small_example()
    ex = excerpts_for(posts, labels, ["GME"], per_ticker=2, chars=10)
    assert [e["post_id"] for e in ex["GME"]] == ["p3", "p4"]
    assert set(ex["GME"][0]) == {"post_id", "source", "score", "excerpt"}
    assert len(ex["GME"][0]["excerpt"]) <= 10


def test_load_history_reads_previous_sessions(cache, records) -> None:
    for d in (date(2026, 12, 9), date(2026, 12, 10), date(2026, 12, 11)):
        records.write(
            "social_features",
            d,
            [{"ticker": "GME", "session": d.isoformat(), "mentions_total": 1}],
            dedup_keys=["ticker"],
        )
    hist = load_history(records, S, 30)
    assert sorted(hist["session"]) == ["2026-12-09", "2026-12-10"]


def test_unknown_sort_weight_key_is_rejected_by_config() -> None:
    with pytest.raises(ValidationError):
        Settings.model_validate({"agents": {"aggregate": {"sort_weights": {"mentionz": 1.0}}}})
