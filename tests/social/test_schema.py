"""Phase 3 Task 1: SocialPost schema and author hashing."""

from __future__ import annotations

import re
from datetime import datetime, timedelta

import pytest
from pydantic import ValidationError

from squeeze_hunter.social.schema import author_hash
from squeeze_hunter.trading_calendar import NY
from tests.fakes.fake_social import make_post


def test_social_post_rejects_raw_author_handle():
    with pytest.raises(ValidationError):
        make_post(author_hash="u/someone")
    with pytest.raises(ValidationError):
        make_post(author_hash="A" * 64)  # author_hash() only emits lower-case hex
    assert make_post(author_hash="").author_hash == ""
    with pytest.raises(ValidationError):
        make_post(post_id="../x")


def test_author_hash_is_salted_platform_scoped_and_refuses_weak_salt():
    salt = "s" * 16
    h = author_hash("reddit", "Alice", salt)
    assert re.fullmatch(r"[0-9a-f]{64}", h)
    assert h == author_hash("reddit", " alice ", salt)  # Reddit names are case-insensitive
    assert h != author_hash("x", "alice", salt)
    assert h != author_hash("reddit", "alice", "t" * 16)
    assert author_hash("reddit", None, salt) == author_hash("reddit", "[deleted]", salt) == ""
    with pytest.raises(ValueError, match="salt"):
        author_hash("reddit", "alice", "short")


def test_social_post_requires_aware_timestamps_and_stores_utc():
    with pytest.raises(ValidationError):
        make_post(created_at=datetime(2026, 12, 11, 20, 0))
    p = make_post(created_at=datetime(2026, 12, 11, 15, 0, tzinfo=NY))
    assert p.created_at.utcoffset() == timedelta(0)
    assert p.created_at.hour == 20
