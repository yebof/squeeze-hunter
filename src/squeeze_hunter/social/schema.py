"""Social post schema and author pseudonymisation (spec 2026-12-12 §5.1).

An author is never stored as a handle: only a salted, platform-scoped
sha256 (`author_hash`), with "" for a deleted or unknown author."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

MIN_SALT_LEN = 16
_NO_AUTHOR = frozenset({"", "[deleted]"})


def utc_now() -> datetime:
    return datetime.now(UTC)


def author_hash(platform: Literal["reddit", "x"], author_key: str | None, salt: str) -> str:
    """sha256 of `salt|platform|key` with the key stripped and lower-cased;
    "" for a missing or deleted author."""
    if len(salt) < MIN_SALT_LEN:
        raise ValueError(f"author salt must be at least {MIN_SALT_LEN} characters")
    if author_key is None:
        return ""
    key = author_key.strip().lower()
    if key in _NO_AUTHOR:
        return ""
    return hashlib.sha256(f"{salt}|{platform}|{key}".encode()).hexdigest()


class SocialPost(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    post_id: str = Field(pattern=r"^[A-Za-z0-9_]{1,40}$")
    platform: Literal["reddit", "x"]
    source: str
    parent_id: str | None
    created_at: AwareDatetime
    fetched_at: AwareDatetime
    fetched_by: str = Field(min_length=1)
    author_hash: str = Field(pattern=r"^([0-9a-f]{64})?$")
    title: str | None
    text: str
    url: str
    score: int
    num_comments: int = Field(ge=0)

    @field_validator("created_at", "fetched_at")
    @classmethod
    def _to_utc(cls, v: datetime) -> datetime:
        return v.astimezone(UTC)
