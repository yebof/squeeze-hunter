"""Fixtures shared by the Phase 4 agent tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from squeeze_hunter.config import Settings, load_settings
from squeeze_hunter.data.cache import ParquetCache

_REPO = Path(__file__).resolve().parents[2]


@pytest.fixture
def agent_settings() -> Settings:
    """The example YAML with the agent layer switched on."""
    settings = load_settings(_REPO / "config" / "settings.example.yml")
    settings.agents.enabled = True
    settings.decision.source = "agent"
    return settings


@pytest.fixture
def cache(tmp_path: Path) -> ParquetCache:
    return ParquetCache(root=tmp_path)
