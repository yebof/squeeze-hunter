"""Shared fixtures for squeeze-hunter tests."""

import pytest


@pytest.fixture
def repo_root(tmp_path_factory):
    """Empty temp directory for filesystem-touching tests."""
    return tmp_path_factory.mktemp("repo")


@pytest.fixture(autouse=True)
def no_agent_secrets(monkeypatch):
    """Keep the real git-ignored .env out of every test (provider amendment
    2026-12-13, item 15): a CliRunner invoke runs `_root`, which loads it, and a
    real OPENAI_API_KEY in os.environ could reach the paid relay."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr("squeeze_hunter.cli._load_dotenv", lambda *a, **k: None)
