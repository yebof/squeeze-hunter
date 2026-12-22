"""Shared fixtures for squeeze-hunter tests."""

import socket
from pathlib import Path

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


_OFFLINE_DIRS = ("llm", "agents", "evaluation", "ingest", "runtime", "team")
_TESTS = Path(__file__).resolve().parent


def _blocked(*a, **k):
    raise AssertionError("network access attempted in an offline test")


@pytest.fixture
def no_network(monkeypatch):
    """Any socket connect or DNS lookup fails the test (P6 Task 7)."""
    monkeypatch.setattr(socket.socket, "connect", _blocked)
    monkeypatch.setattr(socket.socket, "connect_ex", _blocked)
    monkeypatch.setattr(socket, "create_connection", _blocked)
    monkeypatch.setattr(socket, "getaddrinfo", _blocked)


@pytest.fixture(autouse=True)
def _offline_agent_dirs(request):
    """no_network for every test under tests/llm, tests/agents,
    tests/evaluation, tests/ingest, tests/runtime and tests/team (integration-marked tests
    excepted); other directories opt in by name."""
    path = Path(str(request.node.path)).resolve()
    if request.node.get_closest_marker("integration") is None and any(
        path.is_relative_to(_TESTS / d) for d in _OFFLINE_DIRS
    ):
        request.getfixturevalue("no_network")
