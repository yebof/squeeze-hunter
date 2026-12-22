"""Radar versions and every trial ever made (spec 2026-12-22 §5.6).

Version files are never edited. What is active follows from an append-only
ledger, so each change, its test and its end can be read back."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, get_args

import yaml

from squeeze_hunter.team.radar import RadarCfg, load_radar

TrialEvent = Literal["proposed", "tested", "adopted", "confirmed", "rolled_back", "owner_reverted"]


class VersionStateError(RuntimeError):
    """The step does not fit the ledger, e.g. a second trial at once."""


class Versions:
    def __init__(self, root: Path, start: Path) -> None:
        self._folder = root / "radar"
        self._ledger = root / "trials.jsonl"
        self._start = start

    # ------------------------------------------------------------------ ledger
    def events(self) -> list[dict[str, Any]]:
        if not self._ledger.exists():
            return []
        lines = self._ledger.read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines]

    def _append(
        self, event: TrialEvent, version: int, at: datetime, detail: dict[str, Any]
    ) -> None:
        self._ledger.parent.mkdir(parents=True, exist_ok=True)
        row = {"event": event, "version": version, "at": at.isoformat()} | detail
        with self._ledger.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _replayed(self) -> tuple[list[int], bool]:
        """(versions in force, oldest first; whether the last is on trial)."""
        chain, trial = [load_radar(self._start).version], False
        for e in self.events():
            if e["event"] == "adopted":
                chain, trial = [*chain, int(e["version"])], True
            elif e["event"] == "confirmed":
                trial = False
            elif e["event"] in ("rolled_back", "owner_reverted"):
                chain, trial = chain[:-1], False
        return chain, trial

    # ---------------------------------------------------------------- versions
    def load(self, version: int) -> RadarCfg:
        start = load_radar(self._start)
        return start if version == start.version else load_radar(self._folder / f"v{version}.yml")

    def active(self) -> RadarCfg:
        return self.load(self._replayed()[0][-1])

    def previous(self) -> RadarCfg | None:
        chain, _ = self._replayed()
        return self.load(chain[-2]) if len(chain) > 1 else None

    def on_trial(self) -> bool:
        return self._replayed()[1]

    def adopted_at(self) -> datetime | None:
        """When the active version came into force."""
        now = self.active().version
        times = [e["at"] for e in self.events() if e["event"] == "adopted" and e["version"] == now]
        return datetime.fromisoformat(times[-1]) if times else None

    def queued(self) -> list[int]:
        """Passed changes that were never adopted, oldest first."""
        events = self.events()
        used = {e["version"] for e in events if e["event"] == "adopted"}
        return [
            int(e["version"])
            for e in events
            if e["event"] == "tested" and e["passed"] and e["version"] not in used
        ]

    def trials_since(self, day: datetime) -> int:
        return sum(
            e["event"] == "proposed" and datetime.fromisoformat(e["at"]) >= day
            for e in self.events()
        )

    # ----------------------------------------------------------------- changes
    def propose(self, cfg: RadarCfg, hypothesis: str, at: datetime) -> int:
        known = [int(e["version"]) for e in self.events()]
        version = max([load_radar(self._start).version, *known]) + 1
        self._folder.mkdir(parents=True, exist_ok=True)
        text = yaml.safe_dump(cfg.model_dump() | {"version": version}, sort_keys=False)
        with (self._folder / f"v{version}.yml").open("x", encoding="utf-8") as f:
            f.write(text)
        self._append("proposed", version, at, {"hypothesis": hypothesis})
        return version

    def record(self, event: str, version: int, at: datetime, **detail: Any) -> None:
        if event not in get_args(TrialEvent):
            raise ValueError(f"unknown trial event {event!r}")
        chain, trial = self._replayed()
        if event == "adopted" and trial:
            raise VersionStateError("another version is still on trial")
        if event in ("confirmed", "rolled_back") and not (trial and chain[-1] == version):
            raise VersionStateError(f"version {version} is not on trial")
        if event == "owner_reverted" and (len(chain) < 2 or chain[-1] != version):
            raise VersionStateError("there is no earlier version to go back to")
        for name in get_args(TrialEvent):
            if name == event:
                self._append(name, version, at, detail)
