"""The systemd user timer that starts each evening (spec 2026-12-22 §5). The
process ends when the run is done; nothing stays resident."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

NAME = "squeeze-team"
Runner = Callable[[list[str]], object]


def timer_text() -> str:
    return """[Unit]
Description=squeeze-hunter agent team, every weekday evening

[Timer]
OnCalendar=Mon..Fri 19:00 America/New_York
# Tries again after an outage. A finished evening answers "already_done" and
# costs nothing.
OnCalendar=Mon..Fri 21:00 America/New_York
OnCalendar=Mon..Fri 23:00 America/New_York
OnCalendar=Tue..Sat 06:30 America/New_York
# A machine that was off at 19:00 runs it when it is on again.
Persistent=true
RandomizedDelaySec=5min

[Install]
WantedBy=timers.target
"""


def service_text(repo: Path, config: Path) -> str:
    return f"""[Unit]
Description=squeeze-hunter agent team, one run
After=network-online.target

[Service]
Type=oneshot
WorkingDirectory={repo}
ExecStart={repo}/.venv/bin/squeeze-hunter team run --config {config}
TimeoutStartSec=7200
"""


def install(folder: Path, repo: Path, config: Path, *, run: Runner) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{NAME}.service").write_text(service_text(repo, config), encoding="utf-8")
    (folder / f"{NAME}.timer").write_text(timer_text(), encoding="utf-8")
    run(["systemctl", "--user", "daemon-reload"])
    run(["systemctl", "--user", "enable", "--now", f"{NAME}.timer"])


def uninstall(folder: Path, *, run: Runner) -> None:
    run(["systemctl", "--user", "disable", "--now", f"{NAME}.timer"])
    for suffix in ("service", "timer"):
        (folder / f"{NAME}.{suffix}").unlink(missing_ok=True)
    run(["systemctl", "--user", "daemon-reload"])
