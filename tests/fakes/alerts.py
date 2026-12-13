"""An AlertSender that records instead of sending."""

from __future__ import annotations

from dataclasses import dataclass, field

from squeeze_hunter.monitor.alerts import AlertSender, Severity


@dataclass
class RecordingAlerts(AlertSender):
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None
    slack_webhook_url: str | None = None
    sent: list[tuple[str, Severity]] = field(default_factory=list)

    async def send(self, text: str, severity: Severity) -> None:
        self.sent.append((text, severity))
