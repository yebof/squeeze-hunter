"""Phase 1 (agent layer plan), spec 2026-12-12 §12 item 4 / §9.

An exception inside the tick (one malformed position, a broker contract error)
used to abort `_tick_body` before killswitch evaluation and `_persist`, so every
arm and the cooldown froze for as long as the error repeated.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, patch

from squeeze_hunter.backtest.cost_model import StockCostModel
from squeeze_hunter.broker.simulator import SimulatorBroker
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.execution.book import new_position_meta
from squeeze_hunter.monitor.alerts import AlertSender
from squeeze_hunter.runtime import RuntimeContext
from squeeze_hunter.store.state import JsonStateStore
from tests.runtime.test_session_clamp import _seed

_IN_SESSION = datetime(2026, 5, 14, 14, 0, tzinfo=UTC)  # Thu 10:00 ET


def _rc(tmp_path: Path, store: JsonStateStore | None) -> RuntimeContext:
    cache = ParquetCache(root=tmp_path / "parquet")
    _seed(cache)
    settings = Settings()
    settings.score.weights = {"f6_bollinger_breakout": 1.0, "f7_volume_spike": 1.0}
    return RuntimeContext(
        cache=cache,
        settings=settings,
        tickers=["GME"],
        mode="sim",
        broker=SimulatorBroker(initial_cash=100_000.0, cost_model=StockCostModel()),
        state_store=store,
    )


async def test_killswitch_evaluates_and_persists_when_manage_positions_raises(
    tmp_path: Path,
) -> None:
    store = JsonStateStore(tmp_path / "state.json")
    rc = _rc(tmp_path, store)
    await rc.setup()
    rc.alerts = AlertSender(telegram_bot_token="t", telegram_chat_id="c", slack_webhook_url=None)
    rc.alerts._send_telegram = AsyncMock()  # type: ignore[method-assign]
    rc.lifecycle_state.positions["GME"] = new_position_meta(
        ticker="GME", qty=100, entry_price=18.0, score=9.0, setup_type="CAR"
    )
    rc.telemetry.record_equity(datetime(2026, 5, 8, 20, tzinfo=UTC), 100_000.0)
    rc.telemetry.record_equity(datetime(2026, 5, 13, 20, tzinfo=UTC), 85_000.0)  # -15% > 10%
    assert rc.broker is not None
    rc.broker.fetch_quote = AsyncMock(side_effect=TypeError("malformed quote"))  # type: ignore[method-assign]

    assert await rc.tick_safe(now=_IN_SESSION) is False

    assert rc.kill_switch_active
    assert rc._kill_reason == "monthly_drawdown"
    snap = store.load()
    assert snap is not None
    assert snap["killswitch"]["active"] is True
    assert snap["killswitch"]["reason"] == "monthly_drawdown"
    send = rc.alerts._send_telegram  # type: ignore[attr-defined]
    send.assert_awaited_once()
    assert "killswitch tripped: monthly_drawdown" in send.await_args.args[0]
    assert rc._tick_in_progress is False


async def test_tick_exception_clears_marks_of_positions_exited_before_it(tmp_path: Path) -> None:
    rc = _rc(tmp_path, None)
    await rc.setup()
    rc.lifecycle_state.positions["AMC"] = new_position_meta(
        ticker="AMC", qty=10, entry_price=10.0, score=9.0, setup_type="GME"
    )
    rc.telemetry.record_position("AMC", 10.0, 7.0)  # -30%, past gap_through_stop_max -0.25

    async def exit_amc_then_raise(state, broker, now) -> None:
        state.positions.pop("AMC")
        raise TypeError("malformed meta on the next ticker")

    with patch("squeeze_hunter.runtime.manage_positions", exit_amc_then_raise):
        assert await rc.tick_safe(now=_IN_SESSION) is False

    assert "AMC" not in rc.telemetry.position_marks
    assert rc.kill_switch_active is False
