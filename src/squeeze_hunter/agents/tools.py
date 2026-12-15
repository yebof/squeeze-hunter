"""Read-only research tools for the agent tool loop (spec 2026-12-12 §5.6).

Every tool reads the parquet cache through a `BacktestProvider` at the run's
clock, so results are point in time in every mode. Absent data is explicit
(`missing: true` with a reason, or `None` fields listed in `missing_fields`),
never 0 or NaN. Arguments are validated before any cache path is built."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import uuid4

import numpy as np
import pandas as pd

from squeeze_hunter.agents.reference import float_shares, known_splits
from squeeze_hunter.config import Settings
from squeeze_hunter.data.cache import ParquetCache
from squeeze_hunter.data.providers.backtest import BacktestProvider
from squeeze_hunter.data.schema import Bar, OptionChain, OptionQuote
from squeeze_hunter.signals.compute import FACTOR_NAMES, compute_all_factors
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.social.tickers import TICKER_RE
from squeeze_hunter.trading_calendar import nyse_holidays, nyse_holidays_dt64

TOOL_NAMES = (
    "get_price_history",
    "get_technicals",
    "get_short_interest",
    "get_options_summary",
    "get_earnings",
    "get_factor_profile",
    "get_social_evidence",
)
_INT_ARGS = {"get_price_history": "days", "get_social_evidence": "limit"}
_DESCRIPTIONS = {
    "get_price_history": "Daily OHLCV bars for the ticker up to the session, oldest first.",
    "get_technicals": (
        "Script-computed technicals: 1/5/20-day returns, ATR(14), RSI(14), Bollinger width "
        "and position, volume vs 20-day mean, today's gap, distance from 20/50-day highs."
    ),
    "get_short_interest": (
        "Latest published short interest (publication lag respected), SI % of float, days to "
        "cover and recent settlements, newest first."
    ),
    "get_options_summary": (
        "Call/put open interest, near-money call OI and the change against an earlier snapshot."
    ),
    "get_earnings": "The last earnings report with its surprise, and the date of the next one.",
    "get_factor_profile": (
        "The seven factor raw values and each value's percentile against the static universe."
    ),
    "get_social_evidence": (
        "Archived posts about the ticker up to the cutoff and its aggregated social features."
    ),
}


@dataclass(frozen=True)
class ToolCallRecord:
    call_id: str
    name: str
    args: dict[str, Any]
    result: dict[str, Any]
    tool_use_id: str = ""


@dataclass
class ToolLedger:
    entries: dict[str, ToolCallRecord] = field(default_factory=dict)
    loop_id: str = field(default_factory=lambda: uuid4().hex[:12])

    def add(
        self, name: str, args: dict[str, Any], result: dict[str, Any], tool_use_id: str
    ) -> ToolCallRecord:
        call_id = f"c{len(self.entries) + 1}"
        rec = ToolCallRecord(call_id, name, dict(args), {**result, "call_id": call_id}, tool_use_id)
        self.entries[call_id] = rec
        return rec


def resolve_field(result: Mapping[str, Any], path: str) -> float | None:
    """Follow a dot path (dict keys, integer list indices, negative allowed) and
    return a finite number there, else None (booleans are not numbers)."""
    node: Any = result
    for part in path.split("."):
        if isinstance(node, Mapping):
            if part not in node:
                return None
            node = node[part]
        elif isinstance(node, list):
            try:
                node = node[int(part)]
            except (ValueError, IndexError):
                return None
        else:
            return None
    if isinstance(node, bool) or not isinstance(node, int | float):
        return None
    return node if math.isfinite(node) else None


def excerpt(post: SocialPost, chars: int) -> str:
    """The first `chars` characters of the post's title and text."""
    return f"{post.title or ''} {post.text}".strip()[:chars]


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _positive(value: Any) -> float | None:
    v = _finite(value)
    return v if v is not None and v > 0 else None


def _missing(ticker: str, reason: str) -> dict[str, Any]:
    return {"ticker": ticker, "missing": True, "reason": reason}


def _with_missing(out: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    out["missing_fields"] = [f for f in fields if out.get(f) is None]
    return out


def _session_minus(session: date, n: int) -> date:
    d = np.busday_offset(
        np.datetime64(session, "D"), -n, roll="backward", holidays=nyse_holidays_dt64()
    )
    return date.fromisoformat(str(d))


def _bar_date(b: Bar) -> str:
    return b.ts.astimezone(UTC).date().isoformat()


def _chain_from_frame(ticker: str, df: pd.DataFrame) -> OptionChain:
    quotes = [
        OptionQuote(
            strike=float(r["strike"]),
            expiry=date.fromisoformat(str(r["expiry"])[:10]),
            right=r["right"],
            open_interest=int(r["open_interest"]),
            volume=int(r["volume"]),
            implied_vol=float(r["implied_vol"]),
        )
        for _, r in df.iterrows()
    ]
    spot = float(df["spot"].iloc[0]) if "spot" in df.columns else 0.0
    return OptionChain(underlying=ticker, as_of=datetime.now(UTC), spot=spot, quotes=quotes)


def _technicals(ticker: str, bars: list[Bar]) -> dict[str, Any]:
    closes = [b.close for b in bars]
    close = closes[-1]
    out: dict[str, Any] = {"ticker": ticker, "as_of_date": _bar_date(bars[-1]), "close": close}
    for n in (1, 5, 20):
        out[f"ret_{n}d"] = close / closes[-1 - n] - 1 if len(closes) > n else None
    if len(bars) >= 15:
        trs = [
            max(b.high - b.low, abs(b.high - p.close), abs(b.low - p.close))
            for p, b in zip(bars[-15:-1], bars[-14:], strict=True)
        ]
        out["atr14"] = sum(trs) / 14
        changes = [c - p for p, c in zip(closes[-15:-1], closes[-14:], strict=True)]
        gain = sum(c for c in changes if c > 0) / 14
        loss = sum(-c for c in changes if c < 0) / 14
        if loss == 0:
            out["rsi14"] = 100.0 if gain > 0 else 50.0
        else:
            out["rsi14"] = 100 - 100 / (1 + gain / loss)
    else:
        out["atr14"] = out["rsi14"] = None
    out["bb_width"] = out["bb_position"] = None
    if len(closes) >= 20:
        window = np.asarray(closes[-20:], dtype=float)
        mean, sd = float(window.mean()), float(window.std(ddof=0))
        if mean > 0:
            out["bb_width"] = 4 * sd / mean
        if sd > 0:
            out["bb_position"] = (close - (mean - 2 * sd)) / (4 * sd)
    out["volume_vs_20d"] = None
    if len(bars) >= 21:
        adv = sum(b.volume for b in bars[-21:-1]) / 20
        if adv > 0:
            out["volume_vs_20d"] = bars[-1].volume / adv
    out["gap_today"] = bars[-1].open / closes[-2] - 1 if len(closes) >= 2 else None
    for n in (20, 50):
        high = max(b.high for b in bars[-n:]) if len(bars) >= n else None
        out[f"dist_high_{n}d"] = close / high - 1 if high else None
    return _with_missing(
        out,
        [
            "ret_1d",
            "ret_5d",
            "ret_20d",
            "atr14",
            "rsi14",
            "bb_width",
            "bb_position",
            "volume_vs_20d",
            "gap_today",
            "dist_high_20d",
            "dist_high_50d",
        ],
    )


@dataclass
class ResearchTools:
    provider: BacktestProvider
    cache: ParquetCache
    session: date
    cutoff: datetime
    settings: Settings
    static_tickers: frozenset[str]
    archive: SocialArchive
    features: pd.DataFrame
    namespace: str = "live"
    extra_posts: dict[str, list[SocialPost]] = field(default_factory=dict)
    _static_frame: pd.DataFrame | None = field(default=None, init=False, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    def specs(self) -> list[dict[str, Any]]:
        out = []
        for name in TOOL_NAMES:
            props: dict[str, Any] = {"ticker": {"type": "string"}}
            if name in _INT_ARGS:
                props[_INT_ARGS[name]] = {"type": "integer"}
            out.append(
                {
                    "name": name,
                    "description": _DESCRIPTIONS[name],
                    "input_schema": {
                        "type": "object",
                        "properties": props,
                        "required": list(props),
                        "additionalProperties": False,
                    },
                    "strict": True,
                }
            )
        return out

    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in TOOL_NAMES:
            return {"error": "unknown_tool"}
        expected = {"ticker", *([_INT_ARGS[name]] if name in _INT_ARGS else [])}
        if not isinstance(args, dict) or set(args) != expected:
            return {"error": "invalid_arguments"}
        ticker = args["ticker"]
        if not isinstance(ticker, str) or not TICKER_RE.fullmatch(ticker):
            return {"error": "invalid_ticker"}
        cfg = self.settings.agents.research
        if name == "get_price_history":
            days = args["days"]
            if isinstance(days, bool) or not isinstance(days, int):
                return {"error": "invalid_arguments"}
            return await self._price_history(ticker, max(1, min(days, cfg.price_history_max_rows)))
        if name == "get_social_evidence":
            limit = args["limit"]
            if isinstance(limit, bool) or not isinstance(limit, int):
                return {"error": "invalid_arguments"}
            return self._social_evidence(ticker, max(1, min(limit, cfg.social_evidence_max_limit)))
        if name == "get_technicals":
            return await self._technicals(ticker)
        if name == "get_short_interest":
            return await self._short_interest(ticker)
        if name == "get_options_summary":
            return self._options_summary(ticker)
        if name == "get_earnings":
            return await self._earnings(ticker)
        return await self._factor_profile(ticker)

    @property
    def _now(self) -> datetime:
        return self.provider.clock.now

    async def _price_history(self, ticker: str, days: int) -> dict[str, Any]:
        bars = await self.provider.fetch_bars(ticker, datetime(1970, 1, 1, tzinfo=UTC), self._now)
        if not bars:
            return _missing(ticker, "no_bars")
        rows = [
            {
                "date": _bar_date(b),
                "open": b.open,
                "high": b.high,
                "low": b.low,
                "close": b.close,
                "volume": int(b.volume),
            }
            for b in bars[-days:]
        ]
        return {"ticker": ticker, "rows": rows}

    async def _technicals(self, ticker: str) -> dict[str, Any]:
        bars = await self.provider.fetch_bars(ticker, self._now - timedelta(days=120), self._now)
        if not bars:
            return _missing(ticker, "no_bars")
        return _technicals(ticker, sorted(bars, key=lambda b: b.ts))

    def _dynamic_si_rows(self, ticker: str) -> list[tuple[date, int, int]]:
        df = self.cache.read_partition("short_interest", "dynamic")
        if df.empty:
            return []
        df = df[df["ticker"] == ticker].copy()
        if df.empty:
            return []
        df["settlement_date"] = pd.to_datetime(df["settlement_date"]).dt.date
        lag = self.settings.data.finra_publication_lag_bdays
        bday = pd.offsets.CustomBusinessDay(n=lag, holidays=nyse_holidays())
        out = []
        for _, r in df.iterrows():
            settle: date = r["settlement_date"]
            available = (
                date.fromisoformat((pd.Timestamp(settle) + bday).strftime("%Y-%m-%d"))
                if lag > 0
                else settle
            )
            if available <= self.session:
                out.append((settle, int(r["si_shares"]), int(r["avg_daily_volume_20d"])))
        return out

    async def _short_interest(self, ticker: str) -> dict[str, Any]:
        n = self.settings.agents.research.si_settlements
        static = ticker in self.static_tickers
        rows: list[dict[str, Any]] = []
        if static:
            items = sorted(
                await self.provider.fetch_short_interest(ticker),
                key=lambda s: s.settlement_date,
                reverse=True,
            )[:n]
            for s in items:
                adv = _positive(s.avg_daily_volume_20d)
                rows.append(
                    {
                        "settlement_date": s.settlement_date.isoformat(),
                        "si_shares": int(s.si_shares),
                        "si_pct_float": _positive(s.si_pct_float),
                        "days_to_cover": s.si_shares / adv if adv else None,
                        "avg_daily_volume": int(adv) if adv else None,
                    }
                )
        else:
            fl = float_shares(self.cache, ticker, self.session)
            splits = known_splits(self.cache, ticker)
            items_dyn = sorted(self._dynamic_si_rows(ticker), reverse=True)[:n]
            for settle, si_shares, adv_raw in items_dyn:
                factor = math.prod(r for d, r in splits if settle < d <= self.session)
                adv = _positive(adv_raw)
                rows.append(
                    {
                        "settlement_date": settle.isoformat(),
                        "si_shares": si_shares,
                        "si_pct_float": _positive(si_shares * factor / fl) if fl else None,
                        "days_to_cover": si_shares / adv if adv else None,
                        "avg_daily_volume": int(adv) if adv else None,
                    }
                )
        if not rows:
            return _missing(ticker, "no_published_short_interest")
        keys = ("si_pct_float", "days_to_cover", "avg_daily_volume")
        missing: list[str] = [f"latest.{k}" for k in keys if rows[0][k] is None]
        missing += [
            f"settlements.{i}.{k}" for i, r in enumerate(rows) for k in keys if r[k] is None
        ]
        return {
            "ticker": ticker,
            "source": "static" if static else "dynamic",
            "latest": dict(rows[0]),
            "settlements": rows,
            "missing_fields": missing,
        }

    def _snapshot(self, ticker: str, session: date) -> OptionChain | None:
        df = self.cache.read_partition("options", f"{ticker}__{session.isoformat()}")
        return None if df.empty else _chain_from_frame(ticker, df)

    def _options_summary(self, ticker: str) -> dict[str, Any]:
        today = self._snapshot(ticker, self.session)
        if today is None or not today.quotes:
            return _missing(ticker, "no_option_snapshot")
        n = self.settings.agents.research.options_change_sessions
        earlier = self._snapshot(ticker, _session_minus(self.session, n))
        call_oi = today.total_call_oi()
        put_oi = sum(q.open_interest for q in today.quotes if q.right == "P")
        near = sum(q.open_interest for q in today.near_money_calls(0.05))
        out: dict[str, Any] = {
            "ticker": ticker,
            "snapshot_session": self.session.isoformat(),
            "spot": _positive(today.spot),
            "call_oi": call_oi,
            "put_oi": put_oi,
            "near_money_call_oi": near if today.spot > 0 else None,
            "put_call_oi_ratio": put_oi / call_oi if call_oi > 0 else None,
            "call_oi_change": None,
            "near_money_call_oi_change": None,
        }
        if earlier is not None and earlier.quotes:
            out["call_oi_change"] = call_oi - earlier.total_call_oi()
            if today.spot > 0 and earlier.spot > 0:
                out["near_money_call_oi_change"] = near - sum(
                    q.open_interest for q in earlier.near_money_calls(0.05)
                )
        return _with_missing(
            out,
            [
                "spot",
                "near_money_call_oi",
                "put_call_oi_ratio",
                "call_oi_change",
                "near_money_call_oi_change",
            ],
        )

    async def _earnings(self, ticker: str) -> dict[str, Any]:
        past = sorted(await self.provider.fetch_earnings(ticker), key=lambda e: e.report_at)
        next_date: str | None = None
        df = self.cache.read_partition("earnings", "all")
        if not df.empty:
            at = pd.to_datetime(df["report_at"], utc=True)
            future = at[(df["ticker"] == ticker) & (at > self._now)]
            if not future.empty:
                next_date = future.min().strftime("%Y-%m-%d")
        if not past and next_date is None:
            return _missing(ticker, "no_earnings")
        last = past[-1] if past else None
        out: dict[str, Any] = {
            "ticker": ticker,
            "report_date": last.report_at.astimezone(UTC).date().isoformat() if last else None,
            "actual_eps": _finite(last.actual_eps) if last else None,
            "estimate_eps": _finite(last.estimate_eps) if last else None,
            "surprise_pct": _finite(last.surprise_pct) if last else None,
            "next_report_date": next_date,
        }
        return _with_missing(
            out, ["report_date", "actual_eps", "estimate_eps", "surprise_pct", "next_report_date"]
        )

    async def _static_factors(self) -> pd.DataFrame:
        async with self._lock:
            if self._static_frame is None:
                self._static_frame = (
                    await compute_all_factors(sorted(self.static_tickers), self.provider, self._now)
                    if self.static_tickers
                    else pd.DataFrame(columns=["ticker", "factor_name", "raw_value"])
                )
            return self._static_frame

    async def _factor_profile(self, ticker: str) -> dict[str, Any]:
        static = await self._static_factors()
        own = (
            static
            if ticker in self.static_tickers
            else await compute_all_factors([ticker], self.provider, self._now)
        )
        has_options = bool(
            not self.cache.read_partition("options", f"{ticker}__{self.session.isoformat()}").empty
        )
        factors: dict[str, dict[str, Any]] = {}
        for name in FACTOR_NAMES:
            hit = own[(own["ticker"] == ticker) & (own["factor_name"] == name)]["raw_value"]
            raw = _finite(hit.iloc[-1]) if not hit.empty else None
            if name == "f5_call_oi_velocity" and not has_options:
                raw = None
            pool = [
                v
                for v in (
                    _finite(x) for x in static.loc[static["factor_name"] == name, "raw_value"]
                )
                if v is not None
            ]
            pct = sum(v <= raw for v in pool) / len(pool) if raw is not None and pool else None
            factors[name] = {"raw": raw, "percentile": pct}
        missing = [
            f"factors.{name}.{key}"
            for name, entry in factors.items()
            for key, value in entry.items()
            if value is None
        ]
        return {
            "ticker": ticker,
            "factors": factors,
            "universe_size": len(self.static_tickers),
            "missing_fields": missing,
        }

    def _social_evidence(self, ticker: str, limit: int) -> dict[str, Any]:
        since = _session_minus(
            self.session, self.settings.agents.research.social_lookback_sessions - 1
        )
        archived = self.archive.for_ticker(
            ticker, self.session, self.cutoff, limit, since_session=since, namespace=self.namespace
        )
        merged: dict[str, SocialPost] = {}
        for post in [*archived, *self.extra_posts.get(ticker, [])]:
            if post.fetched_at <= self.cutoff and post.post_id not in merged:
                merged[post.post_id] = post
        top = sorted(merged.values(), key=lambda p: (p.score, p.created_at), reverse=True)[:limit]
        chars = self.settings.agents.discovery.excerpt_chars
        posts = [
            {
                "post_id": p.post_id,
                "platform": p.platform,
                "source": p.source,
                "created_at": p.created_at.astimezone(UTC).isoformat(),
                "score": int(p.score),
                "excerpt": excerpt(p, chars),
            }
            for p in sorted(top, key=lambda p: p.created_at, reverse=True)
        ]
        features = None
        if not self.features.empty and "ticker" in self.features.columns:
            row = self.features[self.features["ticker"] == ticker]
            if not row.empty:
                features = json.loads(row.iloc[[-1]].to_json(orient="records"))[0]
        return {"ticker": ticker, "posts": posts, "features": features}
