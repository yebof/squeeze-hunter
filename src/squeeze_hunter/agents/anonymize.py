"""The anonymizing LLM client (spec 2026-12-12 §10.3): in a simulation the
model never sees a real ticker, company name or calendar date, so it cannot
recall what happened next. Tickers become stable five-letter aliases, names
`Company <ALIAS>`, dates `[S±k]` counted in NYSE sessions from the decision
session. Model output is mapped back before the pipeline reads it; the
assistant history is replayed byte-identical."""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Any

import numpy as np

from squeeze_hunter.llm.client import LLMClient, LLMRequest, LLMResponse
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.social.tickers import normalise_ticker
from squeeze_hunter.trading_calendar import nyse_holidays_dt64

log = get_logger("agents.anonymize")

ALIAS_RE = re.compile(r"^[A-Z]{5}$")
SESSION_TOKEN_RE = re.compile(r"\[S([+-]\d+)\]")
ANONYMIZE_NOTE = (
    "\n\nAnonymized inputs: every ticker is a five-letter alias, company names read "
    "'Company <ALIAS>', and dates are written [S±k], meaning k NYSE sessions from the "
    "current session [S+0]. Use the aliases and session tokens exactly as given."
)

_SETUP_TO = {"CAR": "SETUP_A", "GME": "SETUP_B", "Mixed": "SETUP_C"}
_SETUP_FROM = {v: k for k, v in _SETUP_TO.items()}
_SETUP_LINE = re.compile(r"(?m)^(setup:\s*)(CAR|GME|Mixed)\b")
_SETUP_VALUE = re.compile(r'("setup_type"\s*:\s*")(CAR|GME|Mixed)(")')
_SETUP_VALUE_BACK = re.compile(r'("setup_type"\s*:\s*")(SETUP_[ABC])(")')
_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
# One boundary for both directions; `_` separates (report ids), `$`/`.` do not.
_TOKEN = re.compile(
    r"(?P<keep>\[S[+-]\d+\]|SETUP_[ABC](?![A-Za-z0-9]))"
    r"|(?P<cash>(?<![A-Za-z0-9$])\$[A-Za-z]{1,5}(?:\.[A-Za-z])?(?![A-Za-z0-9]))"
    r"|(?P<bare>(?<![A-Za-z0-9$.])[A-Z]{1,5}(?:\.[A-Z])?(?![A-Za-z0-9]))"
)
_ALIAS_BACK = re.compile(r"(?<![A-Za-z0-9$.])[A-Z]{5}(?![A-Za-z0-9])")
_SHARE_CLASS = re.compile(
    r"(?:\s+-)?\s+(?:Class [A-Z]\s+)?(?:Common Stock|Common Shares|Ordinary Shares)$"
    r"|\s+Class [A-Z]$"
)
_CORP_SUFFIX = re.compile(
    r"(?:,? Inc\.?| Corporation| Corp\.?| Holdings| Ltd\.?| Limited| Co\.| plc)$"
)
_MIN_NAME = 4


def core_name(name: str) -> str:
    """The name without share-class phrases and corporate suffixes, stripped
    until nothing changes (NASDAQ and otherlisted formats alike)."""
    s = name.strip()
    while True:
        t = _CORP_SUFFIX.sub("", _SHARE_CLASS.sub("", s)).strip().rstrip(",")
        if t == s:
            return s
        s = t


def _busday_count(begin: date, end: date) -> int:
    return int(
        np.busday_count(np.datetime64(begin), np.datetime64(end), holidays=nyse_holidays_dt64())
    )


def session_token(d: date, session: date) -> str:
    one = timedelta(days=1)
    if d <= session:
        k = _busday_count(d + one, session + one)
        return f"[S-{k}]" if k else "[S+0]"
    return f"[S+{_busday_count(session + one, d + one)}]"


def token_date(offset: int, session: date) -> date:
    if offset == 0:
        return session
    out = np.busday_offset(
        np.datetime64(session), offset, roll="forward", holidays=nyse_holidays_dt64()
    )
    return out.astype("datetime64[D]").astype(object)


@dataclass
class AliasMap:
    salt: str
    reserved: frozenset[str]  # every real symbol; an alias never equals one
    _by_ticker: dict[str, str] = field(default_factory=dict, repr=False)
    _by_alias: dict[str, str] = field(default_factory=dict, repr=False)

    def alias(self, ticker: str) -> str:
        hit = self._by_ticker.get(ticker)
        if hit is not None:
            return hit
        n = 0
        while True:
            digest = hashlib.sha256(f"{self.salt}:{ticker}:{n}".encode()).digest()
            cand = "".join(chr(ord("A") + b % 26) for b in digest[:5])
            if cand not in self.reserved and cand not in self._by_alias and cand != "SETUP":
                break
            n += 1
        self._by_ticker[ticker] = cand
        self._by_alias[cand] = ticker
        return cand

    def ticker(self, alias: str) -> str | None:
        return self._by_alias.get(alias)


def _canon(block: Any) -> str:
    return json.dumps(block, sort_keys=True, default=str)


@dataclass
class AnonymizingLLMClient:
    inner: LLMClient
    aliases: AliasMap
    blocklist: frozenset[str]
    # Upper-case vocabulary that is never a ticker in prose (ATR, OI, RSI...);
    # agents.simulation.anonymize_keep_words.
    keep_words: frozenset[str] = frozenset()
    session: date | None = None
    universe: frozenset[str] = frozenset()
    names: dict[str, str] = field(default_factory=dict)
    _name_re: re.Pattern[str] | None = field(default=None, repr=False)
    _name_ticker: dict[str, str] = field(default_factory=dict, repr=False)
    _memo: dict[str, Any] = field(default_factory=dict, repr=False)

    def begin_session(
        self, session: date, universe: frozenset[str], names: Mapping[str, str]
    ) -> None:
        self.session = session
        self.universe = frozenset(universe)
        self.names = {t: n for t, n in names.items() if t in self.universe}
        cores: dict[str, str] = {}
        for t, n in self.names.items():
            c = core_name(str(n))
            if len(c) >= _MIN_NAME:
                cores.setdefault(c.lower(), t)
        self._name_ticker = cores
        self._name_re = (
            re.compile(
                r"(?<![A-Za-z0-9])(?:"
                + "|".join(re.escape(c) for c in sorted(cores, key=lambda c: -len(c)))
                + r")(?![A-Za-z0-9])",
                re.IGNORECASE,
            )
            if cores
            else None
        )
        log.info("anonymizer_session", session=session.isoformat(), names=len(cores))

    # -------------------------------------------------------------- forward
    def _session(self) -> date:
        if self.session is None:
            raise RuntimeError("AnonymizingLLMClient.begin_session was not called")
        return self.session

    def _date_fwd(self, m: re.Match[str]) -> str:
        try:
            d = date.fromisoformat(m.group(0))
        except ValueError:
            return m.group(0)
        return session_token(d, self._session())

    def _ticker_fwd(self, m: re.Match[str]) -> str:
        if m.group("keep") is not None:
            return m.group(0)
        tok = m.group(0)
        if self.aliases.ticker(tok) is not None:
            return tok  # already an alias (e.g. inside "Company <ALIAS>")
        cash = tok.startswith("$")
        if not cash:
            start, end = m.span()
            text = m.string
            if start > 0 and end < len(text) and text[start - 1] == text[end] == '"':
                # An exact JSON string value: a ticker even if blocklisted.
                return self.aliases.alias(tok) if tok in self.universe else tok
            if len(tok) == 1 or tok in self.keep_words:
                return tok  # S&P, AT&T, P&L; call OI, RSI(14)
        t = normalise_ticker(tok.lstrip("$"), cashtag=cash, blocklist=self.blocklist)
        if t is None or t not in self.universe:
            return tok
        return ("$" if cash else "") + self.aliases.alias(t)

    def _name_fwd(self, m: re.Match[str]) -> str:
        t = self._name_ticker[m.group(0).lower()]
        return f"Company {self.aliases.alias(t)}"

    def fwd_text(self, text: str) -> str:
        s = _SETUP_VALUE.sub(lambda m: m.group(1) + _SETUP_TO[m.group(2)] + m.group(3), text)
        s = _DATE.sub(self._date_fwd, s)
        if self._name_re is not None:
            s = self._name_re.sub(self._name_fwd, s)
        return _TOKEN.sub(self._ticker_fwd, s)

    def _fwd_value(self, value: Any, key: str | None = None) -> Any:
        if isinstance(value, dict):
            return {k: self._fwd_value(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [self._fwd_value(v, key) for v in value]
        if isinstance(value, str):
            if key == "setup_type" and value in _SETUP_TO:
                return _SETUP_TO[value]
            if value in self.universe:
                return self.aliases.alias(value)
            return self.fwd_text(value)
        return value

    def _fwd_tool_result(self, content: Any) -> Any:
        if isinstance(content, list):
            return [
                {**b, "text": self._fwd_tool_result(b["text"])} if b.get("type") == "text" else b
                for b in content
            ]
        if not isinstance(content, str):
            return content
        try:
            parsed = json.loads(content)
        except ValueError:
            return self.fwd_text(content)
        return json.dumps(self._fwd_value(parsed))

    def _fwd_block(self, block: dict[str, Any]) -> dict[str, Any]:
        kind = block.get("type")
        if kind in ("text", "commentary") and isinstance(block.get("text"), str):
            return {**block, "text": self.fwd_text(block["text"])}
        if kind == "tool_use" and isinstance(block.get("input"), dict):
            return {**block, "input": self._fwd_value(block["input"])}
        if kind == "tool_result":
            return {**block, "content": self._fwd_tool_result(block.get("content", ""))}
        return block  # reasoning, refusal, error: opaque

    def _fwd_message(self, msg: dict[str, Any]) -> dict[str, Any]:
        content = msg.get("content")
        if isinstance(content, str):
            return {**msg, "content": self.fwd_text(content)}
        if not isinstance(content, list):
            return msg
        out = []
        for block in content:
            if msg.get("role") == "assistant" and (orig := self._memo.get(_canon(block))):
                out.append(orig)  # the model's own block, byte-identical
            else:
                out.append(self._fwd_block(block))
        return {**msg, "content": out}

    def _fwd_schema(self, node: Any, prop: str | None = None) -> Any:
        """Setup labels in enums become SETUP_*; a `post_id` enum (returned post
        ids, spec §5.7) is forwarded like the tool results that returned them.
        Every other enum literal stays as written: a literal such as "post"
        must not meet the company-name rewrite."""
        if isinstance(node, dict):
            out: dict[str, Any] = {}
            for k, v in node.items():
                if k == "enum" and isinstance(v, list):
                    out[k] = [self._fwd_enum_value(x, prop) for x in v]
                elif k == "description" and isinstance(v, str):
                    out[k] = self.fwd_text(v)
                elif k == "properties" and isinstance(v, dict):
                    out[k] = {name: self._fwd_schema(sub, name) for name, sub in v.items()}
                else:
                    out[k] = self._fwd_schema(v, prop)
            return out
        if isinstance(node, list):
            return [self._fwd_schema(v, prop) for v in node]
        return node

    def _fwd_enum_value(self, value: Any, prop: str | None) -> Any:
        if not isinstance(value, str):
            return value
        if prop == "post_id":
            return self._fwd_value(value, "post_id")
        return _SETUP_TO.get(value, value)

    def _fwd_system(self, system: str) -> str:
        s = _SETUP_LINE.sub(lambda m: m.group(1) + _SETUP_TO[m.group(2)], system)
        return self.fwd_text(s) + ANONYMIZE_NOTE

    # -------------------------------------------------------------- reverse
    def back_text(self, text: str) -> str:
        session = self._session()
        s = _SETUP_VALUE_BACK.sub(lambda m: m.group(1) + _SETUP_FROM[m.group(2)] + m.group(3), text)
        s = SESSION_TOKEN_RE.sub(lambda m: token_date(int(m.group(1)), session).isoformat(), s)
        return _ALIAS_BACK.sub(lambda m: self.aliases.ticker(m.group(0)) or m.group(0), s)

    def _back_value(self, value: Any, key: str | None = None) -> Any:
        if isinstance(value, dict):
            return {k: self._back_value(v, k) for k, v in value.items()}
        if isinstance(value, list):
            return [self._back_value(v, key) for v in value]
        if isinstance(value, str):
            if key == "setup_type" and value in _SETUP_FROM:
                return _SETUP_FROM[value]
            return self.back_text(value)
        return value

    def _back_block(self, block: dict[str, Any]) -> dict[str, Any]:
        kind = block.get("type")
        if kind in ("text", "commentary") and isinstance(block.get("text"), str):
            return {**block, "text": self.back_text(block["text"])}
        if kind == "tool_use" and isinstance(block.get("input"), dict):
            return {**block, "input": self._back_value(block["input"])}
        return block

    # ---------------------------------------------------------------- create
    async def create(self, request: LLMRequest) -> LLMResponse:
        self._session()
        sent = replace(
            request,
            system=self._fwd_system(request.system),
            messages=[self._fwd_message(m) for m in request.messages],
            tools=[self._fwd_schema(copy.deepcopy(t)) for t in request.tools],
            output_schema=(
                None
                if request.output_schema is None
                else self._fwd_schema(copy.deepcopy(request.output_schema))
            ),
        )
        resp = await self.inner.create(sent)
        content = []
        for block in resp.content:
            mapped = self._back_block(block)
            self._memo[_canon(mapped)] = block
            content.append(mapped)
        return replace(resp, content=content)


__all__ = [
    "ALIAS_RE",
    "ANONYMIZE_NOTE",
    "SESSION_TOKEN_RE",
    "AliasMap",
    "AnonymizingLLMClient",
    "core_name",
    "session_token",
    "token_date",
]
