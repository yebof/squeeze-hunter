"""The tools an agent may call (spec 2026-12-22 reasoning §5). They only hand
out what the desk computed, do sums and open a skill; nothing here reaches the
network or changes anything."""

from __future__ import annotations

import ast
import math
import operator
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from importlib.resources import files
from typing import Any, get_args

from squeeze_hunter.agents.tools import ToolLedger
from squeeze_hunter.config import TeamMethodCfg
from squeeze_hunter.team.desk import Desk, price_on
from squeeze_hunter.team.method import STEPS, Verdict, as_verdict, conclude

SKILLS = (
    "earnings",
    "drug_trial",
    "contract_or_product",
    "deal",
    "financing",
    "crowd",
    "unexplained_volume",
)
SKILL_OF = {  # the cause of a breakout -> the page on how to judge it
    "earnings": "earnings",
    "trial": "drug_trial",
    "business": "contract_or_product",
    "deal": "deal",
    "holder": "deal",
    "financing": "financing",
    "sector": "unexplained_volume",
    "unexplained": "unexplained_volume",
}
_LOOKUPS = {
    "start_probability": "Chance of success from volatility, breakout-day rise, short interest "
    "and price, scored on past breakouts, and what pure luck would give.",
    "similar_breakouts": "The 60 past breakouts most like this one and what became of them.",
    "short_pressure": "Change of the short position, the short sellers' likely loss, "
    "volume traded since the report, borrow fee and its change.",
    "cash_and_dilution": "Cash, cash flow a month, months of cash left, convertible debt, "
    "growth of the share count, offerings filed.",
    "industry_move": "How other heavily shorted companies of the industry moved in five sessions.",
    "discussion_history": "Mentions in many forums on each of the last stored days.",
}
_DESCRIPTIONS = {
    **_LOOKUPS,
    "price_on": "Return and volume of a stock on one day, to test a headline against the move.",
    "add_up": "The decision that follows from six verdicts: probability, route, buy or not.",
    "calculate": "Plain arithmetic: numbers, + - * / ** and brackets.",
    "read_skill": "One page on how to judge a kind of news: " + ", ".join(SKILLS) + ".",
}
_BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_MAX_EXPRESSION = 200


def load_skill(name: str) -> str:
    if name not in SKILLS:
        raise ValueError(f"unknown skill {name!r}")
    return (files(__package__) / "skills" / f"{name}.md").read_text(encoding="utf-8")


def calculate(expression: str) -> float:
    """Arithmetic only: no names, no calls, no large powers."""
    if len(expression) > _MAX_EXPRESSION:
        raise ValueError("expression too long")

    def value(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return value(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, int | float):
                raise ValueError("only numbers")
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
                raise ValueError("power too large")
            return float(_BINARY[type(node.op)](left, right))
        raise ValueError("only numbers and + - * / ** are allowed")

    try:
        out = value(ast.parse(expression, mode="eval"))
    except (SyntaxError, ZeroDivisionError, OverflowError, TypeError, RecursionError) as e:
        raise ValueError(f"cannot calculate: {type(e).__name__}") from e
    if not math.isfinite(out):
        raise ValueError("no finite result")
    return out


@dataclass
class Toolbox:
    """One agent's tools. `must` are the tools it has to call for every name."""

    names: Iterable[str]
    desk: Desk
    method: TeamMethodCfg
    tools: tuple[str, ...]
    must: tuple[str, ...] = ()
    reason_known: Mapping[str, bool] = field(default_factory=dict)
    capped: Collection[str] = ()  # names whose price a deal limits
    need_skill: bool = False

    def __post_init__(self) -> None:
        self.names = list(self.names)

    # ------------------------------------------------------------------- specs
    def specs(self) -> list[dict[str, Any]]:
        return [
            {
                "name": name,
                "description": _DESCRIPTIONS[name],
                "input_schema": self._schema(name),
            }
            for name in self.tools
        ]

    def _schema(self, name: str) -> dict[str, Any]:
        ticker = {"type": "string", "enum": list(self.names)}
        props: dict[str, Any] = {"ticker": ticker}
        if name == "price_on":
            props["day"] = {"type": "string", "description": "YYYY-MM-DD"}
        elif name == "add_up":
            props |= {s: {"type": "string", "enum": list(get_args(Verdict))} for s in STEPS}
        elif name == "calculate":
            props = {"expression": {"type": "string"}}
        elif name == "read_skill":
            props = {"name": {"type": "string", "enum": list(SKILLS)}}
        return {
            "type": "object",
            "properties": props,
            "required": list(props),
            "additionalProperties": False,
        }

    # ------------------------------------------------------------------- calls
    async def call(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """A wrong call is answered with an error the model can read."""
        try:
            return self._answer(name, args)
        except (KeyError, ValueError) as e:
            return {"error": str(e) or type(e).__name__}

    def _answer(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in self.tools:
            raise ValueError(f"no tool {name!r}")
        if name == "calculate":
            return {"result": round(calculate(str(args["expression"])), 6)}
        if name == "read_skill":
            return {"skill": load_skill(str(args["name"]))}
        ticker = str(args["ticker"])
        if ticker not in self.names:
            raise ValueError(f"{ticker!r} is not one of tonight's names")
        if name == "price_on":
            return price_on(
                self.desk.bars[ticker], date.fromisoformat(str(args["day"])), self.desk.session
            )
        if name == "add_up":
            return self._add_up(ticker, args)
        return self.desk.get(name, ticker)

    def _add_up(self, ticker: str, args: dict[str, Any]) -> dict[str, Any]:
        steps: dict[str, Verdict] = {}
        for s in STEPS:
            verdict = as_verdict(args[s])
            if verdict is None:
                raise ValueError(f"{s} must be for, neutral or against")
            steps[s] = verdict
        start = self.desk.get("start_probability", ticker).get("start_probability")
        c = conclude(
            start,
            steps,
            reason_known=self.reason_known.get(ticker, False),
            capped=ticker in self.capped,
            m=self.method,
        )
        return {
            "probability": c.probability,
            "route": c.route,
            "action": "buy" if c.buy else "skip",
            "stopped_by": c.stopped_by,
        }

    # ------------------------------------------------------------- compulsory
    @staticmethod
    def _done(ledger: ToolLedger) -> set[tuple[str, str]]:
        """(tool, stock) of the calls that worked; for a page (tool, page)."""
        return {
            (r.name, str(r.args.get("ticker") or r.args.get("name", "")))
            for r in ledger.entries.values()
            if "error" not in r.result
        }

    def owed(self, ledger: ToolLedger, name: str, args: dict[str, Any]) -> bool:
        """A compulsory call that was not made yet; it costs none of the
        agent's own calls. Nor does a page: the first one may be the wrong one."""
        done = self._done(ledger)
        if name == "read_skill":
            return self.need_skill and (name, str(args.get("name"))) not in done
        ticker = str(args.get("ticker", ""))
        return name in self.must and ticker in self.names and (name, ticker) not in done

    def missing(self, ledger: ToolLedger, answer: Mapping[str, Any] | None = None) -> str | None:
        """What the agent still has to call, in words, or None. The page of a
        cause can only be asked for once an `answer` names the cause."""
        done = self._done(ledger)
        left = [
            f"{tool} for {t}" for tool in self.must for t in self.names if (tool, t) not in done
        ]
        pages = {page for name, page in done if name == "read_skill"}
        page = SKILL_OF.get(str((answer or {}).get("cause")))
        if self.need_skill and (page not in pages if page else not pages):
            left.append("read_skill for the cause you named" + (f": `{page}`" if page else ""))
        if not left:
            return None
        return (
            "Your answer cannot be used yet. Call first: "
            + "; ".join(left)
            + ". Then answer again in full."
        )
