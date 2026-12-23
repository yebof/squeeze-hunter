"""How verdicts become a decision (spec 2026-12-22 reasoning §4).

One place for every limit and for the one rule. The tools, the check of the
manager's answer, the scoreboard and the replay of old evenings all use it, so
a changed limit means the same thing everywhere."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, get_args

from pydantic import BaseModel

from squeeze_hunter.config import TeamCfg, TeamMethodCfg

Verdict = Literal["for", "neutral", "against"]
Route = Literal["squeeze", "rerating", "none"]
Setup = Literal["strong", "fair", "weak"]
REASON_UNKNOWN = "reason_unknown"  # nobody could look for a reason tonight
STEPS = ("fuel", "pressure", "ignition", "demand", "supply", "room")
TECHNICAL_STEPS = ("volatility", "breakout_day", "follow_through", "extension")
_ORDER: dict[Verdict, int] = {"against": 0, "neutral": 1, "for": 2}


def stricter(a: Verdict, b: Verdict) -> Verdict:
    return min(a, b, key=_ORDER.__getitem__)


def as_verdict(value: object) -> Verdict | None:
    for v in get_args(Verdict):
        if v == value:
            return v
    return None


def limit_facts(part: BaseModel, *names: str) -> dict[str, Any]:
    """Limits in force for a packet, all of a config part without `names`: a
    prompt that repeated the numbers would go on asking for the old one after a
    change."""
    return {f"limits.{n}": getattr(part, n) for n in names or type(part).model_fields}


def success_facts(cfg: TeamCfg) -> dict[str, Any]:
    """Within how many sessions, and before which fall, a stock has to double."""
    return limit_facts(cfg.score, "horizon") | limit_facts(cfg.exits, "stop")


def _at_least(value: Any, limit: float) -> bool:
    return value is not None and value >= limit


def _below(value: Any, limit: float) -> bool:
    return value is not None and value < limit


# ------------------------------------------------------------- the chart
def technical_steps(facts: Mapping[str, Any], m: TeamMethodCfg) -> dict[str, Verdict]:
    """Verdicts that follow from numbers alone; an unknown number is neutral."""
    vol, day = facts.get("daily_volatility_60"), facts.get("breakout_day_return")
    since, high = facts.get("volume_ratio_since"), facts.get("close_to_60_day_high")
    out: dict[str, Verdict] = dict.fromkeys(TECHNICAL_STEPS, "neutral")
    if _below(vol, m.volatility_calm) or _at_least(vol, m.volatility_wild):
        out["volatility"] = "against"
    elif _below(vol, m.volatility_lively):
        out["volatility"] = "for"
    if _below(day, m.day_quiet):
        out["breakout_day"] = "against"
    elif _below(day, m.day_wild):
        out["breakout_day"] = "for"
    if since is not None and high is not None:  # not on the day itself
        if since < m.follow_weak or high < m.follow_floor:
            out["follow_through"] = "against"
        elif since >= m.follow_strong and high >= 1:
            out["follow_through"] = "for"
    if _at_least(facts.get("above_average_20"), m.extended):
        out["extension"] = "against"
    return out


def setup_of(verdicts: Mapping[str, Verdict]) -> Setup:
    good, bad = _count(verdicts, "for"), _count(verdicts, "against")
    if bad >= 2:
        return "weak"
    return "strong" if good >= 2 and bad == 0 else "fair"


def _count(verdicts: Mapping[str, Verdict], which: Verdict) -> int:
    return sum(v == which for v in verdicts.values())


# ------------------------------------------------------------- the six steps
def fuel(si_pct: float | None, shorts_loss: float | None, m: TeamMethodCfg) -> Verdict:
    heavy, under_water = _at_least(si_pct, m.fuel_si), _at_least(shorts_loss, m.fuel_loss)
    return "for" if heavy or under_water else "neutral"


def pressure(fee_pct: float | None, m: TeamMethodCfg) -> Verdict:
    """Cheap borrowing is no fault, but nobody is forced to buy."""
    return "for" if _at_least(fee_pct, m.scarce_fee_pct) else "neutral"


def ignition(reason: Mapping[str, Any] | None) -> Verdict:
    """`reason`: the breakout-reason card's steps; None when it is unknown."""
    if reason is None:
        return "neutral"
    if (
        reason["cause"] == "unexplained"
        or reason["short_thesis"] == "untouched"
        or reason["lasting"] == "no"
    ):
        return "against"
    return "for" if reason["lasting"] == "yes" else "neutral"


def demand(talk: Mapping[str, Any] | None, mention_jump: float | None, m: TeamMethodCfg) -> Verdict:
    if talk is not None and (talk["stage"] == "euphoric" or talk["origin"] == "coordinated"):
        return "against"
    if talk is not None and talk["stage"] == "spreading":
        return "for"
    return "for" if _at_least(mention_jump, m.mention_jump) else "neutral"


def supply(money: Mapping[str, Any], sign: str | None, m: TeamMethodCfg) -> Verdict:
    """`sign`: whether the headlines point to new shares (yes, no, unclear)."""
    months, offerings = money.get("months_of_cash"), money.get("offerings_90d")
    if sign == "yes" or _below(months, m.cash_low_months) or _at_least(offerings, 1):
        return "against"
    return "neutral"  # being rich is no reason to double


def room(setup: str | None, capped: bool) -> Verdict:
    if capped or setup == "weak":
        return "against"
    return "for" if setup == "strong" else "neutral"


@dataclass(frozen=True)
class Evidence:
    """All that the verdicts of one stock rest on. Stored with the decision, so
    that a changed limit can be replayed on old evenings."""

    start: float | None = None
    si_pct: float | None = None
    shorts_loss: float | None = None
    fee_pct: float | None = None
    mention_jump: float | None = None
    money: dict[str, Any] = field(default_factory=dict)
    reason: dict[str, Any] | None = None  # the breakout-reason steps
    silent: bool = False  # nothing was published at all
    talk: dict[str, Any] | None = None  # stage and origin
    chart: dict[str, Any] | None = None  # the technical numbers; None without a card
    shape: Verdict = "neutral"
    # Where an agent was stricter than the script: step -> its verdict.
    chart_stricter: dict[str, Verdict] = field(default_factory=dict)
    stricter: dict[str, Verdict] = field(default_factory=dict)


def chart_setup(e: Evidence, m: TeamMethodCfg) -> Setup | None:
    if e.chart is None:
        return None
    steps = technical_steps(e.chart, m)
    for name, verdict in e.chart_stricter.items():
        steps[name] = stricter(steps[name], verdict)
    return setup_of(steps | {"shape": e.shape})


def scripted_steps(e: Evidence, m: TeamMethodCfg) -> dict[str, Verdict]:
    """The six verdicts before the manager's own."""
    return {
        "fuel": fuel(e.si_pct, e.shorts_loss, m),
        "pressure": pressure(e.fee_pct, m),
        "ignition": "against" if e.silent else ignition(e.reason),
        "demand": demand(e.talk, e.mention_jump, m),
        "supply": supply(e.money, e.reason["supply"] if e.reason else None, m),
        "room": room(chart_setup(e, m), is_capped(e)),
    }


def is_capped(e: Evidence) -> bool:
    """Whether an agreed or offered deal limits the price; unknown is no."""
    return e.reason is not None and bool(e.reason.get("capped"))


def reason_known(e: Evidence) -> bool:
    """Whether somebody could look for a reason; that there is none is known too."""
    return e.reason is not None or e.silent


def replay(e: Evidence, m: TeamMethodCfg) -> Conclusion:
    """What the rule, with the manager's own caution, says under `m`."""
    steps = scripted_steps(e, m)
    for name, verdict in e.stricter.items():
        steps[name] = stricter(steps[name], verdict)
    return conclude(e.start, steps, reason_known=reason_known(e), capped=is_capped(e), m=m)


# ------------------------------------------------------------------- the rule
@dataclass(frozen=True)
class Conclusion:
    probability: float | None
    route: Route
    buy: bool
    stopped_by: list[str] = field(default_factory=list)  # empty for a buy


def conclude(
    start: float | None,
    steps: Mapping[str, Verdict],
    *,
    reason_known: bool,
    capped: bool,
    m: TeamMethodCfg,
) -> Conclusion:
    """The rule of spec §4.4. `stopped_by` names every step that would have to
    be different, so that a missed winner can be traced to it."""
    if start is None:
        return Conclusion(None, "none", False, ["no_start"])
    route: Route = "none"
    if steps["pressure"] == "for":
        route = "squeeze"
    elif reason_known and steps["ignition"] != "against":
        route = "rerating"
    against = [s for s in STEPS if steps[s] == "against"]
    p = start + m.points * (_count(steps, "for") - len(against))
    p = round(min(0.99, max(0.01, p)), 3)
    stopped: list[str] = []
    if route == "none" and m.need_route:
        # An outage is no verdict on the stock; the evening is tried again.
        stopped.append("no_route" if reason_known else REASON_UNKNOWN)
    if capped:  # at an offered price it cannot double, however good the news
        stopped.append("capped")
    if len(against) > m.max_against:
        stopped += against
    if p < m.min_probability:
        stopped.append("low_probability")
    return Conclusion(p, route, not stopped, stopped)
