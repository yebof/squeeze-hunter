"""AgentSource (spec 2026-12-12 §5, §6.1): the agent pipeline behind the
DecisionSource protocol. One run per session, bounded by an internal deadline,
always ending in exactly one terminal plan record."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from typing import Any, Literal

import httpx
import pandas as pd

from squeeze_hunter.agents.aggregate import (
    aggregate_features,
    excerpts_for,
    load_history,
    top_rows,
)
from squeeze_hunter.agents.binder import SEVERITY, bind_plan, more_severe
from squeeze_hunter.agents.discovery import discover, frame_rows
from squeeze_hunter.agents.eligibility import check_eligibility
from squeeze_hunter.agents.ondemand import OnDemandDeps, admit_and_fetch, live_ondemand_deps
from squeeze_hunter.agents.portfolio import build_portfolio_request, decide_portfolio
from squeeze_hunter.agents.recheck import apply_recheck_rules, overnight_posts_for, recheck_entry
from squeeze_hunter.agents.reference import session_close
from squeeze_hunter.agents.research import research_candidates
from squeeze_hunter.agents.review import load_report, review_position, stale_review_action
from squeeze_hunter.agents.schemas import PositionReview, ResearchReport
from squeeze_hunter.agents.sim import (
    archive_start,
    factor_shortlist,
    sim_admission_reason,
    sim_social_cutoff,
    technicals_only,
)
from squeeze_hunter.agents.tools import ResearchTools
from squeeze_hunter.agents.triage import triage_posts
from squeeze_hunter.agents.universe import DynamicUniverse
from squeeze_hunter.budget.evaluation import RunCappedLedger
from squeeze_hunter.budget.ledger import BudgetLedger, estimate_input_tokens, llm_worst_case_usd
from squeeze_hunter.config import Settings
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.source import (
    PlanSlot,
    PositionAction,
    SourceContext,
    SourceOutput,
)
from squeeze_hunter.evaluation.sim_env import SimIsolationError
from squeeze_hunter.execution.agent_meta import position_source, validate_agent_meta
from squeeze_hunter.execution.exit_log import ExitLog
from squeeze_hunter.llm.client import LLMClient
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore
from squeeze_hunter.scheduler import list_job_specs
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.protocol import SocialFetchIncomplete, SocialSource
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.social.symbols import SymbolDirectory
from squeeze_hunter.social.x_posts import XPostsSource, cashtag_query
from squeeze_hunter.trading_calendar import NY, is_trading_day, next_session, previous_session

log = get_logger("agents.source")

NAMESPACE = "live"
CANDIDATE_COLUMNS = [
    "ticker",
    "score",
    "setup_type",
    "target_weight",
    "run_id",
    "report_id",
    "invalidation_price",
    "horizon_sessions",
    "conviction",
    "decision_close",
    "limit_price",
    "rationale",
]
_X_ERRORS = (httpx.HTTPError, TimeoutError, OSError)


def agent_run_start(session: date) -> datetime:
    """The scheduled agent_run start on `session` (the decision cutoff)."""
    spec = next(j for j in list_job_specs() if j["id"] == "agent_run")
    return datetime.combine(session, time(int(spec["hour"]), int(spec["minute"])), tzinfo=NY)


_PLACEHOLDER_SESSION = date(9999, 12, 31)


def _placeholder_report(ticker: str) -> ResearchReport:
    """A report at least as large as a real one for the hold estimate: an
    8000-character thesis and the longest id shapes."""
    return ResearchReport.model_validate(
        {
            "ticker": ticker,
            "no_trade": False,
            "setup_type": "Mixed",
            "conviction": 1.0,
            "thesis": "x" * 8000,
            "bull_points": [],
            "bear_points": [],
            "catalysts": [],
            "invalidation_price": 1e9,
            "horizon_sessions": 21,
            "evidence": [],
            "report_id": f"{_PLACEHOLDER_SESSION.isoformat()}_{ticker}_{'x' * 32}",
            "session": _PLACEHOLDER_SESSION,
        }
    )


def portfolio_hold_usd(
    shortlist: list[str],
    ctx: SourceContext,
    settings: Settings,
    *,
    reviews: list[PositionReview] | None = None,
    namespace: str = NAMESPACE,
) -> float:
    """Worst case of the portfolio call for the inputs known before research
    (spec §8): reserved first so research cannot starve it."""
    cfg = settings.agents
    closed = ExitLog(ctx.cache, namespace).read_closed(cfg.portfolio.closed_trades, source="agent")
    request = build_portfolio_request(
        reports=[_placeholder_report(t) for t in shortlist],
        reviews=list(reviews or []),
        book=ctx.book.positions,
        equity_usd=ctx.equity_usd,
        kill_active=ctx.kill_active,
        closed_trades=closed,
        session=_PLACEHOLDER_SESSION,
        settings=settings,
    )
    return llm_worst_case_usd(
        cfg.models.portfolio,
        estimate_input_tokens(request),
        cfg.portfolio.output_token_ceiling,
        settings.budget.prices,
    )


@dataclass
class _RunState:
    run_id: str
    session: date
    status: str = "ok"
    rows: list[dict[str, Any]] = field(default_factory=list)
    actions: dict[str, PositionAction] = field(default_factory=dict)
    held_scores: dict[str, float] = field(default_factory=dict)
    # Committed reviews of this run, by ticker.
    reviews: dict[str, PositionReview] = field(default_factory=dict)


class AgentSource:
    def __init__(
        self,
        client: LLMClient,
        ledger: BudgetLedger,
        records: RecordStore,
        *,
        mode: Literal["live", "sim"],
        reddit_x: tuple[SocialSource | None, XPostsSource | None],
        run_id_factory: Callable[[], str],
        deps: OnDemandDeps | None = None,
    ) -> None:
        if mode == "sim":
            if not records.namespace.startswith("sim-"):
                raise ValueError(
                    f"sim mode needs a sim-<run_id> namespace, got {records.namespace!r}"
                )
            if not isinstance(ledger, RunCappedLedger):
                raise ValueError("sim mode needs a RunCappedLedger charged to the evaluation grant")
        self.client = client
        self.ledger = ledger
        self.records = records
        self.mode = mode
        self.x = reddit_x[1]  # reddit_x[0] is unused live: ingest is its own job
        self.run_id_factory = run_id_factory
        self._deps = deps

    @property
    def namespace(self) -> str:
        return self.records.namespace

    @property
    def deps(self) -> OnDemandDeps:
        if self.mode == "sim":
            raise SimIsolationError("sim never fetches on-demand data")
        if self._deps is None:
            self._deps = live_ondemand_deps()
        return self._deps

    # ---------------------------------------------------------------- decide
    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput:
        if not is_trading_day(session):
            raise ValueError(f"{session} is not a trading session")
        if self.records.read_terminal_plan(session) is not None:
            # Spec §4: exactly one terminal record per session; a rerun would
            # spend again for a plan that can never be written.
            raise FileExistsError(f"agent terminal plan already written for {session}")
        cfg = ctx.settings.agents
        run_id = self.run_id_factory()
        self._backfill_not_run(session, cfg.not_run_lookback_sessions)
        state = _RunState(run_id=run_id, session=session)
        deadline_at = datetime.combine(session, time.fromisoformat(cfg.deadline_et), tzinfo=NY)
        try:
            if as_of >= deadline_at:
                state.status = "deadline"
            else:
                try:
                    await asyncio.wait_for(
                        self._pipeline(session, as_of, ctx, state),
                        (deadline_at - self._window_start(session, as_of)).total_seconds(),
                    )
                except TimeoutError:
                    state.status, state.rows = "deadline", []
        except Exception as exc:
            # Programming errors still propagate; the session keeps its one
            # terminal record so the next run does not mark it not_run.
            state.status, state.rows = f"failed:{type(exc).__name__}", []
            await self._stale_sweep(session, ctx, state)
            self._write_terminal(session, state, cfg.min_conviction)
            raise
        await self._stale_sweep(session, ctx, state)
        log.info(
            "agent_run_finished",
            session=session.isoformat(),
            status=state.status,
            rows=len(state.rows),
            run_id=run_id,
        )
        self._write_terminal(session, state, cfg.min_conviction)
        rows = state.rows if state.status == "ok" else []
        return SourceOutput(
            source="agent",
            status=state.status,
            candidates=pd.DataFrame(rows, columns=CANDIDATE_COLUMNS),
            position_actions=dict(state.actions),
            held_scores=dict(state.held_scores),
            gate_universe=frozenset(ctx.static_tickers)
            | {r["ticker"] for r in rows}
            | set(ctx.book.positions),
            score_threshold=cfg.min_conviction,
        )

    def _window_start(self, session: date, as_of: datetime) -> datetime:
        """Live runs from as_of; a sim gets the live agent_run window (its
        as_of is the end of the decision bar, after the live start)."""
        return agent_run_start(session) if self.mode == "sim" else as_of

    def _write_terminal(self, session: date, state: _RunState, threshold: float) -> None:
        self.records.write_terminal_plan(
            session,
            PlanSlot(
                source="agent",
                session=session,
                status=state.status,
                score_threshold=threshold,
                rows=state.rows if state.status == "ok" else [],
                position_actions=list(state.actions.values()),
            ),
        )

    def _backfill_not_run(self, session: date, lookback: int) -> None:
        prior: list[date] = []
        d = session
        for _ in range(lookback):
            d = previous_session(d)
            prior.append(d)
        recorded = [p for p in prior if self.records.read_terminal_plan(p) is not None]
        if not recorded:
            return  # first deployment: nothing to backfill
        newest = max(recorded)
        for p in sorted(prior):
            if p > newest:
                self.records.write_terminal_plan(
                    p,
                    PlanSlot(
                        source="agent", session=p, status="not_run", score_threshold=0.0, rows=[]
                    ),
                )
                log.warning("agent_run_not_run_backfilled", session=p.isoformat())

    # -------------------------------------------------------------- pipeline
    async def _pipeline(
        self, session: date, as_of: datetime, ctx: SourceContext, state: _RunState
    ) -> None:
        settings = ctx.settings
        cfg = settings.agents
        run_id = state.run_id
        cache = ctx.cache

        # 1) Held agent positions keep their tickers in the dynamic universe.
        held = {t for t, m in ctx.book.positions.items() if position_source(m) == "agent"}
        sim = self.mode == "sim"
        universe = DynamicUniverse(cache)
        if not sim:  # the dynamic universe only feeds live admission
            for t in sorted(held):
                universe.record(t, "held", session, run_id)
            universe.expire(
                session, held=held, ttl_sessions=cfg.universe.dynamic_ttl_days, run_id=run_id
            )
        social_cutoff = sim_social_cutoff(session) if sim else as_of
        skip_social = sim and technicals_only(session, archive_start(cache))

        # 2) Triage and aggregate this session's ingested posts.
        listed = SymbolDirectory(cache).as_of(session)
        archive = SocialArchive(cache)
        posts = (
            []
            if skip_social
            else archive.read(
                previous_session(session) + timedelta(days=1),
                session,
                cutoff=social_cutoff,
                fetched_by=frozenset({"ingest"}),
            )
        )
        features = pd.DataFrame()
        labels = []
        triage_failed: str | None = None
        if posts:
            triage = await triage_posts(
                self.client,
                self.ledger,
                self.records,
                posts=posts,
                session=session,
                run_id=run_id,
                namespace=self.namespace,
                settings=settings,
                listed=listed,
            )
            if triage.batches and len(triage.failed) == triage.batches:
                triage_failed = "budget_exhausted" if "budget" in triage.failed else "failed:triage"
            else:
                labels = triage.labels
                history = load_history(self.records, session, cfg.aggregate.history_sessions)
                features = aggregate_features(
                    posts, labels, session=session, history=history, settings=settings
                )
                if not features.empty:
                    self.records.write(
                        "social_features", session, frame_rows(features), dedup_keys=["ticker"]
                    )

        static = frozenset(ctx.static_tickers)

        def build_tools(extra: dict[str, list[SocialPost]]) -> ResearchTools:
            return ResearchTools(
                provider=BacktestProvider(
                    cache=cache,
                    clock=Clock(now=as_of),
                    finra_publication_lag_bdays=settings.data.finra_publication_lag_bdays,
                ),
                cache=cache,
                session=session,
                cutoff=social_cutoff,
                settings=settings,
                static_tickers=static,
                archive=archive,
                features=features,
                namespace=self.namespace,
                extra_posts=extra,
            )

        # A failed triage still reviews the held positions.
        if triage_failed is not None:
            await self._reviews(session, ctx, state, build_tools({}))
            state.status = triage_failed
            return

        # 3) Killswitch: reviews only, no new entries are researched.
        if ctx.kill_active:
            await self._reviews(session, ctx, state, build_tools({}))
            state.status = "killswitch"
            return

        # 4) Discovery over the top of the aggregated table; before the social
        #    archive began, a sim shortlists by factor rank instead.
        if skip_social:
            items = await factor_shortlist(
                ctx.provider,
                list(ctx.static_tickers),
                as_of,
                settings,
                top_n=cfg.simulation.factor_top_n,
                eligible=lambda t: (
                    t not in held
                    and check_eligibility(
                        t, session, cache=cache, listed=listed, cfg=settings.universe
                    ).eligible
                ),
            )
            shortlist = [item.ticker for item in items]
        else:
            shortlist = await self._discover(
                session, ctx, state, features, posts, labels, held, build_tools
            )
            if shortlist is None:
                return

        # 5) Admission and on-demand data, then X candidate checks.
        candidates: list[tuple[str, float]] = []
        extra_posts: dict[str, list[SocialPost]] = {}
        if shortlist and sim:
            eligible = self._sim_admit(shortlist, session, cache, listed, settings, run_id)
            log.info("sim_x_checks_skipped", session=session.isoformat(), run_id=run_id)
            candidates = [
                (t, close)
                for t in eligible
                if (close := session_close(cache, t, session)) is not None
            ]
        elif shortlist:
            admission = await admit_and_fetch(
                shortlist,
                session,
                now=as_of,
                cache=cache,
                settings=settings,
                listed=listed,
                static=static,
                universe=universe,
                deps=self.deps,
                run_id=run_id,
            )
            if isinstance(ctx.provider, BacktestProvider):
                ctx.provider.invalidate()
            eligible = [
                t
                for t in shortlist
                if t in admission.eligibility and admission.eligibility[t].eligible
            ]
            extra_posts = await self._x_candidate_checks(
                eligible, session, archive, settings, run_id
            )
            candidates = [
                (t, close)
                for t in eligible
                if (close := session_close(cache, t, session)) is not None
            ]
        tools = build_tools(extra_posts)
        await self._decide_tail(session, ctx, state, tools, candidates, held, listed)

    async def _discover(
        self,
        session: date,
        ctx: SourceContext,
        state: _RunState,
        features: pd.DataFrame,
        posts: list[SocialPost],
        labels: list[Any],
        held: set[str],
        build_tools: Callable[[dict[str, list[SocialPost]]], ResearchTools],
    ) -> list[str] | None:
        """Live discovery; None when it failed (status set, reviews run)."""
        settings = ctx.settings
        cfg = settings.agents
        table = top_rows(features, cfg.discovery.input_rows, exclude=held)
        excerpts = excerpts_for(
            posts,
            labels,
            [] if table.empty else list(table["ticker"]),
            per_ticker=cfg.discovery.excerpts_per_ticker,
            chars=cfg.discovery.excerpt_chars,
        )
        disc = await discover(
            self.client,
            self.ledger,
            self.records,
            table=table,
            excerpts=excerpts,
            session=session,
            run_id=state.run_id,
            namespace=self.namespace,
            settings=settings,
        )
        if disc.status != "ok":
            # Reviews still run: they never depend on discovery.
            await self._reviews(session, ctx, state, build_tools({}))
            state.status = (
                "budget_exhausted" if disc.status == "budget" else f"failed:discovery_{disc.status}"
            )
            return None
        return [item.ticker for item in disc.shortlist]

    def _sim_admit(
        self,
        shortlist: list[str],
        session: date,
        cache: Any,
        listed: frozenset[str],
        settings: Settings,
        run_id: str,
    ) -> list[str]:
        """Sim admission from the copied cache only: a cached bar on the
        session and live's eligibility checks; drops are recorded."""
        eligible: list[str] = []
        dropped: list[tuple[str, str]] = []
        for t in shortlist:
            reason = (
                sim_admission_reason(cache, t, session)
                or check_eligibility(
                    t, session, cache=cache, listed=listed, cfg=settings.universe
                ).reason
            )
            if reason is None:
                eligible.append(t)
            else:
                dropped.append((t, reason))
                log.info("sim_admission_dropped", ticker=t, reason=reason, run_id=run_id)
        if dropped:
            self.records.write(
                "agent_plan_drops",
                session,
                [
                    {"ticker": t, "reason": r, "run_id": run_id, "session": session.isoformat()}
                    for t, r in dropped
                ],
                dedup_keys=["ticker", "reason", "run_id"],
            )
        return eligible

    async def _decide_tail(
        self,
        session: date,
        ctx: SourceContext,
        state: _RunState,
        tools: ResearchTools,
        candidates: list[tuple[str, float]],
        held: set[str],
        listed: frozenset[str],
    ) -> None:
        settings = ctx.settings
        cfg = settings.agents
        run_id = state.run_id
        cache = ctx.cache

        # 6) Reviews, committed and applied one by one before anything else.
        await self._reviews(session, ctx, state, tools)
        if not candidates:
            return

        # 7) The portfolio call is reserved before research, then research
        #    runs in discovery order.
        hold = await self.ledger.reserve(
            kind="llm",
            namespace=self.namespace,
            session=session,
            stage="portfolio",
            usd=portfolio_hold_usd(
                [t for t, _ in candidates],
                ctx,
                settings,
                reviews=list(state.reviews.values()),
                namespace=self.namespace,
            ),
        )
        if hold is None:
            state.status = "budget_exhausted"
            return
        outcomes = await research_candidates(
            self.client,
            self.ledger,
            self.records,
            tools,
            candidates=candidates,
            session=session,
            run_id=run_id,
            namespace=self.namespace,
            settings=settings,
        )
        accepted: dict[str, ResearchReport] = {
            o.report.report_id: o.report
            for o in outcomes
            if o.status == "accepted" and o.report is not None
        }

        # 8) Portfolio decision and binding.
        if not accepted:
            await self.ledger.settle(hold, actual_usd=0.0, detail={"released": "portfolio_hold"})
            return
        closed = ExitLog(cache, self.namespace).read_closed(
            cfg.portfolio.closed_trades, source="agent"
        )
        result = await decide_portfolio(
            self.client,
            self.ledger,
            self.records,
            reports=list(accepted.values()),
            reviews=list(state.reviews.values()),
            book=ctx.book.positions,
            equity_usd=ctx.equity_usd,
            kill_active=ctx.kill_active,
            closed_trades=closed,
            session=session,
            run_id=run_id,
            namespace=self.namespace,
            settings=settings,
            reservation=hold,
        )
        if result.plan is None:
            state.status = (
                "budget_exhausted"
                if result.status == "budget"
                else f"failed:portfolio_{result.status}"
            )
            return
        bound = bind_plan(
            result.plan,
            accepted,
            state.reviews,
            held_agent=held,
            eligible=lambda t: (
                check_eligibility(
                    t, session, cache=cache, listed=listed, cfg=settings.universe
                ).eligible
            ),
            last_close=lambda t: session_close(cache, t, session) or math.nan,
            cfg=cfg,
            time_stop_days=settings.stops.time_stop_days,
            run_id=run_id,
            session=session,
        )
        if bound.dropped:
            self.records.write(
                "agent_plan_drops",
                session,
                [
                    {"ticker": t, "reason": r, "run_id": run_id, "session": session.isoformat()}
                    for t, r in bound.dropped
                ],
                dedup_keys=["ticker", "reason", "run_id"],
            )
        state.rows = bound.rows
        for pa in bound.position_actions:
            await self._commit_action(ctx, state, pa, conviction=None, reviewed=False)

    # --------------------------------------------------------------- reviews
    async def _reviews(
        self, session: date, ctx: SourceContext, state: _RunState, tools: ResearchTools
    ) -> None:
        settings = ctx.settings
        for t in sorted(ctx.book.positions):
            meta = ctx.book.positions[t]
            if position_source(meta) != "agent":
                continue
            rid = meta.get("report_id")
            original = load_report(self.records, rid) if isinstance(rid, str) else None
            outcome = await review_position(
                self.client,
                self.ledger,
                self.records,
                tools,
                ticker=t,
                meta=meta,
                original=original,
                session=session,
                run_id=state.run_id,
                namespace=self.namespace,
                settings=settings,
            )
            if outcome.committed and outcome.review is not None:
                state.reviews[t] = outcome.review
                action = (
                    PositionAction(
                        t, outcome.action, f"review: {outcome.review.reason}", state.run_id, session
                    )
                    if outcome.action in ("trim", "exit")
                    else None
                )
                if outcome.refresh_conviction is not None:
                    state.held_scores[t] = outcome.refresh_conviction
                await self._commit_action(
                    ctx,
                    state,
                    action,
                    conviction=outcome.refresh_conviction,
                    reviewed=True,
                    ticker=t,
                )
                continue
            stale = stale_review_action(
                t,
                meta,
                session=session,
                max_stale_sessions=settings.agents.review.max_stale_sessions,
                run_id=state.run_id,
            )
            if stale is not None:
                await self._commit_action(ctx, state, stale, conviction=None, reviewed=False)

    async def _stale_sweep(self, session: date, ctx: SourceContext, state: _RunState) -> None:
        """The stale trim is the conservative default when the agent stops
        looking (spec §5.8), so it runs on every terminal path, including a
        run that never reached the review step (review F5). No LLM call; a
        position reviewed in this run is skipped, and re-applying a trim the
        review step already committed changes nothing."""
        for t in sorted(ctx.book.positions):
            meta = ctx.book.positions[t]
            if position_source(meta) != "agent" or t in state.reviews:
                continue
            stale = stale_review_action(
                t,
                meta,
                session=session,
                max_stale_sessions=ctx.settings.agents.review.max_stale_sessions,
                run_id=state.run_id,
            )
            if stale is not None:
                await self._commit_action(ctx, state, stale, conviction=None, reviewed=False)

    async def _commit_action(
        self,
        ctx: SourceContext,
        state: _RunState,
        action: PositionAction | None,
        *,
        conviction: float | None,
        reviewed: bool,
        ticker: str | None = None,
    ) -> None:
        """Merge into the run's actions (never softening) and, when the agent
        owns decisions, apply to the position meta at once."""
        t = ticker or (action.ticker if action is not None else None)
        if t is None:
            return
        if action is not None:
            merged = more_severe(state.actions.get(t), action)
            if merged is not None:
                state.actions[t] = merged
        if self.mode == "sim":
            # Actions and scores reach the book through the runner's T+1
            # queue, never the bar's book. The review stamp is no price
            # information: it anchors the next session's stale check exactly
            # as live's stamp does, so it lands now.
            if reviewed:
                async with ctx.book.lock:
                    meta = ctx.book.positions.get(t)
                    if meta is not None:
                        meta["last_review_session"] = state.session.isoformat()
                        validate_agent_meta(meta)
            return
        if ctx.settings.decision.source != "agent":
            return  # shadow mode: recorded, not applied
        async with ctx.book.lock:
            meta = ctx.book.positions.get(t)
            if meta is None:
                return
            if action is not None and action.action != "hold":
                pending = meta.get("agent_action")
                pending_sev = (
                    SEVERITY.get(pending.get("action"), -1) if isinstance(pending, dict) else -1
                )
                if SEVERITY[action.action] > pending_sev:
                    entry: dict[str, Any] = {
                        "action": action.action,
                        "session": action.session.isoformat(),
                        "run_id": action.run_id,
                    }
                    if action.reason == "agent_review_stale":
                        entry["reason"] = action.reason
                    meta["agent_action"] = entry
            if conviction is not None:
                meta["current_score"] = float(conviction)
            if reviewed:
                meta["last_review_session"] = state.session.isoformat()
            validate_agent_meta(meta)

    async def _x_candidate_checks(
        self,
        tickers: list[str],
        session: date,
        archive: SocialArchive,
        settings: Any,
        run_id: str,
    ) -> dict[str, list[SocialPost]]:
        out: dict[str, list[SocialPost]] = {}
        if self.x is None or not settings.social.x.enabled:
            return out
        xcfg = settings.social.x
        for t in tickers:
            query = cashtag_query(t, use_operator=xcfg.use_cashtag_operator)
            try:
                posts = await self.x.search(query, session, xcfg.reads_per_candidate, run_id)
            except SocialFetchIncomplete as e:
                if e.posts:
                    archive.append(session, e.posts)
                    out[t] = list(e.posts)
                log.warning("x_candidate_checks_stopped", ticker=t, failures=e.failures)
                break
            except _X_ERRORS as e:
                log.warning("x_candidate_check_failed", ticker=t, err=repr(e))
                continue
            if posts:
                archive.append(session, posts)
                out[t] = posts
        return out

    # --------------------------------------------------------------- recheck
    async def recheck_plan(
        self,
        slot: PlanSlot,
        now: datetime,
        ctx: SourceContext,
        *,
        ref_prices: Mapping[str, float | None],
    ) -> PlanSlot:
        """Spec §5.11: recheck each planned entry before 07:58 ET on the trade
        session. Any failure, budget refusal or the deadline cancels."""
        if slot.status != "ok" or not slot.rows:
            return slot
        settings = ctx.settings
        rcfg = settings.agents.recheck
        trade_session = next_session(slot.session)
        deadline = datetime.combine(trade_session, time.fromisoformat(rcfg.deadline_et), tzinfo=NY)
        archive = SocialArchive(ctx.cache)
        after = agent_run_start(slot.session)
        decided: dict[int, dict[str, Any] | None] = {}

        async def run_all() -> None:
            for i, row in enumerate(slot.rows):
                t = str(row["ticker"])
                rid = row.get("report_id")
                report = load_report(self.records, rid) if isinstance(rid, str) else None
                posts = overnight_posts_for(
                    archive,
                    t,
                    plan_session=slot.session,
                    trade_session=trade_session,
                    after=after,
                    now=now,
                    limit=rcfg.max_overnight_posts,
                )
                result = await recheck_entry(
                    self.client,
                    self.ledger,
                    self.records,
                    row=row,
                    report=report,
                    overnight_posts=posts,
                    ref_price=ref_prices.get(t),
                    plan_session=slot.session,
                    trade_session=trade_session,
                    run_id=str(row.get("run_id") or self.run_id_factory()),
                    namespace=self.namespace,
                    settings=settings,
                )
                decided[i] = apply_recheck_rules(
                    row,
                    result,
                    ref_price=ref_prices.get(t),
                    decision_close=float(row["decision_close"]),
                    cfg=rcfg,
                )

        if now < deadline:
            try:
                await asyncio.wait_for(run_all(), (deadline - now).total_seconds())
            except TimeoutError:
                log.warning(
                    "agent_recheck_deadline",
                    trade_session=trade_session.isoformat(),
                    decided=len(decided),
                    rows=len(slot.rows),
                )
        undecided = [row for i, row in enumerate(slot.rows) if i not in decided]
        if undecided:
            self.records.write(
                "agent_rechecks",
                trade_session,
                [
                    {
                        "run_id": str(row.get("run_id") or ""),
                        "ticker": row.get("ticker"),
                        "plan_session": slot.session.isoformat(),
                        "trade_session": trade_session.isoformat(),
                        "status": "deadline",
                        "decision": "",
                        "new_weight": None,
                        "reason": "",
                        "ref_price": ref_prices.get(str(row.get("ticker"))),
                    }
                    for row in undecided
                ],
                dedup_keys=["ticker", "run_id"],
            )
        kept = [decided[i] for i in range(len(slot.rows)) if decided.get(i) is not None]
        return replace(slot, rows=[r for r in kept if r is not None])
