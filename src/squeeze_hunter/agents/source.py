"""AgentSource (spec 2026-12-12 §5, §6.1): the agent pipeline behind the
DecisionSource protocol. One run per session, bounded by an internal deadline,
always ending in exactly one terminal plan record."""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from dataclasses import dataclass, field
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
from squeeze_hunter.agents.binder import bind_plan
from squeeze_hunter.agents.discovery import discover, frame_rows
from squeeze_hunter.agents.eligibility import check_eligibility
from squeeze_hunter.agents.ondemand import OnDemandDeps, admit_and_fetch, live_ondemand_deps
from squeeze_hunter.agents.portfolio import decide_portfolio
from squeeze_hunter.agents.reference import session_close
from squeeze_hunter.agents.research import research_candidates
from squeeze_hunter.agents.schemas import ResearchReport
from squeeze_hunter.agents.tools import ResearchTools
from squeeze_hunter.agents.triage import triage_posts
from squeeze_hunter.agents.universe import DynamicUniverse
from squeeze_hunter.budget.ledger import BudgetLedger
from squeeze_hunter.data.providers.backtest import BacktestProvider, Clock
from squeeze_hunter.decision.source import (
    PlanSlot,
    PositionAction,
    SourceContext,
    SourceOutput,
)
from squeeze_hunter.execution.agent_meta import position_source
from squeeze_hunter.execution.exit_log import ExitLog
from squeeze_hunter.llm.client import LLMClient
from squeeze_hunter.logging_setup import get_logger
from squeeze_hunter.records import RecordStore
from squeeze_hunter.social.archive import SocialArchive
from squeeze_hunter.social.protocol import SocialFetchIncomplete, SocialSource
from squeeze_hunter.social.schema import SocialPost
from squeeze_hunter.social.symbols import SymbolDirectory
from squeeze_hunter.social.x_posts import XPostsSource, cashtag_query
from squeeze_hunter.trading_calendar import NY, is_trading_day, previous_session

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


@dataclass
class _RunState:
    run_id: str
    status: str = "ok"
    rows: list[dict[str, Any]] = field(default_factory=list)
    actions: dict[str, PositionAction] = field(default_factory=dict)
    held_scores: dict[str, float] = field(default_factory=dict)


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
        self.client = client
        self.ledger = ledger
        self.records = records
        self.mode = mode
        self.x = reddit_x[1]  # reddit_x[0] is unused live: ingest is its own job
        self.run_id_factory = run_id_factory
        self._deps = deps

    @property
    def deps(self) -> OnDemandDeps:
        if self._deps is None:
            self._deps = live_ondemand_deps()
        return self._deps

    # ---------------------------------------------------------------- decide
    async def decide(self, session: date, as_of: datetime, ctx: SourceContext) -> SourceOutput:
        if self.mode == "sim":
            raise NotImplementedError("sim mode: Phase 6")
        if not is_trading_day(session):
            raise ValueError(f"{session} is not a trading session")
        if self.records.read_terminal_plan(session) is not None:
            # Spec §4: exactly one terminal record per session; a rerun would
            # spend again for a plan that can never be written.
            raise FileExistsError(f"agent terminal plan already written for {session}")
        cfg = ctx.settings.agents
        run_id = self.run_id_factory()
        self._backfill_not_run(session, cfg.not_run_lookback_sessions)
        state = _RunState(run_id=run_id)
        deadline_at = datetime.combine(session, time.fromisoformat(cfg.deadline_et), tzinfo=NY)
        try:
            if as_of >= deadline_at:
                state.status = "deadline"
            else:
                try:
                    await asyncio.wait_for(
                        self._pipeline(session, as_of, ctx, state),
                        (deadline_at - as_of).total_seconds(),
                    )
                except TimeoutError:
                    state.status, state.rows = "deadline", []
        except Exception as exc:
            # Programming errors still propagate; the session keeps its one
            # terminal record so the next run does not mark it not_run.
            state.status, state.rows = f"failed:{type(exc).__name__}", []
            self._write_terminal(session, state, cfg.min_conviction)
            raise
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
        universe = DynamicUniverse(cache)
        for t in sorted(held):
            universe.record(t, "held", session, run_id)
        universe.expire(
            session, held=held, ttl_sessions=cfg.universe.dynamic_ttl_days, run_id=run_id
        )

        # 2) Triage and aggregate this session's ingested posts.
        listed = SymbolDirectory(cache).as_of(session)
        archive = SocialArchive(cache)
        posts = archive.read(
            previous_session(session) + timedelta(days=1),
            session,
            cutoff=as_of,
            fetched_by=frozenset({"ingest"}),
        )
        features = pd.DataFrame()
        labels = []
        if posts:
            triage = await triage_posts(
                self.client,
                self.ledger,
                self.records,
                posts=posts,
                session=session,
                run_id=run_id,
                namespace=NAMESPACE,
                settings=settings,
                listed=listed,
            )
            if triage.batches and len(triage.failed) == triage.batches:
                state.status = "budget_exhausted" if "budget" in triage.failed else "failed:triage"
                return
            labels = triage.labels
            history = load_history(self.records, session, cfg.aggregate.history_sessions)
            features = aggregate_features(
                posts, labels, session=session, history=history, settings=settings
            )
            if not features.empty:
                self.records.write(
                    "social_features", session, frame_rows(features), dedup_keys=["ticker"]
                )

        # 3) Killswitch: no new entries are researched.
        if ctx.kill_active:
            state.status = "killswitch"
            return

        # 4) Discovery over the top of the aggregated table.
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
            run_id=run_id,
            namespace=NAMESPACE,
            settings=settings,
        )
        if disc.status != "ok":
            state.status = (
                "budget_exhausted" if disc.status == "budget" else f"failed:discovery_{disc.status}"
            )
            return
        shortlist = [s.ticker for s in disc.shortlist]

        # 5) Admission and on-demand data, then X candidate checks.
        static = frozenset(ctx.static_tickers)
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
            t for t in shortlist if t in admission.eligibility and admission.eligibility[t].eligible
        ]
        extra_posts = await self._x_candidate_checks(eligible, session, archive, settings, run_id)
        tools = ResearchTools(
            provider=BacktestProvider(
                cache=cache,
                clock=Clock(now=as_of),
                finra_publication_lag_bdays=settings.data.finra_publication_lag_bdays,
            ),
            cache=cache,
            session=session,
            cutoff=as_of,
            settings=settings,
            static_tickers=static,
            archive=archive,
            features=features,
            namespace=NAMESPACE,
            extra_posts=extra_posts,
        )

        # 7) Research every eligible candidate, in discovery order.
        candidates = [
            (t, close) for t in eligible if (close := session_close(cache, t, session)) is not None
        ]
        outcomes = await research_candidates(
            self.client,
            self.ledger,
            self.records,
            tools,
            candidates=candidates,
            session=session,
            run_id=run_id,
            namespace=NAMESPACE,
            settings=settings,
        )
        accepted: dict[str, ResearchReport] = {
            o.report.report_id: o.report
            for o in outcomes
            if o.status == "accepted" and o.report is not None
        }

        # 8) Portfolio decision and binding.
        if not accepted:
            return
        closed = ExitLog(cache, NAMESPACE).read_closed(cfg.portfolio.closed_trades, source="agent")
        result = await decide_portfolio(
            self.client,
            self.ledger,
            self.records,
            reports=list(accepted.values()),
            reviews=[],
            book=ctx.book.positions,
            equity_usd=ctx.equity_usd,
            kill_active=ctx.kill_active,
            closed_trades=closed,
            session=session,
            run_id=run_id,
            namespace=NAMESPACE,
            settings=settings,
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
            {},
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
            state.actions[pa.ticker] = pa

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
