"""投资研究总综合评估引擎模块。

基于 LangGraph 状态机统筹四维分析师并发初审、多空分析与综合评估，支持阶段检查点与执行控制。
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from contextvars import copy_context
from typing import Any, TypedDict

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import (
    ExecutionContext,
    check_execution_active,
    emit_tool_progress,
    execution_context_scope,
    execution_stage_scope,
    get_current_execution_context,
)
from fin_arbiter.core.observability import (
    build_langchain_config,
    flush_langfuse_async,
    is_langfuse_enabled,
)
from fin_arbiter.core.schema import ArbitrateStreamEvent, StockHoldingContext
from fin_arbiter.memory.service import fetch_memory_evidence_for_judge
from fin_arbiter.records.advice import check_execution_constraints
from fin_arbiter.records.context import (
    AccountBinding,
    build_stock_holding_context,
    get_current_account_binding,
)
from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.analysts.team import AnalystTeam
from fin_arbiter.research.debate.arena import DebateArena
from fin_arbiter.research.debate.schema import FullDebateRecord
from fin_arbiter.research.judgement.judge import JudgementJudge
from fin_arbiter.research.judgement.schema import (
    ArbitrationResult,
    ExecutionCheckResult,
    FinalArbitrationDecision,
)
from fin_arbiter.research.screener.engine import compute_regime_composite


def build_memory_query_context(bundle: AnalystReportsBundle) -> tuple[str | None, str | None]:
    """从分析师底稿提炼用于检索相似历史案例的行业标签与四维均衡查询文本。"""
    industry: str | None = None
    for fact in (bundle.fundamental_fact, bundle.technical_fact):
        raw_ind = getattr(fact, "industry", None) if fact is not None else None
        cleaned_ind = raw_ind.strip() if isinstance(raw_ind, str) else ""
        if cleaned_ind and cleaned_ind not in {"UNKNOWN", "脱敏行业"}:
            industry = cleaned_ind
            break

    snippets: list[str] = []
    if bundle.technical_report is not None:
        tech_parts = [
            p.strip()[:24] if idx == 0 else p.strip()[:90]
            for idx, p in enumerate((bundle.technical_report.trend_state, bundle.technical_report.summary))
            if p and p.strip()
        ]
        if tech_parts:
            snippets.append(" ".join(tech_parts))
    if bundle.fundamental_report is not None and bundle.fundamental_report.summary:
        text = bundle.fundamental_report.summary.strip()
        if text:
            snippets.append(text[:100])
    if bundle.sentiment_report is not None and bundle.sentiment_report.main_force_intent:
        text = bundle.sentiment_report.main_force_intent.strip()
        if text:
            snippets.append(text[:80])
    if bundle.news_report is not None and bundle.news_report.summary:
        text = bundle.news_report.summary.strip()
        if text:
            snippets.append(text[:60])

    combined = " ".join(snippets).strip()
    if len(combined) > 400:
        combined = combined[:400]
    return industry, combined or None


def resolve_regime_label(market_regime: dict[str, Any] | None) -> str | None:
    """从市场环境字典提取标准化的体制标签（BULLISH/NEUTRAL/BEARISH）。"""
    if not isinstance(market_regime, dict) or not market_regime:
        return None
    composite = market_regime.get("regime_composite")
    if isinstance(composite, dict):
        raw_label = composite.get("regime_label")
        if isinstance(raw_label, str) and raw_label.strip():
            return raw_label.strip().upper()
    computed = compute_regime_composite(market_regime)
    if isinstance(computed, dict):
        raw_label = computed.get("regime_label")
        if isinstance(raw_label, str) and raw_label.strip():
            return raw_label.strip().upper()
    return None


class _ArbitrationGraphState(TypedDict, total=False):
    """综合评估四阶段 LangGraph 状态数据结构。"""

    stock_code: str
    holding_context: StockHoldingContext
    include_chart: bool
    supplementary_facts: str | None
    as_of_date: str | None
    market_regime: dict[str, Any] | None
    force_refresh: bool
    start_all: float
    stage_elapsed: dict[str, float]
    bundle: AnalystReportsBundle
    debate_record: FullDebateRecord
    playbook_text: str | None
    rag_evidence_text: str | None
    memory_provenance: dict[str, Any]
    decision: FinalArbitrationDecision
    execution_check: ExecutionCheckResult
    total_elapsed: float


class FinArbiter:
    """投资研究总综合评估引擎。"""

    def __init__(
        self,
        analyst_team: AnalystTeam | None = None,
        debate_arena: DebateArena | None = None,
        judge: JudgementJudge | None = None,
        model: BaseChatModel | ChatOpenAI | None = None,
        deep_model: str | None = None,
        quick_model: str | None = None,
        checkpointer: BaseCheckpointSaver | None = None,
    ) -> None:
        self.model = model
        self.deep_model = deep_model or settings.deep_model
        self.quick_model = quick_model or settings.quick_model
        self.checkpointer: BaseCheckpointSaver = checkpointer or InMemorySaver()

        self.analyst_team = analyst_team or AnalystTeam(
            model=self.model,
            model_name=self.quick_model,
        )
        self.debate_arena = debate_arena or DebateArena(
            model=self.model,
            model_name=self.quick_model,
        )
        self.judge = judge or JudgementJudge(
            model=self.model,
            model_name=self.deep_model,
        )
        self._arbitration_graph = self._build_arbitration_graph()

    @staticmethod
    def _prepare_holding_context(
        stock_code: str,
        context: StockHoldingContext | None,
        binding: AccountBinding | None,
    ) -> StockHoldingContext:
        if binding is None and context is None:
            return StockHoldingContext(stock_code=stock_code, is_holding=False)
        if binding is None and context is not None and context.source != "ACCOUNT":
            return context
        return build_stock_holding_context(stock_code=stock_code, context=context, binding=binding)

    @staticmethod
    def _refresh_hypothetical_pnl(context: StockHoldingContext, current_price: float) -> None:
        if context.source == "ACCOUNT":
            return
        if context.is_holding and context.cost_price and context.cost_price > 0 and current_price > 0:
            context.unrealized_pnl_pct = round((current_price / context.cost_price - 1) * 100, 2)

    @staticmethod
    def _evaluate_execution_check(
        decision: FinalArbitrationDecision,
        holding_ctx: StockHoldingContext,
        binding: AccountBinding | None,
    ) -> ExecutionCheckResult:
        return check_execution_constraints(
            decision=decision,
            holding_context=holding_ctx,
            snapshot=binding.snapshot if binding is not None else None,
        )

    def _build_arbitration_graph(self) -> Any:
        """构建并编译四阶段综合评估 LangGraph 状态机。"""

        async def _node_analysts(state: _ArbitrationGraphState) -> dict[str, Any]:
            check_execution_active()
            t0 = time.perf_counter()
            stock_code = state["stock_code"]
            emit_tool_progress(
                sub_stage="analysts_start",
                stage="四维分析",
                message=f"正在并发获取 {stock_code} 四维分析数据...",
                data={"stock_code": stock_code},
            )
            tech_kwargs = {"generate_chart": True} if state.get("include_chart") else None
            analyst_kwargs: dict[str, Any] = {
                "stock_code": stock_code,
                "technical_kwargs": tech_kwargs,
            }
            if state.get("as_of_date"):
                analyst_kwargs["as_of_date"] = state["as_of_date"]
            if state.get("force_refresh"):
                analyst_kwargs["force_refresh"] = True
            with execution_stage_scope("analysts"):
                bundle: AnalystReportsBundle = await self.analyst_team.run_async(
                    **analyst_kwargs,
                )
            stage_elapsed = dict(state.get("stage_elapsed") or {})
            analysts_sec = round(time.perf_counter() - t0, 2)
            stage_elapsed["analysts"] = analysts_sec
            emit_tool_progress(
                sub_stage="analysts_done",
                stage="四维分析完成",
                message=f"四维分析汇总完成 ({analysts_sec:.1f}s)",
                data={
                    "stock_code": stock_code,
                    "elapsed": analysts_sec,
                    "elapsed_times": dict(bundle.elapsed_times),
                },
            )
            holding_ctx = state["holding_context"].model_copy(deep=True)
            if bundle.technical_fact is not None:
                self._refresh_hypothetical_pnl(holding_ctx, bundle.technical_fact.current_price)
            return {
                "bundle": bundle,
                "holding_context": holding_ctx,
                "stage_elapsed": stage_elapsed,
            }

        async def _node_debate(state: _ArbitrationGraphState) -> dict[str, Any]:
            check_execution_active()
            t1 = time.perf_counter()
            stock_code = state["stock_code"]
            emit_tool_progress(
                sub_stage="debate_start",
                stage="多空分析",
                message="正在检索历史案例并启动多空分析...",
                data={"stock_code": stock_code},
            )
            loop = asyncio.get_running_loop()
            industry, query_text = build_memory_query_context(state["bundle"])
            regime_label = resolve_regime_label(state.get("market_regime"))
            mem_ev = await loop.run_in_executor(
                None,
                copy_context().run,
                lambda: fetch_memory_evidence_for_judge(
                    stock_code,
                    industry=industry,
                    query_text=query_text,
                    current_regime=regime_label,
                ),
            )
            playbook_text = mem_ev.playbook_text
            rag_text = mem_ev.rag_text
            mem_prov_dict = mem_ev.provenance.model_dump(mode="json")

            sup_facts = state.get("supplementary_facts")
            extra_kwargs: dict[str, Any] = {}
            if sup_facts:
                extra_kwargs["supplementary_facts"] = sup_facts
            if state.get("market_regime"):
                extra_kwargs["market_regime"] = state["market_regime"]
            if rag_text:
                extra_kwargs["memory_evidence"] = rag_text
            if playbook_text:
                extra_kwargs["playbook_text"] = playbook_text
            with execution_stage_scope("debate"):
                debate_ctx = copy_context()
                debate_record: FullDebateRecord = await loop.run_in_executor(
                    None,
                    debate_ctx.run,
                    lambda: self.debate_arena.conduct_debate(
                        stock_code=stock_code,
                        bundle=state["bundle"],
                        holding_context=state["holding_context"],
                        **extra_kwargs,
                    ),
                )
            stage_elapsed = dict(state.get("stage_elapsed") or {})
            debate_sec = round(time.perf_counter() - t1, 2)
            stage_elapsed["debate"] = debate_sec
            emit_tool_progress(
                sub_stage="debate_done",
                stage="多空分析完成",
                message=f"多空分析完成（{debate_record.memo.dominant_side} · {debate_sec:.1f}s）",
                data={
                    "stock_code": stock_code,
                    "elapsed": debate_sec,
                    "dominant_side": debate_record.memo.dominant_side,
                    "debate_verdict": debate_record.memo.debate_verdict,
                },
            )
            return {
                "debate_record": debate_record,
                "playbook_text": playbook_text,
                "rag_evidence_text": rag_text,
                "memory_provenance": mem_prov_dict,
                "stage_elapsed": stage_elapsed,
            }

        async def _node_judgement(state: _ArbitrationGraphState) -> dict[str, Any]:
            check_execution_active()
            t2 = time.perf_counter()
            stock_code = state["stock_code"]
            emit_tool_progress(
                sub_stage="judgement_start",
                stage="风险评估",
                message="正在综合四维底稿与多空结论，测算评级与关键价位...",
                data={"stock_code": stock_code},
            )
            loop = asyncio.get_running_loop()
            playbook_text = state.get("playbook_text")
            rag_text = state.get("rag_evidence_text")
            mem_prov_dict = state.get("memory_provenance")
            if mem_prov_dict is None:
                industry, query_text = build_memory_query_context(state["bundle"])
                regime_label = resolve_regime_label(state.get("market_regime"))
                mem_ev = await loop.run_in_executor(
                    None,
                    copy_context().run,
                    lambda: fetch_memory_evidence_for_judge(
                        stock_code,
                        industry=industry,
                        query_text=query_text,
                        current_regime=regime_label,
                    ),
                )
                playbook_text = mem_ev.playbook_text
                rag_text = mem_ev.rag_text
                mem_prov_dict = mem_ev.provenance.model_dump(mode="json")
            sup_facts = state.get("supplementary_facts")
            extra_kwargs: dict[str, Any] = {}
            if sup_facts:
                extra_kwargs["supplementary_facts"] = sup_facts
            if playbook_text:
                extra_kwargs["playbook_text"] = playbook_text
            if state.get("market_regime"):
                extra_kwargs["market_regime"] = state["market_regime"]
            with execution_stage_scope("judgement"):
                judge_ctx = copy_context()
                decision: FinalArbitrationDecision = await loop.run_in_executor(
                    None,
                    judge_ctx.run,
                    lambda: self.judge.judge(
                        stock_code=stock_code,
                        bundle=state["bundle"],
                        debate_record=state["debate_record"],
                        holding_context=state["holding_context"],
                        current_price=state["bundle"].technical_fact.current_price,
                        memory_evidence=rag_text,
                        **extra_kwargs,
                    ),
                )
            stage_elapsed = dict(state.get("stage_elapsed") or {})
            judge_sec = round(time.perf_counter() - t2, 2)
            stage_elapsed["judgement"] = judge_sec
            emit_tool_progress(
                sub_stage="judgement_done",
                stage="风险评估完成",
                message=f"风险评估完成：{decision.rating.value} · 置信度 {decision.confidence_score} ({judge_sec:.1f}s)",
                data={
                    "stock_code": stock_code,
                    "elapsed": judge_sec,
                    "rating": decision.rating.value,
                    "confidence_score": decision.confidence_score,
                },
            )
            return {
                "playbook_text": playbook_text,
                "rag_evidence_text": rag_text,
                "memory_provenance": mem_prov_dict,
                "decision": decision,
                "stage_elapsed": stage_elapsed,
            }

        def _node_execution_check(state: _ArbitrationGraphState) -> dict[str, Any]:
            check_execution_active()
            binding = get_current_account_binding()
            exec_check = self._evaluate_execution_check(
                state["decision"],
                state["holding_context"],
                binding,
            )
            emit_tool_progress(
                sub_stage="execution_check_done",
                stage="执行约束校验",
                message=f"执行约束校验：{exec_check.status.value}",
                data={
                    "stock_code": state["stock_code"],
                    "status": exec_check.status.value,
                    "reasons": list(exec_check.reasons),
                },
            )
            return {
                "execution_check": exec_check,
                "total_elapsed": round(time.perf_counter() - state["start_all"], 2),
            }

        graph = StateGraph(_ArbitrationGraphState)
        graph.add_node("analysts", _node_analysts)
        graph.add_node("debate", _node_debate)
        graph.add_node("judgement", _node_judgement)
        graph.add_node("execution_check", _node_execution_check)
        graph.add_edge(START, "analysts")
        graph.add_edge("analysts", "debate")
        graph.add_edge("debate", "judgement")
        graph.add_edge("judgement", "execution_check")
        graph.add_edge("execution_check", END)
        return graph.compile(checkpointer=self.checkpointer)

    def _build_graph_invocation(
        self,
        *,
        stock_code: str,
        holding_context: StockHoldingContext | None,
        include_chart: bool,
        supplementary_facts: str | None,
        as_of_date: str | None,
        market_regime: dict[str, Any] | None,
        force_refresh: bool = False,
        thread_id: str | None,
        resume: bool,
    ) -> tuple[_ArbitrationGraphState | None, dict[str, Any]]:
        """构造 LangGraph 调用初始输入与检查点线程配置。"""
        if resume and thread_id:
            graph_input: _ArbitrationGraphState | None = None
        else:
            binding = get_current_account_binding()
            holding_ctx = self._prepare_holding_context(stock_code, holding_context, binding)
            graph_input = {
                "stock_code": stock_code,
                "holding_context": holding_ctx,
                "include_chart": include_chart,
                "supplementary_facts": supplementary_facts,
                "as_of_date": as_of_date,
                "market_regime": market_regime,
                "force_refresh": force_refresh,
                "start_all": time.perf_counter(),
                "stage_elapsed": {},
            }
        config = build_langchain_config(
            {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}},
            stock_code=stock_code,
            stage="arbitration",
        )
        return graph_input, config

    @staticmethod
    @contextmanager
    def _trace_scope(thread_id: str | None) -> Iterator[None]:
        """在独立调用且启用 Langfuse 时挂载临时执行上下文并在结束时异步刷新追踪。"""
        temp_ctx = (
            ExecutionContext(
                task_id=f"arbitrate-{uuid.uuid4().hex[:8]}",
                session_id=thread_id,
                enforce_budget=False,
            )
            if get_current_execution_context() is None and is_langfuse_enabled()
            else None
        )
        scope = (
            execution_context_scope(temp_ctx)
            if temp_ctx is not None
            else contextlib.nullcontext()
        )
        try:
            with scope:
                yield
        finally:
            if temp_ctx is not None:
                flush_langfuse_async()

    async def arbitrate_async(
        self,
        stock_code: str,
        holding_context: StockHoldingContext | None = None,
        include_chart: bool = False,
        *,
        supplementary_facts: str | None = None,
        as_of_date: str | None = None,
        market_regime: dict[str, Any] | None = None,
        force_refresh: bool = False,
        thread_id: str | None = None,
        resume: bool = False,
    ) -> ArbitrationResult:
        """执行异步综合评估流水线。"""
        with self._trace_scope(thread_id):
            graph_input, config = self._build_graph_invocation(
                stock_code=stock_code,
                holding_context=holding_context,
                include_chart=include_chart,
                supplementary_facts=supplementary_facts,
                as_of_date=as_of_date,
                market_regime=market_regime,
                force_refresh=force_refresh,
                thread_id=thread_id,
                resume=resume,
            )
            final_state = await self._arbitration_graph.ainvoke(graph_input, config=config)
        return ArbitrationResult(
            stock_code=stock_code,
            bundle=final_state["bundle"],
            debate_record=final_state["debate_record"],
            decision=final_state["decision"],
            holding_context=final_state["holding_context"],
            execution_check=final_state["execution_check"],
            memory_provenance=final_state.get("memory_provenance"),
            stage_elapsed=final_state["stage_elapsed"],
            total_elapsed=final_state["total_elapsed"],
        )

    async def stream_arbitrate(
        self,
        stock_code: str,
        holding_context: StockHoldingContext | None = None,
        include_chart: bool = False,
        *,
        supplementary_facts: str | None = None,
        as_of_date: str | None = None,
        market_regime: dict[str, Any] | None = None,
        thread_id: str | None = None,
        resume: bool = False,
    ) -> AsyncGenerator[ArbitrateStreamEvent]:
        """执行流式综合评估推演生成器，按阶段发射事件帧。"""
        with self._trace_scope(thread_id):
            graph_input, config = self._build_graph_invocation(
                stock_code=stock_code,
                holding_context=holding_context,
                include_chart=include_chart,
                supplementary_facts=supplementary_facts,
                as_of_date=as_of_date,
                market_regime=market_regime,
                thread_id=thread_id,
                resume=resume,
            )

            yield ArbitrateStreamEvent(
                event="stage_start",
                stage="四维分析",
                message=f"正在分析 {stock_code} 的基本面、技术面、资金面和消息面...",
            )

            collected: dict[str, Any] = {}
            async for chunk in self._arbitration_graph.astream(
                graph_input,
                config=config,
                stream_mode="updates",
            ):
                for node_name, update in chunk.items():
                    collected.update(update)
                    if node_name == "analysts":
                        bundle: AnalystReportsBundle = collected["bundle"]
                        stage_elapsed = collected["stage_elapsed"]
                        yield ArbitrateStreamEvent(
                            event="analyst_ready",
                            stage="四维分析完成",
                            message=f"四席分析师客观事实采掘完成，并发总耗时 {stage_elapsed['analysts']} 秒",
                            data={
                                "current_price": bundle.technical_fact.current_price,
                                "ma_trend": bundle.technical_fact.ma_trend,
                                "market_sentiment": bundle.sentiment_fact.market_sentiment,
                                "pe_ttm": bundle.fundamental_fact.pe_ttm,
                                "elapsed_times": bundle.elapsed_times,
                            },
                        )
                        yield ArbitrateStreamEvent(
                            event="debate_update",
                            stage="多空分析",
                            message="正在分析支持因素与风险...",
                        )
                    elif node_name == "debate":
                        debate_record: FullDebateRecord = collected["debate_record"]
                        yield ArbitrateStreamEvent(
                            event="debate_update",
                            stage="多空观点汇总",
                            message=f"多空观点汇总完成，当前多空倾向为: {debate_record.memo.dominant_side}",
                            data={
                                "dominant_side": debate_record.memo.dominant_side,
                                "consensus_strengths": debate_record.memo.consensus_strengths,
                                "consensus_risk_factors": debate_record.memo.consensus_risk_factors,
                                "debate_verdict": debate_record.memo.debate_verdict,
                            },
                        )
                        yield ArbitrateStreamEvent(
                            event="judgement_ready",
                            stage="风险评估",
                            message="综合评估人员审阅全案底稿，执行风控校验与量化价格测算...",
                        )
                    elif node_name == "execution_check":
                        if "decision" not in collected:
                            snapshot = await self._arbitration_graph.aget_state(config)
                            collected = {**snapshot.values, **collected}
                        decision: FinalArbitrationDecision = collected["decision"]
                        exec_check = collected["execution_check"]
                        mem_prov = collected.get("memory_provenance")
                        total_elapsed = collected["total_elapsed"]
                        pos_text = (
                            "维持现有持仓"
                            if decision.rating.value == "HOLD" and decision.recommended_position_pct is None
                            else f"建议仓位 {decision.recommended_position_pct}%"
                        )
                        yield ArbitrateStreamEvent(
                            event="complete",
                            stage="评估完成",
                            message=(
                                f"评估完成：评级为 {decision.rating.value}，"
                                f"{pos_text}，总耗时 {total_elapsed} 秒"
                            ),
                            data={
                                "rating": decision.rating.value,
                                "recommended_position_pct": decision.recommended_position_pct,
                                "entry_price_low": decision.entry_price_low,
                                "entry_price_high": decision.entry_price_high,
                                "target_profit_price": decision.target_profit_price,
                                "stop_loss_price": decision.stop_loss_price,
                                "risk_reward_ratio": decision.risk_reward_ratio,
                                "review_conditions": decision.review_conditions,
                                "executive_summary": decision.executive_summary,
                                "execution_check": exec_check.model_dump(mode="json"),
                                "memory_provenance": mem_prov,
                                "total_elapsed": total_elapsed,
                            },
                        )
