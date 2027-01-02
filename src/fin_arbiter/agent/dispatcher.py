"""投资研究主控智能体。

基于 LangChain 原生工具编排实现意图研判、并发选股评估与权威结果渲染。
"""

import asyncio
import contextvars
import logging
import re
import time
import uuid
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, wrap_tool_call
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError

from fin_arbiter.agent.compaction import build_context_middlewares
from fin_arbiter.agent.formatters import _format_portfolio_plan, render_final_answer
from fin_arbiter.agent.schema import (
    CodeBlock,
    DispatchArtifacts,
    DispatchResponse,
    DispatchStreamEvent,
    ScreenerFailureResult,
    ThinkingStep,
    ToolCallRecord,
)
from fin_arbiter.agent.session_context import (
    DispatcherAgentState,
    assemble_session_messages,
    is_real_user_msg,
    msg_role,
)
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import (
    ExecutionContext,
    ExecutionControlSignal,
    emit_tool_progress,
    execution_context_scope,
    execution_stage_scope,
    get_current_execution_context,
    progress_emitter_scope,
    tool_call_scope,
)
from fin_arbiter.core.llm import get_chat_model
from fin_arbiter.core.observability import build_langchain_config, flush_langfuse_async
from fin_arbiter.core.token_budget import (
    ContextBreakdownItem,
    ContextBudget,
    ContextWindowSnapshot,
    TokenUsageSummary,
    estimate_message_token_parts,
    estimate_model_input_tokens,
    estimate_tool_definitions_tokens,
)
from fin_arbiter.records.advice import (
    check_aggregate_cash_constraints,
    check_execution_constraints,
)
from fin_arbiter.records.context import AccountBinding, get_current_account_binding
from fin_arbiter.records.schema import AccountPositionsSnapshot
from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.data.web_search import WebSearchResult
from fin_arbiter.research.fact_store import (
    SessionFactStore,
    fact_reuse_scope,
    get_current_fact_store,
    get_thread_fact_store,
)
from fin_arbiter.research.judgement.portfolio_manager import (
    PortfolioManagerAgent,
    StockVerdictInput,
    build_limit_buy_orders,
)
from fin_arbiter.research.judgement.schema import ArbitrationResult
from fin_arbiter.research.sandbox import PythonAnalysisResult
from fin_arbiter.research.screener.schema import ScreeningResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是 FinArbiter 投资研究助手，自主规划并组合可用工具完成用户的投研、选股、持仓与量化分析诉求。

【工作底线】：
- 事实真实：严禁编造未获取的行情、财报、持仓与日期；如实展示数据日期与缺失项，工具失败时直接说明原因。
- 忠实约束：保留用户明确提出的筛选条件与硬限制，不擅自放宽或篡改。
- 职责边界：买卖评级、仓位与价位计划由 arbitrate_stock 产出，正文基于其返回参数陈述，不另行改写交易数值；沙箱仅用于数值计算与自定义绘图，不替代历史回测。
- 高效收敛：个股近期动态、行业催化与外盘传导优先通过 run_analysts 获取垂直财经资讯；若 web_search 可用且需追查涨跌或事件归因，同类主题收敛在 1~2 次内，信息不足时如实说明边界直接作答。
- 横向对比：当四维分析显示个股与所属板块资金或走势明显背离时，主动对比 2~3 只同行业可比标的的同期涨跌幅，区分板块普跌与个股定向受损。
- 表格与图表分工：静态少项数值对比（如少量关键价位或有限仓位情景枚举）直接以 Markdown 表格呈现；run_python_analysis 绘图用于时间序列走势（收盘价与均线叠加关键价位参考线）、多标的归一化收益对比、多维分布/相关性/资金流时序以及用户明确要求作图的场景。
- 图表原位嵌入：当 run_python_analysis 返回生成图表的 Markdown 图片语法（`![图注](/api/v1/dispatch/sandbox-charts/...)`）时，在正文对应分析段落处直接写入该图片语法展示，由前端原位渲染。
- 过程简明：发起工具调用前，先用 1~2 句简明中文说明当前判断与下一步行动。
"""

_THINK_TAG_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_INTERNAL_TOKEN_RE = re.compile(r"<｜[^>]+｜>.*?(?:</｜[^>]+｜>|$)", re.DOTALL)


def _extract_thinking_and_text(ai_msg: Any) -> tuple[str, str]:
    """拆解模型响应中的推理文本与对外可见正文。"""
    thinking_parts: list[str] = []
    extra = getattr(ai_msg, "additional_kwargs", None)
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                thinking_parts.append(val.strip())

    raw_content = getattr(ai_msg, "content", "")
    text_parts: list[str] = []
    if isinstance(raw_content, str):
        if raw_content:
            text_parts.append(raw_content)
    elif isinstance(raw_content, list):
        for item in raw_content:
            if isinstance(item, str):
                if item:
                    text_parts.append(item)
            elif isinstance(item, dict):
                block_type = str(item.get("type") or "").lower()
                if block_type in {"thinking", "reasoning"}:
                    block_val = item.get("thinking") or item.get("reasoning") or item.get("text")
                    if isinstance(block_val, str) and block_val.strip():
                        thinking_parts.append(block_val.strip())
                elif isinstance(item.get("text"), str):
                    text_parts.append(item["text"])

    combined_text = "\n".join(text_parts)
    for match in _THINK_TAG_RE.finditer(combined_text):
        snippet = match.group(1).strip()
        if snippet:
            thinking_parts.append(snippet)

    visible = _THINK_TAG_RE.sub("", combined_text)
    visible = _INTERNAL_TOKEN_RE.sub("", visible).strip()
    reasoning = "\n".join(dict.fromkeys(thinking_parts))
    return reasoning, visible


def _build_python_code_blocks(tool_calls: list[dict[str, Any]]) -> list[CodeBlock]:
    """从本轮工具调用中提取沙箱待执行的 Python 脚本。"""
    blocks: list[CodeBlock] = []
    for tc in tool_calls:
        if tc.get("name") != "run_python_analysis":
            continue
        args = tc.get("args") or {}
        code = str(args.get("code") or "")
        if code.strip():
            blocks.append(
                CodeBlock(
                    title=str(args.get("title") or "量化计算分析"),
                    language="python",
                    code=code,
                )
            )
    return blocks


def _apply_account_final_checks(artifacts: DispatchArtifacts) -> None:
    """在生成终稿前补齐账户快照并对多标的增配执行合并现金校验。"""
    binding = get_current_account_binding()
    if binding is None:
        return
    if artifacts.account_positions is None:
        artifacts.account_positions = binding.snapshot
    if artifacts.arbitration_reports:
        check_aggregate_cash_constraints(artifacts.arbitration_reports, binding.cash)


def _record_tool_artifact(
    tc_name: str,
    text_summary: str,
    artifact_obj: Any,
    record: ToolCallRecord,
    artifacts: DispatchArtifacts,
) -> ScreenerFailureResult | None:
    """将工具返回的 artifact 写入结构化产物集合。"""
    if isinstance(artifact_obj, ScreenerFailureResult):
        artifacts.screener_failure = artifact_obj
        return artifact_obj
    if tc_name == "resolve_stock_code" and isinstance(artifact_obj, list):
        artifacts.resolved_stocks.extend(artifact_obj)
    elif tc_name == "filter_stocks":
        if isinstance(artifact_obj, ScreeningResult):
            artifacts.screening_candidates = artifact_obj.candidates
            if artifact_obj.summary and artifact_obj.summary not in artifacts.screening_summaries:
                artifacts.screening_summaries.append(artifact_obj.summary)
        elif isinstance(artifact_obj, list):
            artifacts.screening_candidates = artifact_obj
            if text_summary and text_summary not in artifacts.screening_summaries:
                artifacts.screening_summaries.append(text_summary)
    elif tc_name == "get_account_positions" and isinstance(artifact_obj, AccountPositionsSnapshot):
        artifacts.account_positions = artifact_obj
    elif tc_name == "run_analysts" and artifact_obj is not None:
        artifacts.analyst_bundles.append(artifact_obj)
    elif tc_name == "web_search" and isinstance(artifact_obj, WebSearchResult):
        artifacts.web_search_results.append(artifact_obj)
    elif tc_name == "run_python_analysis" and isinstance(artifact_obj, PythonAnalysisResult):
        artifacts.analysis_results.append(artifact_obj)
    elif tc_name == "arbitrate_stock":
        if artifact_obj is not None:
            artifacts.arbitration_reports.append(artifact_obj)
        else:
            artifacts.failed_arbitrations.append(record)
    return None


def _build_analyst_card_rows(bundle: AnalystReportsBundle) -> list[dict[str, Any]]:
    dims = (
        ("technical", "技术面分析", bundle.technical_report),
        ("fundamental", "基本面分析", bundle.fundamental_report),
        ("sentiment", "资金与情绪面", bundle.sentiment_report),
        ("news", "消息面分析", bundle.news_report),
    )
    rows: list[dict[str, Any]] = []
    for dim, label, report in dims:
        if report is None:
            continue
        elapsed = (bundle.elapsed_times or {}).get(dim)
        rows.append(
            {
                "dimension": dim,
                "label": label,
                "elapsed": elapsed,
                "summary": str(getattr(report, "summary", "") or ""),
            }
        )
    return rows


def _build_tool_done_card(
    tc_name: str,
    artifact_obj: Any,
    fargs: dict[str, Any],
) -> dict[str, Any] | None:
    if tc_name == "web_search" and isinstance(artifact_obj, WebSearchResult):
        return {
            "type": "web_search_facts",
            "query": artifact_obj.query,
            "provider": artifact_obj.provider,
            "start_date": artifact_obj.start_date,
            "end_date": artifact_obj.end_date,
            "facts": [f.model_dump(mode="json") for f in artifact_obj.facts],
            "limitations": list(artifact_obj.limitations),
        }
    if tc_name == "run_python_analysis" and isinstance(artifact_obj, PythonAnalysisResult):
        return {
            "type": "python_analysis",
            "title": artifact_obj.title,
            "code": artifact_obj.code or str(fargs.get("code") or ""),
            "status": artifact_obj.status,
            "stdout": artifact_obj.stdout,
            "structured_output": artifact_obj.structured_output,
            "charts": [c.model_dump(mode="json") for c in artifact_obj.charts],
            "staged_files": list(artifact_obj.staged_files),
            "warnings": list(artifact_obj.warnings),
        }
    if tc_name == "arbitrate_stock" and isinstance(artifact_obj, ArbitrationResult):
        dec = artifact_obj.decision
        memo = artifact_obj.debate_record.memo
        chk = artifact_obj.execution_check
        return {
            "type": "arbitration_summary",
            "stock_code": artifact_obj.stock_code,
            "rating": dec.rating.value,
            "confidence_score": dec.confidence_score,
            "current_price": dec.current_price,
            "dominant_side": memo.dominant_side,
            "debate_verdict": memo.debate_verdict,
            "bullish_arguments": list(memo.bullish_arguments),
            "bearish_arguments": list(memo.bearish_arguments),
            "stage_elapsed": dict(artifact_obj.stage_elapsed),
            "total_elapsed": artifact_obj.total_elapsed,
            "executive_summary": dec.executive_summary,
            "execution_check": (
                {"status": chk.status.value, "reasons": list(chk.reasons)}
                if chk is not None
                else None
            ),
            "analysts": _build_analyst_card_rows(artifact_obj.bundle),
        }
    if tc_name == "run_analysts" and isinstance(artifact_obj, AnalystReportsBundle):
        return {
            "type": "analysts_summary",
            "stock_code": artifact_obj.stock_code,
            "elapsed_times": dict(artifact_obj.elapsed_times),
            "total_elapsed": artifact_obj.total_elapsed,
            "analysts": _build_analyst_card_rows(artifact_obj),
        }
    if tc_name == "filter_stocks" and isinstance(artifact_obj, ScreeningResult):
        return {
            "type": "screener_summary",
            "candidate_count": len(artifact_obj.candidates),
            "summary": artifact_obj.summary,
            "candidates": [
                {
                    "stock_code": c.stock_code,
                    "stock_name": c.stock_name,
                    "current_price": c.current_price,
                    "pct_change_1d": c.pct_change_1d,
                    "pe_ttm": c.pe_ttm,
                }
                for c in artifact_obj.candidates[:10]
            ],
        }
    return None


@dataclass
class _ActivePMSession:
    """单次对话内共享的 PM 前置配置状态容器。"""

    artifacts: DispatchArtifacts
    active_ctx: ExecutionContext
    screening_market_breadth: dict[str, Any] | None = None
    last_evaluated_sig: tuple[tuple[str, str, int], ...] | None = None
    injected_summary: str | None = None


_CURRENT_PM_SESSION: contextvars.ContextVar[_ActivePMSession | None] = contextvars.ContextVar(
    "fin_arbiter_current_pm_session",
    default=None,
)


@contextmanager
def _pm_session_scope(session: _ActivePMSession) -> Iterator[None]:
    token = _CURRENT_PM_SESSION.set(session)
    try:
        yield
    finally:
        _CURRENT_PM_SESSION.reset(token)


def _reports_signature(artifacts: DispatchArtifacts) -> tuple[tuple[str, str, int], ...]:
    return tuple(
        (normalize_stock_code(r.stock_code), r.decision.rating.value, id(r))
        for r in artifacts.arbitration_reports
    )


def _apply_portfolio_plan_to_reports(
    artifacts: DispatchArtifacts,
    binding: AccountBinding,
) -> None:
    """将 PM 配权结果回写至各标的裁决建议仓位与执行约束校验。"""
    plan = artifacts.portfolio_plan
    if plan is None:
        return
    orders_by_code = {
        normalize_stock_code(order.stock_code): order for order in plan.orders
    }
    for idx, report in enumerate(artifacts.arbitration_reports):
        norm_code = normalize_stock_code(report.stock_code)
        order = orders_by_code.get(norm_code)
        if order is None:
            continue
        pm_note = f"[PM组合配权:{order.action} {order.target_position_pct:.2f}%]"
        if order.rationale.strip():
            pm_note = f"{pm_note} {order.rationale.strip()}"
        orig_rationale = (report.decision.position_sizing_rationale or "").strip()
        if orig_rationale and not orig_rationale.startswith("[PM组合配权:"):
            merged_rationale = f"{pm_note}；{orig_rationale}"
        else:
            merged_rationale = pm_note

        updated_decision = report.decision.model_copy(
            update={
                "recommended_position_pct": round(float(order.target_position_pct), 2),
                "pm_action": order.action,
                "position_sizing_rationale": merged_rationale,
            }
        )
        updated_check = check_execution_constraints(
            decision=updated_decision,
            holding_context=report.holding_context,
            snapshot=binding.snapshot,
        )
        artifacts.arbitration_reports[idx] = report.model_copy(
            update={
                "decision": updated_decision,
                "execution_check": updated_check,
            }
        )


def _build_tool_call_scope_middleware() -> Any:
    @wrap_tool_call(state_schema=DispatcherAgentState)
    async def _bind_tool_call_scope(request: Any, handler: Any) -> Any:
        tc = getattr(request, "tool_call", None) or {}
        with tool_call_scope(str(tc.get("id") or ""), str(tc.get("name") or "")):
            return await handler(request)

    return _bind_tool_call_scope


_CATEGORY_LABELS: tuple[tuple[str, str], ...] = (
    ("tool_results", "工具结果"),
    ("system_prompt", "系统提示"),
    ("tool_definitions", "工具定义"),
    ("anchors_and_summary", "锚点与摘要"),
    ("assistant_reply", "助手回复"),
    ("user_messages", "用户消息"),
    ("assistant_thinking", "助手思考"),
)


def _context_window(
    messages: Sequence[Any],
    tools: Sequence[Any],
    *,
    system_message: Any = None,
    budget: ContextBudget | None = None,
    tool_tokens: int | None = None,
    model_name: str | None = None,
    token_usage: TokenUsageSummary | None = None,
    raw_messages: Sequence[Any] | None = None,
    folded_tool_groups_count: int = 0,
    compaction_count: int = 0,
) -> ContextWindowSnapshot:
    """按主控实际消息和工具定义估算输入并生成分类明细，供调用前检查和回复后展示。"""
    est = estimate_model_input_tokens(
        messages=messages,
        system_message=system_message,
        tools=tools,
        tool_tokens=tool_tokens,
        budget=budget,
    )

    cat_tokens: dict[str, int] = {}
    cat_counts: dict[str, int] = {}

    def _add_cat(key: str, tok: int, cnt: int = 0) -> None:
        if tok > 0 or cnt > 0:
            cat_tokens[key] = cat_tokens.get(key, 0) + tok
            cat_counts[key] = cat_counts.get(key, 0) + cnt

    if system_message is not None:
        _add_cat("system_prompt", estimate_message_token_parts(system_message)[0], 1)
    if est.tool_tokens > 0 or tools:
        _add_cat("tool_definitions", est.tool_tokens, len(tools))

    for m in messages:
        tok, reason_tok = estimate_message_token_parts(m)
        role = msg_role(m)
        if role == "system":
            _add_cat("system_prompt", tok, 1)
        elif role == "user":
            key = "user_messages" if is_real_user_msg(m) else "anchors_and_summary"
            _add_cat(key, tok, 1)
        elif role == "tool":
            _add_cat("tool_results", tok, 1)
        elif role == "assistant":
            if reason_tok > 0:
                reply_tok = max(0, tok - reason_tok)
                _add_cat("assistant_thinking", reason_tok, 1)
                if reply_tok > 0:
                    _add_cat("assistant_reply", reply_tok, 1)
            else:
                _add_cat("assistant_reply", tok, 1)
        else:
            _add_cat("assistant_reply", tok, 1)

    delta = est.estimated_input_tokens - sum(cat_tokens.values())
    if delta > 0:
        if cat_tokens.get("system_prompt", 0) > 0:
            cat_tokens["system_prompt"] += delta
        else:
            for key, _ in _CATEGORY_LABELS:
                if cat_tokens.get(key, 0) > 0:
                    cat_tokens[key] += delta
                    break

    by_category = [
        ContextBreakdownItem(
            key=key,
            label=label,
            tokens=cat_tokens[key],
            count=cat_counts.get(key, 0),
        )
        for key, label in _CATEGORY_LABELS
        if cat_tokens.get(key, 0) > 0
    ]

    source_msgs = raw_messages if raw_messages is not None else messages
    turn_count = sum(1 for m in source_msgs if is_real_user_msg(m))
    tool_call_count = sum(1 for m in source_msgs if msg_role(m) == "tool")

    effective_folded = max(folded_tool_groups_count, token_usage.folded_tool_groups if token_usage else 0)
    effective_compactions = max(compaction_count, token_usage.compaction_count if token_usage else 0)
    saved_input_tokens = token_usage.saved_input_tokens if token_usage else 0
    total_model_calls = token_usage.total_calls if token_usage else 0

    cache_hit_rate: float | None = None
    if (
        token_usage is not None
        and token_usage.input_tokens
        and token_usage.input_tokens > 0
        and token_usage.cached_tokens is not None
    ):
        cache_hit_rate = round(min(1.0, token_usage.cached_tokens / token_usage.input_tokens), 4)

    return ContextWindowSnapshot(
        estimated_input_tokens=est.estimated_input_tokens,
        input_limit_tokens=est.input_limit_tokens,
        soft_limit_tokens=est.soft_limit_tokens,
        model_name=model_name,
        turn_count=turn_count,
        tool_call_count=tool_call_count,
        folded_tool_groups=effective_folded,
        compaction_count=effective_compactions,
        saved_input_tokens=saved_input_tokens,
        cache_hit_rate=cache_hit_rate,
        total_model_calls=total_model_calls,
        by_category=by_category,
    )


class DispatcherAgent:
    """FinArbiter 投资研究调度智能体。"""

    def __init__(
        self,
        model: BaseChatModel | str | None = None,
        model_name: str | None = None,
        tool_executor: DispatchToolExecutor | None = None,
        tools: list[BaseTool] | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        *,
        enable_context_compaction: bool = True,
        context_budget: ContextBudget | None = None,
        summary_model: BaseChatModel | str | None = None,
        portfolio_manager: PortfolioManagerAgent | None = None,
    ) -> None:
        self.executor = tool_executor or DispatchToolExecutor()
        self.tools = tools or self.executor.create_tools()
        self.checkpointer = checkpointer
        self.enable_context_compaction = enable_context_compaction
        self._context_budget = context_budget
        self._portfolio_manager = portfolio_manager

        if isinstance(model, BaseChatModel):
            self.model: BaseChatModel = model
        else:
            name = (model if isinstance(model, str) else None) or model_name
            self.model = get_chat_model(model_name=name)

        if isinstance(summary_model, str):
            self._summary_model: BaseChatModel | None = get_chat_model(
                model_name=summary_model,
                temperature=0.1,
                max_tokens=(context_budget or ContextBudget()).effective_compaction_output_tokens,
            )
        else:
            self._summary_model = summary_model

        self._tool_ids = tuple(id(t) for t in self.tools)
        self._tool_tokens = estimate_tool_definitions_tokens(self.tools)
        middleware = build_context_middlewares(
            default_tool_ids=self._tool_ids,
            default_tool_tokens=self._tool_tokens,
            context_budget=self._context_budget,
            summary_model=self._summary_model,
            enable_context_compaction=self.enable_context_compaction,
        )

        self.agent = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            state_schema=DispatcherAgentState,
            middleware=[
                self._build_pm_before_model_middleware(),
                *middleware,
                _build_tool_call_scope_middleware(),
            ],
            checkpointer=self.checkpointer,
        )

    def _build_pm_before_model_middleware(self) -> Any:
        """在回复模型调用前自动执行 PM 组合配权并将最终仓位方案注入系统上下文。"""

        @wrap_model_call(state_schema=DispatcherAgentState)
        async def _pm_before_model(request: Any, handler: Any) -> Any:
            pm_session = _CURRENT_PM_SESSION.get()
            binding = get_current_account_binding()
            if (
                pm_session is not None
                and binding is not None
                and pm_session.artifacts.arbitration_reports
            ):
                sig = _reports_signature(pm_session.artifacts)
                if sig != pm_session.last_evaluated_sig:
                    emit_tool_progress(
                        sub_stage="pm_start",
                        stage="组合配置",
                        message="正在结合绑定账户持仓与市场状态生成组合仓位方案...",
                    )
                    await self._run_portfolio_manager(
                        pm_session.artifacts,
                        binding,
                        pm_session.screening_market_breadth,
                        pm_session.active_ctx,
                    )
                    pm_session.last_evaluated_sig = _reports_signature(pm_session.artifacts)
                    if pm_session.artifacts.portfolio_plan is not None:
                        pm_session.injected_summary = _format_portfolio_plan(
                            pm_session.artifacts.portfolio_plan,
                            pm_session.artifacts.portfolio_buy_tranches,
                        )
                if pm_session.injected_summary:
                    base_sys = getattr(request, "system_message", None)
                    base_text = str(getattr(base_sys, "content", "") or SYSTEM_PROMPT)
                    injected_sys = SystemMessage(
                        content=(
                            f"{base_text}\n\n"
                            "【组合管理师（PM）最终配置方案（已同步回写至各标的建议仓位，回复正文中的仓位与调仓口径须与该方案一致）】\n"
                            f"{pm_session.injected_summary}"
                        )
                    )
                    request = request.override(system_message=injected_sys)
            return await handler(request)

        return _pm_before_model

    async def _repair_dangling_tool_calls(self, config: dict[str, Any]) -> list[Any]:
        """检查会话最新快照中是否存在因中断遗留的未闭合 tool_calls，并自动补全 ToolMessage。"""
        state = await self.agent.aget_state(config)
        existing_messages = list((state.values or {}).get("messages") or [])
        if not existing_messages:
            return []

        last_ai_idx = -1
        for idx in range(len(existing_messages) - 1, -1, -1):
            if isinstance(existing_messages[idx], AIMessage):
                last_ai_idx = idx
                break
        if last_ai_idx < 0:
            return existing_messages

        last_ai = existing_messages[last_ai_idx]
        tool_calls = getattr(last_ai, "tool_calls", None) or []
        if not tool_calls:
            return existing_messages

        answered_ids = {
            m.tool_call_id
            for m in existing_messages[last_ai_idx + 1 :]
            if isinstance(m, ToolMessage)
        }
        repair_messages = [
            ToolMessage(
                content="上次执行被中断，该工具调用未完成。",
                tool_call_id=tc["id"],
                name=tc.get("name", ""),
            )
            for tc in tool_calls
            if tc.get("id") and tc["id"] not in answered_ids
        ]
        if repair_messages:
            await self.agent.aupdate_state(
                config,
                {"messages": repair_messages},
                as_node="tools",
            )
            existing_messages.extend(repair_messages)
        return existing_messages

    async def chat_async(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
        max_steps: int | None = None,
        thread_id: str | None = None,
        image_attachments: list[dict[str, str]] | None = None,
    ) -> DispatchResponse:
        """执行端到端自主决策流程并返回完整结构化响应。"""
        last_response: DispatchResponse | None = None
        async for event in self.stream_chat(
            user_query=user_query,
            history=history,
            max_steps=max_steps,
            thread_id=thread_id,
            image_attachments=image_attachments,
        ):
            if event.event == "complete" and event.data:
                last_response = DispatchResponse.model_validate(event.data)

        if last_response is not None:
            return last_response
        raise RuntimeError("研究服务未生成有效响应")

    async def stream_chat(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
        max_steps: int | None = None,
        thread_id: str | None = None,
        image_attachments: list[dict[str, str]] | None = None,
    ) -> AsyncGenerator[DispatchStreamEvent]:
        """流式执行研究服务并推送思考、工具执行与最终总结事件。"""
        resolved_steps = settings.max_dispatch_steps if max_steps is None else max_steps
        t_start = time.perf_counter()
        existing_ctx = get_current_execution_context()
        active_ctx = existing_ctx or ExecutionContext(
            task_id=f"dispatch-{uuid.uuid4().hex[:8]}",
            session_id=thread_id,
            enforce_budget=False,
        )
        active_ctx.check_active()
        existing_store = get_current_fact_store()
        active_fact_store = (
            existing_store
            if existing_store is not None
            else (get_thread_fact_store(thread_id) if thread_id else SessionFactStore())
        )

        yield DispatchStreamEvent(
            event="think",
            stage="意图研判",
            message=f"正在分析问题: '{user_query}'...",
        )

        run_config: dict[str, Any] = {"recursion_limit": max(2 * resolved_steps + 5, 10)}
        has_saved_thread = False
        if self.checkpointer is not None:
            effective_thread_id = thread_id or str(uuid.uuid4())
            run_config["configurable"] = {"thread_id": effective_thread_id}
            if thread_id is not None:
                with execution_context_scope(active_ctx):
                    existing_messages = await self._repair_dangling_tool_calls(run_config)
                has_saved_thread = bool(existing_messages)

        if image_attachments:
            blocks: list[dict[str, Any]] = [{"type": "text", "text": user_query}]
            public_urls: list[str] = []
            for att in image_attachments:
                data_url = att.get("data_url")
                if data_url:
                    blocks.append({"type": "image_url", "image_url": {"url": data_url}})
                pub_url = att.get("url")
                if pub_url:
                    public_urls.append(pub_url)
            user_msg: Any = HumanMessage(
                content=blocks,
                additional_kwargs={"attachment_urls": public_urls} if public_urls else {},
            )
        else:
            user_msg = {"role": "user", "content": user_query}

        messages: list[Any] = (
            [user_msg]
            if has_saved_thread
            else [*(history or []), user_msg]
        )
        latest_values_state: dict[str, Any] = {}
        tool_records: list[ToolCallRecord] = []
        thinking_steps: list[ThinkingStep] = []
        artifacts = DispatchArtifacts()
        tool_call_meta: dict[str, tuple[float, str, dict[str, Any]]] = {}

        tool_rounds = 0
        screener_failed = False
        final_answer_text = ""
        pm_session = _ActivePMSession(artifacts=artifacts, active_ctx=active_ctx)
        agent_stream = None
        loop = asyncio.get_running_loop()
        progress_queue: asyncio.Queue[DispatchStreamEvent] = asyncio.Queue()

        def _enqueue_progress(item: dict[str, Any]) -> None:
            raw_data = item.get("data")
            ev = DispatchStreamEvent(
                event="tool_progress",
                stage=str(item.get("stage") or "子阶段执行"),
                message=str(item.get("message") or ""),
                data=dict(raw_data) if isinstance(raw_data, dict) else None,
            )
            loop.call_soon_threadsafe(progress_queue.put_nowait, ev)

        stream_end = object()
        chunk_task: asyncio.Task[Any] | None = None
        queue_task: asyncio.Task[DispatchStreamEvent] | None = None

        try:
            with (
                execution_context_scope(active_ctx),
                fact_reuse_scope(active_fact_store),
                progress_emitter_scope(_enqueue_progress),
                _pm_session_scope(pm_session),
            ):
                run_config = build_langchain_config(run_config, stage="dispatcher")
                stream_kwargs: dict[str, Any] = {
                    "stream_mode": ["updates", "values"],
                    "config": run_config,
                }
                if self.checkpointer is not None:
                    stream_kwargs["durability"] = "sync"
                agent_stream = self.agent.astream({"messages": messages}, **stream_kwargs)
                aiter_chunks = aiter(agent_stream)

            async def _next_chunk() -> Any:
                with (
                    execution_context_scope(active_ctx),
                    fact_reuse_scope(active_fact_store),
                    progress_emitter_scope(_enqueue_progress),
                    _pm_session_scope(pm_session),
                ):
                    try:
                        return await anext(aiter_chunks)
                    except StopAsyncIteration:
                        return stream_end

            chunk_task = asyncio.create_task(_next_chunk())
            while True:
                if queue_task is None:
                    queue_task = asyncio.create_task(progress_queue.get())

                done, _ = await asyncio.wait(
                    {chunk_task, queue_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )

                if queue_task in done:
                    progress_ev = queue_task.result()
                    queue_task = None
                    yield progress_ev
                    while not progress_queue.empty():
                        yield progress_queue.get_nowait()

                if chunk_task not in done:
                    continue

                item = chunk_task.result()
                chunk_task = None

                # 处理节点更新（含 tool_done）前先排空已入队的子进度
                if queue_task is not None:
                    queue_task.cancel()
                    try:
                        await queue_task
                    except asyncio.CancelledError:
                        pass
                    queue_task = None
                while not progress_queue.empty():
                    yield progress_queue.get_nowait()

                if item is stream_end:
                    break

                mode, chunk = item
                if mode == "values":
                    if isinstance(chunk, Mapping):
                        latest_values_state = dict(chunk)
                    chunk_task = asyncio.create_task(_next_chunk())
                    continue
                if not isinstance(chunk, Mapping):
                    chunk_task = asyncio.create_task(_next_chunk())
                    continue

                for node, update in chunk.items():
                    if node == "model":
                        active_ctx.check_active()
                        msgs = update.get("messages", [])
                        if not msgs:
                            continue
                        ai_msg = msgs[-1]
                        tcs = getattr(ai_msg, "tool_calls", None)
                        reasoning_text, visible_text = _extract_thinking_and_text(ai_msg)
                        if not tcs:
                            if reasoning_text:
                                step = ThinkingStep(
                                    round=tool_rounds + 1,
                                    stage="综合推理",
                                    content="",
                                    reasoning=reasoning_text,
                                )
                                thinking_steps.append(step)
                                yield DispatchStreamEvent(
                                    event="think",
                                    stage="综合推理",
                                    message="已完成综合推理，正在汇总结论...",
                                    data=step.model_dump(mode="json"),
                                )
                            final_answer_text = visible_text
                            continue

                        if tool_rounds >= resolved_steps:
                            artifacts.exhausted = True
                            break

                        plan_text = visible_text
                        code_blocks = _build_python_code_blocks(tcs)
                        if plan_text or reasoning_text or code_blocks:
                            planned_tools = [tc["name"] for tc in tcs]
                            step = ThinkingStep(
                                round=tool_rounds + 1,
                                stage="推理规划",
                                content=plan_text,
                                reasoning=reasoning_text,
                                planned_tools=planned_tools,
                                code_blocks=code_blocks,
                            )
                            thinking_steps.append(step)
                            if plan_text:
                                think_message = plan_text
                            elif code_blocks:
                                think_message = (
                                    f"准备执行沙箱代码: {', '.join(cb.title for cb in code_blocks)}"
                                )
                            else:
                                think_message = f"准备调用工具: {', '.join(planned_tools)}"
                            yield DispatchStreamEvent(
                                event="think",
                                stage="推理规划",
                                message=think_message,
                                data=step.model_dump(mode="json"),
                            )

                        tool_rounds += 1
                        for tc in tcs:
                            tc_id = tc["id"]
                            tc_name = tc["name"]
                            tc_args = tc.get("args") or {}
                            tool_call_meta[tc_id] = (time.perf_counter(), tc_name, tc_args)
                            tool_start_data: dict[str, Any] = {
                                "tool_call_id": tc_id,
                                "tool_name": tc_name,
                                "arguments": tc_args,
                            }
                            tool_start_msg = f"正在调用工具: {tc_name}"
                            if tc_name == "run_python_analysis" and tc_args.get("code"):
                                code_title = str(tc_args.get("title") or "量化计算分析")
                                tool_start_data["card"] = {
                                    "type": "python_analysis_code",
                                    "title": code_title,
                                    "stock_codes": tc_args.get("stock_codes") or [],
                                    "code": str(tc_args["code"]),
                                }
                                tool_start_msg = f"正在调用沙箱计算: {code_title}"
                            yield DispatchStreamEvent(
                                event="tool_start",
                                stage="工具调用",
                                message=tool_start_msg,
                                data=tool_start_data,
                            )

                    elif node == "tools":
                        active_ctx.check_active()
                        for tool_msg in update.get("messages", []):
                            tc_id = getattr(tool_msg, "tool_call_id", "")
                            t0, cached_name, fargs = tool_call_meta.get(
                                tc_id, (time.perf_counter(), "", {})
                            )
                            tc_name = getattr(tool_msg, "name", None) or cached_name
                            elapsed = round(time.perf_counter() - t0, 2)
                            text_summary = str(getattr(tool_msg, "content", ""))
                            artifact_obj = getattr(tool_msg, "artifact", None)

                            record = ToolCallRecord(
                                tool_call_id=tc_id,
                                tool_name=tc_name,
                                arguments=fargs,
                                output_summary=text_summary[:300],
                                elapsed=elapsed,
                            )
                            tool_records.append(record)
                            if (
                                tc_name == "filter_stocks"
                                and isinstance(artifact_obj, ScreeningResult)
                                and artifact_obj.market_breadth
                            ):
                                pm_session.screening_market_breadth = dict(
                                    artifact_obj.market_breadth
                                )
                            if (
                                _record_tool_artifact(
                                    tc_name, text_summary, artifact_obj, record, artifacts
                                )
                                is not None
                            ):
                                screener_failed = True

                            tool_done_data: dict[str, Any] = {
                                "tool_call_id": tc_id,
                                "tool_name": tc_name,
                                "elapsed": elapsed,
                                "summary": text_summary,
                            }
                            card = _build_tool_done_card(tc_name, artifact_obj, fargs)
                            if card is not None:
                                tool_done_data["card"] = card

                            yield DispatchStreamEvent(
                                event="tool_done",
                                stage="工具执行完毕",
                                message=f"工具 {tc_name} 执行完成 (耗时 {elapsed}s)",
                                data=tool_done_data,
                            )

                if artifacts.exhausted or screener_failed:
                    break
                chunk_task = asyncio.create_task(_next_chunk())

        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except GraphRecursionError:
            artifacts.exhausted = True
        finally:
            for pending_task in (queue_task, chunk_task):
                if pending_task is not None and not pending_task.done():
                    pending_task.cancel()
                    try:
                        await pending_task
                    except asyncio.CancelledError:
                        pass
                    except Exception as exc:
                        logger.debug("清理后台流式等待任务异常: %s", exc)
            if agent_stream is not None and hasattr(agent_stream, "aclose"):
                with execution_context_scope(active_ctx):
                    await agent_stream.aclose()
            if existing_ctx is None:
                flush_langfuse_async()

        cleaned_text = _INTERNAL_TOKEN_RE.sub("", final_answer_text).strip() or "投研分析完成。"
        binding = get_current_account_binding()
        if (
            binding is not None
            and artifacts.arbitration_reports
            and _reports_signature(artifacts) != pm_session.last_evaluated_sig
        ):
            yield DispatchStreamEvent(
                event="tool_progress",
                stage="组合配置",
                message="正在结合绑定账户持仓与市场状态生成组合仓位方案...",
            )
            await self._run_portfolio_manager(
                artifacts,
                binding,
                pm_session.screening_market_breadth,
                active_ctx,
            )
        _apply_account_final_checks(artifacts)
        answer = render_final_answer(cleaned_text, artifacts, max_steps=resolved_steps)

        if self.checkpointer is not None:
            state = await self.agent.aget_state(run_config)
            state_values = dict(state.values or {}) or latest_values_state
        else:
            state_values = latest_values_state
        context_messages = list(state_values.get("messages") or [])
        if self.enable_context_compaction:
            assembled_msgs, _ = assemble_session_messages(
                messages=context_messages,
                compaction_summary=state_values.get("compaction_summary"),
                folded_tool_groups=state_values.get("folded_tool_groups"),
                session_facts=state_values.get("session_facts"),
                binding=get_current_account_binding(),
            )
        else:
            assembled_msgs = context_messages

        token_usage = active_ctx.export_token_usage()
        raw_model_name = getattr(self.model, "model_name", None) or getattr(self.model, "model", None)
        resolved_model_name = (
            raw_model_name.strip()
            if isinstance(raw_model_name, str) and raw_model_name.strip()
            else (settings.quick_model or None)
        )
        state_folded = state_values.get("folded_tool_groups")
        state_summary = state_values.get("compaction_summary")
        context_window = _context_window(
            assembled_msgs,
            self.tools,
            system_message=SystemMessage(content=SYSTEM_PROMPT),
            budget=self._context_budget,
            tool_tokens=self._tool_tokens,
            model_name=resolved_model_name,
            token_usage=token_usage,
            raw_messages=context_messages,
            folded_tool_groups_count=len(state_folded) if isinstance(state_folded, Mapping) else 0,
            compaction_count=int(state_summary.get("version") or 0)
            if isinstance(state_summary, Mapping)
            else 0,
        )

        yield DispatchStreamEvent(
            event="complete",
            stage="评估总结",
            message="分析完成",
            data=DispatchResponse(
                query=user_query,
                answer=answer,
                thinking_steps=thinking_steps,
                tool_records=tool_records,
                artifacts=artifacts,
                total_elapsed=round(time.perf_counter() - t_start, 2),
                token_usage=token_usage,
                context_window=context_window,
            ).model_dump(),
        )

    def _fetch_market_regime_snapshot(self) -> dict[str, Any]:
        """获取轻量全市场状态简报，异常时降级为不可用占位。"""
        try:
            engine = self.executor.screener_engine
            df = engine.get_market_snapshot()
            breadth = engine.evaluate_market_breadth(
                df,
                include_index_trend=True,
                include_industry_names=False,
            )
            if isinstance(breadth, dict) and breadth:
                return breadth
        except Exception as exc:
            logger.warning("获取组合配置市场状态简报失败，降级为中性基准: %s", exc)
        return {"status": "unavailable", "note": "全市场快照暂不可用，按中性基准评估"}

    async def _run_portfolio_manager(
        self,
        artifacts: DispatchArtifacts,
        binding: AccountBinding,
        cached_market_breadth: dict[str, Any] | None,
        active_ctx: ExecutionContext,
    ) -> None:
        """在绑定账户且本轮存在个股裁决时调用组合管理师生成方式 A 组合配置方案。"""
        try:
            latest_reports: dict[str, ArbitrationResult] = {}
            for report in artifacts.arbitration_reports:
                latest_reports[normalize_stock_code(report.stock_code)] = report

            verdicts: list[StockVerdictInput] = []
            for code, report in latest_reports.items():
                dec = report.decision
                hctx = report.holding_context
                tech_fact = report.bundle.technical_fact if report.bundle is not None else None
                memo = report.debate_record.memo if report.debate_record is not None else None
                risk_warnings = list(memo.consensus_risk_factors[:3]) if memo is not None else []
                verdicts.append(
                    StockVerdictInput(
                        stock_code=code,
                        current_price=dec.current_price,
                        rating=dec.rating.value,
                        confidence_score=dec.confidence_score,
                        is_holding=bool(hctx.is_holding) if hctx is not None else False,
                        current_position_pct=float(hctx.current_position_pct or 0.0) if hctx is not None else 0.0,
                        unrealized_pnl_pct=hctx.unrealized_pnl_pct if hctx is not None else None,
                        atr_14_pct=tech_fact.atr_14_pct if tech_fact is not None else None,
                        stop_loss_price=dec.stop_loss_price,
                        target_profit_price=dec.target_profit_price,
                        entry_price_low=dec.entry_price_low,
                        entry_price_high=dec.entry_price_high,
                        executive_summary=dec.executive_summary,
                        risk_warnings=risk_warnings,
                    )
                )

            evaluated_codes = set(latest_reports.keys())
            fixed_positions = [
                p for p in binding.snapshot.positions if normalize_stock_code(p.stock_code) not in evaluated_codes
            ]
            fixed_holdings_count = len(fixed_positions)
            fixed_position_pct = round(
                sum(float(p.position_pct or 0.0) for p in fixed_positions),
                2,
            )

            total_equity = float(binding.snapshot.total_equity) if binding.snapshot.total_equity is not None else None
            total_mv = (
                float(binding.snapshot.total_market_value)
                if binding.snapshot.total_market_value is not None
                else None
            )
            cash_val = float(binding.snapshot.cash)
            cash_pct = (
                round(max(0.0, min(100.0, cash_val / total_equity * 100.0)), 2)
                if total_equity and total_equity > 0
                else None
            )
            total_pos_pct = (
                round(max(0.0, min(100.0, total_mv / total_equity * 100.0)), 2)
                if total_equity is not None and total_mv is not None and total_equity > 0
                else None
            )
            account_summary: dict[str, Any] = {
                "account_name": binding.account_name,
                "account_mode": binding.account_mode,
                "total_equity": total_equity,
                "cash": cash_val,
                "cash_pct": cash_pct,
                "current_total_position_pct": total_pos_pct,
                "total_holdings_count": len(binding.snapshot.positions),
                "fixed_holdings_count": fixed_holdings_count,
                "fixed_position_pct": fixed_position_pct,
                "fixed_holdings": [
                    {
                        "stock_code": normalize_stock_code(p.stock_code),
                        "quantity": p.quantity,
                        "position_pct": float(p.position_pct) if p.position_pct is not None else None,
                        "unrealized_pnl_pct": float(p.unrealized_pnl_pct)
                        if p.unrealized_pnl_pct is not None
                        else None,
                    }
                    for p in fixed_positions
                ],
            }

            market_regime = (
                cached_market_breadth
                if cached_market_breadth is not None
                else await asyncio.to_thread(self._fetch_market_regime_snapshot)
            )
            pm = self._portfolio_manager or PortfolioManagerAgent()

            def _call_pm() -> Any:
                with execution_context_scope(active_ctx), execution_stage_scope("portfolio_manager"):
                    return pm.allocate(
                        market_regime=market_regime,
                        account_summary=account_summary,
                        verdicts=verdicts,
                        fixed_holdings_count=fixed_holdings_count,
                        fixed_position_pct=fixed_position_pct,
                    )

            plan = await asyncio.to_thread(_call_pm)
            artifacts.portfolio_plan = plan

            buy_tranches: dict[str, list[dict[str, Any]]] = {}
            for order in plan.orders:
                if order.action != "BUY" or order.target_position_pct <= 0:
                    continue
                rep = latest_reports.get(order.stock_code)
                if rep is None:
                    continue
                dec = rep.decision
                tech_fact = rep.bundle.technical_fact if rep.bundle is not None else None
                tranches = build_limit_buy_orders(
                    stock_code=order.stock_code,
                    signal_price=dec.current_price,
                    target_position_pct=order.target_position_pct,
                    entry_price_high=dec.entry_price_high,
                    entry_price_low=dec.entry_price_low,
                    stop_loss_price=dec.stop_loss_price,
                    target_profit_price=dec.target_profit_price,
                    atr_14_pct=tech_fact.atr_14_pct if tech_fact is not None else None,
                    reason=f"PM_BUY({dec.rating.value})",
                )
                if tranches:
                    buy_tranches[order.stock_code] = tranches
            artifacts.portfolio_buy_tranches = buy_tranches
            _apply_portfolio_plan_to_reports(artifacts, binding)
        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except Exception as exc:
            logger.warning("组合管理师配置执行失败，保留个股研判结果: %s", exc)
