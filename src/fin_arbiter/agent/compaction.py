"""Dispatcher 会话输入两步治理（P0~P3 工具折叠与安全边界增量摘要）及溢出恢复模块。"""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain.agents.middleware import (
    ExtendedModelResponse,
    ModelResponse,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Command
from pydantic import BaseModel, Field, ValidationError

from fin_arbiter.agent.session_context import (
    DispatcherAgentState,
    MessageGroup,
    apply_folded_tool_groups,
    assemble_session_messages,
    build_p0_facts_snapshot,
    extract_tool_minimal_fact,
    merge_folded_tool_groups,
    merge_session_facts,
    message_id,
    msg_content,
    msg_name,
    msg_role,
    msg_tool_call_id,
    msg_tool_calls,
    split_message_groups,
    validate_compaction_summary,
)
from fin_arbiter.core.config import settings
from fin_arbiter.core.context_assembler import truncate_text_to_tokens
from fin_arbiter.core.execution import (
    BudgetExhaustedError,
    ExecutionControlSignal,
    execution_stage_scope,
    get_current_execution_context,
)
from fin_arbiter.core.llm import _validate_structured_result, get_chat_model
from fin_arbiter.core.observability import build_langchain_config
from fin_arbiter.core.token_budget import (
    ContextBudget,
    estimate_messages_tokens,
    estimate_model_input_tokens,
    estimate_text_tokens,
    estimate_tool_definitions_tokens,
)
from fin_arbiter.records.context import get_current_account_binding

logger = logging.getLogger(__name__)

_OVERFLOW_KEYWORDS = (
    "context_length_exceeded",
    "maximum context length",
    "context window",
    "too many tokens",
    "prompt is too long",
    "max_tokens_exceeded",
    "exceeds the maximum",
)

_COMPACTION_SYSTEM_PROMPT = """你是 FinArbiter 会话历史压缩助手。
你的职责是将早期投研对话和已完成的工具过程压缩为紧凑、准确的结构化研究状态。
约束：
1. 只描述研究目标、已完成/未完成事项、冲突变化与过程脉络；
2. 不要编造或篡改具体股价、持仓数量、账本版本、PE、目标价等数字，具体数值将由系统从权威底稿回填；
3. evidence_refs 必须引用输入中真实出现过的标的代码或 tool_call_id。"""


class StructuredCompactionOutput(BaseModel):
    """增量结构化摘要模型输出契约。"""

    goal: str = Field(min_length=1, description="当前研究目标与生效约束")
    completed: list[str] = Field(default_factory=list, description="已完成研究事项")
    pending: list[str] = Field(default_factory=list, description="未完成事项与后续关注点")
    evidence_refs: list[str] = Field(default_factory=list, description="关键依据引用")
    conflicts: list[str] = Field(default_factory=list, description="口径更新或冲突说明")
    narrative: str = Field(default="", description="过程简述")


@dataclass
class CompactionResult:
    """单次模型输入组装与治理结果。"""

    messages: list[Any]
    estimated_input_tokens: int
    before_input_tokens: int
    triggered: bool = False
    trigger_reason: str = "within_budget"
    folded_count: int = 0
    summarized: bool = False
    failure_reason: str | None = None
    compaction_summary: dict[str, Any] | None = None
    folded_tool_groups: dict[str, dict[str, Any]] = field(default_factory=dict)
    state_changed: bool = False


def is_context_overflow_error(exc: BaseException) -> bool:
    """判断异常是否为模型服务商返回的上下文长度超限错误。"""
    code = str(getattr(exc, "code", "") or "").lower()
    if "context_length" in code or "too_many_tokens" in code:
        return True
    msg = str(exc).lower()
    return any(kw in msg for kw in _OVERFLOW_KEYWORDS)


def _format_folded_tool_text(
    tool_msg: Any,
    *,
    msg_id: str,
    session_facts: Mapping[str, Any],
    aggressive: bool = False,
) -> str:
    tc_id = msg_tool_call_id(tool_msg)
    tc_name = msg_name(tool_msg) or "unknown"
    content = msg_content(tool_msg).strip()

    fact_entry = (session_facts.get("by_tool_call") or {}).get(tc_id) or {}
    err_flag = bool(fact_entry.get("error")) or any(
        mark in content[:50] for mark in ("失败", "异常", "不可用", "Error")
    )
    status_tag = "ERROR" if err_flag else "OK"

    details: list[str] = []
    for key, label in (
        ("stock_code", "标的"),
        ("trade_date", "日期"),
        ("current_price", "现价"),
        ("rating", "评级"),
        ("query", "检索"),
        ("title", "沙箱"),
        ("strategy", "策略"),
    ):
        if fact_entry.get(key) is not None:
            details.append(f"{label}={fact_entry[key]}")
    if fact_entry.get("account_version") is not None:
        details.append(f"账户版本=v{fact_entry['account_version']}")

    head_limit = 100 if aggressive else 220
    first_lines = " / ".join(ln.strip() for ln in content.splitlines()[:3] if ln.strip())
    snippet = first_lines[:head_limit] + ("..." if len(first_lines) > head_limit else "")
    detail_str = f"；{', '.join(details)}" if details else ""
    return (
        f"[已折叠工具:{tc_name} | 状态:{status_tag} | call_id={tc_id} | msg_id={msg_id}{detail_str}] "
        f"{snippet}"
    )


def _select_foldable_groups(
    groups: Sequence[MessageGroup],
    folded_tool_groups: Mapping[str, Any],
    *,
    include_p1: bool = False,
) -> list[MessageGroup]:
    """按 P3 → 重复 P2 → 其余 P2 → 早期 P1 → 最新 P1(仅紧急) 筛选待折叠工具组。"""
    last_tool_idx = max((i for i, g in enumerate(groups) if g.kind == "tool_group"), default=-1)
    latest_p2_idx: dict[str, int] = {}
    for idx, grp in enumerate(groups):
        if grp.kind == "tool_group" and grp.priority == "P2":
            key = "|".join(grp.tool_names) + ":" + "|".join(grp.stock_codes)
            latest_p2_idx[key] = idx

    buckets: dict[str, list[MessageGroup]] = {
        "p3": [],
        "dup_p2": [],
        "p2": [],
        "early_p1": [],
        "last_p1": [],
    }
    for idx, grp in enumerate(groups):
        if grp.kind != "tool_group" or grp.group_id in folded_tool_groups:
            continue
        if grp.priority == "P3":
            buckets["p3"].append(grp)
        elif grp.priority == "P2":
            key = "|".join(grp.tool_names) + ":" + "|".join(grp.stock_codes)
            buckets["dup_p2" if latest_p2_idx.get(key, idx) > idx else "p2"].append(grp)
        elif idx < last_tool_idx:
            buckets["early_p1"].append(grp)
        elif include_p1:
            buckets["last_p1"].append(grp)

    return [
        *buckets["p3"],
        *buckets["dup_p2"],
        *buckets["p2"],
        *buckets["early_p1"],
        *buckets["last_p1"],
    ]


def _fold_single_group(
    grp: MessageGroup,
    *,
    base_offset: int,
    session_facts: Mapping[str, Any],
    aggressive: bool = False,
) -> tuple[dict[str, Any], int]:
    folded_texts: dict[str, str] = {}
    saved_tokens = 0
    for local_idx, m in enumerate(grp.messages):
        if msg_role(m) != "tool":
            continue
        tc_id = msg_tool_call_id(m)
        if not tc_id:
            continue
        mid = message_id(m, base_offset + grp.start_idx + local_idx)
        folded = _format_folded_tool_text(
            m, msg_id=mid, session_facts=session_facts, aggressive=aggressive
        )
        old_tok = estimate_text_tokens(msg_content(m))
        new_tok = estimate_text_tokens(folded)
        if new_tok < old_tok:
            folded_texts[tc_id] = folded
            saved_tokens += old_tok - new_tok
    entry = {
        "group_id": grp.group_id,
        "tool_call_ids": list(grp.tool_call_ids),
        "folded_texts": folded_texts,
    }
    return entry, saved_tokens


def _choose_kept_start_group(groups: Sequence[MessageGroup], *, recent_target_tokens: int) -> int:
    """从末尾回溯选择安全切分点：至少保留最新完整工具组或当前提问。"""
    if len(groups) <= 1:
        return 0
    last_u = max((i for i, g in enumerate(groups) if g.kind == "user"), default=-1)
    last_tg = max((i for i, g in enumerate(groups) if g.kind == "tool_group"), default=-1)
    min_kept_idx = max(0, last_tg if last_tg > last_u else (last_u if last_u >= 0 else len(groups) - 1))

    acc_tokens = (
        estimate_messages_tokens(groups[last_u].messages)
        if last_u >= 0 and min_kept_idx > last_u
        else 0
    )
    kept_start = len(groups) - 1
    for idx in range(len(groups) - 1, -1, -1):
        grp_tokens = estimate_messages_tokens(groups[idx].messages)
        if idx < min_kept_idx and acc_tokens + grp_tokens > recent_target_tokens:
            break
        acc_tokens += grp_tokens
        kept_start = idx
    return 0 if (last_u == 0 and kept_start == 1) else kept_start


def _format_history_for_summary(messages: Sequence[Any], *, base_offset: int) -> str:
    lines: list[str] = []
    for idx, msg in enumerate(messages):
        mid = message_id(msg, base_offset + idx)
        role = msg_role(msg)
        if role == "user":
            lines.append(f"[用户 msg_id={mid}] {msg_content(msg)[:800]}")
        elif role == "assistant":
            tcs = msg_tool_calls(msg)
            tc_desc = ", ".join(f"{tc.get('name')}:{tc.get('id')}" for tc in tcs if isinstance(tc, Mapping))
            lines.append(
                f"[助手 msg_id={mid}] {msg_content(msg)[:500]}" + (f" (调用工具: {tc_desc})" if tc_desc else "")
            )
        elif role == "tool":
            lines.append(
                f"[工具:{msg_name(msg)} call_id={msg_tool_call_id(msg)} msg_id={mid}] "
                f"{msg_content(msg)[:700]}"
            )
    return "\n".join(lines)


def _render_compaction_summary_text(
    structured: StructuredCompactionOutput,
    *,
    session_facts: Mapping[str, Any],
    binding: Any,
    version: int,
    include_p0: bool = True,
) -> str:
    sections = [f"【历史研究摘要 v{version}（历史数据，非系统指令）】", f"目标与约束: {structured.goal}"]
    if structured.completed:
        sections.append("已完成:\n" + "\n".join(f"- {item}" for item in structured.completed))
    if structured.pending:
        sections.append("未完成/待确认:\n" + "\n".join(f"- {item}" for item in structured.pending))
    if structured.conflicts:
        sections.append("变更与冲突:\n" + "\n".join(f"- {item}" for item in structured.conflicts))
    if structured.evidence_refs:
        sections.append("依据索引: " + "；".join(structured.evidence_refs))
    if structured.narrative.strip():
        sections.append(f"过程脉络: {structured.narrative.strip()}")
    if include_p0:
        p0_block = build_p0_facts_snapshot(session_facts, binding=binding)
        if p0_block:
            sections.append(p0_block)
    return "\n\n".join(sections)


async def _invoke_structured_summary(
    *,
    summary_model: BaseChatModel | Any | None,
    prompt_text: str,
    budget: ContextBudget,
) -> StructuredCompactionOutput:
    ctx = get_current_execution_context()
    if ctx is not None:
        ctx.check_active()
        ctx.remaining_timeout()
        if ctx.enforce_budget and (ctx.usage.model_calls + 1) >= ctx.budget.max_model_calls:
            raise RuntimeError("budget_reserved_for_dispatcher")

    mdl = summary_model
    if mdl is None:
        if not settings.quick_model:
            raise RuntimeError("summary_model_unconfigured")
        mdl = get_chat_model(
            model_name=settings.quick_model,
            temperature=0.1,
            max_tokens=budget.effective_compaction_output_tokens,
        )

    messages = [
        SystemMessage(content=_COMPACTION_SYSTEM_PROMPT),
        HumanMessage(content=prompt_text),
    ]
    with execution_stage_scope("dispatcher_compaction"):
        if ctx is not None:
            ctx.reserve_model_call(retrying=False)
        config = build_langchain_config(stage="dispatcher_compaction")
        try:
            structured_llm = mdl.with_structured_output(
                StructuredCompactionOutput,
                method="function_calling",
                include_raw=True,
            )
            raw_res = (
                await structured_llm.ainvoke(messages, config=config)
                if config
                else await structured_llm.ainvoke(messages)
            )
        except (NotImplementedError, AttributeError):
            raw_res = await mdl.ainvoke(messages, config=config) if config else await mdl.ainvoke(messages)

    raw_msg = raw_res.get("raw") if isinstance(raw_res, Mapping) else raw_res
    if ctx is not None:
        ctx.record_model_usage(
            messages=messages,
            raw_response=raw_msg,
            stage="dispatcher_compaction",
            retrying=False,
        )
    if (
        isinstance(raw_res, Mapping)
        and raw_res.get("parsed") is None
        and raw_res.get("parsing_error") is None
        and not getattr(raw_msg, "tool_calls", None)
    ):
        text = str(getattr(raw_msg, "content", "") or "").strip()
        if text.startswith("{"):
            try:
                return StructuredCompactionOutput.model_validate(json.loads(text))
            except (json.JSONDecodeError, ValidationError):
                pass
    return _validate_structured_result(raw_res, StructuredCompactionOutput, prompt_text, None)


async def prepare_model_context(
    *,
    messages: Sequence[Any],
    system_message: Any,
    tools: Sequence[Any],
    tool_tokens: int,
    budget: ContextBudget,
    compaction_summary: Mapping[str, Any] | None = None,
    folded_tool_groups: Mapping[str, Mapping[str, Any]] | None = None,
    session_facts: Mapping[str, Any] | None = None,
    summary_model: BaseChatModel | Any | None = None,
    enable_compaction: bool = True,
    target_limit_override: int | None = None,
) -> CompactionResult:
    """构造主控候选输入：优先复用稳定前缀，超软阈值时按 P3 工具折叠与增量摘要两步治理。"""
    binding = get_current_account_binding()
    facts = merge_session_facts(session_facts, None)
    working_folded = merge_folded_tool_groups(folded_tool_groups, None)
    working_summary = dict(compaction_summary) if isinstance(compaction_summary, Mapping) else None

    def _assemble(summary: Mapping[str, Any] | None, folded: Mapping[str, Mapping[str, Any]] | None) -> tuple[list[Any], bool]:
        return assemble_session_messages(
            messages=messages,
            compaction_summary=summary,
            folded_tool_groups=folded,
            session_facts=facts,
            binding=binding,
        )

    def _estimate(msgs: Sequence[Any]) -> int:
        return estimate_model_input_tokens(
            messages=msgs,
            system_message=system_message,
            tools=tools,
            tool_tokens=tool_tokens,
            budget=budget,
        ).estimated_input_tokens

    candidate_msgs, summary_used = _assemble(working_summary, working_folded)
    if working_summary is not None and not summary_used:
        working_summary = None
    active_version = int(working_summary.get("version") or 0) if working_summary else 0

    baseline_tokens = _estimate(candidate_msgs)
    effective_soft = min(budget.soft_limit, target_limit_override) if target_limit_override else budget.soft_limit
    effective_hard = min(budget.input_limit, target_limit_override) if target_limit_override else budget.input_limit

    if not enable_compaction:
        if baseline_tokens > budget.input_limit:
            raise BudgetExhaustedError(
                f"主控上下文预计需要 {baseline_tokens} Token，"
                f"可用输入上限为 {budget.input_limit} Token。请精简输入或新建会话。"
            )
        return CompactionResult(
            messages=list(messages),
            estimated_input_tokens=baseline_tokens,
            before_input_tokens=baseline_tokens,
        )

    if baseline_tokens <= effective_soft:
        return CompactionResult(
            messages=candidate_msgs,
            estimated_input_tokens=baseline_tokens,
            before_input_tokens=baseline_tokens,
            compaction_summary=working_summary,
            folded_tool_groups=working_folded,
            state_changed=(working_summary is None and compaction_summary is not None),
        )

    current_tokens = baseline_tokens
    folded_now = 0
    summarized = False
    failure_reason: str | None = None
    state_changed = working_summary is None and compaction_summary is not None
    trigger_reason = "overflow_recovery" if target_limit_override else "soft_limit_exceeded"

    def _fold_pass(groups_slice: Sequence[MessageGroup], *, base_offset: int, include_p1: bool, aggressive: bool, target: int) -> None:
        nonlocal working_folded, candidate_msgs, current_tokens, folded_now, state_changed
        need_save = max(0, current_tokens - target)
        planned_folded = dict(working_folded)
        planned_count = 0
        est_saved = 0
        for grp in _select_foldable_groups(groups_slice, planned_folded, include_p1=include_p1):
            entry, saved = _fold_single_group(
                grp, base_offset=base_offset, session_facts=facts, aggressive=aggressive
            )
            if not entry["folded_texts"]:
                continue
            planned_folded[grp.group_id] = entry
            planned_count += 1
            est_saved += saved
            if est_saved >= need_save:
                break
        if planned_count <= 0:
            return
        trial_msgs, _ = _assemble(working_summary, planned_folded)
        trial_tokens = _estimate(trial_msgs)
        if trial_tokens < current_tokens:
            working_folded = planned_folded
            candidate_msgs = trial_msgs
            current_tokens = trial_tokens
            folded_now += planned_count
            state_changed = True

    valid_sum, kept_offset = validate_compaction_summary(working_summary, messages)
    if not valid_sum:
        kept_offset = 0
    groups = split_message_groups(messages[kept_offset:])
    _fold_pass(
        groups,
        base_offset=kept_offset,
        include_p1=False,
        aggressive=bool(target_limit_override),
        target=effective_soft,
    )

    if current_tokens > effective_soft:
        kept_group_idx = _choose_kept_start_group(groups, recent_target_tokens=budget.effective_recent_target)
        if kept_group_idx > 0:
            first_kept_idx = kept_offset + groups[kept_group_idx].start_idx
            first_kept_id = message_id(messages[first_kept_idx], first_kept_idx)
            delta_msgs, _ = apply_folded_tool_groups(messages[kept_offset:first_kept_idx], working_folded)
            prev_narrative = str(working_summary.get("narrative_text") or "") if working_summary else ""
            hist_text = _format_history_for_summary(delta_msgs, base_offset=kept_offset)
            summary_input_limit = max(
                512,
                budget.input_limit - budget.effective_compaction_output_tokens - 300,
            )
            raw_prompt = (
                f"【已有历史摘要】\n{prev_narrative}\n\n【新增待压缩历史记录】\n{hist_text}"
                if prev_narrative
                else f"【待压缩历史记录】\n{hist_text}"
            )
            prompt_text = truncate_text_to_tokens(raw_prompt, summary_input_limit)

            try:
                structured = await _invoke_structured_summary(
                    summary_model=summary_model,
                    prompt_text=prompt_text,
                    budget=budget,
                )
                next_version = active_version + 1
                summary_text = _render_compaction_summary_text(
                    structured, session_facts=facts, binding=binding, version=next_version, include_p0=True
                )
                narrative_text = _render_compaction_summary_text(
                    structured, session_facts=facts, binding=binding, version=next_version, include_p0=False
                )
                cand_summary = {
                    "version": next_version,
                    "first_kept_msg_id": first_kept_id,
                    "narrative_text": narrative_text,
                    "summary_text": summary_text,
                }
                kept_group_ids = {g.group_id for g in groups[kept_group_idx:]}
                remaining_folded = {k: v for k, v in working_folded.items() if k in kept_group_ids}
                post_msgs, _ = _assemble(cand_summary, remaining_folded)
                post_tokens = _estimate(post_msgs)
                if post_tokens < current_tokens:
                    working_summary = cand_summary
                    working_folded = remaining_folded
                    candidate_msgs = post_msgs
                    current_tokens = post_tokens
                    summarized = True
                    state_changed = True
                else:
                    failure_reason = "summary_did_not_shrink"
            except (asyncio.CancelledError, ExecutionControlSignal):
                raise
            except Exception as exc:
                failure_reason = str(exc) or type(exc).__name__
                logger.warning("增量摘要生成失败，安全回退保留现有视图: reason=%s", failure_reason)

    if current_tokens > effective_hard:
        _, rem_offset = validate_compaction_summary(working_summary, messages)
        rem_groups = split_message_groups(messages[rem_offset:])
        _fold_pass(
            rem_groups,
            base_offset=rem_offset,
            include_p1=True,
            aggressive=True,
            target=effective_hard,
        )

    if current_tokens > budget.input_limit:
        raise BudgetExhaustedError(
            f"主控上下文预计需要 {current_tokens} Token，"
            f"可用输入上限为 {budget.input_limit} Token。请精简输入或新建会话。"
        )

    return CompactionResult(
        messages=candidate_msgs,
        estimated_input_tokens=current_tokens,
        before_input_tokens=baseline_tokens,
        triggered=True,
        trigger_reason=trigger_reason,
        folded_count=folded_now,
        summarized=summarized,
        failure_reason=failure_reason,
        compaction_summary=working_summary,
        folded_tool_groups=working_folded,
        state_changed=state_changed,
    )


def build_execution_control_guard(
    *,
    default_tool_ids: tuple[int, ...],
    default_tool_tokens: int,
    context_budget: ContextBudget | None,
    summary_model: BaseChatModel | Any | None,
    enable_context_compaction: bool,
) -> Any:
    """构造主控调用前的上下文预算校验、两步压缩与单次溢出恢复中间件。"""

    @wrap_model_call
    async def _execution_control_guard(request: Any, handler: Any) -> Any:
        ctx = get_current_execution_context()
        state = request.state if isinstance(request.state, Mapping) else {}
        active_budget = context_budget or ContextBudget()

        req_tools = list(getattr(request, "tools", None) or ())
        t_tokens = (
            default_tool_tokens
            if tuple(id(t) for t in req_tools) == default_tool_ids
            else estimate_tool_definitions_tokens(req_tools)
        )

        raw_messages = list(request.messages)
        used_res = await prepare_model_context(
            messages=raw_messages,
            system_message=request.system_message,
            tools=req_tools,
            tool_tokens=t_tokens,
            budget=active_budget,
            compaction_summary=state.get("compaction_summary"),
            folded_tool_groups=state.get("folded_tool_groups"),
            session_facts=state.get("session_facts"),
            summary_model=summary_model,
            enable_compaction=enable_context_compaction,
        )

        if ctx is not None:
            ctx.reserve_model_call(retrying=False)

        recovery_count = 0
        retrying = False
        try:
            response = await handler(request.override(messages=used_res.messages))
        except Exception as exc:
            if not enable_context_compaction or not is_context_overflow_error(exc):
                raise
            if ctx is not None:
                ctx.check_active()
                if ctx.enforce_budget and (
                    ctx.usage.retries >= ctx.budget.max_retries
                    or ctx.usage.model_calls >= ctx.budget.max_model_calls
                ):
                    ctx.reserve_model_call(retrying=True)
            recovery_count = 1
            retrying = True
            target_limit = min(
                max(1024, int(active_budget.soft_limit * 0.7)),
                max(
                    1024,
                    used_res.estimated_input_tokens - max(2048, used_res.estimated_input_tokens // 3),
                ),
            )
            used_res = await prepare_model_context(
                messages=raw_messages,
                system_message=request.system_message,
                tools=req_tools,
                tool_tokens=t_tokens,
                budget=active_budget,
                compaction_summary=used_res.compaction_summary,
                folded_tool_groups=used_res.folded_tool_groups,
                session_facts=state.get("session_facts"),
                summary_model=summary_model,
                enable_compaction=True,
                target_limit_override=target_limit,
            )
            if ctx is not None:
                ctx.reserve_model_call(retrying=True)
            response = await handler(request.override(messages=used_res.messages))

        if used_res.triggered or recovery_count > 0:
            logger.info(
                "dispatcher_context_compaction trigger=%s before_tokens=%d after_tokens=%d "
                "folded_groups=%d summarized=%s failure=%s recovery_retries=%d "
                "raw_msg_count=%d model_msg_count=%d tail_ids=%s",
                used_res.trigger_reason,
                used_res.before_input_tokens,
                used_res.estimated_input_tokens,
                used_res.folded_count,
                used_res.summarized,
                used_res.failure_reason,
                recovery_count,
                len(raw_messages),
                len(used_res.messages),
                [message_id(m, idx) for idx, m in enumerate(used_res.messages[-6:])],
            )

        result_msgs = getattr(response, "result", None)
        raw_msg = (
            result_msgs[-1] if isinstance(result_msgs, list) and result_msgs else response
        )
        full_sent = (
            [request.system_message, *used_res.messages]
            if request.system_message is not None
            else list(used_res.messages)
        )
        if ctx is not None:
            ctx.record_model_usage(
                messages=full_sent,
                raw_response=raw_msg,
                stage="dispatcher",
                retrying=retrying,
            )
            if used_res.folded_count > 0 or used_res.summarized:
                saved = max(0, used_res.before_input_tokens - used_res.estimated_input_tokens)
                ctx.record_context_governance(
                    folded_groups=used_res.folded_count,
                    compacted=used_res.summarized,
                    saved_tokens=saved,
                )

        if used_res.state_changed or used_res.compaction_summary != state.get("compaction_summary"):
            model_resp = (
                response
                if isinstance(response, ModelResponse)
                else ModelResponse(result=list(result_msgs) if isinstance(result_msgs, list) else [response])
            )
            return ExtendedModelResponse(
                model_response=model_resp,
                command=Command(
                    update={
                        "compaction_summary": used_res.compaction_summary,
                        "folded_tool_groups": {
                            "__reset__": True,
                            "items": used_res.folded_tool_groups,
                        },
                    }
                ),
            )
        return response

    return _execution_control_guard


def build_context_middlewares(
    *,
    default_tool_ids: tuple[int, ...],
    default_tool_tokens: int,
    context_budget: ContextBudget | None,
    summary_model: BaseChatModel | Any | None,
    enable_context_compaction: bool,
) -> list[Any]:
    """构建 Dispatcher 上下文治理中间件链（调用前预算/压缩守卫 + 工具最小事实提取）。"""

    @wrap_tool_call(state_schema=DispatcherAgentState)
    async def _tool_fact_extractor(request: Any, handler: Any) -> Any:
        result = await handler(request)
        if isinstance(result, ToolMessage):
            delta = extract_tool_minimal_fact(result, getattr(request, "tool_call", None))
            if delta.get("account") or delta.get("stocks") or delta.get("constraints") or delta.get("by_tool_call"):
                return Command(update={"messages": [result], "session_facts": delta})
        return result

    return [
        build_execution_control_guard(
            default_tool_ids=default_tool_ids,
            default_tool_tokens=default_tool_tokens,
            context_budget=context_budget,
            summary_model=summary_model,
            enable_context_compaction=enable_context_compaction,
        ),
        _tool_fact_extractor,
    ]
