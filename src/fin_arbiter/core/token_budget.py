"""全链路 Token 估算器、上下文预算与用量账本模块。"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Mapping, Sequence
from functools import lru_cache
from typing import Any

import tiktoken
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field

from fin_arbiter.core.config import settings

_DEFAULT_ENCODING_NAME = "cl100k_base"


@lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding(_DEFAULT_ENCODING_NAME)


def estimate_text_tokens(text: str | None, *, safety_margin: float = 1.0) -> int:
    """使用 tiktoken (cl100k_base) 估算纯文本 Token 数量，支持安全余量倍率。"""
    if not text:
        return 0
    count = len(_get_encoding().encode(text, disallowed_special=()))
    if safety_margin > 1.0:
        return math.ceil(count * safety_margin)
    return count


def _extract_content_text(content: Any) -> str:
    """从字符串或多模态块列表中提取纯文本内容。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, bytes | bytearray):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, Mapping):
                for key in ("text", "thinking", "reasoning"):
                    val = item.get(key)
                    if isinstance(val, str) and val:
                        parts.append(val)
                        break
        return "\n".join(parts)
    return str(content)


def estimate_message_token_parts(msg: Any) -> tuple[int, int]:
    """估算单条消息的总 Token 与其中思考/推理内容所占 Token，返回 (total, reasoning)。"""
    enc = _get_encoding()

    def _count(text: str) -> int:
        return len(enc.encode(text, disallowed_special=())) if text else 0

    total = 4
    reasoning_tokens = 0
    is_map = isinstance(msg, Mapping)
    content = msg.get("content") if is_map else getattr(msg, "content", None)
    additional_kwargs = (
        msg.get("additional_kwargs") if is_map else getattr(msg, "additional_kwargs", None)
    )
    tool_calls = msg.get("tool_calls") if is_map else getattr(msg, "tool_calls", None)
    name = msg.get("name") if is_map else getattr(msg, "name", None)
    tool_call_id = msg.get("tool_call_id") if is_map else getattr(msg, "tool_call_id", None)

    if isinstance(content, Sequence) and not isinstance(content, str | bytes | bytearray):
        for item in content:
            if isinstance(item, str):
                total += _count(item)
            elif isinstance(item, Mapping):
                if item.get("type") == "image_url":
                    total += 258
                    continue
                for key in ("text", "thinking", "reasoning"):
                    val = item.get(key)
                    if isinstance(val, str) and val:
                        tok = _count(val)
                        total += tok
                        if key in ("thinking", "reasoning"):
                            reasoning_tokens += tok
                        break
    else:
        total += _count(_extract_content_text(content))

    if isinstance(additional_kwargs, Mapping):
        for key in ("reasoning_content", "reasoning"):
            val = additional_kwargs.get(key)
            if isinstance(val, str) and val:
                tok = _count(val)
                total += tok
                reasoning_tokens += tok

    if isinstance(tool_calls, Sequence) and not isinstance(tool_calls, str | bytes | bytearray):
        for tc in tool_calls:
            if isinstance(tc, Mapping):
                tc_name = tc.get("name")
                tc_args = tc.get("args") if tc.get("args") is not None else tc.get("arguments")
            else:
                tc_name = getattr(tc, "name", None)
                tc_args = getattr(tc, "args", None)
            if tc_name:
                total += _count(str(tc_name))
            if tc_args is not None:
                args_str = (
                    tc_args
                    if isinstance(tc_args, str)
                    else json.dumps(tc_args, ensure_ascii=False, default=str)
                )
                total += _count(args_str)

    for meta_val in (name, tool_call_id):
        if isinstance(meta_val, str) and meta_val:
            total += _count(meta_val)

    return total, reasoning_tokens


def estimate_messages_tokens(messages: Sequence[Any], *, safety_margin: float = 1.0) -> int:
    """估算对话消息列表的总 Token 数（兼容 LangChain BaseMessage 与字典结构）。"""
    if not messages:
        return 0

    total = sum(estimate_message_token_parts(msg)[0] for msg in messages) + 3
    if safety_margin > 1.0:
        return math.ceil(total * safety_margin)
    return total


class ContextBudget(BaseModel):
    """模型上下文输入窗口预算尺。"""

    window_tokens: int = Field(
        default_factory=lambda: settings.context_window_tokens,
        ge=4096,
        description="模型最大上下文窗口 Token 数",
    )
    output_reserve_tokens: int = Field(
        default=4096,
        ge=256,
        description="为模型单轮输出预留的 Token 空间",
    )
    safety_ratio: float = Field(
        default=0.85,
        gt=0.1,
        le=1.0,
        description="触发软警戒阈值的输入水位比例",
    )
    recent_raw_target_tokens: int = Field(
        default=32000,
        ge=512,
        description="回溯保留近期原文的目标 Token 数",
    )
    compaction_output_tokens: int = Field(
        default=4096,
        ge=256,
        description="单次摘要输出预留上限",
    )

    @property
    def input_limit(self) -> int:
        """可用输入预算硬上限。"""
        return max(1024, self.window_tokens - self.output_reserve_tokens)

    @property
    def soft_limit(self) -> int:
        """触发裁剪或压缩的软警戒水位。"""
        return max(1024, int(self.input_limit * self.safety_ratio))

    @property
    def effective_recent_target(self) -> int:
        """按当前窗口可用空间自适应调整的近期原文保留目标。"""
        return min(self.recent_raw_target_tokens, max(512, int(self.soft_limit * 0.4)))

    @property
    def effective_compaction_output_tokens(self) -> int:
        """按当前窗口可用空间自适应调整的单次摘要输出上限。"""
        return min(self.compaction_output_tokens, max(256, self.input_limit // 4))

    def remaining(self, used_tokens: int) -> int:
        """计算当前已用输入之外的剩余可用输入预算。"""
        return max(0, self.input_limit - max(0, used_tokens))

    def exceeds_soft_limit(self, used_tokens: int) -> bool:
        """判断当前输入估算是否超过软警戒水位。"""
        return used_tokens > self.soft_limit


def estimate_tool_definitions_tokens(tools: Sequence[Any]) -> int:
    """将工具定义列表按 OpenAI schema 序列化并估算 Token 开销。"""
    if not tools:
        return 0
    definitions = [tool if isinstance(tool, Mapping) else convert_to_openai_tool(tool) for tool in tools]
    serialized = json.dumps(definitions, ensure_ascii=False)
    return estimate_text_tokens(serialized) if serialized else 0


class InputTokenEstimate(BaseModel):
    """主控模型单次输入 Token 计量结果。"""

    estimated_input_tokens: int = Field(ge=0)
    input_limit_tokens: int = Field(gt=0)
    soft_limit_tokens: int = Field(gt=0)
    tool_tokens: int = Field(ge=0, default=0)
    exceeds_soft_limit: bool = False
    exceeds_hard_limit: bool = False


def estimate_model_input_tokens(
    *,
    messages: Sequence[Any],
    system_message: Any = None,
    tools: Sequence[Any] = (),
    tool_tokens: int | None = None,
    budget: ContextBudget | None = None,
) -> InputTokenEstimate:
    """统一计量主控输入 Token（系统提示 + 对话消息 + 工具定义）。"""
    active_budget = budget or ContextBudget()
    full_messages: list[Any] = (
        [system_message, *messages] if system_message is not None else list(messages)
    )
    resolved_tool_tokens = (
        estimate_tool_definitions_tokens(tools) if tool_tokens is None else max(0, int(tool_tokens))
    )
    estimated = estimate_messages_tokens(full_messages) + resolved_tool_tokens
    return InputTokenEstimate(
        estimated_input_tokens=estimated,
        input_limit_tokens=active_budget.input_limit,
        soft_limit_tokens=active_budget.soft_limit,
        tool_tokens=resolved_tool_tokens,
        exceeds_soft_limit=estimated > active_budget.soft_limit,
        exceeds_hard_limit=estimated > active_budget.input_limit,
    )


def _as_non_negative_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def extract_usage_from_message(message: Any) -> tuple[int | None, int | None, int | None]:
    """从模型响应提取真实 (input_tokens, output_tokens, cached_tokens)，缺失返回 None。"""
    if message is None:
        return None, None, None

    is_map = isinstance(message, Mapping)
    usage_meta = message.get("usage_metadata") if is_map else getattr(message, "usage_metadata", None)
    resp_meta = (
        message.get("response_metadata") if is_map else getattr(message, "response_metadata", None)
    )

    in_tok: int | None = None
    out_tok: int | None = None
    cached_tok: int | None = None

    if isinstance(usage_meta, Mapping):
        in_tok = _as_non_negative_int(usage_meta.get("input_tokens"))
        out_tok = _as_non_negative_int(usage_meta.get("output_tokens"))
        details = usage_meta.get("input_token_details")
        if isinstance(details, Mapping):
            cached_tok = _as_non_negative_int(details.get("cache_read"))

    if isinstance(resp_meta, Mapping):
        raw_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(raw_usage, Mapping):
            if in_tok is None:
                raw_in = (
                    raw_usage.get("input_tokens")
                    if raw_usage.get("input_tokens") is not None
                    else raw_usage.get("prompt_tokens")
                )
                in_tok = _as_non_negative_int(raw_in)
            if out_tok is None:
                raw_out = (
                    raw_usage.get("output_tokens")
                    if raw_usage.get("output_tokens") is not None
                    else raw_usage.get("completion_tokens")
                )
                out_tok = _as_non_negative_int(raw_out)
            if cached_tok is None:
                p_details = raw_usage.get("prompt_tokens_details")
                if isinstance(p_details, Mapping):
                    cached_tok = _as_non_negative_int(p_details.get("cached_tokens"))
                if cached_tok is None:
                    cached_tok = _as_non_negative_int(raw_usage.get("prompt_cache_hit_tokens"))
                if cached_tok is None:
                    cached_tok = _as_non_negative_int(raw_usage.get("cached_tokens"))

    return in_tok, out_tok, cached_tok


def _accumulate_optional(current: int | None, delta: int | None) -> int | None:
    if delta is None:
        return current
    return (current or 0) + delta


class ContextBreakdownItem(BaseModel):
    """上下文单个分类的 Token 构成条目。"""

    key: str
    label: str
    tokens: int = Field(ge=0)
    count: int = Field(default=0, ge=0)


class ContextWindowSnapshot(BaseModel):
    """回复结束后的会话输入窗口估算及构成明细。"""

    estimated_input_tokens: int = Field(ge=0)
    input_limit_tokens: int = Field(gt=0)
    soft_limit_tokens: int | None = Field(default=None, ge=0)
    model_name: str | None = None
    turn_count: int = Field(default=0, ge=0)
    tool_call_count: int = Field(default=0, ge=0)
    folded_tool_groups: int = Field(default=0, ge=0)
    compaction_count: int = Field(default=0, ge=0)
    saved_input_tokens: int = Field(default=0, ge=0)
    cache_hit_rate: float | None = Field(default=None, ge=0.0, le=1.0)
    total_model_calls: int = Field(default=0, ge=0)
    by_category: list[ContextBreakdownItem] = Field(default_factory=list)


class StageTokenStats(BaseModel):
    """单个执行阶段的 Token 与调用统计。"""

    calls: int = 0
    retries: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    effective_input_tokens: int = 0
    effective_output_tokens: int = 0
    unknown_usage_calls: int = 0


class TokenUsageSummary(BaseModel):
    """全链路 Token 用量与预算统计汇总。"""

    total_calls: int = 0
    total_retries: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cached_tokens: int | None = None
    estimated_input_tokens: int = 0
    estimated_output_tokens: int = 0
    unknown_usage_calls: int = 0
    effective_input_tokens: int = 0
    effective_output_tokens: int = 0
    folded_tool_groups: int = 0
    compaction_count: int = 0
    saved_input_tokens: int = 0
    by_stage: dict[str, StageTokenStats] = Field(default_factory=dict)


class TokenUsageLedger:
    """线程安全的分阶段 Token 用量账本。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._by_stage: dict[str, StageTokenStats] = {}
        self._folded_tool_groups = 0
        self._compaction_count = 0
        self._saved_input_tokens = 0

    def record_call(
        self,
        *,
        stage: str,
        input_tokens: int | None,
        output_tokens: int | None,
        cached_tokens: int | None,
        estimated_input_tokens: int,
        estimated_output_tokens: int,
        retrying: bool = False,
    ) -> None:
        """记录单次模型调用的真实与估算 Token 用量。"""
        stage_key = stage.strip() or "default"
        with self._lock:
            stats = self._by_stage.setdefault(stage_key, StageTokenStats())
            stats.calls += 1
            if retrying:
                stats.retries += 1
            stats.input_tokens = _accumulate_optional(stats.input_tokens, input_tokens)
            stats.output_tokens = _accumulate_optional(stats.output_tokens, output_tokens)
            stats.cached_tokens = _accumulate_optional(stats.cached_tokens, cached_tokens)
            stats.estimated_input_tokens += max(0, estimated_input_tokens)
            stats.estimated_output_tokens += max(0, estimated_output_tokens)
            stats.effective_input_tokens += (
                input_tokens if input_tokens is not None else max(0, estimated_input_tokens)
            )
            stats.effective_output_tokens += (
                output_tokens if output_tokens is not None else max(0, estimated_output_tokens)
            )
            if input_tokens is None and output_tokens is None:
                stats.unknown_usage_calls += 1

    def record_context_governance(
        self,
        *,
        folded_groups: int = 0,
        compacted: bool = False,
        saved_tokens: int = 0,
    ) -> None:
        """累计上下文治理统计（工具折叠数、历史压缩次数与节省的输入 Token）。"""
        with self._lock:
            self._folded_tool_groups += max(0, folded_groups)
            if compacted:
                self._compaction_count += 1
            self._saved_input_tokens += max(0, saved_tokens)

    def export_summary(self) -> TokenUsageSummary:
        """导出账本当前聚合快照副本。"""
        with self._lock:
            by_stage = {k: v.model_copy() for k, v in self._by_stage.items()}
            folded_groups = self._folded_tool_groups
            compaction_count = self._compaction_count
            saved_input_tokens = self._saved_input_tokens

        total_calls = 0
        total_retries = 0
        input_tokens: int | None = None
        output_tokens: int | None = None
        cached_tokens: int | None = None
        est_in = 0
        est_out = 0
        unknown_calls = 0

        for stats in by_stage.values():
            total_calls += stats.calls
            total_retries += stats.retries
            input_tokens = _accumulate_optional(input_tokens, stats.input_tokens)
            output_tokens = _accumulate_optional(output_tokens, stats.output_tokens)
            cached_tokens = _accumulate_optional(cached_tokens, stats.cached_tokens)
            est_in += stats.estimated_input_tokens
            est_out += stats.estimated_output_tokens
            unknown_calls += stats.unknown_usage_calls

        total_tokens = (
            input_tokens + output_tokens
            if input_tokens is not None and output_tokens is not None
            else None
        )
        return TokenUsageSummary(
            total_calls=total_calls,
            total_retries=total_retries,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cached_tokens=cached_tokens,
            estimated_input_tokens=est_in,
            estimated_output_tokens=est_out,
            unknown_usage_calls=unknown_calls,
            effective_input_tokens=sum(s.effective_input_tokens for s in by_stage.values()),
            effective_output_tokens=sum(s.effective_output_tokens for s in by_stage.values()),
            folded_tool_groups=folded_groups,
            compaction_count=compaction_count,
            saved_input_tokens=saved_input_tokens,
            by_stage=by_stage,
        )
