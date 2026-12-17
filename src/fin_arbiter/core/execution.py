"""核心执行控制信号与共享上下文模块。

定义运行期取消、预算耗尽异常及跨协程/线程池共享的执行控制上下文。
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import uuid
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from fin_arbiter.core.token_budget import (
    TokenUsageLedger,
    TokenUsageSummary,
    estimate_messages_tokens,
    extract_usage_from_message,
)


class ExecutionControlSignal(Exception):
    """执行控制基础信号。"""


class TaskCancelledError(ExecutionControlSignal):
    """任务被显式取消中断。"""


class BudgetExhaustedError(ExecutionControlSignal):
    """任务执行超出预算限制（时长、调用次数或重试次数）。"""


@dataclass
class ExecutionBudget:
    """任务执行预算约束。"""

    max_duration_seconds: float = 900.0
    max_model_calls: int = 64
    max_retries: int = 4


@dataclass
class ExecutionBudgetUsage:
    """任务执行预算消耗统计。"""

    model_calls: int = 0
    retries: int = 0


class ExecutionContext:
    """跨组件共享的运行时执行控制上下文。"""

    def __init__(
        self,
        task_id: uuid.UUID | str,
        deadline: datetime | None = None,
        budget: ExecutionBudget | None = None,
        initial_usage: ExecutionBudgetUsage | None = None,
        is_cancelled_callback: Callable[[], bool] | None = None,
        on_budget_consume: Callable[[int, int], None] | None = None,
        enforce_budget: bool = True,
        session_id: str | None = None,
        callbacks: Sequence[Any] | None = None,
    ) -> None:
        self.task_id = task_id
        self.session_id = session_id
        if deadline is not None:
            deadline = (
                deadline.replace(tzinfo=UTC)
                if deadline.tzinfo is None
                else deadline.astimezone(UTC)
            )
        self.deadline = deadline
        self.budget = budget or ExecutionBudget()
        self.usage = initial_usage or ExecutionBudgetUsage()
        self._is_cancelled_callback = is_cancelled_callback
        self._on_budget_consume = on_budget_consume
        self.enforce_budget = enforce_budget
        self._lock = threading.Lock()
        self._cancelled = False
        self._token_ledger = TokenUsageLedger()
        if callbacks is not None:
            self.callbacks: tuple[Any, ...] = tuple(cb for cb in callbacks if cb is not None)
        else:
            from fin_arbiter.core.observability import create_langfuse_callback

            cb = create_langfuse_callback()
            self.callbacks = (cb,) if cb is not None else ()

    def mark_cancelled(self) -> None:
        """在内存中标记取消意图。"""
        with self._lock:
            self._cancelled = True

    def is_cancelled(self) -> bool:
        """判断是否已触发取消。"""
        with self._lock:
            if self._cancelled:
                return True
        if self._is_cancelled_callback is not None:
            return self._is_cancelled_callback()
        return False

    def check_active(self) -> None:
        """检查取消标记与截止时间，不满足则抛出对应控制异常。"""
        if self.is_cancelled():
            raise TaskCancelledError("任务已被用户或系统取消")

        if self.deadline is not None and datetime.now(UTC) >= self.deadline:
            raise BudgetExhaustedError("任务执行超过最大截止时间预算")

    def remaining_timeout(self) -> float | None:
        """计算距离截止时间的剩余秒数；超时则抛出 BudgetExhaustedError。"""
        self.check_active()
        if self.deadline is None:
            return self.budget.max_duration_seconds

        remaining = (self.deadline - datetime.now(UTC)).total_seconds()
        if remaining <= 0:
            raise BudgetExhaustedError("任务执行超过最大时长预算")
        return max(1.0, remaining)

    def reserve_model_call(self, retrying: bool = False) -> None:
        """在发起模型请求前原子预占调用预算与重试预算。"""
        self.check_active()
        with self._lock:
            if self.enforce_budget and self.usage.model_calls >= self.budget.max_model_calls:
                raise BudgetExhaustedError(
                    f"模型调用次数达到上限: {self.usage.model_calls}/{self.budget.max_model_calls}"
                )
            if self.enforce_budget and retrying and self.usage.retries >= self.budget.max_retries:
                raise BudgetExhaustedError(
                    f"模型重试次数达到上限: {self.usage.retries}/{self.budget.max_retries}"
                )
            self.usage.model_calls += 1
            if retrying:
                self.usage.retries += 1
            current_calls = self.usage.model_calls
            current_retries = self.usage.retries

        if self._on_budget_consume is not None:
            with contextlib.suppress(Exception):
                self._on_budget_consume(current_calls, current_retries)

    def record_model_usage(
        self,
        *,
        messages: Sequence[Any],
        raw_response: Any,
        stage: str | None = None,
        retrying: bool = False,
    ) -> None:
        """从模型输入消息与原始响应提取并记录 Token 用量。"""
        in_tok, out_tok, cached_tok = extract_usage_from_message(raw_response)
        self.record_token_usage(
            stage=stage,
            input_tokens=in_tok,
            output_tokens=out_tok,
            cached_tokens=cached_tok,
            estimated_input_tokens=estimate_messages_tokens(messages),
            estimated_output_tokens=(
                estimate_messages_tokens([raw_response]) if raw_response is not None else 0
            ),
            retrying=retrying,
        )

    def record_token_usage(
        self,
        *,
        stage: str | None = None,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cached_tokens: int | None = None,
        estimated_input_tokens: int = 0,
        estimated_output_tokens: int = 0,
        retrying: bool = False,
    ) -> None:
        """向当前上下文账本记录一次模型调用的真实与估算 Token 用量。"""
        resolved_stage = stage or get_current_execution_stage()
        self._token_ledger.record_call(
            stage=resolved_stage,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cached_tokens=cached_tokens,
            estimated_input_tokens=estimated_input_tokens,
            estimated_output_tokens=estimated_output_tokens,
            retrying=retrying,
        )

    def record_context_governance(
        self,
        *,
        folded_groups: int = 0,
        compacted: bool = False,
        saved_tokens: int = 0,
    ) -> None:
        """向当前上下文账本记录折叠工具组数、压缩次数与节省的输入 Token。"""
        self._token_ledger.record_context_governance(
            folded_groups=folded_groups,
            compacted=compacted,
            saved_tokens=saved_tokens,
        )

    def export_token_usage(self) -> TokenUsageSummary:
        """导出当前上下文累计 Token 用量快照。"""
        return self._token_ledger.export_summary()


_current_execution_context: contextvars.ContextVar[ExecutionContext | None] = (
    contextvars.ContextVar("current_execution_context", default=None)
)
_current_execution_stage: contextvars.ContextVar[str] = contextvars.ContextVar(
    "current_execution_stage", default="default"
)


@dataclass(frozen=True)
class ToolCallScope:
    """当前正在执行的工具调用标识上下文。"""

    tool_call_id: str
    tool_name: str


_current_tool_call: contextvars.ContextVar[ToolCallScope | None] = (
    contextvars.ContextVar("current_tool_call", default=None)
)
_current_progress_emitter: contextvars.ContextVar[
    Callable[[dict[str, Any]], None] | None
] = contextvars.ContextVar("current_progress_emitter", default=None)


def get_current_execution_context() -> ExecutionContext | None:
    """获取当前协程或线程中的执行控制上下文。"""
    return _current_execution_context.get()


def get_current_execution_stage() -> str:
    """获取当前协程或线程中的执行阶段标签。"""
    return _current_execution_stage.get()


def get_current_tool_call() -> ToolCallScope | None:
    """获取当前正在执行的父工具调用作用域。"""
    return _current_tool_call.get()


@contextmanager
def execution_stage_scope(stage: str) -> Generator[str]:
    """绑定执行阶段标签到当前上下文变量。"""
    token = _current_execution_stage.set(stage)
    try:
        yield stage
    finally:
        _current_execution_stage.reset(token)


@contextmanager
def tool_call_scope(tool_call_id: str, tool_name: str) -> Generator[ToolCallScope]:
    """绑定父工具调用标识到当前上下文，供嵌套子图或并发池透传归属。"""
    scope = ToolCallScope(tool_call_id=tool_call_id, tool_name=tool_name)
    token = _current_tool_call.set(scope)
    try:
        yield scope
    finally:
        _current_tool_call.reset(token)


@contextmanager
def progress_emitter_scope(
    emitter: Callable[[dict[str, Any]], None] | None,
) -> Generator[None]:
    """绑定工具内部实时进度回调函数到当前上下文。"""
    token = _current_progress_emitter.set(emitter)
    try:
        yield None
    finally:
        _current_progress_emitter.reset(token)


def emit_tool_progress(
    *,
    sub_stage: str,
    stage: str,
    message: str,
    data: dict[str, Any] | None = None,
) -> None:
    """向当前监听的任务流发射一条工具子进度事件，无监听时静默忽略。"""
    emitter = _current_progress_emitter.get()
    if emitter is None:
        return
    scope = _current_tool_call.get()
    payload: dict[str, Any] = dict(data) if data is not None else {}
    payload.setdefault("sub_stage", sub_stage)
    if scope is not None:
        payload.setdefault("parent_tool_call_id", scope.tool_call_id)
        payload.setdefault("tool_name", scope.tool_name)
    with contextlib.suppress(Exception):
        emitter(
            {
                "stage": stage,
                "message": message,
                "data": payload,
            }
        )


def check_execution_active() -> None:
    """若当前存在执行上下文，校验其未取消且未超时。"""
    ctx = _current_execution_context.get()
    if ctx is not None:
        ctx.check_active()


@contextmanager
def execution_context_scope(
    ctx: ExecutionContext | None,
) -> Generator[ExecutionContext | None]:
    """绑定执行控制上下文到当前上下文变量。"""
    token = _current_execution_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_execution_context.reset(token)
