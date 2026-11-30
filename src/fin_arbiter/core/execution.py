"""核心执行控制信号与共享上下文模块。

定义运行期取消、预算耗尽异常及跨协程/线程池共享的执行控制上下文。
"""

from __future__ import annotations

import contextlib
import contextvars
import threading
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime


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
    ) -> None:
        self.task_id = task_id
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
        self._lock = threading.Lock()
        self._cancelled = False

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
            if self.usage.model_calls >= self.budget.max_model_calls:
                raise BudgetExhaustedError(
                    f"模型调用次数达到上限: {self.usage.model_calls}/{self.budget.max_model_calls}"
                )
            if retrying and self.usage.retries >= self.budget.max_retries:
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


_current_execution_context: contextvars.ContextVar[ExecutionContext | None] = (
    contextvars.ContextVar("current_execution_context", default=None)
)


def get_current_execution_context() -> ExecutionContext | None:
    """获取当前协程或线程中的执行控制上下文。"""
    return _current_execution_context.get()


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
