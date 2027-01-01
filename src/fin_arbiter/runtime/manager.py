"""单机后台任务协程管理器与投研任务执行管道。"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from sqlalchemy import select
from sqlalchemy.exc import ArgumentError

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import DispatchResponse
from fin_arbiter.core.config import settings
from fin_arbiter.core.database import (
    DatabaseUnavailableError,
    DatabaseUnconfiguredError,
    get_session_factory,
)
from fin_arbiter.core.execution import (
    BudgetExhaustedError,
    ExecutionBudget,
    ExecutionContext,
    ExecutionControlSignal,
    TaskCancelledError,
    execution_context_scope,
)
from fin_arbiter.core.observability import flush_langfuse_async
from fin_arbiter.memory.service import (
    MemoryContext,
    ensure_observations_for_decisions,
    memory_context_scope,
)
from fin_arbiter.records.archives import extract_model_info, save_research_archive
from fin_arbiter.records.context import (
    AccountBindingError,
    bound_account_context,
    resolve_account_binding,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.runtime.checkpointer import SqlAlchemyCheckpointSaver
from fin_arbiter.runtime.models import ResearchTask, TaskStatus
from fin_arbiter.runtime.service import (
    claim_pending_task,
    extract_budget_limits,
    finish_task_success,
    finish_task_terminal,
    is_task_cancelled,
    reap_stale_running_tasks,
    record_budget_consumption,
    record_task_event,
)

if TYPE_CHECKING:
    from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)


def _sanitize_error_message(exc: BaseException) -> str:
    """将底层异常脱敏为对外可安全展示的任务失败说明。"""
    if isinstance(exc, TaskCancelledError | asyncio.CancelledError):
        return "任务被取消中断"
    if isinstance(exc, BudgetExhaustedError):
        return str(exc) or "任务超出预算限制"
    if isinstance(exc, AccountBindingError):
        return f"账户绑定解析失败: {exc}"
    return "投研执行发生内部异常"


def _build_model_info(use_memory: bool, started_at: datetime) -> dict[str, Any]:
    info = extract_model_info()
    if use_memory:
        info["use_memory"] = True
        info["memory_as_of"] = started_at.isoformat()
    return info


async def run_task_pipeline(
    task_id: uuid.UUID,
    *,
    session_factory: sessionmaker[Session] | None = None,
    dispatcher: DispatcherAgent | None = None,
    context_ref: dict[str, Any] | None = None,
) -> None:
    """领取 PENDING 任务、驱动 DispatcherAgent 流式执行并持久化阶段事件与终态结果。"""
    factory = session_factory or get_session_factory()
    with factory() as session:
        task = claim_pending_task(session, task_id)
        if task is None:
            logger.warning("任务不可领取或已开始执行: task_id=%s", task_id)
            return
        payload = dict(task.request_payload)
        thread_id = task.thread_id
        deadline = task.deadline
        started_at = ensure_utc(task.started_at) or datetime.now(UTC)

    limits = extract_budget_limits(payload)

    def _is_cancelled() -> bool:
        with factory() as sess:
            return is_task_cancelled(sess, task_id)

    def _on_budget_consume(calls: int, retries: int) -> None:
        with factory() as sess:
            record_budget_consumption(sess, task_id, calls, retries)

    exec_ctx = ExecutionContext(
        task_id=task_id,
        deadline=deadline,
        budget=ExecutionBudget(
            max_duration_seconds=float(limits["timeout_seconds"]),
            max_model_calls=limits["max_model_calls"],
            max_retries=limits["max_retries"],
        ),
        is_cancelled_callback=_is_cancelled,
        on_budget_consume=_on_budget_consume,
        session_id=thread_id,
    )
    if context_ref is not None:
        context_ref["ctx"] = exec_ctx

    events_iter = None
    binding = None
    memory_ctx = None
    succeeded = False

    try:
        query = str(payload["query"])
        history = payload.get("history")
        raw_images = payload.get("images") or []
        use_account = bool(payload.get("use_account", False))
        archive = bool(payload.get("archive", False))
        use_memory = bool(payload.get("use_memory", False))

        image_attachments: list[dict[str, str]] = []
        if raw_images:
            from fin_arbiter.api.routes.dispatch import load_attachment_data_url

            for fname in raw_images:
                if isinstance(fname, str) and fname.strip():
                    data_url, public_url = await asyncio.to_thread(
                        load_attachment_data_url, fname.strip()
                    )
                    image_attachments.append({"data_url": data_url, "url": public_url})

        if use_account:
            requested_acc_id = payload.get("account_id")
            binding = await asyncio.to_thread(
                resolve_account_binding,
                str(requested_acc_id) if requested_acc_id else None,
            )
        if use_memory:
            memory_ctx = MemoryContext(as_of=started_at, use_memory=True)

        active_dispatcher = dispatcher or DispatcherAgent(
            checkpointer=SqlAlchemyCheckpointSaver(session_factory=factory)
        )
        seq = 0
        completed = False
        has_errored = False
        final_response_obj: DispatchResponse | None = None
        complete_stage = "评估总结"
        complete_event = "complete"
        complete_message = "分析完成"

        with (
            bound_account_context(binding),
            memory_context_scope(memory_ctx),
            execution_context_scope(exec_ctx),
        ):
            events_iter = active_dispatcher.stream_chat(
                user_query=query,
                history=history,
                thread_id=thread_id,
                image_attachments=image_attachments or None,
            )
            async for ev in events_iter:
                exec_ctx.check_active()
                if ev.event == "error":
                    has_errored = True
                    seq += 1
                    with factory() as sess:
                        record_task_event(
                            sess,
                            task_id,
                            seq=seq,
                            stage=ev.stage,
                            event=ev.event,
                            message=ev.message,
                            payload=ev.data,
                        )
                    break

                if ev.event == "complete":
                    final_response_obj = (
                        DispatchResponse.model_validate(ev.data) if ev.data else None
                    )
                    complete_stage = ev.stage
                    complete_event = ev.event
                    complete_message = ev.message
                    completed = True
                    break

                seq += 1
                with factory() as sess:
                    record_task_event(
                        sess,
                        task_id,
                        seq=seq,
                        stage=ev.stage,
                        event=ev.event,
                        message=ev.message,
                        payload=ev.data,
                    )

        if completed and not has_errored and final_response_obj is not None:
            seq += 1

            def _archive_callback(sess: Session, resp: DispatchResponse) -> DispatchResponse:
                persisted = save_research_archive(
                    session=sess,
                    query=query,
                    request_payload=payload,
                    response=resp,
                    started_at=started_at,
                    completed_at=datetime.now(UTC),
                    model_info=_build_model_info(use_memory, started_at),
                )
                if use_memory and persisted.archive and persisted.archive.decision_ids:
                    ensure_observations_for_decisions(sess, persisted.archive.decision_ids)
                return persisted

            with factory() as sess:
                succeeded = finish_task_success(
                    sess,
                    task_id,
                    result_obj=final_response_obj,
                    complete_seq=seq,
                    complete_stage=complete_stage,
                    complete_event=complete_event,
                    complete_message=complete_message,
                    archive_fn=_archive_callback if archive else None,
                )
        else:
            with factory() as sess:
                finish_task_terminal(
                    sess,
                    task_id,
                    target_status=TaskStatus.FAILED,
                    error_message="任务未产出完整完成结果",
                    stop_reason="INCOMPLETE_RESULT",
                )

    except TaskCancelledError:
        logger.info("任务执行被主动取消: task_id=%s", task_id)
        if not succeeded:
            with factory() as sess:
                finish_task_terminal(
                    sess,
                    task_id,
                    target_status=TaskStatus.CANCELLED,
                    error_message="任务被取消中断",
                    stop_reason="USER_CANCELLED",
                )
    except BudgetExhaustedError as exc:
        logger.warning("任务执行超出预算限制: task_id=%s, exc=%s", task_id, exc)
        if not succeeded:
            with factory() as sess:
                finish_task_terminal(
                    sess,
                    task_id,
                    target_status=TaskStatus.FAILED,
                    error_message=str(exc) or "任务超出预算限制",
                    stop_reason="BUDGET_EXHAUSTED",
                )
    except asyncio.CancelledError:
        logger.info("任务协程收到 CancelledError: task_id=%s", task_id)
        if not succeeded:
            with factory() as sess:
                cancelled = is_task_cancelled(sess, task_id)
                finish_task_terminal(
                    sess,
                    task_id,
                    target_status=TaskStatus.CANCELLED if cancelled else TaskStatus.INTERRUPTED,
                    error_message="任务被取消中断" if cancelled else "任务被异步中断",
                    stop_reason="USER_CANCELLED" if cancelled else "INTERRUPTED",
                )
        raise
    except ExecutionControlSignal as exc:
        logger.warning("捕获执行控制信号: task_id=%s, exc=%s", task_id, exc)
        if not succeeded:
            with factory() as sess:
                finish_task_terminal(
                    sess,
                    task_id,
                    target_status=TaskStatus.FAILED,
                    error_message=str(exc),
                    stop_reason="TERMINATED",
                )
    except Exception as exc:
        logger.exception("任务执行失败: task_id=%s", task_id)
        if not succeeded:
            with factory() as sess:
                finish_task_terminal(
                    sess,
                    task_id,
                    target_status=TaskStatus.FAILED,
                    error_message=_sanitize_error_message(exc),
                    stop_reason="INTERNAL_ERROR",
                )
    finally:
        if events_iter is not None and hasattr(events_iter, "aclose"):
            try:
                with bound_account_context(binding), memory_context_scope(memory_ctx):
                    await events_iter.aclose()
            except Exception as exc:
                logger.warning("关闭事件生成器资源异常: task_id=%s, err=%s", task_id, exc)
        flush_langfuse_async()


class TaskManager:
    """进程内异步投研任务后台调度与生命周期管理器。"""

    def __init__(self) -> None:
        self._running_tasks: dict[uuid.UUID, asyncio.Task[None]] = {}
        self._task_contexts: dict[uuid.UUID, dict[str, Any]] = {}
        self._task_factories: dict[uuid.UUID, sessionmaker[Session] | None] = {}
        self._lock = asyncio.Lock()
        self._session_factory: sessionmaker[Session] | None = None
        self._dispatcher: DispatcherAgent | None = None

    def configure(
        self,
        *,
        session_factory: sessionmaker[Session] | None = None,
        dispatcher: DispatcherAgent | None = None,
    ) -> None:
        """配置全局会话工厂与共享调度智能体。"""
        self._session_factory = session_factory
        self._dispatcher = dispatcher

    async def startup(self) -> None:
        """启动恢复：收敛遗留运行中任务为 INTERRUPTED，并拉起遗留 PENDING 任务。"""
        if self._session_factory is None and not settings.database_url:
            return
        try:
            factory = self._session_factory or get_session_factory()
        except (DatabaseUnconfiguredError, DatabaseUnavailableError, ArgumentError, ValueError):
            return

        def _recover() -> list[uuid.UUID]:
            with factory() as session:
                reaped = reap_stale_running_tasks(session)
                if reaped:
                    logger.info("启动收敛遗留运行中任务: %s", reaped)
                return list(
                    session.scalars(
                        select(ResearchTask.id).where(ResearchTask.status == TaskStatus.PENDING.value)
                    ).all()
                )

        try:
            pending_ids = await asyncio.wait_for(asyncio.to_thread(_recover), timeout=3.0)
            for tid in pending_ids:
                await self.submit_task(tid, session_factory=factory)
        except TimeoutError:
            logger.warning("服务启动阶段恢复数据库检查超时，已跳过")
        except Exception:
            logger.exception("服务启动阶段恢复调度失败")

    async def submit_task(
        self,
        task_id: uuid.UUID,
        *,
        session_factory: sessionmaker[Session] | None = None,
    ) -> asyncio.Task[None]:
        """提交投研任务至当前事件循环后台运行。"""
        effective_factory = session_factory or self._session_factory
        async with self._lock:
            existing = self._running_tasks.get(task_id)
            if existing is not None and not existing.done():
                return existing

            context_holder: dict[str, Any] = {}
            coro = run_task_pipeline(
                task_id,
                session_factory=effective_factory,
                dispatcher=self._dispatcher,
                context_ref=context_holder,
            )
            async_task = asyncio.create_task(coro)
            self._running_tasks[task_id] = async_task
            self._task_contexts[task_id] = context_holder
            self._task_factories[task_id] = effective_factory

            def _on_done(done_task: asyncio.Task[None]) -> None:
                self._running_tasks.pop(task_id, None)
                self._task_contexts.pop(task_id, None)
                task_factory = self._task_factories.pop(task_id, effective_factory)
                if not done_task.cancelled() and done_task.exception() is not None:
                    logger.error(
                        "后台任务未捕获异常: task_id=%s, exc=%s",
                        task_id,
                        done_task.exception(),
                    )
                    try:
                        fb_factory = task_factory or get_session_factory()
                        with fb_factory() as sess:
                            finish_task_terminal(
                                sess,
                                task_id,
                                target_status=TaskStatus.FAILED,
                                error_message="投研执行发生内部异常",
                                stop_reason="INTERNAL_ERROR",
                            )
                    except Exception:
                        logger.exception("兜底标记任务失败异常: task_id=%s", task_id)

            async_task.add_done_callback(_on_done)
            return async_task

    async def cancel_task(self, task_id: uuid.UUID) -> bool:
        """向进程内运行中的任务发送协作式取消与协程中断信号。"""
        async with self._lock:
            task = self._running_tasks.get(task_id)
            holder = self._task_contexts.get(task_id)

        if holder is not None:
            ctx = holder.get("ctx")
            if ctx is not None:
                ctx.mark_cancelled()

        if task is not None and not task.done():
            task.cancel()
            return True
        return False

    async def shutdown(self, timeout: float = 5.0) -> None:
        """停机优雅收尾：取消后台协程并将未完结任务收敛为 INTERRUPTED（不触发 USER_CANCELLED）。"""
        async with self._lock:
            pending_items = list(self._task_factories.items())
            tasks = list(self._running_tasks.values())

        if not tasks:
            return

        for t in tasks:
            if not t.done():
                t.cancel()

        try:
            await asyncio.wait_for(
                asyncio.gather(*tasks, return_exceptions=True),
                timeout=timeout,
            )
        except TimeoutError:
            logger.warning("停机等待超时，部分后台任务协程尚未完全退出")

        for tid, task_factory in pending_items:
            try:
                fb_factory = task_factory or self._session_factory or get_session_factory()
                with fb_factory() as sess:
                    finish_task_terminal(
                        sess,
                        tid,
                        target_status=TaskStatus.INTERRUPTED,
                        error_message="应用进程退出，任务被中断",
                        stop_reason="SHUTDOWN",
                    )
            except Exception:
                logger.exception("停机中断状态落库失败: task_id=%s", tid)

        async with self._lock:
            self._running_tasks.clear()
            self._task_contexts.clear()
            self._task_factories.clear()

    @property
    def running_count(self) -> int:
        """当前运行中的后台任务数量。"""
        return len(self._running_tasks)


_global_manager: TaskManager | None = None


def get_task_manager() -> TaskManager:
    """获取进程内全局 TaskManager 单例。"""
    global _global_manager
    if _global_manager is None:
        _global_manager = TaskManager()
    return _global_manager
