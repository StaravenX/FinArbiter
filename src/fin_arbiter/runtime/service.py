"""单机投研任务持久化与状态流转服务。"""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

from sqlalchemy import and_, delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from fin_arbiter.agent.schema import ArchiveReceipt, ArchiveReceiptStatus, DispatchResponse
from fin_arbiter.runtime.models import ResearchTask, ResearchTaskEvent, TaskStatus
from fin_arbiter.runtime.schema import TaskCreateRequest

logger = logging.getLogger(__name__)


class TaskRuntimeError(Exception):
    """投研任务运行时基础异常。"""


class TaskNotFoundError(TaskRuntimeError):
    """任务不存在。"""


class TaskPayloadConflictError(TaskRuntimeError):
    """幂等键相同但请求参数不一致冲突。"""


def build_request_payload(req: TaskCreateRequest) -> dict[str, Any]:
    """提取任务请求的规范化持久化快照。"""
    return {
        "query": req.query,
        "images": list(req.images),
        "thread_id": req.thread_id,
        "history": req.history,
        "archive": req.archive,
        "use_account": req.use_account,
        "account_id": str(req.account_id) if req.account_id is not None else None,
        "use_memory": req.use_memory,
        "timeout_seconds": req.timeout_seconds,
        "max_model_calls": req.max_model_calls,
        "max_retries": req.max_retries,
    }


def extract_budget_limits(request_payload: dict[str, Any]) -> dict[str, int]:
    """从任务请求快照派生预算上限视图。"""
    return {
        "timeout_seconds": int(request_payload.get("timeout_seconds", 900)),
        "max_model_calls": int(request_payload.get("max_model_calls", 64)),
        "max_retries": int(request_payload.get("max_retries", 4)),
    }


def create_research_task(
    session: Session,
    req: TaskCreateRequest,
) -> tuple[ResearchTask, bool]:
    """按幂等键创建或复用投研任务，载荷冲突时抛出 TaskPayloadConflictError。"""
    payload = build_request_payload(req)
    stmt = select(ResearchTask).where(ResearchTask.idempotency_key == req.idempotency_key)
    existing = session.scalar(stmt)
    if existing is not None:
        if existing.request_payload != payload:
            raise TaskPayloadConflictError("相同幂等键已存在且请求参数不一致")
        return existing, False

    task = ResearchTask(
        idempotency_key=req.idempotency_key,
        thread_id=req.thread_id or str(uuid.uuid4()),
        request_payload=payload,
        status=TaskStatus.PENDING.value,
        created_at=datetime.now(UTC),
    )
    session.add(task)
    try:
        session.commit()
        session.refresh(task)
        return task, True
    except IntegrityError:
        session.rollback()
        conflict_task = session.scalar(stmt)
        if conflict_task is not None:
            if conflict_task.request_payload != payload:
                raise TaskPayloadConflictError("相同幂等键已存在且请求参数不一致") from None
            return conflict_task, False
        raise


def get_research_task(session: Session, task_id: uuid.UUID) -> ResearchTask | None:
    """查询单个投研任务。"""
    return session.scalar(select(ResearchTask).where(ResearchTask.id == task_id))


def list_research_tasks(
    session: Session,
    *,
    status: str | None = None,
    thread_id: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> tuple[list[ResearchTask], int]:
    """分页查询投研任务列表与总数。"""
    limit = max(1, min(limit, 100))
    offset = max(0, offset)
    filters = []
    if status is not None:
        filters.append(ResearchTask.status == status)
    if thread_id is not None:
        filters.append(ResearchTask.thread_id == thread_id)

    total = session.scalar(select(func.count()).select_from(ResearchTask).where(*filters)) or 0
    rows = list(
        session.scalars(
            select(ResearchTask)
            .where(*filters)
            .order_by(ResearchTask.created_at.desc())
            .offset(offset)
            .limit(limit)
        ).all()
    )
    return rows, total


def get_task_events(
    session: Session,
    task_id: uuid.UUID,
    *,
    limit: int = 100,
) -> list[ResearchTaskEvent]:
    """按序号正序获取任务最近阶段事件列表。"""
    limit = max(1, min(limit, 500))
    desc_events = list(
        session.scalars(
            select(ResearchTaskEvent)
            .where(ResearchTaskEvent.task_id == task_id)
            .order_by(ResearchTaskEvent.seq.desc())
            .limit(limit)
        ).all()
    )
    desc_events.reverse()
    return desc_events


def get_task_max_seq(session: Session, task_id: uuid.UUID) -> int:
    """获取任务已保存事件的最大序号，无事件时返回 0。"""
    val = session.scalar(
        select(func.coalesce(func.max(ResearchTaskEvent.seq), 0)).where(
            ResearchTaskEvent.task_id == task_id
        )
    )
    return int(val or 0)


def fetch_task_batch_and_status(
    session: Session,
    task_id: uuid.UUID,
    *,
    after_seq: int,
    limit: int = 100,
) -> tuple[list[ResearchTaskEvent], str, str | None, str | None] | None:
    """读取游标之后的新增事件与任务当前状态，任务不存在时返回 None。"""
    task = get_research_task(session, task_id)
    if task is None:
        return None

    limit = max(1, min(limit, 500))
    events = list(
        session.scalars(
            select(ResearchTaskEvent)
            .where(
                ResearchTaskEvent.task_id == task_id,
                ResearchTaskEvent.seq > after_seq,
            )
            .order_by(ResearchTaskEvent.seq.asc())
            .limit(limit)
        ).all()
    )
    return events, task.status, task.error_message, task.stop_reason


def claim_pending_task(session: Session, task_id: uuid.UUID) -> ResearchTask | None:
    """原子领取 PENDING 任务转为 RUNNING，并设定执行起始时刻与截止时间。"""
    now = datetime.now(UTC)
    task = session.scalar(
        select(ResearchTask)
        .where(
            ResearchTask.id == task_id,
            ResearchTask.status == TaskStatus.PENDING.value,
        )
        .with_for_update()
    )
    if task is None:
        session.rollback()
        return None

    timeout_seconds = extract_budget_limits(task.request_payload)["timeout_seconds"]
    task.status = TaskStatus.RUNNING.value
    task.cancelled = False
    task.stop_reason = None
    task.started_at = now
    task.deadline = now + timedelta(seconds=timeout_seconds)
    session.commit()
    session.refresh(task)
    return task


def record_task_event(
    session: Session,
    task_id: uuid.UUID,
    *,
    seq: int,
    stage: str,
    event: str,
    message: str = "",
    payload: dict[str, Any] | None = None,
    created_at: datetime | None = None,
) -> ResearchTaskEvent | None:
    """仅当任务处于未取消 RUNNING 状态时追加阶段事件。"""
    task = session.scalar(
        select(ResearchTask).where(
            ResearchTask.id == task_id,
            ResearchTask.status == TaskStatus.RUNNING.value,
            ResearchTask.cancelled.is_(False),
        )
    )
    if task is None:
        return None

    ev = ResearchTaskEvent(
        task_id=task_id,
        seq=seq,
        stage=stage,
        event=event,
        message=message,
        payload=payload,
        created_at=created_at or datetime.now(UTC),
    )
    session.add(ev)
    session.commit()
    session.refresh(ev)
    return ev


def record_budget_consumption(
    session: Session,
    task_id: uuid.UUID,
    model_calls: int,
    retries: int,
) -> None:
    """更新任务累计模型调用与重试次数计数。"""
    session.execute(
        update(ResearchTask)
        .where(ResearchTask.id == task_id)
        .values(model_calls_count=model_calls, model_retries_count=retries)
    )
    session.commit()


def is_task_cancelled(session: Session, task_id: uuid.UUID) -> bool:
    """查询任务是否已标记取消。"""
    task = get_research_task(session, task_id)
    if task is None:
        return True
    return bool(task.cancelled or task.status == TaskStatus.CANCELLING.value)


def request_task_cancellation(session: Session, task_id: uuid.UUID) -> ResearchTask | None:
    """记录用户取消意图：排队中直接 CANCELLED，运行中置 CANCELLING，终态保持不变。"""
    now = datetime.now(UTC)
    task = session.scalar(
        select(ResearchTask).where(ResearchTask.id == task_id).with_for_update()
    )
    if task is None:
        session.rollback()
        return None

    if task.status == TaskStatus.PENDING.value:
        task.status = TaskStatus.CANCELLED.value
        task.cancelled = True
        task.stop_reason = "USER_CANCELLED"
        task.completed_at = now
    elif task.status == TaskStatus.RUNNING.value:
        task.status = TaskStatus.CANCELLING.value
        task.cancelled = True
        task.stop_reason = "USER_CANCELLED"

    session.commit()
    session.refresh(task)
    return task


def finish_task_success(
    session: Session,
    task_id: uuid.UUID,
    *,
    result_obj: DispatchResponse,
    complete_seq: int,
    complete_stage: str,
    complete_event: str,
    complete_message: str,
    archive_fn: Callable[[Session, DispatchResponse], DispatchResponse] | None = None,
) -> bool:
    """在单一事务内提交 SUCCEEDED 终态、落盘 complete 事件并按需触发档案入库。"""
    now = datetime.now(UTC)
    active_stmt = (
        select(ResearchTask)
        .where(
            ResearchTask.id == task_id,
            ResearchTask.status == TaskStatus.RUNNING.value,
            ResearchTask.cancelled.is_(False),
        )
        .with_for_update()
    )
    task = session.scalar(active_stmt)
    if task is None:
        session.rollback()
        return False

    final_response = result_obj
    if archive_fn is not None:
        try:
            final_response = archive_fn(session, result_obj)
        except Exception:
            logger.exception("终态档案落库失败，回滚并降级记录失败凭据: task_id=%s", task_id)
            session.rollback()
            task = session.scalar(active_stmt)
            if task is None:
                session.rollback()
                return False
            final_response = result_obj.model_copy(
                update={
                    "archive": ArchiveReceipt(
                        status=ArchiveReceiptStatus.FAILED,
                        error="投研档案最终事务落库异常",
                    )
                }
            )

    result_payload = final_response.model_dump(mode="json")
    task.status = TaskStatus.SUCCEEDED.value
    task.result_payload = result_payload
    task.completed_at = now
    task.error_message = None

    session.add(
        ResearchTaskEvent(
            task_id=task_id,
            seq=complete_seq,
            stage=complete_stage,
            event=complete_event,
            message=complete_message,
            payload=result_payload,
            created_at=now,
        )
    )
    session.commit()
    return True


def finish_task_terminal(
    session: Session,
    task_id: uuid.UUID,
    *,
    target_status: TaskStatus,
    error_message: str | None = None,
    stop_reason: str | None = None,
) -> bool:
    """将非终态任务流转为 FAILED / CANCELLED / INTERRUPTED 终态，严禁覆盖既有终态。"""
    now = datetime.now(UTC)
    stmt = (
        update(ResearchTask)
        .where(
            ResearchTask.id == task_id,
            ResearchTask.status.in_(
                [
                    TaskStatus.PENDING.value,
                    TaskStatus.RUNNING.value,
                    TaskStatus.CANCELLING.value,
                ]
            ),
        )
        .values(
            status=target_status.value,
            error_message=error_message,
            stop_reason=stop_reason,
            completed_at=now,
        )
    )
    res = session.execute(stmt)
    if res.rowcount != 1:
        session.rollback()
        return False
    session.commit()
    return True


def reap_stale_running_tasks(session: Session) -> list[uuid.UUID]:
    """单机启动时收割上次进程残留的 RUNNING / CANCELLING 任务。"""
    now = datetime.now(UTC)
    stale_tasks = list(
        session.scalars(
            select(ResearchTask)
            .where(
                ResearchTask.status.in_(
                    [TaskStatus.RUNNING.value, TaskStatus.CANCELLING.value]
                )
            )
            .with_for_update()
        ).all()
    )
    reaped_ids: list[uuid.UUID] = []
    for task in stale_tasks:
        is_canc = bool(task.cancelled or task.status == TaskStatus.CANCELLING.value)
        task.status = TaskStatus.CANCELLED.value if is_canc else TaskStatus.INTERRUPTED.value
        task.stop_reason = "USER_CANCELLED" if is_canc else "PROCESS_RESTART"
        task.error_message = "任务被取消中断" if is_canc else "服务重启导致在途任务中断"
        task.completed_at = now
        reaped_ids.append(task.id)
    session.commit()
    return reaped_ids


def _thread_task_condition(thread_id: str) -> Any:
    try:
        parsed_uuid = uuid.UUID(thread_id)
    except ValueError:
        return ResearchTask.thread_id == thread_id
    return or_(
        ResearchTask.thread_id == thread_id,
        and_(ResearchTask.id == parsed_uuid, ResearchTask.thread_id.is_(None)),
    )


def list_active_task_ids_for_thread(session: Session, thread_id: str) -> list[uuid.UUID]:
    """查询指定会话下仍处于未完结状态的任务 ID 列表。"""
    cond = _thread_task_condition(thread_id)
    active_statuses = (
        TaskStatus.PENDING.value,
        TaskStatus.RUNNING.value,
        TaskStatus.CANCELLING.value,
    )
    return list(
        session.scalars(
            select(ResearchTask.id).where(cond, ResearchTask.status.in_(active_statuses))
        ).all()
    )


def delete_thread_tasks(session: Session, thread_id: str) -> int:
    """删除指定会话关联的任务事件与任务记录，保留独立投研档案。"""
    cond = _thread_task_condition(thread_id)
    task_ids = list(session.scalars(select(ResearchTask.id).where(cond)).all())
    if not task_ids:
        return 0
    session.execute(
        delete(ResearchTaskEvent).where(ResearchTaskEvent.task_id.in_(task_ids))
    )
    res = session.execute(delete(ResearchTask).where(ResearchTask.id.in_(task_ids)))
    session.commit()
    return int(res.rowcount or 0)
