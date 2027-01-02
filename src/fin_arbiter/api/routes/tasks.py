"""单机异步投研任务 HTTP 与 SSE 控制路由模块。"""

from __future__ import annotations

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Response, status
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, sessionmaker

from fin_arbiter.api.routes.portfolio import _map_portfolio_errors, get_portfolio_db
from fin_arbiter.research.fact_store import clear_thread_fact_store
from fin_arbiter.runtime.checkpointer import SqlAlchemyCheckpointSaver, get_thread_messages
from fin_arbiter.runtime.events import resolve_event_cursor, task_events_stream_generator
from fin_arbiter.runtime.manager import get_task_manager
from fin_arbiter.runtime.media_cleanup import (
    collect_thread_media,
    delete_media_files,
    extract_media_from_messages,
)
from fin_arbiter.runtime.models import TERMINAL_TASK_STATUSES, ResearchTask, TaskStatus
from fin_arbiter.runtime.schema import (
    TaskCreateRequest,
    TaskCreateResponse,
    TaskDetailResponse,
    TaskEventItem,
    TaskListResponse,
    TaskResultResponse,
    TaskSummaryResponse,
    ThreadMessageItem,
    ThreadMessagesResponse,
    ThreadTruncateRequest,
)
from fin_arbiter.runtime.service import (
    TaskPayloadConflictError,
    create_research_task,
    delete_thread_tasks,
    extract_budget_limits,
    get_research_task,
    get_task_events,
    get_task_max_seq,
    list_active_task_ids_for_thread,
    list_research_tasks,
    request_task_cancellation,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tasks", tags=["投研任务运行时"])


def _to_summary(task: ResearchTask) -> TaskSummaryResponse:
    raw_query = (task.request_payload or {}).get("query")
    query_preview = str(raw_query).strip()[:120] if isinstance(raw_query, str) and raw_query.strip() else None
    return TaskSummaryResponse(
        id=task.id,
        idempotency_key=task.idempotency_key,
        thread_id=task.thread_id,
        query=query_preview,
        status=task.status,
        stop_reason=task.stop_reason,
        budget_limits=extract_budget_limits(task.request_payload),
        budget_usage={
            "model_calls": task.model_calls_count,
            "retries": task.model_retries_count,
        },
        error_message=task.error_message,
        created_at=task.created_at,
        started_at=task.started_at,
        completed_at=task.completed_at,
    )


def _build_task_detail_response(db: Session, task: ResearchTask) -> TaskDetailResponse:
    events = get_task_events(db, task.id, limit=200)
    summary = _to_summary(task)
    return TaskDetailResponse(
        **summary.model_dump(),
        request_payload=task.request_payload,
        events=[
            TaskEventItem(
                seq=e.seq,
                stage=e.stage,
                event=e.event,
                message=e.message,
                payload=e.payload,
                created_at=e.created_at,
            )
            for e in events
        ],
    )


@router.post(
    "",
    response_model=TaskCreateResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="创建异步投研任务",
    description="持久化接收投研请求并在后台启动调度执行，立即返回 202 与 task_id。",
)
async def create_task_endpoint(
    req: TaskCreateRequest,
    db: Annotated[Session, Depends(get_portfolio_db)],
) -> TaskCreateResponse:
    """创建或幂等复用投研任务并触发后台执行。"""
    with _map_portfolio_errors():
        try:
            task, is_new = create_research_task(db, req)
        except TaskPayloadConflictError as exc:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=str(exc),
            ) from exc

    if is_new and task.status == TaskStatus.PENDING.value:
        manager = get_task_manager()
        bind = db.get_bind()
        session_factory = (
            manager._session_factory
            if manager._session_factory is not None
            else sessionmaker(bind=bind, expire_on_commit=False)
        )
        await manager.submit_task(task.id, session_factory=session_factory)

    return TaskCreateResponse(
        task_id=task.id,
        thread_id=task.thread_id,
        status=task.status,
        created_at=task.created_at,
    )


@router.get(
    "",
    response_model=TaskListResponse,
    summary="分页获取投研任务列表",
)
def list_tasks_endpoint(
    db: Annotated[Session, Depends(get_portfolio_db)],
    task_status: Annotated[str | None, Query(alias="status", description="按状态筛选")] = None,
    thread_id: Annotated[str | None, Query(description="按会话线程 ID 筛选")] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="分页大小")] = 20,
    offset: Annotated[int, Query(ge=0, description="偏移量")] = 0,
) -> TaskListResponse:
    """分页查询投研任务列表。"""
    with _map_portfolio_errors():
        tasks, total = list_research_tasks(
            db,
            status=task_status,
            thread_id=thread_id,
            limit=limit,
            offset=offset,
        )
    return TaskListResponse(
        items=[_to_summary(t) for t in tasks],
        total=total,
        limit=limit,
        offset=offset,
    )


@router.get(
    "/threads/{thread_id}/messages",
    response_model=ThreadMessagesResponse,
    summary="获取会话线程持久化多轮对话历史",
)
def get_thread_messages_endpoint(
    thread_id: str,
    db: Annotated[Session, Depends(get_portfolio_db)],
) -> ThreadMessagesResponse:
    """读取指定 thread_id 在 LangGraph 检查点中的多轮对话消息。"""
    with _map_portfolio_errors():
        session_factory = sessionmaker(bind=db.get_bind(), expire_on_commit=False)
        raw_messages = get_thread_messages(thread_id, session_factory=session_factory)
        context_window = None
        if raw_messages:
            completed, _ = list_research_tasks(
                db, thread_id=thread_id, status=TaskStatus.SUCCEEDED.value, limit=1
            )
            if completed:
                context_window = (completed[0].result_payload or {}).get("context_window")
    return ThreadMessagesResponse(
        thread_id=thread_id,
        messages=[ThreadMessageItem.model_validate(item) for item in raw_messages],
        context_window=context_window,
    )


@router.delete(
    "/threads/{thread_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    summary="删除指定对话会话及其关联任务历史",
)
async def delete_thread_endpoint(
    thread_id: str,
    db: Annotated[Session, Depends(get_portfolio_db)],
) -> Response:
    """终止会话在途任务并删除检查点与任务历史，不影响已归档的投研档案。"""
    with _map_portfolio_errors():
        active_ids = list_active_task_ids_for_thread(db, thread_id)
        for tid in active_ids:
            request_task_cancellation(db, tid)

    manager = get_task_manager()
    for tid in active_ids:
        await manager.cancel_task(tid)

    with _map_portfolio_errors():
        session_factory = sessionmaker(bind=db.get_bind(), expire_on_commit=False)
        sbx_files, upl_files = collect_thread_media(db, thread_id, session_factory=session_factory)
        SqlAlchemyCheckpointSaver(session_factory=session_factory).delete_thread(thread_id)
        delete_thread_tasks(db, thread_id)

    delete_media_files(sbx_files, upl_files)
    clear_thread_fact_store(thread_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/threads/{thread_id}/truncate",
    response_model=ThreadMessagesResponse,
    summary="按轮次截断会话历史以便覆盖重新生成",
)
def truncate_thread_endpoint(
    thread_id: str,
    req: ThreadTruncateRequest,
    db: Annotated[Session, Depends(get_portfolio_db)],
) -> ThreadMessagesResponse:
    """回滚指定会话的 LangGraph 检查点至前 keep_turns 轮，丢弃目标轮次及之后的旧回复。"""
    with _map_portfolio_errors():
        active_ids = list_active_task_ids_for_thread(db, thread_id)
        if active_ids:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="当前会话仍有运行中任务，请等待完成或停止后再重新生成",
            )
        session_factory = sessionmaker(bind=db.get_bind(), expire_on_commit=False)
        before_messages = get_thread_messages(thread_id, session_factory=session_factory)
        before_sbx, before_upl = extract_media_from_messages(before_messages)
        SqlAlchemyCheckpointSaver(session_factory=session_factory).truncate_thread_to_turns(
            thread_id, req.keep_turns
        )
        raw_messages = get_thread_messages(thread_id, session_factory=session_factory)
        after_sbx, after_upl = extract_media_from_messages(raw_messages)

    delete_media_files(before_sbx - after_sbx, before_upl - after_upl)
    clear_thread_fact_store(thread_id)
    return ThreadMessagesResponse(
        thread_id=thread_id,
        messages=[ThreadMessageItem.model_validate(item) for item in raw_messages],
        context_window=None,
    )


@router.get(
    "/{task_id}",
    response_model=TaskDetailResponse,
    summary="获取单个投研任务详情与最近事件",
)
def get_task_endpoint(
    task_id: uuid.UUID,
    db: Annotated[Session, Depends(get_portfolio_db)],
) -> TaskDetailResponse:
    """获取投研任务详情与阶段事件摘要。"""
    with _map_portfolio_errors():
        task = get_research_task(db, task_id)
        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="任务不存在",
            )
        return _build_task_detail_response(db, task)


@router.post(
    "/{task_id}/cancel",
    response_model=TaskDetailResponse,
    summary="取消投研任务",
)
async def cancel_task_endpoint(
    task_id: uuid.UUID,
    db: Annotated[Session, Depends(get_portfolio_db)],
) -> TaskDetailResponse:
    """标记取消意图并通知后台协程停止执行。"""
    with _map_portfolio_errors():
        task = request_task_cancellation(db, task_id)
        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="任务不存在",
            )

    await get_task_manager().cancel_task(task_id)
    with _map_portfolio_errors():
        refreshed = get_research_task(db, task_id) or task
        return _build_task_detail_response(db, refreshed)


@router.get(
    "/{task_id}/result",
    response_model=TaskResultResponse,
    summary="获取已完成投研任务最终结果",
)
def get_task_result_endpoint(
    task_id: uuid.UUID,
    db: Annotated[Session, Depends(get_portfolio_db)],
) -> TaskResultResponse:
    """获取投研任务最终结果，未进入终态则返回 409。"""
    with _map_portfolio_errors():
        task = get_research_task(db, task_id)
        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="任务不存在",
            )

    if task.status not in TERMINAL_TASK_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"任务尚未进入终态，当前状态为: {task.status}",
        )

    return TaskResultResponse(
        task_id=task.id,
        status=task.status,
        result=task.result_payload,
        error_message=task.error_message,
        completed_at=task.completed_at,
    )


@router.get(
    "/{task_id}/events",
    summary="订阅投研任务事件流（支持 Last-Event-ID 断线续传）",
    response_class=StreamingResponse,
)
def subscribe_task_events_endpoint(
    task_id: uuid.UUID,
    db: Annotated[Session, Depends(get_portfolio_db)],
    after_seq: Annotated[int | None, Query(description="起始事件序号")] = 0,
    last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None,
) -> StreamingResponse:
    """订阅持久化任务阶段事件流。"""
    cursor = resolve_event_cursor(after_seq=after_seq, last_event_id=last_event_id)

    with _map_portfolio_errors():
        task = get_research_task(db, task_id)
        if task is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="任务不存在",
            )

        max_seq = get_task_max_seq(db, task_id)
        if cursor > max_seq:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"游标超出已保存最大序号: cursor={cursor}, max_seq={max_seq}",
            )

        bind = db.get_bind()
        session_factory = sessionmaker(bind=bind, expire_on_commit=False)

    db.close()

    generator = task_events_stream_generator(
        task_id=task_id,
        cursor=cursor,
        session_factory=session_factory,
    )
    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
