"""投研任务 SSE 事件流式订阅与断线续传模块。"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncGenerator
from typing import TYPE_CHECKING, Any

from fastapi import HTTPException, status

from fin_arbiter.core.database import get_session_factory
from fin_arbiter.runtime.models import TERMINAL_TASK_STATUSES
from fin_arbiter.runtime.service import fetch_task_batch_and_status

if TYPE_CHECKING:
    from sqlalchemy.orm import Session, sessionmaker

logger = logging.getLogger(__name__)


def resolve_event_cursor(
    after_seq: int | None,
    last_event_id: str | None,
) -> int:
    """从 Last-Event-ID 请求头或 after_seq 参数解析非负整数游标，前者优先。"""
    if last_event_id is not None and last_event_id.strip() != "":
        raw_cursor: Any = last_event_id.strip()
    elif after_seq is not None:
        raw_cursor = after_seq
    else:
        raw_cursor = 0

    try:
        cursor = int(raw_cursor)
    except (ValueError, TypeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"游标必须为非负整数: {raw_cursor}",
        ) from exc

    if cursor < 0:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"游标不能为负数: {cursor}",
        )
    return cursor


def format_sse_event(
    seq: int,
    event: str,
    stage: str,
    message: str,
    payload: dict[str, Any] | None,
) -> str:
    """格式化带序号 id 的标准持久化业务事件 SSE 帧。"""
    data_dict = {
        "event": event,
        "stage": stage,
        "message": message,
        "data": payload,
    }
    return f"id: {seq}\nevent: {event}\ndata: {json.dumps(data_dict, ensure_ascii=False)}\n\n"


def format_task_status_frame(
    task_id: uuid.UUID,
    task_status: str,
    error_message: str | None = None,
    stop_reason: str | None = None,
) -> str:
    """格式化无序号 id 的任务终态控制帧。"""
    data_dict: dict[str, Any] = {
        "task_id": str(task_id),
        "status": task_status,
        "error_message": error_message,
    }
    if stop_reason is not None:
        data_dict["stop_reason"] = stop_reason
    return f"event: task_status\ndata: {json.dumps(data_dict, ensure_ascii=False)}\n\n"


def format_heartbeat_comment() -> str:
    """格式化 SSE 保活心跳注释行。"""
    return ": heartbeat\n\n"


async def task_events_stream_generator(
    task_id: uuid.UUID,
    cursor: int,
    *,
    session_factory: sessionmaker[Session] | None = None,
    poll_interval: float = 0.25,
    heartbeat_interval: float = 15.0,
    batch_size: int = 100,
) -> AsyncGenerator[str]:
    """按游标持久化轮询并推送投研任务事件流，进入终态并排空事件后退出。"""
    factory = session_factory or get_session_factory()
    current_cursor = cursor
    loop = asyncio.get_running_loop()
    last_activity_time = loop.time()

    def _fetch_batch(c: int) -> tuple[list[Any], str, str | None, str | None] | None:
        with factory() as session:
            return fetch_task_batch_and_status(
                session=session,
                task_id=task_id,
                after_seq=c,
                limit=batch_size,
            )

    while True:
        try:
            batch_result = await asyncio.to_thread(_fetch_batch, current_cursor)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("订阅任务事件读取数据库失败: task_id=%s", task_id)
            err_data = {
                "event": "error",
                "stage": "事件订阅",
                "message": "读取任务事件流失败，订阅已终止",
                "data": None,
            }
            yield f"event: error\ndata: {json.dumps(err_data, ensure_ascii=False)}\n\n"
            return

        if batch_result is None:
            return

        events, current_task_status, task_error, stop_reason = batch_result
        if events:
            for ev in events:
                yield format_sse_event(
                    seq=ev.seq,
                    event=ev.event,
                    stage=ev.stage,
                    message=ev.message,
                    payload=ev.payload,
                )
                current_cursor = ev.seq
            last_activity_time = loop.time()

            if len(events) >= batch_size:
                await asyncio.sleep(0)
                continue

        if current_task_status in TERMINAL_TASK_STATUSES:
            if not events:
                yield format_task_status_frame(
                    task_id=task_id,
                    task_status=current_task_status,
                    error_message=task_error,
                    stop_reason=stop_reason,
                )
                return
            continue

        now = loop.time()
        if now - last_activity_time >= heartbeat_interval:
            yield format_heartbeat_comment()
            last_activity_time = now

        await asyncio.sleep(poll_interval)
