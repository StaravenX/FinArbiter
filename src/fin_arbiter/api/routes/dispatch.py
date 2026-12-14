"""研究服务智能体交互路由。

提供基于 LangChain 编排的同步对话与 SSE 流式事件推送接口，并支持持仓账户绑定、反思记忆与投研档案持久化。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncGenerator
from datetime import UTC, datetime
from functools import lru_cache
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from sqlalchemy.exc import SQLAlchemyError

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import DispatchResponse, DispatchStreamEvent
from fin_arbiter.api.dto.dispatch import DispatchChatRequest, DispatchChatResponse
from fin_arbiter.core.config import settings
from fin_arbiter.core.database import (
    DatabaseUnavailableError,
    DatabaseUnconfiguredError,
    get_session_factory,
)
from fin_arbiter.core.execution import BudgetExhaustedError
from fin_arbiter.memory.service import (
    MemoryContext,
    ensure_observations_for_decisions,
    memory_context_scope,
)
from fin_arbiter.records.archives import archive_dispatch_result, extract_model_info
from fin_arbiter.records.context import (
    AccountBinding,
    AccountBindingError,
    AccountConfigurationError,
    BoundAccountNotFoundError,
    bound_account_context,
    resolve_account_binding,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/dispatch", tags=["投资研究"])


@lru_cache(maxsize=1)
def get_dispatcher() -> DispatcherAgent:
    """提供共享的 LangChain 调度实例。"""
    return DispatcherAgent()


async def _prepare_dispatch(
    req: DispatchChatRequest,
) -> tuple[AccountBinding | None, MemoryContext | None, datetime, dict[str, Any]]:
    """校验账户/记忆/归档前置依赖并构建请求作用域上下文。"""
    if (req.archive or req.use_memory) and not settings.database_url:
        detail = (
            "启用记忆检索需要先配置数据库"
            if req.use_memory and not req.archive
            else "数据库连接未配置"
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)

    binding: AccountBinding | None = None
    if req.use_account:
        try:
            binding = await asyncio.to_thread(resolve_account_binding)
        except BoundAccountNotFoundError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
        except (
            AccountConfigurationError,
            AccountBindingError,
            DatabaseUnconfiguredError,
            DatabaseUnavailableError,
            SQLAlchemyError,
        ) as exc:
            detail = str(exc) if isinstance(exc, AccountConfigurationError) else "数据库服务不可用"
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail) from exc

    started_at = datetime.now(UTC)
    memory_ctx = MemoryContext(as_of=started_at, use_memory=True) if req.use_memory else None
    return binding, memory_ctx, started_at, req.model_dump(mode="json")


def _archive_model_info(req: DispatchChatRequest, started_at: datetime) -> dict[str, Any]:
    info = extract_model_info()
    if req.use_memory:
        info["use_memory"] = True
        info["memory_as_of"] = started_at.isoformat()
    return info


async def _auto_create_observations_if_needed(
    req: DispatchChatRequest,
    res: DispatchResponse,
) -> None:
    """在开启记忆归档时为新产出裁决自动建立观察计划。"""
    if not (req.archive and req.use_memory and res.archive and res.archive.decision_ids):
        return

    decision_ids = list(res.archive.decision_ids)

    def _sync_create() -> None:
        factory = get_session_factory()
        with factory() as session, session.begin():
            ensure_observations_for_decisions(session, decision_ids)

    try:
        await asyncio.to_thread(_sync_create)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.warning("归档后自动创建观察计划失败: %s", exc)


@router.post(
    "/chat",
    response_model=DispatchChatResponse,
    summary="研究服务同步对话交互",
    description="解析用户自然语言并调度底层原子工具，返回最终投研结论、调用轨迹与结构化底稿。",
)
async def chat_endpoint(
    req: DispatchChatRequest,
    dispatcher: Annotated[DispatcherAgent, Depends(get_dispatcher)],
) -> DispatchChatResponse:
    """研究服务同步决策接口。"""
    binding, memory_ctx, started_at, request_snapshot = await _prepare_dispatch(req)
    try:
        with bound_account_context(binding), memory_context_scope(memory_ctx):
            res = await dispatcher.chat_async(
                user_query=req.query,
                history=req.history,
                max_steps=req.max_steps,
            )
    except BudgetExhaustedError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except Exception:
        logger.exception("交互异常")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="发生异常",
        ) from None

    if req.archive:
        res = await archive_dispatch_result(
            res,
            request_payload=request_snapshot,
            started_at=started_at,
            completed_at=datetime.now(UTC),
            model_info=_archive_model_info(req, started_at),
        )
        await _auto_create_observations_if_needed(req, res)

    return DispatchChatResponse(
        code=status.HTTP_200_OK,
        message="成功",
        data=res,
    )


@router.post(
    "/stream",
    summary="研究服务流式思考与工具执行推送",
    description="以 Server-Sent Events (SSE) 协议逐步推送意图研判、工具执行与最终评估结果。",
)
async def stream_endpoint(
    req: DispatchChatRequest,
    dispatcher: Annotated[DispatcherAgent, Depends(get_dispatcher)],
) -> StreamingResponse:
    """研究服务 SSE 流式交互接口。"""
    binding, memory_ctx, started_at, request_snapshot = await _prepare_dispatch(req)
    with bound_account_context(binding), memory_context_scope(memory_ctx):
        events = dispatcher.stream_chat(
            user_query=req.query,
            history=req.history,
            max_steps=req.max_steps,
        )

    async def _sse_generator() -> AsyncGenerator[str]:
        aiter_events = aiter(events)
        try:
            while True:
                with bound_account_context(binding), memory_context_scope(memory_ctx):
                    try:
                        ev = await anext(aiter_events)
                    except StopAsyncIteration:
                        break

                if ev.event == "complete" and req.archive and ev.data:
                    persisted = await archive_dispatch_result(
                        DispatchResponse.model_validate(ev.data),
                        request_payload=request_snapshot,
                        started_at=started_at,
                        completed_at=datetime.now(UTC),
                        model_info=_archive_model_info(req, started_at),
                    )
                    await _auto_create_observations_if_needed(req, persisted)
                    ev = DispatchStreamEvent(
                        event=ev.event,
                        stage=ev.stage,
                        message=ev.message,
                        data=persisted.model_dump(),
                    )

                yield f"data: {ev.model_dump_json()}\n\n"
                if ev.event in {"complete", "error"}:
                    break
        except asyncio.CancelledError:
            raise
        except BudgetExhaustedError as exc:
            err_ev = DispatchStreamEvent(event="error", stage="预算检查", message=str(exc))
            yield f"data: {err_ev.model_dump_json()}\n\n"
        except Exception:
            logger.exception("流式异常")
            err_ev = DispatchStreamEvent(
                event="error",
                stage="执行异常",
                message="流程中断",
            )
            yield f"data: {err_ev.model_dump_json()}\n\n"
        finally:
            if hasattr(events, "aclose"):
                with bound_account_context(binding), memory_context_scope(memory_ctx):
                    await events.aclose()

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
