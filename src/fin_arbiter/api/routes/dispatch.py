"""研究服务智能体交互路由。

提供基于 LangChain 编排的同步对话与 SSE 流式事件推送接口。
"""

import asyncio
import logging
from collections.abc import AsyncGenerator
from functools import lru_cache
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import DispatchStreamEvent
from fin_arbiter.api.dto.dispatch import DispatchChatRequest, DispatchChatResponse

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/dispatch", tags=["投资研究"])


@lru_cache(maxsize=1)
def get_dispatcher() -> DispatcherAgent:
    """提供共享的 LangChain 调度实例。"""
    return DispatcherAgent()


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
    try:
        res = await dispatcher.chat_async(
            user_query=req.query,
            history=req.history,
            max_steps=req.max_steps,
        )
        return DispatchChatResponse(
            code=status.HTTP_200_OK,
            message="成功",
            data=res,
        )
    except Exception:
        logger.exception("交互异常")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="发生异常",
        ) from None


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
    events = dispatcher.stream_chat(
        user_query=req.query,
        history=req.history,
        max_steps=req.max_steps,
    )

    async def _sse_generator() -> AsyncGenerator[str]:
        try:
            async for ev in events:
                yield f"data: {ev.model_dump_json()}\n\n"
        except asyncio.CancelledError:
            raise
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
