"""股票投决综合评估路由模块。

支持常规结构化 JSON 同步响应与 SSE 增量流式打字机事件推送。
"""

import logging
from collections.abc import AsyncGenerator
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from fin_arbiter.api.dto.arbitrate import ArbitrateRequest
from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.core.schema import (
    ArbitrateStreamEvent,
    ArbitrationResult,
    StockHoldingContext,
)
from fin_arbiter.research.workflow import FinArbiter

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/arbitrate", tags=["Arbitration"])


def get_arbiter() -> FinArbiter:
    """依赖注入提供总综合评估引擎实例。"""
    return FinArbiter()

@router.post("/stream")
async def arbitrate_stock_stream(
    req: ArbitrateRequest,
    arbiter: Annotated[FinArbiter, Depends(get_arbiter)],
) -> StreamingResponse:
    """SSE 流式综合评估接口。

    以 Server-Sent Events (SSE) 协议逐步推送各审级阶段的推演事件，提供实时打字机推演体验。
    """
    holding_ctx = req.holding_context or StockHoldingContext(stock_code=req.ticker, is_holding=False)
    events = arbiter.stream_arbitrate(
        stock_code=req.ticker,
        holding_context=holding_ctx,
    )
    return StreamingResponse(
        _sse_stream_adapter(events),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

@router.post("", response_model=ApiResponse[ArbitrationResult])
async def arbitrate_stock_sync(
    req: ArbitrateRequest,
    arbiter: Annotated[FinArbiter, Depends(get_arbiter)],
) -> ApiResponse[ArbitrationResult]:
    """同步综合评估接口。

    等待完整研究流程执行完毕后，统一返回包含完整初审底稿、辩论实录与评估结论的结构化结果。
    """
    try:
        result = await arbiter.arbitrate_async(
            stock_code=req.ticker,
            holding_context=req.holding_context,
        )
        return ApiResponse(code=200, message="综合评估执行完毕", data=result)
    except Exception as exc:
        logger.exception("执行股票 %s 综合评估异常", req.ticker)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"综合评估执行失败: {exc}",
        ) from exc


async def _sse_stream_adapter(
    event_generator: AsyncGenerator[ArbitrateStreamEvent],
) -> AsyncGenerator[str]:
    """将领域层流式事件帧转换为符合 SSE 协议的纯文本数据包。"""
    try:
        async for event in event_generator:
            yield f"data: {event.model_dump_json()}\n\n"
    except Exception as exc:
        logger.exception("SSE 流式综合评估执行异常")
        err_event = ArbitrateStreamEvent(
            event="error",
            stage="执行异常",
            message=f"综合评估流程中断: {exc}",
        )
        yield f"data: {err_event.model_dump_json()}\n\n"


