"""自适应选股漏斗 API 路由端点。"""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from fin_arbiter.api.dto.screener import ScreenRequest, ScreenResponse
from fin_arbiter.research.screener.engine import MarketSnapshotUnavailableError
from fin_arbiter.research.screener.industry import IndustryLookupError
from fin_arbiter.research.screener.pipeline import AdaptiveScreenerPipeline

router = APIRouter(prefix="/screener", tags=["Screener"])


def get_screener_pipeline() -> AdaptiveScreenerPipeline:
    """依赖注入获取 AdaptiveScreenerPipeline 实例。"""
    return AdaptiveScreenerPipeline()


@router.post(
    "/run",
    response_model=ScreenResponse,
    summary="执行自然语言自适应选股",
    description="解析自然语言选股偏好，执行 0 Token 本地量化初筛，并通过自适应反馈回路收敛至候选股票池。",
)
async def screen_stocks_endpoint(
    req: ScreenRequest,
    pipeline: Annotated[AdaptiveScreenerPipeline, Depends(get_screener_pipeline)],
) -> ScreenResponse:
    """执行自适应选股初筛。"""
    try:
        result = await asyncio.to_thread(
            pipeline.run,
            user_query=req.query,
            max_iterations=req.max_iterations,
        )
        return ScreenResponse(
            code=status.HTTP_200_OK,
            message="自适应选股初筛完成",
            data=result,
        )
    except MarketSnapshotUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"行情快照服务暂时不可用: {exc}",
        ) from exc
    except (IndustryLookupError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"选股参数或行业条件无效: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"自适应选股流程异常: {exc}",
        ) from exc
