"""系统健康状态检查路由。"""

from datetime import datetime
from fastapi import APIRouter

from fin_arbiter.api.dto.base import ApiResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=ApiResponse[dict[str, str]])
async def health_check() -> ApiResponse[dict[str, str]]:
    """系统存活探针接口。"""
    return ApiResponse(
        code=200,
        message="FinArbiter service is running normally",
        data={
            "status": "UP",
            "timestamp": datetime.now().isoformat(),
            "version": "0.1.0",
        },
    )
