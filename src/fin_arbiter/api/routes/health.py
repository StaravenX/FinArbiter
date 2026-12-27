"""系统健康状态检查路由。"""

from datetime import datetime

from fastapi import APIRouter

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.research.data.ftshare import ftshare_client
from fin_arbiter.research.data.hithink import hithink_client

router = APIRouter(tags=["Health"])


def _resolve_data_mode() -> str:
    has_ft = ftshare_client.is_enabled
    has_ht = hithink_client.is_enabled
    if has_ft and has_ht:
        return "ftshare+hithink"
    if has_ft:
        return "ftshare+akshare_fallback"
    if has_ht:
        return "hithink+akshare_fallback"
    return "akshare_fallback"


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
            "data_mode": _resolve_data_mode(),
        },
    )
