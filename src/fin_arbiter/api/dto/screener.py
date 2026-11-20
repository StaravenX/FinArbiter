"""自适应选股接口数据传输对象 (DTO)。"""

from pydantic import BaseModel, Field

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.research.screener.schema import ScreeningResult


class ScreenRequest(BaseModel):
    """自适应选股请求契约。"""

    query: str = Field(
        ...,
        description="用户自然语言选股意图或策略偏好，如 '半导体行业，均线多头且主力净流入' 或 '低估值高股息央企'",
        examples=["半导体产业链，均线多头且主力资金异动", "低估值高股息蓝筹，市盈率低于15倍"],
    )
    max_iterations: int = Field(
        default=2,
        ge=1,
        le=5,
        description="自适应反馈调节最大迭代轮次",
    )


class ScreenResponse(ApiResponse[ScreeningResult]):
    """自适应选股响应契约。"""
