"""综合评估业务相关的请求与流式事件 DTO 定义。"""

from pydantic import BaseModel, Field

from fin_arbiter.core.schema import ArbitrateStreamEvent, StockHoldingContext


class ArbitrateRequest(BaseModel):
    """股票投决综合评估请求入参。"""

    ticker: str = Field(..., min_length=6, max_length=10, description="A 股股票代码，如 '002475' 或 '600519'")
    as_of_date: str | None = Field(default=None, description="历史行情切片基准日，格式 'YYYY-MM-DD'")
    holding_context: StockHoldingContext | None = Field(default=None, description="可选的账户存量持仓上下文")


__all__ = ["ArbitrateRequest", "ArbitrateStreamEvent"]
