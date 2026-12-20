"""核心数据契约与数据模型定义。

包含跨子域共享上下文实体，并作为领域模型的统一兼容门面向后导出。
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


# 1. 跨子域共享上下文实体 (Shared Kernel)
class StockHoldingContext(BaseModel):
    """个股持仓与账户上下文。"""

    stock_code: str = Field(description="股票代码")
    stock_name: str | None = Field(default=None, description="股票名称")
    is_holding: bool = Field(default=False, description="是否为存量持仓标的")
    cost_price: float | None = Field(default=0.0, ge=0, allow_inf_nan=False, description="持仓成本均价")
    holding_shares: int = Field(default=0, ge=0, description="持仓股数")
    unrealized_pnl_pct: float | None = Field(default=0.0, allow_inf_nan=False, description="当前浮动盈亏百分比")
    current_position_pct: float | None = Field(
        default=None, ge=0, le=100, allow_inf_nan=False, description="当前持仓仓位占比百分比"
    )
    source: str = Field(default="HYPOTHETICAL", description="上下文来源: ACCOUNT / HYPOTHETICAL")
    account_id: str | None = Field(default=None, description="绑定的账户 ID")
    account_version: int | None = Field(default=None, description="账本版本号")
    sellable_shares: int | None = Field(default=None, ge=0, description="保守估算可卖股数")
    account_holdings_count: int | None = Field(default=None, ge=0, description="账户当前持仓标的只数")
    account_total_position_pct: float | None = Field(
        default=None, ge=0, le=100, allow_inf_nan=False, description="账户当前股票总仓位占比百分比"
    )
    account_cash_pct: float | None = Field(
        default=None, ge=0, le=100, allow_inf_nan=False, description="账户可用现金占总资产百分比"
    )


class ArbitrateStreamEvent(BaseModel):
    """综合评估推演流式事件帧。"""

    event: str = Field(..., description="事件类型标识")
    stage: str = Field(..., description="当前审级阶段名称")
    message: str = Field(..., description="面向前端或终端的推演描述")
    data: dict[str, Any] | None = Field(default=None, description="当前阶段产出的结构化载荷")
    timestamp: str = Field(default_factory=lambda: datetime.now().isoformat(), description="事件发生时间戳")


# 2. 从各领域子包导入并统一向外暴露，保持向后兼容
from fin_arbiter.research.analysts.schema import (
    AnalystReportsBundle,
    FundamentalFact,
    FundamentalInterpretation,
    FundamentalReport,
    NewsFact,
    NewsInterpretation,
    NewsReport,
    SentimentFact,
    SentimentInterpretation,
    SentimentReport,
    TechnicalFact,
    TechnicalInterpretation,
    TechnicalReport,
)
from fin_arbiter.research.debate.schema import (
    DebateMemo,
    DebateRound,
    FullDebateRecord,
)
from fin_arbiter.research.judgement.schema import (
    ArbitrationResult,
    EntryTranche,
    ExecutionCheckResult,
    ExecutionCheckStatus,
    FinalArbitrationDecision,
    RatingAction,
)

# 确保 ArbitrationResult 中的 StockHoldingContext 前向引用解析成功
ArbitrationResult.model_rebuild()

__all__ = [
    "AnalystReportsBundle",
    "ArbitrateStreamEvent",
    "ArbitrationResult",
    "DebateMemo",
    "DebateRound",
    "EntryTranche",
    "ExecutionCheckResult",
    "ExecutionCheckStatus",
    "FinalArbitrationDecision",
    "FullDebateRecord",
    "FundamentalFact",
    "FundamentalInterpretation",
    "FundamentalReport",
    "NewsFact",
    "NewsInterpretation",
    "NewsReport",
    "RatingAction",
    "SentimentFact",
    "SentimentInterpretation",
    "SentimentReport",
    "StockHoldingContext",
    "TechnicalFact",
    "TechnicalInterpretation",
    "TechnicalReport",
]
