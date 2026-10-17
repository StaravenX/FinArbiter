"""核心数据契约与数据模型定义。

包含跨子域共享上下文实体，并作为领域模型的统一兼容门面向后导出。
"""

from pydantic import BaseModel, Field

# 1. 跨子域共享上下文实体 (Shared Kernel)
class StockHoldingContext(BaseModel):
    """个股持仓与账户上下文。"""

    stock_code: str = Field(description="股票代码")
    stock_name: str | None = Field(default=None, description="股票名称")
    is_holding: bool = Field(default=False, description="是否为存量持仓标的")
    cost_price: float = Field(default=0.0, description="持仓成本均价")
    holding_shares: int = Field(default=0, description="持仓股数")
    unrealized_pnl_pct: float = Field(default=0.0, description="当前浮动盈亏百分比")


# 2. 从各领域子包导入并统一向外暴露，保持向后兼容
from fin_arbiter.analysts.schema import (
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
from fin_arbiter.debate.schema import (
    DebateMemo,
    DebateRound,
    FullDebateRecord,
)
from fin_arbiter.judgement.schema import (
    ArbitrationResult,
    FinalArbitrationDecision,
    RatingAction,
)

# 确保 ArbitrationResult 中的 StockHoldingContext 前向引用解析成功
ArbitrationResult.model_rebuild()

__all__ = [
    # 共享上下文
    "StockHoldingContext",
    # 研究分析师
    "FundamentalFact",
    "FundamentalInterpretation",
    "FundamentalReport",
    "TechnicalFact",
    "TechnicalInterpretation",
    "TechnicalReport",
    "SentimentFact",
    "SentimentInterpretation",
    "SentimentReport",
    "NewsFact",
    "NewsInterpretation",
    "NewsReport",
    "AnalystReportsBundle",
    # 多空分析博弈
    "DebateRound",
    "DebateMemo",
    "FullDebateRecord",
    # 综合评估
    "RatingAction",
    "FinalArbitrationDecision",
    "ArbitrationResult",
]