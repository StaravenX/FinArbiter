"""投资评估结果与风控评估结果领域模型定义。"""

from datetime import datetime
from enum import Enum
from typing import TYPE_CHECKING, Self

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema

from fin_arbiter.analysts.schema import AnalystReportsBundle
from fin_arbiter.debate.schema import FullDebateRecord

if TYPE_CHECKING:
    from fin_arbiter.core.schema import StockHoldingContext


class RatingAction(str, Enum):
    """投资评级与交易动作枚举。"""

    STRONG_BUY = "STRONG_BUY"  # 强烈买入
    BUY = "BUY"  # 买入
    WATCH = "WATCH"  # 空仓观望
    HOLD = "HOLD"  # 持股观望
    REDUCE = "REDUCE"  # 减持
    HIGH_RISK_AVOID = "HIGH_RISK_AVOID"  # 风险规避


class FinalArbitrationDecision(BaseModel):
    """投资评估结果与风控评估结果。包含评级、交易区间、盈亏比与风控止损。"""

    stock_code: str = Field(description="股票代码")
    current_price: float = Field(description="当前最新价")

    # 风控一票否决
    is_vetoed: bool = Field(default=False, description="是否触发风控一票否决")
    veto_reason: str | None = Field(default=None, description="触发一票否决的具体原因")

    # 评级与周期
    rating: RatingAction = Field(description="最终投资评级")
    holding_horizon: str = Field(
        default="MEDIUM_TERM", description="建议持仓周期: SHORT_TERM / MEDIUM_TERM / LONG_TERM"
    )
    confidence_score: int = Field(default=50, ge=0, le=100, description="决议置信度评分(0-100)")

    # 交易价格计划
    entry_price_low: float | None = Field(default=None, description="建议建仓区间下沿")
    entry_price_high: float | None = Field(default=None, description="建议建仓区间上沿")
    target_profit_price: float | None = Field(default=None, description="目标止盈价")
    exit_price_low: float | None = Field(default=None, description="建议减仓区间下沿")
    exit_price_high: float | None = Field(default=None, description="建议减仓区间上沿")
    stop_loss_price: float | None = Field(default=None, description="防守止损价")
    risk_reward_ratio: float | None = Field(default=None, description="预期盈亏比")

    # 仓位与执行摘要
    recommended_position_pct: float = Field(
        default=0.0, ge=0.0, le=100.0, description="建议仓位百分比(0-100)"
    )
    position_sizing_rationale: str = Field(default="", description="仓位配置与执行说明")
    executive_summary: str = Field(description="最终投资决议摘要")

    timestamp: SkipJsonSchema[datetime] = Field(default_factory=datetime.now)

    @model_validator(mode="after")
    def enforce_risk_and_price_consistency(self) -> Self:
        # 1. 如果触发一票否决或高危规避，强制清零建议仓位与建仓区间
        if self.is_vetoed or self.rating == RatingAction.HIGH_RISK_AVOID:
            self.rating = RatingAction.HIGH_RISK_AVOID
            self.recommended_position_pct = 0.0
            self.entry_price_low = None
            self.entry_price_high = None

        # 保证价格区间满足 low <= high
        if (
            self.entry_price_low is not None
            and self.entry_price_high is not None
            and self.entry_price_low > self.entry_price_high
        ):
            self.entry_price_low, self.entry_price_high = (
                self.entry_price_high,
                self.entry_price_low,
            )
        if (
            self.exit_price_low is not None
            and self.exit_price_high is not None
            and self.exit_price_low > self.exit_price_high
        ):
            self.exit_price_low, self.exit_price_high = (
                self.exit_price_high,
                self.exit_price_low,
            )
        return self


class ArbitrationResult(BaseModel):
    """投资研究全流程综合评估结果。涵盖初审事实底稿、多空分析辩论实录与综合评估结果。"""

    stock_code: str = Field(description="股票代码")
    bundle: AnalystReportsBundle = Field(description="四维分析师研报聚合底稿")
    debate_record: FullDebateRecord = Field(description="多空分析实录与备忘录")
    decision: FinalArbitrationDecision = Field(description="投资与风险评估结果")
    holding_context: "StockHoldingContext" = Field(description="标的账户持仓上下文")
    stage_elapsed: dict[str, float] = Field(default_factory=dict, description="各审级阶段耗时(秒)")
    total_elapsed: float = Field(default=0.0, description="全流程执行总耗时(秒)")
