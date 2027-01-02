"""投资评估结果与风控领域模型定义。"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import Enum, StrEnum
from typing import TYPE_CHECKING, Any, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, model_validator
from pydantic.json_schema import SkipJsonSchema

from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.debate.schema import FullDebateRecord

if TYPE_CHECKING:
    from fin_arbiter.core.schema import StockHoldingContext


class RatingAction(str, Enum):
    """投资评级与交易动作枚举。"""

    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    WATCH = "WATCH"
    HOLD = "HOLD"
    REDUCE = "REDUCE"
    HIGH_RISK_AVOID = "HIGH_RISK_AVOID"


class ExecutionCheckStatus(StrEnum):
    """执行约束检查状态。"""

    PASSED = "PASSED"
    BLOCKED = "BLOCKED"


class ExecutionCheckResult(BaseModel):
    """程序化执行约束检查结果。"""

    model_config = ConfigDict(extra="forbid")

    status: ExecutionCheckStatus = Field(description="约束检查状态: PASSED / BLOCKED")
    reasons: list[str] = Field(default_factory=list, description="校验说明或阻断原因列表")
    required_cash: Decimal | None = Field(default=None, description="增配所需资金估算 (元)")
    available_cash: Decimal | None = Field(default=None, description="账户可用现金 (元)")
    required_reduction_shares: int | None = Field(default=None, description="减配折算卖出股数估算")
    sellable_shares: int | None = Field(default=None, description="保守估算可卖股数")
    account_version_at_check: int | None = Field(default=None, description="校验时账户版本号")
    is_hypothetical: bool = Field(default=False, description="是否为假设分析")


class EntryTranche(BaseModel):
    """计划建仓的参考价格与相对权重。"""

    model_config = ConfigDict(allow_inf_nan=False)

    price: float = Field(gt=0)
    weight: float = Field(gt=0)


class FinalArbitrationDecision(BaseModel):
    """投资评估结果与风控计划。"""

    model_config = ConfigDict(allow_inf_nan=False)

    stock_code: str = Field(description="股票代码")
    current_price: float = Field(gt=0, description="当前最新价")

    rating: RatingAction = Field(description="最终投资评级")
    holding_horizon: str = Field(
        default="MEDIUM_TERM", description="建议持仓周期: SHORT_TERM / MEDIUM_TERM / LONG_TERM"
    )
    confidence_score: int = Field(default=50, ge=0, le=100, description="决议置信度评分(0-100)")

    entry_price_low: float | None = Field(
        default=None, gt=0, description="建议建仓区间下沿（BUY/STRONG_BUY 必填正数，其余评级填 null）"
    )
    entry_price_high: float | None = Field(
        default=None,
        gt=0,
        description="建议建仓区间上沿，即最高可接受买入限价（BUY/STRONG_BUY 必填正数，其余评级填 null）",
    )
    stop_loss_price: float | None = Field(
        default=None,
        gt=0,
        description="防守止损价，亦为次日大幅低开时的买入保护底线（BUY/STRONG_BUY/HOLD 必填正数）",
    )
    target_profit_price: float | None = Field(
        default=None, gt=0, description="目标止盈价（BUY/STRONG_BUY/HOLD 必填正数）"
    )
    entry_tranches: list[EntryTranche] = Field(default_factory=list, description="可选分批价格与相对比例")
    exit_price_low: float | None = Field(
        default=None, gt=0, description="建议减仓触发下沿，达到或高于该价即可减仓（仅 REDUCE 必填）"
    )
    exit_price_high: float | None = Field(
        default=None, gt=0, description="建议减仓参考上沿（仅 REDUCE 必填）"
    )
    entry_reference_price: SkipJsonSchema[float | None] = Field(default=None, description="程序计算的建仓参考价")
    entry_reference_basis: SkipJsonSchema[str | None] = Field(default=None, description="参考价计算口径")
    risk_reward_ratio: SkipJsonSchema[float | None] = Field(default=None, description="程序计算的预期盈亏比")

    recommended_position_pct: float | None = Field(
        default=None,
        ge=0.0,
        le=100.0,
        description="目标总仓位百分比(0-100)；HOLD 且未知当前总仓位占比时为 null",
    )
    pm_action: SkipJsonSchema[str | None] = Field(
        default=None,
        description="组合管理师配权执行动作（BUY/HOLD/REDUCE/SELL/SKIP）",
    )
    position_sizing_rationale: str = Field(default="", description="仓位配置与执行说明")
    executive_summary: str = Field(description="最终投资决议摘要")
    review_conditions: list[str] = Field(default_factory=list, description="观察状态下的重新评估条件")

    timestamp: SkipJsonSchema[datetime] = Field(default_factory=datetime.now)

    @model_validator(mode="before")
    @classmethod
    def anchor_caller_facts(cls, data: Any, info: ValidationInfo) -> Any:
        """先于字段校验锁定调用方传入的标的代码与现价，防止模型改写。"""
        if isinstance(data, dict) and info.context:
            data = dict(data)
            for key in ("stock_code", "current_price"):
                if key in info.context:
                    data[key] = info.context[key]
        return data

    @model_validator(mode="after")
    def enforce_risk_and_price_consistency(self, info: ValidationInfo) -> Self:
        if info.context is not None:
            if (
                self.rating in {RatingAction.WATCH, RatingAction.HIGH_RISK_AVOID}
                and self.recommended_position_pct not in (None, 0, 0.0)
            ):
                raise ValueError("WATCH/HIGH_RISK_AVOID 的建议仓位须为零")
            if self.rating not in {RatingAction.BUY, RatingAction.STRONG_BUY} and (
                self.entry_price_low is not None or self.entry_price_high is not None
            ):
                raise ValueError("建仓区间仅适用于买入评级")
            if info.context.get("is_holding") is False and self.rating in {
                RatingAction.HOLD,
                RatingAction.REDUCE,
            }:
                raise ValueError("空仓标的仅适用 STRONG_BUY、BUY、WATCH 或 HIGH_RISK_AVOID 评级")

        if self.rating in {RatingAction.WATCH, RatingAction.HIGH_RISK_AVOID}:
            self.recommended_position_pct = 0.0
        elif self.rating == RatingAction.HOLD:
            if info.context and info.context.get("current_position_pct") is not None:
                self.recommended_position_pct = round(float(info.context["current_position_pct"]), 2)
            elif info.context is not None and self.recommended_position_pct == 0:
                # 未知账户总资产与持仓占比时，将 0 规范化为 null 避免误读为清仓
                self.recommended_position_pct = None

        if self.rating not in {RatingAction.BUY, RatingAction.STRONG_BUY}:
            self.entry_price_low = None
            self.entry_price_high = None
            self.risk_reward_ratio = None
            self.entry_tranches = []
            self.entry_reference_price = None
            self.entry_reference_basis = None

        if (
            self.entry_price_low is not None
            and self.entry_price_high is not None
            and self.entry_price_low > self.entry_price_high
        ):
            self.entry_price_low, self.entry_price_high = self.entry_price_high, self.entry_price_low

        if (
            self.exit_price_low is not None
            and self.exit_price_high is not None
            and self.exit_price_low > self.exit_price_high
        ):
            self.exit_price_low, self.exit_price_high = self.exit_price_high, self.exit_price_low

        if self.rating in {RatingAction.BUY, RatingAction.STRONG_BUY}:
            self._validate_and_compute_buy_plan(info.context)
        elif self.rating == RatingAction.REDUCE:
            missing_exit = [
                name
                for name, val in (
                    ("exit_price_low", self.exit_price_low),
                    ("exit_price_high", self.exit_price_high),
                )
                if val is None
            ]
            if missing_exit:
                raise ValueError(
                    f"减仓评估结果必须提供完整的减仓价格区间，缺失字段: {', '.join(missing_exit)}"
                )
            if self.recommended_position_pct is None:
                raise ValueError("减仓评估结果必须提供目标仓位百分比")

        return self

    def _validate_and_compute_buy_plan(self, context: dict[str, Any] | None = None) -> None:
        if self.entry_tranches:
            tranche_prices = [t.price for t in self.entry_tranches]
            if self.entry_price_low is None:
                self.entry_price_low = min(tranche_prices)
            if self.entry_price_high is None:
                self.entry_price_high = max(tranche_prices)
        elif self.entry_price_low is not None and self.entry_price_high is None:
            self.entry_price_high = self.entry_price_low
        elif self.entry_price_high is not None and self.entry_price_low is None:
            self.entry_price_low = self.entry_price_high

        if (
            self.entry_price_low is not None
            and self.entry_price_high is not None
            and self.entry_price_low > self.entry_price_high
        ):
            self.entry_price_low, self.entry_price_high = self.entry_price_high, self.entry_price_low

        low, high = self.entry_price_low, self.entry_price_high
        stop, target = self.stop_loss_price, self.target_profit_price
        missing = [
            name
            for name, val in (
                ("entry_price_low", low),
                ("entry_price_high", high),
                ("stop_loss_price", stop),
                ("target_profit_price", target),
            )
            if val is None
        ]
        if missing:
            raise ValueError(
                f"买入评估结果必须提供完整建仓区间、止损价与目标价，缺失字段: {', '.join(missing)}"
            )
        assert low is not None and high is not None and stop is not None and target is not None
        if not stop < low <= high < target:
            raise ValueError(
                "买入价格必须满足 止损价 < 建仓下沿 <= 建仓上沿 < 目标价"
                f"（当前: stop_loss_price={stop}, entry_price_low={low}, "
                f"entry_price_high={high}, target_profit_price={target}）"
            )
        if self.pm_action != "SKIP" and (
            self.recommended_position_pct is None or self.recommended_position_pct <= 0
        ):
            raise ValueError("买入评估结果必须提供大于零的建议仓位")

        if self.entry_tranches:
            if any(not low <= t.price <= high for t in self.entry_tranches):
                raise ValueError("分批价格必须位于建仓区间内")
            total_weight = sum(t.weight for t in self.entry_tranches)
            reference = sum(t.price * t.weight for t in self.entry_tranches) / total_weight
            self.entry_reference_basis = "分批比例加权均价"
        else:
            reference = (low + high) / 2
            self.entry_reference_basis = "建仓区间中点"

        self.entry_reference_price = reference
        self.risk_reward_ratio = round((target - reference) / (reference - stop), 2)

        raw_atr_pct = context.get("atr_14_pct") if isinstance(context, dict) else None
        if isinstance(raw_atr_pct, (int, float)) and raw_atr_pct > 0:
            atr_pct = float(raw_atr_pct)
            atr_yuan = self.current_price * atr_pct / 100.0
            stop_atr_mult = (reference - stop) / atr_yuan
            if stop_atr_mult < 0.8:
                max_stop = round(reference - 0.8 * atr_yuan, 2)
                raise ValueError(
                    f"买入止损距离过窄（当前仅 {stop_atr_mult:.2f} 倍 ATR14，ATR14≈{atr_yuan:.2f}元/{atr_pct}%），"
                    f"易被日常波动噪音扫损并虚高盈亏比；请将 stop_loss_price 放宽至 <= {max_stop} 元（至少 0.8 倍 ATR14），"
                    "若放宽止损后盈亏比不佳请改为 WATCH。"
                )


class ArbitrationResult(BaseModel):
    """投资研究全流程综合评估结果。"""

    stock_code: str = Field(description="股票代码")
    bundle: AnalystReportsBundle = Field(description="四维分析师研报聚合底稿")
    debate_record: FullDebateRecord = Field(description="多空分析实录与备忘录")
    decision: FinalArbitrationDecision = Field(description="投资与风险评估结果")
    holding_context: StockHoldingContext = Field(description="标的账户持仓上下文")
    execution_check: ExecutionCheckResult | None = Field(default=None, description="程序化执行约束检查结果")
    memory_provenance: dict[str, Any] | None = Field(default=None, description="反思记忆检索与注入凭据")
    stage_elapsed: dict[str, float] = Field(default_factory=dict, description="各审级阶段耗时(秒)")
    total_elapsed: float = Field(default=0.0, description="全流程执行总耗时(秒)")
