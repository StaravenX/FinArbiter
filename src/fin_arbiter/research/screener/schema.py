"""自适应选股漏斗领域模型定义。

包含多因子策略契约、候选标的画像、反馈收敛轨迹与全流程选股结果。
"""

from enum import Enum
from math import isfinite
from typing import Any, Self

from pydantic import BaseModel, Field, model_validator


class FactorOperator(str, Enum):
    """因子过滤比较运算符。"""

    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"
    EQ = "eq"
    BETWEEN = "between"


class FactorPriority(str, Enum):
    """因子约束优先级。"""

    MANDATORY = "MANDATORY"
    SECONDARY = "SECONDARY"


class ScreenerFactorCriteria(BaseModel):
    """单因子过滤规则定义。"""

    factor_name: str = Field(
        description=(
            "筛选因子名称，阶段一快照因子：pct_change_1d（当日涨跌幅%）、amount（成交额/元）、"
            "turnover_rate（换手率%）、pe_ttm（动态市盈率 PE(TTM)）、pb（市净率）、current_price（股价/元）、"
            "market_cap_bn（总市值/亿元）、float_market_cap_bn（流通市值/亿元）、amplitude_1d（当日振幅%）、"
            "implied_roe（隐含ROE=pb/pe_ttm*100%）、momentum_20d（20日涨跌幅%）、momentum_5d（5日涨跌幅%）、"
            "momentum_20d_ex_5d（20日剔除近5日动量%）；"
            "阶段二K线因子（启用后会触发日K线复筛并收缩候选池）：pct_change_5d（5日涨跌幅%）、"
            "pct_change_20d（20日涨跌幅%）、bias_ma20（20日均线乖离率%）、rsi_14（14日RSI）、"
            "vol_ratio_5d（5日量比）、atr_14_pct（14日ATR波动率%）、drawdown_20d_pct（距20日高点回撤%）、"
            "ma_bullish（是否全多头排列 1/0）"
        )
    )
    operator: FactorOperator = Field(default=FactorOperator.GTE, description="比较运算符")
    value: float | int | list[float] | list[int] | str = Field(description="阈值或区间数值")
    priority: FactorPriority = Field(default=FactorPriority.MANDATORY, description="因子优先级")
    description: str = Field(default="", description="规则自然语言说明")

    @model_validator(mode="after")
    def validate_threshold(self) -> Self:
        if self.operator == FactorOperator.EQ and isinstance(self.value, str):
            return self
        values = self.value if isinstance(self.value, list) else [self.value]
        expected_length = 2 if self.operator == FactorOperator.BETWEEN else 1
        if len(values) != expected_length or (
            self.operator != FactorOperator.BETWEEN and isinstance(self.value, list)
        ):
            raise ValueError("between 需要两个数值，其他比较运算需要单个数值")
        try:
            numbers = [float(v) for v in values]
        except (ValueError, TypeError):
            raise ValueError("筛选阈值必须为有限数值") from None
        if not all(isfinite(v) for v in numbers):
            raise ValueError("筛选阈值必须为有限数值")
        if self.operator == FactorOperator.BETWEEN and numbers[0] > numbers[1]:
            raise ValueError("between 区间下限须小于或等于上限")
        return self


class ScreenerStrategy(BaseModel):
    """Planner Agent 编译生成的结构化选股策略。"""

    strategy_name: str = Field(description="策略名称")
    target_industry: str | None = Field(
        default=None,
        description="目标行业或主题概念，为 None 表示全市场筛选",
    )
    market_sentiment: str = Field(
        default="NEUTRAL",
        description="宏观大盘周期: BULLISH / NEUTRAL / BEARISH",
    )
    macro_reasoning: str = Field(default="", description="大盘环境与宏观周期解读")
    criteria: list[ScreenerFactorCriteria] = Field(
        default_factory=list,
        description="多因子过滤规则列表",
    )
    exclude_st: bool = Field(default=False, description="是否过滤 ST 及退市警示标的")
    trend_filter: bool = Field(default=False, description="是否启用中期下跌趋势剔除复筛")
    sort_by: str = Field(
        default="amount",
        description="候选排序因子，默认按成交额 amount 降序，支持按 factor_weights 动态加权的 composite_score 以及所有快照与历史因子",
    )
    sort_ascending: bool = Field(
        default=False,
        description="是否升序排序（如按低估值 pe_ttm/pb 排序时设为 true）",
    )
    factor_weights: dict[str, float] | None = Field(
        default=None,
        description=(
            "动态多因子综合打分权重映射（仅 sort_by='composite_score' 时生效）；"
            "可选键：implied_roe、value、momentum_20d、momentum_5d、momentum_20d_ex_5d、"
            "low_volatility（基于当日换手率与当日振幅），取值非负"
        ),
    )
    industry_neutral: bool = Field(
        default=False,
        description="composite_score 是否对 value 与 implied_roe 启用全市场行业内百分位排名；false 为全市场横截面排名",
    )
    max_per_industry: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="单行业最多保留候选数量，用于控制同板块集中度；为 None 时不限制",
    )
    min_candidates: int = Field(default=3, description="期望最少命中候选标的数")
    max_candidates: int = Field(default=8, description="期望最多命中候选标的数")
    allow_relaxation: bool = Field(default=True, description="初筛标的过少时是否允许放宽条件")


class ScreeningCandidate(BaseModel):
    """初筛通过的候选标的。"""

    stock_code: str = Field(description="股票代码，如 '600519'")
    stock_name: str = Field(description="股票简称")
    current_price: float = Field(default=0.0, description="最新股价")
    pct_change_1d: float = Field(default=0.0, description="当日涨跌幅(%)")
    turnover_rate: float | None = Field(default=None, description="换手率(%)")
    pe_ttm: float | None = Field(
        default=None,
        description="动态市盈率 PE(TTM)",
    )
    amount: float | None = Field(default=None, description="成交金额(元)")
    market_cap_bn: float | None = Field(default=None, description="总市值(亿元)")
    float_market_cap_bn: float | None = Field(default=None, description="流通市值(亿元)")
    matched_factors: dict[str, Any] = Field(default_factory=dict, description="命中的核心因子明细")
    selection_rationale: str = Field(default="", description="选拔入围核心逻辑简评")


class FeedbackIteration(BaseModel):
    """自适应反馈回路单次迭代轨迹。"""

    round_num: int = Field(description="迭代轮次")
    action: str = Field(
        description=(
            "执行动作: INITIAL(初筛) / TIGHTEN(加严) / LOOSEN(放宽) / "
            "CAP(超限截断) / RETAIN(禁止放宽保留条件)"
        )
    )
    candidate_count_before: int = Field(description="调整前候选数")
    candidate_count_after: int = Field(description="调整后候选数")
    adjustment_details: str = Field(description="因子门槛调整明细与原因")


class ScreeningResult(BaseModel):
    """自适应选股全流程最终输出。"""

    user_query: str = Field(description="用户输入的自然语言选股诉求")
    strategy: ScreenerStrategy = Field(description="最终编译或调整后的量化策略")
    iterations: list[FeedbackIteration] = Field(default_factory=list, description="反馈收敛迭代轨迹")
    candidates: list[ScreeningCandidate] = Field(default_factory=list, description="最终胜出的候选股票池")
    summary: str = Field(description="选股报告总结陈词")
    market_breadth: dict[str, Any] | None = Field(default=None, description="全市场宏观广度快照")
    snapshot_metadata: dict[str, Any] | None = Field(
        default=None,
        description="行情快照元数据（数据源、日期、PE口径）",
    )
    trend_diagnostics: dict[str, Any] | None = Field(default=None, description="趋势复筛诊断明细")
    factor_quantiles: dict[str, Any] | None = Field(default=None, description="命中池因子分位数统计")
