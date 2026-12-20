"""回测输入契约、交易规则与评估结果领域模型。"""

from __future__ import annotations

import enum
import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator

from fin_arbiter.records.ledger import ensure_utc

Code = Annotated[str, Field(pattern=r"^\d{6}$")]
Money = Annotated[Decimal, Field(ge=0, le=Decimal(99999999999999999999))]
Price = Annotated[Decimal, Field(gt=0, le=Decimal(999999999999))]


class BacktestMode(str, enum.Enum):
    """回测运行模式。"""

    LEDGER_REPLAY = "LEDGER_REPLAY"
    DECISION_SIMULATION = "DECISION_SIMULATION"


class OrderSide(str, enum.Enum):
    """订单买卖方向。"""

    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, enum.Enum):
    """模拟订单状态。"""

    FILLED = "FILLED"
    REJECTED = "REJECTED"
    EXPIRED = "EXPIRED"


class CorporateActionType(str, enum.Enum):
    """企业行动类型。"""

    CASH_DIVIDEND = "CASH_DIVIDEND"
    STOCK_SPLIT = "STOCK_SPLIT"
    DIVIDEND_AND_SPLIT = "DIVIDEND_AND_SPLIT"
    UNSUPPORTED_RIGHTS_ISSUE = "UNSUPPORTED_RIGHTS_ISSUE"
    OTHER_UNSUPPORTED = "OTHER_UNSUPPORTED"


class BaseSchema(BaseModel):
    """回测契约基类：禁用额外字段与非有限浮点。"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class StockTradingRule(BaseSchema):
    """单只标的交易与交割规则。"""

    stock_code: Code
    min_buy_quantity: int = Field(ge=1, le=1000000)
    step_size: int = Field(ge=1, le=1000000)
    sell_step_size: int = Field(ge=1, le=1000000)
    price_tick: Price
    t_plus: int = Field(ge=0, le=10)
    allow_odd_lot_sell: bool
    published_at: AwareDatetime
    effective_from: date
    effective_to: date | None = None

    @model_validator(mode="after")
    def validate_interval(self) -> StockTradingRule:
        if self.effective_to and self.effective_to < self.effective_from:
            raise ValueError("规则生效区间倒置")
        return self


class FeeSchedule(BaseSchema):
    """交易费率与滑点配置。"""

    commission_rate: Decimal = Field(ge=0, le=1)
    min_commission: Money
    transfer_fee_rate: Decimal = Field(ge=0, le=1)
    stamp_tax_rate: Decimal = Field(ge=0, le=1)
    buy_slippage_bps: Decimal = Field(ge=0, le=10000)
    sell_slippage_bps: Decimal = Field(ge=0, lt=10000)
    buy_slippage_ticks: int = Field(ge=0, le=100000)
    sell_slippage_ticks: int = Field(ge=0, le=100000)


class MarketDailyBar(BaseSchema):
    """单只标的日线行情及报价可用时间。"""

    trade_date: date
    stock_code: Code
    open_price: Price | None = None
    high_price: Price | None = None
    low_price: Price | None = None
    close_price: Price | None = None
    volume: int | None = Field(default=None, ge=0)
    is_suspended: bool
    has_price_limit: bool
    limit_up_price: Price | None = None
    limit_down_price: Price | None = None
    open_available_at: AwareDatetime | None = None
    close_available_at: AwareDatetime | None = None
    status_available_at: AwareDatetime

    @model_validator(mode="after")
    def validate_prices(self) -> MarketDailyBar:
        if self.open_price is not None and self.open_available_at is None:
            raise ValueError("开盘报价必须有可用时间")
        if self.close_price is not None and self.close_available_at is None:
            raise ValueError("收盘报价必须有可用时间")
        if self.has_price_limit and (self.limit_up_price is None or self.limit_down_price is None):
            raise ValueError("有限价标的必须同时提供绝对涨跌停价")
        if not self.has_price_limit and (
            self.limit_up_price is not None or self.limit_down_price is not None
        ):
            raise ValueError("无涨跌停声明与限价字段冲突")
        if (
            self.limit_up_price is not None
            and self.limit_down_price is not None
            and self.limit_down_price > self.limit_up_price
        ):
            raise ValueError("涨跌停上下限倒置")
        if (
            self.low_price is not None
            and self.high_price is not None
            and self.low_price > self.high_price
        ):
            raise ValueError("高低价倒置")
        return self


class TradingCalendarDay(BaseSchema):
    """单个日历日的交易时段信息。"""

    trade_date: date
    is_trading_day: bool
    open_time: AwareDatetime | None = None
    close_time: AwareDatetime | None = None


class CorporateAction(BaseSchema):
    """分红送转等企业行动事件。"""

    action_id: str = Field(min_length=1, max_length=128)
    stock_code: Code
    action_type: CorporateActionType
    announcement_at: AwareDatetime
    record_date: date
    ex_date: date
    payable_date: date
    listing_date: date | None = None
    cash_dividend_per_share: Money
    stock_split_ratio: Decimal = Field(ge=0, le=100)
    source_version: str = Field(min_length=1, max_length=128)
    matched_ledger_entry_id: uuid.UUID | None = None

    @model_validator(mode="after")
    def validate_timeline(self) -> CorporateAction:
        if not self.record_date < self.ex_date <= self.payable_date:
            raise ValueError("企业行动日期顺序非法")
        if self.stock_split_ratio and (
            self.listing_date is None or self.listing_date < self.ex_date
        ):
            raise ValueError("送转需要独立且不早于除权日的上市日期")
        return self


class BacktestDataBundle(BaseSchema):
    """冻结的离线回测数据包。"""

    bundle_version: str = Field(min_length=1, max_length=64)
    price_basis: Literal["UNADJUSTED"]
    calendar: list[TradingCalendarDay] = Field(min_length=1, max_length=4000)
    bars: list[MarketDailyBar] = Field(max_length=100000)
    rules: list[StockTradingRule] = Field(max_length=10000)
    fee_schedule: FeeSchedule
    corporate_actions: list[CorporateAction] = Field(default_factory=list, max_length=10000)


class InitialPositionInput(BaseSchema):
    """决策模拟模式下的期初持仓输入。"""

    stock_code: Code
    quantity: int = Field(gt=0, le=1000000000000)
    cost_price: Money


class CreateBacktestRunRequest(BaseSchema):
    """发起账本回放或决策模拟回测请求。"""

    mode: BacktestMode
    account_id: uuid.UUID | None = None
    decision_ids: list[uuid.UUID] = Field(default_factory=list, max_length=1000)
    initial_cash: Money = Decimal(1000000)
    initial_positions: list[InitialPositionInput] = Field(default_factory=list, max_length=100)
    start_date: date | None = None
    end_date: date | None = None
    data_bundle: BacktestDataBundle | None = None
    save_as_account_name: str | None = Field(default=None, max_length=128)

    @model_validator(mode="after")
    def validate_mode(self) -> CreateBacktestRunRequest:
        if self.start_date and self.end_date and self.start_date > self.end_date:
            raise ValueError("评估区间倒置")
        if len({p.stock_code for p in self.initial_positions}) != len(self.initial_positions):
            raise ValueError("重复期初持仓")
        if len(set(self.decision_ids)) != len(self.decision_ids):
            raise ValueError("重复评估结果")
        save_name = (self.save_as_account_name or "").strip()
        if self.mode == BacktestMode.LEDGER_REPLAY:
            if self.account_id is None or self.decision_ids or self.initial_positions:
                raise ValueError("账本回放需要账户，评估结果和期初持仓由账本提供")
            if save_name:
                raise ValueError("账本回放模式不支持另存为回测账本")
        elif not self.decision_ids or self.account_id:
            raise ValueError("决策模拟须提供评估结果 ID，账户须为空")
        self.save_as_account_name = save_name or None
        return self


class DiagnosticViolation(BaseSchema):
    """账本回放中识别的交易规则违规诊断。"""

    occurred_at: AwareDatetime
    stock_code: str
    violation_type: str
    message: str
    entry_id: uuid.UUID | None = None


class SimulatedOrder(BaseSchema):
    """模拟撮合订单记录。"""

    order_id: uuid.UUID
    decision_id: uuid.UUID
    stock_code: str
    side: OrderSide
    order_date: date
    executed_at: AwareDatetime | None = None
    target_quantity: int
    target_amount: Decimal
    price_limit: Decimal | None = None
    target_position_ratio: Decimal | None = None
    signal_time: AwareDatetime
    status: OrderStatus
    executed_quantity: int
    executed_price: Decimal | None = None
    executed_fees: Decimal = Decimal(0)
    trigger_type: str | None = None
    rejection_reason: str | None = None
    scaling_reason: str | None = None


class DailyPositionSnapshot(BaseSchema):
    """单日持仓估值快照。"""

    stock_code: str
    quantity: int
    sellable_quantity: int
    pending_quantity: int = 0
    average_cost: Decimal
    total_cost: Decimal
    close_price: Decimal | None = None
    market_value: Decimal | None = None
    unrealized_pnl: Decimal | None = None
    is_stale: bool = False
    stale_date: date | None = None


class DailyEquityPoint(BaseSchema):
    """逐日净值与资金权益切片。"""

    trade_date: date
    is_trading_day: bool
    cash: Decimal
    positions: list[DailyPositionSnapshot]
    total_market_value: Decimal | None
    receivable_cash: Decimal
    receivable_shares_value: Decimal | None
    total_equity: Decimal | None
    units: Decimal | None
    nav: Decimal | None
    daily_return: Decimal | None
    cumulative_return: Decimal | None
    max_drawdown: Decimal | None
    realized_pnl: Decimal
    unrealized_pnl: Decimal | None
    fees: Decimal
    dividend_income: Decimal
    external_cashflow: Decimal
    has_valuation_gap: bool = False
    gap_reason: str | None = None


class PerformanceSummary(BaseSchema):
    """回测绩效汇总统计。"""

    is_complete: bool
    data_gaps: list[str] = Field(default_factory=list)
    start_date: date | None = None
    end_date: date | None = None
    initial_equity: Decimal | None = None
    final_equity: Decimal | None = None
    total_return: Decimal | None = None
    max_drawdown: Decimal | None = None
    total_fees: Decimal = Decimal(0)
    total_realized_pnl: Decimal = Decimal(0)
    total_unrealized_pnl: Decimal | None = None
    total_pnl: Decimal | None = None
    total_dividend_income: Decimal = Decimal(0)
    total_trades: int = 0
    filled_trades: int = 0
    rejected_trades: int = 0


class BacktestResultPayload(BaseSchema):
    """回测与回放完整输出载荷。"""

    mode: BacktestMode
    data_version: str
    source_account_id: uuid.UUID | None = None
    source_account_version: int | None = None
    daily_equity: list[DailyEquityPoint]
    orders: list[SimulatedOrder] = Field(default_factory=list)
    diagnostics: list[DiagnosticViolation] = Field(default_factory=list)
    performance: PerformanceSummary


class BacktestRunResponse(BaseSchema):
    """回测运行完整详情响应。"""

    id: uuid.UUID
    mode: BacktestMode
    source_account_id: uuid.UUID | None = None
    source_account_version: int | None = None
    created_at: datetime
    result: BacktestResultPayload

    @field_validator("created_at")
    @classmethod
    def normalize_created_at(cls, v: datetime) -> datetime:
        res = ensure_utc(v)
        assert res is not None
        return res


class BacktestRunSummaryResponse(BaseSchema):
    """回测运行列表摘要响应。"""

    id: uuid.UUID
    mode: BacktestMode
    source_account_id: uuid.UUID | None = None
    created_at: datetime
    is_complete: bool
    total_return: Decimal | None = None
    max_drawdown: Decimal | None = None

    @field_validator("created_at")
    @classmethod
    def normalize_created_at(cls, v: datetime) -> datetime:
        res = ensure_utc(v)
        assert res is not None
        return res
