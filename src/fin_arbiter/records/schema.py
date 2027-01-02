"""持仓账本数据契约与请求响应模型。"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fin_arbiter.records.fees import AccountFeeConfig, resolve_account_fee_config
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.research.data.market_data import normalize_stock_code


class AccountMode(StrEnum):
    """投资组合账户运行模式。"""

    REAL = "REAL"
    SIMULATION = "SIMULATION"
    BACKTEST = "BACKTEST"


class LedgerEntryKind(StrEnum):
    """账本财务事实事件类型。"""

    DEPOSIT = "DEPOSIT"
    WITHDRAW = "WITHDRAW"
    OPENING_POSITION = "OPENING_POSITION"
    BUY = "BUY"
    SELL = "SELL"
    REVERSAL = "REVERSAL"


def _to_decimal(v: Any) -> Decimal | None:
    if v is None:
        return None
    if isinstance(v, bool):
        raise ValueError("金额不能为布尔值")  # noqa: TRY004
    try:
        d = Decimal(str(v))
    except Exception as exc:
        raise ValueError("非法数值格式") from exc
    if not d.is_finite():
        raise ValueError("数值必须为有限数值")
    return d.quantize(Decimal("0.00000001"), rounding=ROUND_HALF_UP)


class CreateAccountRequest(BaseModel):
    """创建投资组合账户请求。"""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=1, max_length=128, description="账户名称")
    mode: AccountMode = Field(..., description="账户模式 (REAL/SIMULATION/BACKTEST)")
    fee_config: AccountFeeConfig | None = Field(
        default=None, description="可选自定义交易费率配置，未传时使用默认费率"
    )

    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v


class UpdateAccountRequest(BaseModel):
    """更新投资组合账户名称或自定义费率请求。"""

    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, min_length=1, max_length=128, description="账户名称")
    fee_config: AccountFeeConfig | None = Field(default=None, description="自定义交易费率配置")

    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v


class AccountResponse(BaseModel):
    """投资组合账户明细响应。"""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    mode: AccountMode
    version: int
    fee_config: AccountFeeConfig = Field(default_factory=AccountFeeConfig)
    created_at: datetime

    @field_validator("fee_config", mode="before")
    @classmethod
    def normalize_fee_config(cls, v: Any) -> AccountFeeConfig:
        return resolve_account_fee_config(v)

    @field_validator("created_at")
    @classmethod
    def normalize_created_at(cls, v: datetime) -> datetime:
        res = ensure_utc(v)
        assert res is not None
        return res


class LedgerEntryCreateRequest(BaseModel):
    """单条财务分录写入请求。"""

    model_config = ConfigDict(extra="forbid", validate_default=True)

    kind: LedgerEntryKind = Field(..., description="事件类型")
    amount: Decimal | None = Field(default=None, description="资金金额")
    price: Decimal | None = Field(default=None, description="成交或期初单价")
    fees: Decimal = Field(default=Decimal(0), description="交易费用")
    quantity: int | None = Field(default=None, gt=0, description="标的成交股数")
    stock_code: str | None = Field(default=None, description="6位股票代码")
    decision_id: uuid.UUID | None = Field(default=None, description="关联评估结果档案 ID")
    reverses_entry_id: uuid.UUID | None = Field(default=None, description="冲正目标分录 ID")
    note: str | None = Field(default=None, max_length=512, description="备注说明")
    occurred_at: datetime | None = Field(default=None, description="业务发生时间，默认当前时间")

    @field_validator("amount", "price", "fees", mode="before")
    @classmethod
    def parse_decimal_fields(cls, v: Any) -> Decimal | None:
        return _to_decimal(v)

    @field_validator("stock_code")
    @classmethod
    def normalize_code(cls, v: str | None) -> str | None:
        return normalize_stock_code(v) if v is not None else None

    @field_validator("occurred_at")
    @classmethod
    def to_utc_occurred_at(cls, v: datetime | None) -> datetime | None:
        return ensure_utc(v)


class RecordEntriesRequest(BaseModel):
    """原子写入一笔或多笔账本分录请求。"""

    model_config = ConfigDict(extra="forbid")

    entries: list[LedgerEntryCreateRequest] = Field(
        ...,
        min_length=1,
        max_length=100,
        description="待记录的分录列表",
    )


class LedgerEntryResponse(BaseModel):
    """账本分录明细响应。"""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    account_id: uuid.UUID
    sequence: int
    kind: LedgerEntryKind
    amount: Decimal | None
    price: Decimal | None
    fees: Decimal
    quantity: int | None
    stock_code: str | None
    decision_id: uuid.UUID | None = None
    reverses_entry_id: uuid.UUID | None
    note: str | None
    occurred_at: datetime

    @field_validator("occurred_at")
    @classmethod
    def normalize_occurred_at(cls, v: datetime) -> datetime:
        res = ensure_utc(v)
        assert res is not None
        return res


class RecordEntriesResponse(BaseModel):
    """记账写入结果响应。"""

    account_id: uuid.UUID
    version_before: int
    version_after: int
    entries: list[LedgerEntryResponse]


class PositionSnapshot(BaseModel):
    """单只标的持仓明细快照。"""

    stock_code: str = Field(..., description="标的代码")
    quantity: int = Field(..., description="当前持仓数量")
    remaining_total_cost: Decimal = Field(..., description="剩余持仓总成本")
    average_cost: Decimal = Field(..., description="持仓加权平均成本")


class SnapshotResponse(BaseModel):
    """账户持仓与资金快照响应。"""

    account_id: uuid.UUID
    account_version: int
    cash: Decimal
    positions: list[PositionSnapshot]
    total_realized_pnl: Decimal
    as_of: datetime | None


class AccountValuationPosition(BaseModel):
    """单只标的估值与持仓明细。"""

    stock_code: str = Field(..., description="标的代码")
    stock_name: str | None = Field(default=None, description="标的中文简称")
    quantity: int = Field(..., description="当前持仓股数")
    average_cost: Decimal = Field(..., description="加权持仓成本单价")
    remaining_total_cost: Decimal = Field(..., description="剩余总成本基准")
    current_price: Decimal | None = Field(default=None, description="行情参考单价")
    market_value: Decimal | None = Field(default=None, description="当前市值")
    unrealized_pnl: Decimal | None = Field(default=None, description="浮动盈亏金额")
    unrealized_pnl_pct: Decimal | None = Field(default=None, description="浮动盈亏百分比")
    position_pct: Decimal | None = Field(default=None, description="持仓占账户总权益百分比")
    quote_source: str | None = Field(default=None, description="行情数据源标识")
    trade_date: str | None = Field(default=None, description="行情交易日期")
    sellable_shares: int = Field(default=0, ge=0, description="保守估算可卖股数")
    latest_decision_id: uuid.UUID | None = Field(default=None, description="最近一次研判档案 ID")
    latest_decision_rating: str | None = Field(default=None, description="最近一次研判评级")
    latest_decision_at: datetime | None = Field(default=None, description="最近一次研判时间")
    stop_loss_price: Decimal | None = Field(default=None, description="最近研判防守止损价")
    target_profit_price: Decimal | None = Field(default=None, description="最近研判目标止盈价")
    risk_alert_level: Literal[
        "STOP_LOSS_BREACHED",
        "STOP_LOSS_NEAR",
        "TARGET_PROFIT_HIT",
        "TARGET_PROFIT_NEAR",
    ] | None = Field(default=None, description="持仓风控预警级别")
    risk_alert_message: str | None = Field(default=None, description="持仓风控预警说明")


class AccountPositionsSnapshot(BaseModel):
    """账户资产估值完整快照。"""

    account_id: uuid.UUID = Field(..., description="账户 ID")
    account_name: str = Field(..., description="账户名称")
    mode: AccountMode = Field(..., description="账户模式")
    account_version: int = Field(..., description="账本版本号")
    cash: Decimal = Field(..., description="可用资金")
    positions: list[AccountValuationPosition] = Field(default_factory=list, description="持仓估值明细列表")
    total_cost: Decimal = Field(default=Decimal(0), description="持仓总剩余成本")
    total_market_value: Decimal | None = Field(default=None, description="持仓总市值")
    total_equity: Decimal | None = Field(default=None, description="账户总权益")
    total_unrealized_pnl: Decimal | None = Field(default=None, description="持仓总浮动盈亏")
    total_unrealized_pnl_pct: Decimal | None = Field(default=None, description="持仓总浮动盈亏率 (%)")
    total_realized_pnl: Decimal = Field(default=Decimal(0), description="累计已实现盈亏")
    valuation_complete: bool = Field(default=True, description="全持仓估值与日期是否完整")
    as_of: datetime | None = Field(default=None, description="数据切片业务时刻")


class DecisionArchiveSummary(BaseModel):
    """评估结果档案摘要。"""

    id: uuid.UUID = Field(description="评估结果档案唯一标识")
    research_id: uuid.UUID = Field(description="所属研究档案唯一标识")
    ordinal: int = Field(description="同次研究内顺序标识")
    stock_code: str = Field(description="标的股票代码")
    rating: str = Field(description="评估评级动作")
    dates: dict[str, Any] = Field(description="数据源真实日期快照")
    completed_at: datetime | None = Field(default=None, description="所属研究完成时刻")
    account_id: uuid.UUID | None = Field(default=None, description="绑定的账户 ID")
    account_version: int | None = Field(default=None, description="账本版本号")
    context_source: str | None = Field(default=None, description="上下文来源 (ACCOUNT/HYPOTHETICAL)")

    @field_validator("completed_at")
    @classmethod
    def normalize_completed_at(cls, v: datetime | None) -> datetime | None:
        return ensure_utc(v)


class DecisionArchiveDetail(DecisionArchiveSummary):
    """评估结果档案完整详情，直接返回落库快照。"""

    report_payload: dict[str, Any] = Field(description="完整综合评估结果底稿快照")


class LinkedTradeDetail(BaseModel):
    """评估结果关联的成交明细。"""

    id: uuid.UUID = Field(description="成交分录 ID")
    account_id: uuid.UUID = Field(description="账户 ID")
    sequence: int = Field(description="账本序号")
    kind: str = Field(description="分录类型 (BUY/SELL)")
    stock_code: str = Field(description="标的代码")
    quantity: int = Field(description="成交股数")
    price: Decimal = Field(description="成交单价")
    fees: Decimal = Field(default=Decimal(0), description="费用")
    occurred_at: datetime = Field(description="业务发生时间")
    decision_id: uuid.UUID = Field(description="关联评估结果档案 ID")
    is_reversed: bool = Field(default=False, description="是否已被冲正更正")
    reversal_entry_id: uuid.UUID | None = Field(default=None, description="更正冲正分录 ID")

    @field_validator("occurred_at")
    @classmethod
    def normalize_occurred_at(cls, v: datetime) -> datetime:
        res = ensure_utc(v)
        assert res is not None
        return res


class ResearchArchiveSummary(BaseModel):
    """研究档案列表摘要。"""

    id: uuid.UUID = Field(description="研究档案唯一标识")
    query: str = Field(description="原始用户提问")
    started_at: datetime = Field(description="研究启动时刻")
    completed_at: datetime = Field(description="研究完成时刻")
    decision_ids: list[uuid.UUID] = Field(default_factory=list, description="包含的评估结果 ID 列表")
    stock_codes: list[str] = Field(default_factory=list, description="涉及的标的代码列表")

    @field_validator("started_at", "completed_at")
    @classmethod
    def normalize_timestamps(cls, v: datetime) -> datetime:
        res = ensure_utc(v)
        assert res is not None
        return res


class ResearchArchiveDetail(BaseModel):
    """研究档案完整详情，直接返回落库快照。"""

    id: uuid.UUID = Field(description="研究档案唯一标识")
    query: str = Field(description="原始用户提问")
    started_at: datetime = Field(description="研究启动时刻")
    completed_at: datetime = Field(description="研究完成时刻")
    request_payload: dict[str, Any] = Field(description="请求参数快照")
    response_payload: dict[str, Any] = Field(description="研究服务完整响应快照")
    model_info: dict[str, Any] = Field(default_factory=dict, description="模型配置信息")
    decisions: list[DecisionArchiveSummary] = Field(default_factory=list, description="评估结果摘要列表")

    @field_validator("started_at", "completed_at")
    @classmethod
    def normalize_timestamps(cls, v: datetime) -> datetime:
        res = ensure_utc(v)
        assert res is not None
        return res


class ArchiveStatsResponse(BaseModel):
    """投研与决策档案全量统计摘要（按当前筛选条件汇总）。"""

    decision_total: int = 0
    decision_bullish: int = 0
    decision_watch: int = 0
    decision_high_risk: int = 0
    research_total: int = 0
    research_unique_stocks: int = 0
    research_linked_decisions: int = 0
    research_latest_at: datetime | None = None

    @field_validator("research_latest_at")
    @classmethod
    def normalize_latest_at(cls, v: datetime | None) -> datetime | None:
        return ensure_utc(v)


class QuoteHintResponse(BaseModel):
    """股票最新参考价与名称提示。"""

    stock_code: str
    stock_name: str | None = None
    latest_price: Decimal | None = None
    trade_date: str | None = None


class ParseEntriesRequest(BaseModel):
    """自然语言、交割单文本或持仓/交割单截图解析分录请求。"""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(default="", max_length=8000, description="记账自然语言描述或交割单文本")
    images: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="持仓页或交割单截图 Base64 Data URL 列表（最多 4 张）",
    )
    account_id: uuid.UUID | None = Field(
        default=None,
        description="可选目标账户 ID，传入后按该账户自定义费率估算缺失手续费",
    )

    @model_validator(mode="after")
    def validate_text_or_images(self) -> ParseEntriesRequest:
        if not self.text.strip() and not self.images:
            raise ValueError("请输入记账文本或上传至少一张截图")
        return self


class CandidateDecisionOption(BaseModel):
    """与流水同标的的可关联研判档案摘要。"""

    id: uuid.UUID
    stock_code: str
    rating: str
    completed_at: datetime | None = None
    stop_loss_price: Decimal | None = None
    target_profit_price: Decimal | None = None

    @field_validator("completed_at")
    @classmethod
    def normalize_completed_at(cls, v: datetime | None) -> datetime | None:
        return ensure_utc(v)


class ParsedEntryDraft(BaseModel):
    """解析出的单条分录预览草案。"""

    kind: LedgerEntryKind
    stock_code: str | None = None
    stock_name: str | None = None
    price: Decimal | None = None
    quantity: int | None = Field(default=None, gt=0)
    amount: Decimal | None = None
    fees: Decimal = Field(default=Decimal(0))
    occurred_at: datetime | None = None
    note: str | None = None
    suggested_decision_id: uuid.UUID | None = Field(
        default=None, description="系统自动匹配的最近同标的研判档案 ID"
    )
    candidate_decisions: list[CandidateDecisionOption] = Field(
        default_factory=list, description="同标的可选历史研判档案列表"
    )


class ParseEntriesResponse(BaseModel):
    """文本解析分录预览响应。"""

    entries: list[ParsedEntryDraft] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class AccountEquityCurvePoint(BaseModel):
    """账户单日收盘净值点。"""

    trade_date: str
    total_equity: float
    cash: float
    market_value: float
    cum_return_pct: float
    benchmark_return_pct: float | None = None
    drawdown_pct: float


class AccountEquityCurveResponse(BaseModel):
    """账户基于不可变流水与历史日线动态核算的收盘净值曲线。"""

    account_id: uuid.UUID
    start_date: str | None = None
    end_date: str | None = None
    trading_days: int = 0
    total_return_pct: float | None = None
    benchmark_return_pct: float | None = None
    excess_return_pct: float | None = None
    max_drawdown_pct: float | None = None
    points: list[AccountEquityCurvePoint] = Field(default_factory=list)
