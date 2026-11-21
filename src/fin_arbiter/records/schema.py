"""持仓账本数据契约与请求响应模型。"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    created_at: datetime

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
