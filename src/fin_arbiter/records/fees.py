"""投资组合账户自定义交易费率配置与股票/场内 ETF 手续费估算模块。"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from fin_arbiter.research.data.symbols import is_etf_code


class AccountFeeConfig(BaseModel):
    """账户级股票与场内 ETF 交易费率配置。"""

    model_config = ConfigDict(extra="forbid")

    stock_commission_rate: Decimal = Field(
        default=Decimal("0.00025"),
        ge=Decimal(0),
        le=Decimal("0.01"),
        description="股票佣金率（默认万 2.5，即 0.00025）",
    )
    stock_min_commission: Decimal = Field(
        default=Decimal("5.00"),
        ge=Decimal(0),
        le=Decimal(100),
        description="股票单笔最低佣金（元，默认 5 元，设 0 表示免 5）",
    )
    stock_transfer_fee_rate: Decimal = Field(
        default=Decimal("0.00001"),
        ge=Decimal(0),
        le=Decimal("0.01"),
        description="股票过户费率（默认万 0.1，即 0.00001）",
    )
    stock_stamp_tax_rate: Decimal = Field(
        default=Decimal("0.0005"),
        ge=Decimal(0),
        le=Decimal("0.01"),
        description="股票卖出印花税率（默认万 5，即 0.0005）",
    )
    etf_commission_rate: Decimal = Field(
        default=Decimal("0.0001"),
        ge=Decimal(0),
        le=Decimal("0.01"),
        description="场内 ETF 佣金率（默认万 1，即 0.0001）",
    )
    etf_min_commission: Decimal = Field(
        default=Decimal("5.00"),
        ge=Decimal(0),
        le=Decimal(100),
        description="场内 ETF 单笔最低佣金（元，默认 5 元，设 0 表示免 5）",
    )
    etf_transfer_fee_rate: Decimal = Field(
        default=Decimal("0.00"),
        ge=Decimal(0),
        le=Decimal("0.01"),
        description="场内 ETF 过户费率（默认 0）",
    )


def resolve_account_fee_config(raw: AccountFeeConfig | dict[str, Any] | None) -> AccountFeeConfig:
    """将数据库可空费率列或请求字典解析为有效 AccountFeeConfig，缺省回退默认费率。"""
    if isinstance(raw, AccountFeeConfig):
        return raw
    if isinstance(raw, dict) and raw:
        return AccountFeeConfig.model_validate(raw)
    return AccountFeeConfig()


def estimate_trade_fees(
    kind: str,
    stock_code: str | None,
    price: Decimal,
    quantity: int,
    fee_config: AccountFeeConfig | dict[str, Any] | None = None,
) -> Decimal:
    """按账户费率配置及标的品种（股票 / 场内 ETF）估算单笔买入或卖出交易费用。"""
    norm_kind = str(kind).upper()
    if norm_kind not in {"BUY", "SELL"}:
        return Decimal(0)
    turnover = price * Decimal(quantity)
    if turnover <= 0:
        return Decimal(0)

    cfg = resolve_account_fee_config(fee_config)
    etf = False
    if stock_code:
        try:
            etf = is_etf_code(stock_code)
        except ValueError:
            etf = False

    if etf:
        commission = max(cfg.etf_min_commission, turnover * cfg.etf_commission_rate)
        transfer = turnover * cfg.etf_transfer_fee_rate
        stamp = Decimal(0)
    else:
        commission = max(cfg.stock_min_commission, turnover * cfg.stock_commission_rate)
        transfer = turnover * cfg.stock_transfer_fee_rate
        stamp = turnover * cfg.stock_stamp_tax_rate if norm_kind == "SELL" else Decimal(0)

    return (commission + transfer + stamp).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
