"""请求作用域账户绑定与持仓上下文管理。"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import case, select
from sqlalchemy.exc import SQLAlchemyError

from fin_arbiter.core.config import settings
from fin_arbiter.core.database import get_db_session
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.records.advice import build_account_valuation_snapshot
from fin_arbiter.records.models import LedgerEntry, PortfolioAccount
from fin_arbiter.records.schema import AccountPositionsSnapshot
from fin_arbiter.research.data.market_data import normalize_stock_code


class AccountBindingError(Exception):
    """账户绑定基础异常。"""


class AccountConfigurationError(AccountBindingError):
    """服务端账户绑定配置异常。"""


class BoundAccountNotFoundError(AccountBindingError):
    """绑定账户不存在。"""


@dataclass(frozen=True)
class AccountBinding:
    """单次请求内不可变的账户快照绑定。"""

    account_id: uuid.UUID
    account_name: str
    account_mode: str
    version: int
    cash: Decimal
    snapshot: AccountPositionsSnapshot
    source: str = "ACCOUNT"


_current_binding_var: ContextVar[AccountBinding | None] = ContextVar(
    "_current_binding_var", default=None
)


def get_current_account_binding() -> AccountBinding | None:
    """获取当前协程作用域绑定的可信账户。"""
    return _current_binding_var.get()


@contextmanager
def bound_account_context(binding: AccountBinding | None) -> Generator[AccountBinding | None]:
    """在作用域内绑定账户快照，退出时自动恢复原上下文。"""
    token = _current_binding_var.set(binding)
    try:
        yield binding
    finally:
        _current_binding_var.reset(token)


def build_stock_holding_context(
    stock_code: str,
    context: StockHoldingContext | None = None,
    binding: AccountBinding | None = None,
) -> StockHoldingContext:
    """构建标的持仓上下文，已绑定账户时始终优先采用可信账本事实。"""
    norm_code = normalize_stock_code(stock_code)
    if binding is not None:
        holdings_count = len(binding.snapshot.positions)
        total_eq = binding.snapshot.total_equity
        if total_eq is not None and total_eq > 0:
            cash_pct = round(max(0.0, min(100.0, float(binding.snapshot.cash / total_eq * 100))), 2)
            total_mv = binding.snapshot.total_market_value or Decimal(0)
            total_pos_pct = round(max(0.0, min(100.0, float(total_mv / total_eq * 100))), 2)
        else:
            cash_pct = None
            total_pos_pct = None
        pos = next(
            (p for p in binding.snapshot.positions if normalize_stock_code(p.stock_code) == norm_code),
            None,
        )
        if pos is not None:
            return StockHoldingContext(
                stock_code=norm_code,
                is_holding=True,
                cost_price=float(pos.average_cost),
                holding_shares=pos.quantity,
                unrealized_pnl_pct=float(pos.unrealized_pnl_pct) if pos.unrealized_pnl_pct is not None else None,
                current_position_pct=float(pos.position_pct) if pos.position_pct is not None else None,
                source="ACCOUNT",
                account_id=str(binding.account_id),
                account_version=binding.version,
                sellable_shares=pos.sellable_shares,
                account_holdings_count=holdings_count,
                account_total_position_pct=total_pos_pct,
                account_cash_pct=cash_pct,
            )
        return StockHoldingContext(
            stock_code=norm_code,
            is_holding=False,
            cost_price=0.0,
            holding_shares=0,
            unrealized_pnl_pct=0.0,
            current_position_pct=0.0,
            source="ACCOUNT",
            account_id=str(binding.account_id),
            account_version=binding.version,
            sellable_shares=0,
            account_holdings_count=holdings_count,
            account_total_position_pct=total_pos_pct,
            account_cash_pct=cash_pct,
        )

    if context is None:
        return StockHoldingContext(
            stock_code=norm_code,
            is_holding=False,
            cost_price=0.0,
            holding_shares=0,
            unrealized_pnl_pct=None,
            current_position_pct=None,
            source="HYPOTHETICAL",
        )

    if normalize_stock_code(context.stock_code) != norm_code:
        raise ValueError("持仓上下文标的与本次综合评估标的不一致")

    return StockHoldingContext(
        stock_code=norm_code,
        stock_name=context.stock_name,
        is_holding=context.is_holding,
        cost_price=context.cost_price,
        holding_shares=context.holding_shares,
        unrealized_pnl_pct=context.unrealized_pnl_pct,
        current_position_pct=context.current_position_pct,
        source="HYPOTHETICAL",
    )


def resolve_account_binding(
    account_id: str | None = None,
    price_provider: Callable[[list[str]], dict[str, dict[str, Any]]] | None = None,
    as_of: datetime | None = None,
) -> AccountBinding:
    """加载指定账户与账本分录并构建不可变估值快照绑定；未指定账户时自动选择最新可用账户。"""
    raw_acc_id = account_id or settings.portfolio_account_id
    acc_uuid: uuid.UUID | None = None
    if raw_acc_id and str(raw_acc_id).strip():
        try:
            acc_uuid = uuid.UUID(str(raw_acc_id).strip())
        except ValueError as exc:
            raise AccountConfigurationError("PORTFOLIO_ACCOUNT_ID 格式必须为合法 UUID") from exc

    effective_as_of = as_of or datetime.now(UTC)
    db_gen = get_db_session()
    db_session = next(db_gen)
    try:
        if acc_uuid is not None:
            account = db_session.execute(
                select(PortfolioAccount).where(PortfolioAccount.id == acc_uuid)
            ).scalar_one_or_none()
            if account is None:
                raise BoundAccountNotFoundError("绑定账户不存在")
        else:
            mode_rank = case(
                (PortfolioAccount.mode == "REAL", 0),
                (PortfolioAccount.mode == "SIMULATION", 1),
                else_=2,
            )
            account = db_session.execute(
                select(PortfolioAccount)
                .order_by(mode_rank.asc(), PortfolioAccount.created_at.desc())
                .limit(1)
            ).scalar_one_or_none()
            if account is None:
                raise AccountConfigurationError("未找到可用的持仓账户，请先在「持仓账本」创建账户")
            acc_uuid = account.id

        entries = list(
            db_session.execute(
                select(LedgerEntry)
                .where(
                    LedgerEntry.account_id == acc_uuid,
                    LedgerEntry.sequence <= account.version,
                )
                .order_by(LedgerEntry.sequence.asc())
            )
            .scalars()
            .all()
        )
        snapshot_account = PortfolioAccount(
            id=account.id,
            name=str(account.name),
            mode=str(account.mode),
            version=int(account.version),
            created_at=account.created_at,
        )
    except (BoundAccountNotFoundError, AccountConfigurationError):
        raise
    except SQLAlchemyError as exc:
        raise AccountBindingError("数据库服务不可用") from exc
    finally:
        db_session.close()

    snapshot = build_account_valuation_snapshot(
        account=snapshot_account,
        entries=entries,
        price_provider=price_provider,
        as_of=effective_as_of,
    )
    return AccountBinding(
        account_id=snapshot_account.id,
        account_name=snapshot_account.name,
        account_mode=snapshot_account.mode,
        version=snapshot_account.version,
        cash=snapshot.cash,
        snapshot=snapshot,
        source="ACCOUNT",
    )
