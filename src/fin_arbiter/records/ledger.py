"""纯内存财务时序回放与会计核算引擎。

作为持仓账本财务合法性的单一权威校验层，在 Decimal 下按 ROUND_HALF_UP 量化到 8 位小数，
确保账户现金、持仓成本与已实现盈亏可按严格时序回放重演。
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

SCALE_8 = Decimal("0.00000001")
_EPOCH_FALLBACK = datetime.min.replace(tzinfo=UTC)


class LedgerReplayError(ValueError):
    """账本时序回放或财务逻辑校验异常。"""


def ensure_utc(dt: datetime | None) -> datetime | None:
    """将时间统一规范为 UTC aware datetime。"""
    if dt is None:
        return None
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)


def quantize_8(val: Decimal) -> Decimal:
    """校验有限数值并量化至 8 位小数。"""
    if not val.is_finite():
        raise LedgerReplayError("金额必须为有限数值")
    return val.quantize(SCALE_8, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class AccountingEntry:
    """账本核算分录抽象表示。"""

    id: uuid.UUID
    sequence: int
    kind: str
    amount: Decimal | None = None
    price: Decimal | None = None
    fees: Decimal = Decimal(0)
    quantity: int | None = None
    stock_code: str | None = None
    reverses_entry_id: uuid.UUID | None = None
    occurred_at: datetime | None = None


@dataclass
class PositionState:
    """单只标的持仓状态。"""

    stock_code: str
    quantity: int
    remaining_total_cost: Decimal

    @property
    def average_cost(self) -> Decimal:
        """加权平均成本。"""
        if self.quantity <= 0:
            return Decimal(0)
        return quantize_8(self.remaining_total_cost / Decimal(self.quantity))


@dataclass
class ReplayResult:
    """账本回放核算结果。"""

    cash: Decimal
    positions: dict[str, PositionState]
    total_realized_pnl: Decimal


def to_accounting_entry(item: Any) -> AccountingEntry:
    """将 ORM 分录实体或字典转为标准核算分录对象。"""
    if isinstance(item, AccountingEntry):
        return AccountingEntry(
            id=item.id,
            sequence=item.sequence,
            kind=item.kind,
            amount=item.amount,
            price=item.price,
            fees=item.fees,
            quantity=item.quantity,
            stock_code=item.stock_code,
            reverses_entry_id=item.reverses_entry_id,
            occurred_at=ensure_utc(item.occurred_at),
        )
    if isinstance(item, dict):
        return AccountingEntry(
            id=item["id"],
            sequence=item["sequence"],
            kind=str(item["kind"]),
            amount=item.get("amount"),
            price=item.get("price"),
            fees=item.get("fees") or Decimal(0),
            quantity=item.get("quantity"),
            stock_code=item.get("stock_code"),
            reverses_entry_id=item.get("reverses_entry_id"),
            occurred_at=ensure_utc(item.get("occurred_at")),
        )
    return AccountingEntry(
        id=item.id,
        sequence=item.sequence,
        kind=str(item.kind),
        amount=getattr(item, "amount", None),
        price=getattr(item, "price", None),
        fees=getattr(item, "fees", Decimal(0)) or Decimal(0),
        quantity=getattr(item, "quantity", None),
        stock_code=getattr(item, "stock_code", None),
        reverses_entry_id=getattr(item, "reverses_entry_id", None),
        occurred_at=ensure_utc(getattr(item, "occurred_at", None)),
    )


def _apply_entry(
    entry: AccountingEntry,
    cash: Decimal,
    positions: dict[str, PositionState],
    seen_symbols: set[str],
) -> tuple[Decimal, Decimal]:
    """将单条有效分录作用于现金与持仓状态，返回更新后的现金和已实现盈亏增量。"""
    realized_delta = Decimal(0)

    if entry.kind in ("DEPOSIT", "WITHDRAW"):
        amt = quantize_8(entry.amount or Decimal(0))
        if amt <= 0:
            raise LedgerReplayError("资金金额必须大于 0")
        if entry.kind == "DEPOSIT":
            return quantize_8(cash + amt), realized_delta
        if cash < amt:
            raise LedgerReplayError(f"现金不足，提现失败 (需要 {amt}, 可用 {cash})")
        return quantize_8(cash - amt), realized_delta

    if entry.kind == "OPENING_POSITION":
        symbol = entry.stock_code
        if not symbol:
            raise LedgerReplayError("期初持仓必须提供股票代码")
        if symbol in seen_symbols:
            raise LedgerReplayError(f"期初持仓必须是标的 {symbol} 的首笔财务记录")
        seen_symbols.add(symbol)
        qty = entry.quantity or 0
        if qty <= 0:
            raise LedgerReplayError("期初持仓数量必须大于 0")
        px = quantize_8(entry.price or Decimal(0))
        if px < 0:
            raise LedgerReplayError("期初成本价格须大于或等于零")
        positions[symbol] = PositionState(
            stock_code=symbol,
            quantity=qty,
            remaining_total_cost=quantize_8(Decimal(qty) * px),
        )
        return cash, realized_delta

    if entry.kind in ("BUY", "SELL"):
        symbol = entry.stock_code
        if not symbol:
            raise LedgerReplayError("交易记录必须提供股票代码")
        seen_symbols.add(symbol)
        qty = entry.quantity or 0
        px = quantize_8(entry.price or Decimal(0))
        fees = quantize_8(entry.fees or Decimal(0))
        if qty <= 0 or px <= 0 or fees < 0:
            raise LedgerReplayError("成交数量、价格须大于零，费用须非负")

        if entry.kind == "BUY":
            total_cost = quantize_8(Decimal(qty) * px + fees)
            if cash < total_cost:
                raise LedgerReplayError(
                    f"现金不足，无法买入 {symbol} (需要 {total_cost}, 可用 {cash})"
                )
            cash = quantize_8(cash - total_cost)
            pos = positions.setdefault(
                symbol,
                PositionState(stock_code=symbol, quantity=0, remaining_total_cost=Decimal(0)),
            )
            pos.quantity += qty
            pos.remaining_total_cost = quantize_8(pos.remaining_total_cost + total_cost)
            return cash, realized_delta

        net_proceeds = quantize_8(quantize_8(Decimal(qty) * px) - fees)
        pos = positions.get(symbol)
        if pos is None or pos.quantity < qty:
            curr_qty = pos.quantity if pos else 0
            raise LedgerReplayError(
                f"持仓不足，无法卖出 {symbol} (尝试卖出 {qty}, 可用 {curr_qty})"
            )
        if cash + net_proceeds < 0:
            raise LedgerReplayError(f"卖出手续费过高导致现金不足 (净额 {net_proceeds}, 可用 {cash})")
        cash = quantize_8(cash + net_proceeds)

        if pos.quantity == qty:
            allocated_cost = pos.remaining_total_cost
            pos.quantity = 0
            pos.remaining_total_cost = Decimal(0)
        else:
            allocated_cost = quantize_8(
                pos.remaining_total_cost * Decimal(qty) / Decimal(pos.quantity)
            )
            pos.quantity -= qty
            pos.remaining_total_cost = quantize_8(pos.remaining_total_cost - allocated_cost)
        return cash, quantize_8(net_proceeds - allocated_cost)

    raise LedgerReplayError(f"未知的核算事件类型: {entry.kind}")


def replay_ledger(
    entries: Sequence[object],
    as_of: datetime | None = None,
) -> ReplayResult:
    """按严格业务发生时序回放账户分录历史。"""
    parsed_entries = [to_accounting_entry(e) for e in entries]
    entries_by_id = {e.id: e for e in parsed_entries}
    reversed_target_ids: set[uuid.UUID] = set()

    for e in parsed_entries:
        if e.kind == "REVERSAL":
            if e.reverses_entry_id is None:
                raise LedgerReplayError("REVERSAL 分录未指定冲正目标")
            if e.reverses_entry_id in reversed_target_ids:
                raise LedgerReplayError(f"分录 {e.reverses_entry_id} 已冲正")
            target = entries_by_id.get(e.reverses_entry_id)
            if target is None:
                raise LedgerReplayError("冲正目标不存在")
            if target.kind == "REVERSAL":
                raise LedgerReplayError("冲正目标须为原始分录")
            reversed_target_ids.add(e.reverses_entry_id)

    active_entries = [
        e for e in parsed_entries if e.kind != "REVERSAL" and e.id not in reversed_target_ids
    ]
    cutoff = ensure_utc(as_of)
    if cutoff is not None:
        active_entries = [
            e for e in active_entries if e.occurred_at is None or e.occurred_at <= cutoff
        ]

    active_entries.sort(key=lambda item: (item.occurred_at or _EPOCH_FALLBACK, item.sequence))

    cash = Decimal(0)
    positions: dict[str, PositionState] = {}
    seen_symbols: set[str] = set()
    total_realized_pnl = Decimal(0)

    for entry in active_entries:
        cash, realized_delta = _apply_entry(entry, cash, positions, seen_symbols)
        total_realized_pnl = quantize_8(total_realized_pnl + realized_delta)

    return ReplayResult(
        cash=cash,
        positions={k: v for k, v in positions.items() if v.quantity > 0},
        total_realized_pnl=total_realized_pnl,
    )
