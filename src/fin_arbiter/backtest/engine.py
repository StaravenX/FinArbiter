"""离线事件驱动回测与账本回放引擎。"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta
from decimal import ROUND_CEILING, ROUND_FLOOR, ROUND_HALF_UP, Decimal, localcontext
from typing import Any

from fin_arbiter.backtest.data import SHANGHAI, IndexedDataBundle, aware, next_day_start
from fin_arbiter.backtest.metrics import PerformanceCalculator, quantize_8
from fin_arbiter.backtest.schema import (
    BacktestMode,
    BacktestResultPayload,
    CorporateAction,
    DailyPositionSnapshot,
    DiagnosticViolation,
    OrderSide,
    OrderStatus,
    SimulatedOrder,
    StockTradingRule,
    TradingCalendarDay,
)


@dataclass
class PositionLot:
    """单笔持仓买入或除权上市批次。"""

    quantity: int
    acquired: date | None
    available_from: date | None = None


@dataclass
class HoldingState:
    """单只股票的实时持仓、待上市股份与批次队列。"""

    stock_code: str
    quantity: int = 0
    pending_quantity: int = 0
    total_cost: Decimal = Decimal(0)
    lots: list[PositionLot] = field(default_factory=list)

    @property
    def average_cost(self) -> Decimal:
        qty = self.quantity + self.pending_quantity
        return quantize_8(self.total_cost / qty) if qty else Decimal(0)

    def add_position(
        self,
        quantity: int,
        cost_basis: Decimal,
        buy_date: date | None,
        available_from: date | None = None,
    ) -> None:
        self.quantity += quantity
        self.total_cost = quantize_8(self.total_cost + cost_basis)
        self.lots.append(PositionLot(quantity, buy_date, available_from))

    def get_sellable_quantity(
        self, current_date: date, t_plus: int, data: IndexedDataBundle
    ) -> int:
        return sum(
            lot.quantity
            for lot in self.lots
            if (lot.available_from is None or lot.available_from <= current_date)
            and data.sellable(lot.acquired, current_date, t_plus)
        )

    def remove_position(
        self,
        quantity: int,
        eligible: Callable[[PositionLot], bool] | None = None,
    ) -> Decimal:
        if not 0 < quantity <= self.quantity:
            raise ValueError("卖出数量超过实际持仓")
        total = self.quantity + self.pending_quantity
        allocated = (
            self.total_cost
            if quantity == total
            else quantize_8(self.total_cost * quantity / total)
        )
        remaining = quantity
        for lot in self.lots:
            if eligible and not eligible(lot):
                continue
            removed = min(remaining, lot.quantity)
            lot.quantity -= removed
            remaining -= removed
            if not remaining:
                break
        if remaining:
            raise ValueError("卖出数量超过可卖批次")
        self.lots = [lot for lot in self.lots if lot.quantity]
        self.quantity -= quantity
        self.total_cost = quantize_8(self.total_cost - allocated)
        return allocated


class SimulationEngine:
    """时间有序的撮合、企业行动、流水回放与不变量检查引擎。"""

    def __init__(
        self,
        indexed_data: IndexedDataBundle,
        initial_cash: Decimal,
        initial_positions: list[dict[str, Any]],
        start_date: date,
        end_date: date,
    ) -> None:
        self.data = indexed_data
        self.cash = quantize_8(initial_cash)
        self.holdings: dict[str, HoldingState] = {}
        self.start_date = start_date
        self.end_date = end_date
        for pos in initial_positions:
            h = self.holdings.setdefault(pos["stock_code"], HoldingState(pos["stock_code"]))
            h.add_position(
                pos["quantity"],
                Decimal(str(pos["cost_price"])) * pos["quantity"],
                None,
            )
        self.realized_pnl = Decimal(0)
        self.total_fees = Decimal(0)
        self.dividend_income = Decimal(0)
        self.receivable_cash = Decimal(0)
        self.rights: dict[str, dict[str, Any]] = {}
        self.orders: list[SimulatedOrder] = []
        self.diagnostics: list[DiagnosticViolation] = []
        self.calculator = PerformanceCalculator()
        self.matched_entries: dict[str, dict[str, Any]] = {}
        self.matched_amounts: dict[str, Decimal] = {}

    def diagnostic(
        self,
        at: datetime,
        code: str | None,
        kind: str,
        message: str,
        entry_id: uuid.UUID | None = None,
    ) -> None:
        self.diagnostics.append(
            DiagnosticViolation(
                occurred_at=at,
                stock_code=code or "",
                violation_type=kind,
                message=message,
                entry_id=entry_id,
            )
        )

    def invariant(self) -> None:
        if self.cash < 0 or self.receivable_cash < 0:
            raise ValueError("资金守恒校验失败：负现金或负应收权益")
        for h in self.holdings.values():
            if min(h.quantity, h.pending_quantity, h.total_cost) < 0:
                raise ValueError("持仓守恒校验失败")
            if sum(lot.quantity for lot in h.lots) != h.quantity:
                raise ValueError("持仓批次数量不守恒")

    def mark(self, at: datetime, flow: bool = False) -> tuple[Decimal | None, dict[str, Decimal]]:
        """计算给定时刻的账户总权益与各持仓市值。"""
        equity = self.cash + self.receivable_cash
        market: dict[str, Decimal] = {}
        day = self.data.all_calendar_days.get(at.astimezone(SHANGHAI).date())
        for code, h in self.holdings.items():
            if not h.quantity + h.pending_quantity:
                continue
            if flow and day and day.is_trading_day and day.open_time < at < day.close_time:
                return None, {}
            px, _, _ = self.data.close_at(code, at)
            if flow and day and day.is_trading_day and at == day.open_time:
                bar = self.data.get_bar(code, day.trade_date)
                if bar and bar.open_available_at and bar.open_available_at <= at:
                    px = bar.open_price
            if px is None:
                return None, {}
            market[code] = quantize_8(px * (h.quantity + h.pending_quantity))
            equity += market[code]
        return quantize_8(equity), market

    def calculate_trade_fees(self, side: OrderSide, price: Decimal, quantity: int) -> Decimal:
        cfg = self.data.fee_schedule
        gross = price * quantity
        cents = lambda v: v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        commission = cents(max(cents(gross * cfg.commission_rate), cfg.min_commission))
        transfer = cents(gross * cfg.transfer_fee_rate)
        tax = cents(gross * cfg.stamp_tax_rate) if side == OrderSide.SELL else Decimal(0)
        return quantize_8(commission + transfer + tax)

    def apply_slippage_and_tick(
        self, side: OrderSide, base_price: Decimal, rule: StockTradingRule
    ) -> Decimal:
        cfg = self.data.fee_schedule
        buy = side == OrderSide.BUY
        bps = cfg.buy_slippage_bps if buy else cfg.sell_slippage_bps
        ticks = cfg.buy_slippage_ticks if buy else cfg.sell_slippage_ticks
        sign = 1 if buy else -1
        adjusted = base_price * (1 + sign * bps / 10000) + sign * ticks * rule.price_tick
        rounding = ROUND_CEILING if buy else ROUND_FLOOR
        return quantize_8(
            (adjusted / rule.price_tick).to_integral_value(rounding=rounding) * rule.price_tick
        )

    def _finalize_order_execution(
        self,
        trade_date: date,
        at: datetime,
        item: dict[str, Any],
        bar: Any,
        rule: StockTradingRule,
        base_price: Decimal,
        trigger_type: str,
        base: dict[str, Any],
    ) -> SimulatedOrder:
        side = item["side"]
        px = self.apply_slippage_and_tick(side, base_price, rule)
        if px <= 0 or (
            bar.has_price_limit
            and bar.limit_down_price is not None
            and bar.limit_up_price is not None
            and not bar.limit_down_price <= px <= bar.limit_up_price
        ):
            return SimulatedOrder(**base, rejection_reason="SLIPPAGE_OUT_OF_BOUNDS")

        outcome = (
            self._match_buy(item["stock_code"], trade_date, px, item.get("target_amount", Decimal(0)), rule, base)
            if side == OrderSide.BUY
            else self._match_sell(item["stock_code"], trade_date, px, item, rule, base)
        )
        if isinstance(outcome, str):
            return SimulatedOrder(**base, rejection_reason=outcome)

        qty, fee, scaling = outcome
        self.total_fees = quantize_8(self.total_fees + fee)
        self.invariant()
        base.update(
            status=OrderStatus.FILLED,
            executed_quantity=qty,
            executed_price=px,
            executed_fees=fee,
            executed_at=at,
            trigger_type=trigger_type,
            scaling_reason=scaling,
        )
        return SimulatedOrder(**base)

    def match_orders_at_open(
        self, trade_date: date, pending_orders: list[dict[str, Any]]
    ) -> tuple[list[SimulatedOrder], list[dict[str, Any]]]:
        """Stage 1 (09:30): 先卖后买撮合开盘可确定单，其余条件单延后至盘中 OHL 阶段结算。"""
        pending_orders.sort(
            key=lambda o: (
                o["side"] != OrderSide.SELL,
                o["stock_code"],
                o["signal_time"],
                str(o["decision_id"]),
            )
        )
        completed: list[SimulatedOrder] = []
        deferred: list[dict[str, Any]] = []
        day = self.data.all_calendar_days[trade_date]
        at = day.open_time
        assert at is not None

        for item in pending_orders:
            code, side = item["stock_code"], item["side"]
            base: dict[str, Any] = {
                "order_id": uuid.uuid5(uuid.UUID(str(item["decision_id"])), trade_date.isoformat()),
                "decision_id": item["decision_id"],
                "stock_code": code,
                "side": side,
                "order_date": trade_date,
                "target_quantity": 0,
                "target_amount": item.get("target_amount", Decimal(0)),
                "target_position_ratio": item.get("target_position_ratio"),
                "signal_time": item["signal_time"],
                "status": OrderStatus.REJECTED,
                "executed_quantity": 0,
            }

            if item.get("reject"):
                completed.append(SimulatedOrder(**base, rejection_reason=item["reject"]))
                continue
            if at <= item["signal_time"]:
                completed.append(SimulatedOrder(**base, rejection_reason="SIGNAL_NOT_AVAILABLE"))
                continue

            bar = self.data.get_bar(code, trade_date)
            rule = self.data.find_effective_rule(code, trade_date, at)
            if not rule:
                completed.append(SimulatedOrder(**base, rejection_reason="RULE_NOT_FOUND"))
                continue
            if bar is None or bar.status_available_at > at:
                completed.append(SimulatedOrder(**base, rejection_reason="MARKET_DATA_MISSING"))
                continue
            if bar.is_suspended:
                completed.append(SimulatedOrder(**base, rejection_reason="SUSPENDED"))
                continue
            if bar.open_price is None or bar.open_available_at is None or bar.open_available_at > at:
                completed.append(SimulatedOrder(**base, rejection_reason="MARKET_DATA_MISSING"))
                continue

            if item.get("liquidate"):
                if (
                    bar.has_price_limit
                    and bar.limit_down_price is not None
                    and bar.open_price <= bar.limit_down_price
                ):
                    completed.append(SimulatedOrder(**base, rejection_reason="LIMIT_DOWN_RESTRICTED"))
                    continue
                completed.append(
                    self._finalize_order_execution(
                        trade_date, at, item, bar, rule, bar.open_price, "MARKET_LIQUIDATE", base
                    )
                )
                continue

            c, d, stop = item.get("min_price"), item.get("max_price"), item.get("stop_loss_price")
            if side == OrderSide.BUY:
                if stop is not None and bar.open_price <= stop:
                    completed.append(SimulatedOrder(**base, rejection_reason="BELOW_STOP_LOSS"))
                    continue
                open_hits = (
                    (d is None or bar.open_price <= d)
                    if stop is not None
                    else ((c is None or bar.open_price >= c) and (d is None or bar.open_price <= d))
                )
                if open_hits:
                    if (
                        bar.has_price_limit
                        and bar.limit_up_price is not None
                        and bar.open_price >= bar.limit_up_price
                    ):
                        completed.append(SimulatedOrder(**base, rejection_reason="LIMIT_UP_RESTRICTED"))
                        continue
                    trig = "OPEN_DISCOUNT" if (c is not None and bar.open_price < c) else "OPEN_IN_BAND"
                    completed.append(
                        self._finalize_order_execution(
                            trade_date, at, item, bar, rule, bar.open_price, trig, base
                        )
                    )
                    continue

                if d is not None and bar.open_price > d:
                    deferred.append(
                        {
                            **item,
                            "target_px": d,
                            "trigger_type": "INTRADAY_HIGH_BOUND",
                            "band_kind": "LOW_LE",
                            "base": base,
                        }
                    )
                elif stop is None and c is not None and bar.open_price < c:
                    deferred.append(
                        {
                            **item,
                            "target_px": c,
                            "trigger_type": "INTRADAY_LOW_BOUND",
                            "band_kind": "HIGH_GE",
                            "base": base,
                        }
                    )
                else:
                    completed.append(SimulatedOrder(**base, rejection_reason="PRICE_OUT_OF_RANGE"))
                continue

            # 减仓卖单：开盘达到或超过下沿即直接成交，低于下沿时等待盘中反抽触及下沿。
            if c is None or bar.open_price >= c:
                if (
                    bar.has_price_limit
                    and bar.limit_down_price is not None
                    and bar.open_price <= bar.limit_down_price
                ):
                    completed.append(SimulatedOrder(**base, rejection_reason="LIMIT_DOWN_RESTRICTED"))
                    continue
                completed.append(
                    self._finalize_order_execution(
                        trade_date, at, item, bar, rule, bar.open_price, "OPEN_IN_BAND", base
                    )
                )
            else:
                deferred.append(
                    {
                        **item,
                        "target_px": c,
                        "trigger_type": "INTRADAY_LOW_BOUND",
                        "band_kind": "HIGH_GE",
                        "base": base,
                    }
                )

        return completed, deferred

    def match_orders_at_close(
        self, trade_date: date, deferred_orders: list[dict[str, Any]]
    ) -> list[SimulatedOrder]:
        """Stage 2 (close_time): 盘中 OHL 条件单按先买后卖结算，避免买单透支同日盘中卖出资金。"""
        deferred_orders.sort(
            key=lambda o: (
                o["side"] != OrderSide.BUY,
                o["stock_code"],
                o["signal_time"],
                str(o["decision_id"]),
            )
        )
        day = self.data.all_calendar_days[trade_date]
        at = day.close_time
        assert at is not None
        results: list[SimulatedOrder] = []

        for item in deferred_orders:
            code, side, base = item["stock_code"], item["side"], item["base"]
            target_px: Decimal = item["target_px"]

            bar = self.data.get_bar(code, trade_date)
            rule = self.data.find_effective_rule(code, trade_date, day.open_time)
            if (
                not rule
                or bar is None
                or bar.high_price is None
                or bar.low_price is None
                or bar.close_available_at is None
                or bar.close_available_at > at
            ):
                results.append(
                    SimulatedOrder(
                        **base,
                        rejection_reason="MARKET_DATA_MISSING" if rule else "RULE_NOT_FOUND",
                    )
                )
                continue

            if (
                side == OrderSide.BUY
                and bar.has_price_limit
                and bar.limit_up_price is not None
                and bar.low_price >= bar.limit_up_price
            ):
                results.append(SimulatedOrder(**base, rejection_reason="LIMIT_UP_RESTRICTED"))
                continue
            if (
                side == OrderSide.SELL
                and bar.has_price_limit
                and bar.limit_down_price is not None
                and bar.high_price <= bar.limit_down_price
            ):
                results.append(SimulatedOrder(**base, rejection_reason="LIMIT_DOWN_RESTRICTED"))
                continue

            triggered = (
                bar.low_price <= target_px
                if item["band_kind"] == "LOW_LE"
                else bar.high_price >= target_px
            )
            if not triggered:
                results.append(SimulatedOrder(**base, rejection_reason="PRICE_OUT_OF_RANGE"))
                continue

            if (
                side == OrderSide.BUY
                and bar.has_price_limit
                and bar.limit_up_price is not None
                and target_px >= bar.limit_up_price
            ):
                results.append(SimulatedOrder(**base, rejection_reason="LIMIT_UP_RESTRICTED"))
                continue
            if (
                side == OrderSide.SELL
                and bar.has_price_limit
                and bar.limit_down_price is not None
                and target_px <= bar.limit_down_price
            ):
                results.append(SimulatedOrder(**base, rejection_reason="LIMIT_DOWN_RESTRICTED"))
                continue

            results.append(
                self._finalize_order_execution(
                    trade_date, at, item, bar, rule, target_px, item["trigger_type"], base
                )
            )

        return results

    def _match_buy(
        self,
        code: str,
        trade_date: date,
        px: Decimal,
        amount: Decimal,
        rule: StockTradingRule,
        base: dict[str, Any],
    ) -> tuple[int, Decimal, str | None] | str:
        raw = int(amount / px)
        base["target_quantity"] = raw
        step, minimum = rule.step_size, rule.min_buy_quantity
        qty = minimum + ((raw - minimum) // step) * step if raw >= minimum else 0
        low, high, best = 0, max(0, (qty - minimum) // step), 0
        while qty and low <= high:
            mid = (low + high) // 2
            candidate = minimum + mid * step
            required = quantize_8(
                px * candidate + self.calculate_trade_fees(OrderSide.BUY, px, candidate)
            )
            if required <= min(self.cash, amount):
                best, low = candidate, mid + 1
            else:
                high = mid - 1
        if not best:
            return "INSUFFICIENT_FUNDS"
        fee = self.calculate_trade_fees(OrderSide.BUY, px, best)
        cost = quantize_8(px * best + fee)
        self.cash = quantize_8(self.cash - cost)
        self.holdings.setdefault(code, HoldingState(code)).add_position(best, cost, trade_date)
        scaling = "现金、费用或数量步长约束，按合法数量缩单" if best < raw else None
        return best, fee, scaling

    def _match_sell(
        self,
        code: str,
        trade_date: date,
        px: Decimal,
        item: dict[str, Any],
        rule: StockTradingRule,
        base: dict[str, Any],
    ) -> tuple[int, Decimal, str | None] | str:
        h = self.holdings.get(code)
        if h is None or not h.quantity:
            return "INSUFFICIENT_POSITION"
        sellable = h.get_sellable_quantity(trade_date, rule.t_plus, self.data)
        amount = item.get("target_amount", Decimal(0))
        target = h.quantity if item.get("liquidate") else min(h.quantity, int(amount / px))
        base["target_quantity"] = target
        qty = min(target, sellable)
        if not qty:
            return "T_PLUS_RESTRICTED" if target else "NO_ADJUSTMENT"
        if not (qty == h.quantity and rule.allow_odd_lot_sell):
            qty = qty // rule.sell_step_size * rule.sell_step_size
        if not qty:
            return "LOT_SIZE_RESTRICTED"
        fee = self.calculate_trade_fees(OrderSide.SELL, px, qty)
        proceeds = quantize_8(px * qty - fee)
        if self.cash + proceeds < 0:
            return "INSUFFICIENT_FUNDS"
        cost = h.remove_position(
            qty,
            lambda lot: (
                (lot.available_from is None or lot.available_from <= trade_date)
                and self.data.sellable(lot.acquired, trade_date, rule.t_plus)
            ),
        )
        self.cash = quantize_8(self.cash + proceeds)
        self.realized_pnl = quantize_8(self.realized_pnl + proceeds - cost)
        scaling = "T+N可卖数量或卖出步长限制，部分成交" if qty < target else None
        return qty, fee, scaling

    def corporate(self, action: CorporateAction, phase: str, at: datetime) -> None:
        """按发生时点执行分红、送转等企业行动阶段处理。"""
        if action.announcement_at > at:
            self.calculator.gap(f"{action.action_id}: 企业行动尚未公布")
            return
        if action.action_type.value in {"UNSUPPORTED_RIGHTS_ISSUE", "OTHER_UNSUPPORTED"}:
            holding = self.holdings.get(action.stock_code)
            if phase == "record" and holding and holding.quantity + holding.pending_quantity:
                self.calculator.gap(f"{action.action_id}: UNSUPPORTED_CORPORATE_ACTION")
                self.diagnostic(
                    at,
                    action.stock_code,
                    "UNSUPPORTED_CORPORATE_ACTION",
                    "配股或未知权利无法用本撮合规则核算",
                )
            return
        if phase == "record":
            h = self.holdings.get(action.stock_code)
            quantity = h.quantity if h else 0
            if h and h.pending_quantity:
                self.calculator.gap(f"{action.action_id}: 待上市股份登记权利未明确")
            extra = Decimal(quantity) * action.stock_split_ratio
            if extra != extra.to_integral_value():
                self.calculator.gap(f"{action.action_id}: 零碎送转股缺少处理口径")
                extra = Decimal(0)
            cash = quantize_8(Decimal(quantity) * action.cash_dividend_per_share)
            self.rights[action.action_id] = {"quantity": quantity, "extra": int(extra), "cash": cash}
            if action.matched_ledger_entry_id:
                entry = self.matched_entries.get(str(action.matched_ledger_entry_id))
                if (
                    entry is None
                    or entry["kind"] != "DEPOSIT"
                    or entry["amount"] != cash
                    or entry["occurred_at"].astimezone(SHANGHAI).date() != action.payable_date
                ):
                    raise ValueError("分红匹配必须指向当前已知账本中的同额派息日 DEPOSIT")
                self.matched_amounts[str(action.matched_ledger_entry_id)] = cash
        elif phase == "ex":
            right = self.rights.get(action.action_id)
            if right is None:
                self.calculator.gap(f"{action.action_id}: 登记日持仓缺失")
                return
            self.receivable_cash = quantize_8(self.receivable_cash + right["cash"])
            self.dividend_income = quantize_8(self.dividend_income + right["cash"])
            h = self.holdings.setdefault(action.stock_code, HoldingState(action.stock_code))
            h.pending_quantity += right["extra"]
        elif phase == "pay" and action.action_id in self.rights and not action.matched_ledger_entry_id:
            cash = self.rights[action.action_id]["cash"]
            self.receivable_cash = quantize_8(self.receivable_cash - cash)
            self.cash = quantize_8(self.cash + cash)
        elif phase == "list" and action.action_id in self.rights:
            qty = self.rights[action.action_id]["extra"]
            h = self.holdings.setdefault(action.stock_code, HoldingState(action.stock_code))
            h.pending_quantity -= qty
            h.add_position(qty, Decimal(0), None, action.listing_date)
        self.invariant()

    def snapshots(self, day: TradingCalendarDay) -> list[DailyPositionSnapshot]:
        result: list[DailyPositionSnapshot] = []
        at = next_day_start(day.trade_date) - timedelta(microseconds=1)
        rule_day = next(
            (d for d in reversed(self.data.trading_days) if d.trade_date <= day.trade_date),
            None,
        )
        for code, h in sorted(self.holdings.items()):
            if not h.quantity + h.pending_quantity:
                continue
            px, stale, stale_date = self.data.close_at(code, at)
            rule = self.data.find_effective_rule(code, rule_day.trade_date, at) if rule_day else None
            available = h.get_sellable_quantity(day.trade_date, rule.t_plus, self.data) if rule else 0
            result.append(
                DailyPositionSnapshot(
                    stock_code=code,
                    quantity=h.quantity,
                    pending_quantity=h.pending_quantity,
                    sellable_quantity=available,
                    average_cost=h.average_cost,
                    total_cost=h.total_cost,
                    close_price=px,
                    is_stale=stale,
                    stale_date=stale_date if stale else None,
                )
            )
        return result


def _active_entries(raw_entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """过滤已被 REVERSAL 冲正的记录，按业务发生时序排序。"""
    entries: list[dict[str, Any]] = []
    for raw in raw_entries:
        e = dict(raw)
        for key in ("id", "reverses_entry_id"):
            if e.get(key) is not None:
                e[key] = uuid.UUID(str(e[key]))
        e["occurred_at"] = aware(e["occurred_at"])
        for key in ("amount", "price", "fees"):
            if e.get(key) is not None:
                e[key] = Decimal(str(e[key]))
        entries.append(e)

    ids = {e["id"]: e for e in entries}
    reversed_ids: set[uuid.UUID] = set()
    for e in entries:
        if e["kind"] == "REVERSAL":
            target = e.get("reverses_entry_id")
            if target not in ids or ids[target]["kind"] == "REVERSAL" or target in reversed_ids:
                raise ValueError("非法冲正关系")
            reversed_ids.add(target)

    return sorted(
        [e for e in entries if e["kind"] != "REVERSAL" and e["id"] not in reversed_ids],
        key=lambda e: (e["occurred_at"], e["sequence"]),
    )


def _apply_ledger_entry(
    engine: SimulationEngine, e: dict[str, Any], report_started: bool
) -> Decimal:
    kind, code = e["kind"], e.get("stock_code")
    at = e["occurred_at"]
    day = at.astimezone(SHANGHAI).date()
    amount = e.get("amount") or Decimal(0)
    qty = e.get("quantity") or 0
    px = e.get("price") or Decimal(0)
    fee = e.get("fees") or Decimal(0)
    external = Decimal(0)

    if kind in {"DEPOSIT", "WITHDRAW"}:
        delta = amount if kind == "DEPOSIT" else -amount
        matched = engine.matched_amounts.get(str(e["id"]))
        if matched is not None:
            engine.receivable_cash = quantize_8(engine.receivable_cash - matched)
        else:
            external = delta
            if report_started:
                engine.calculator.flow(delta, engine.mark(at, flow=True)[0])
        engine.cash = quantize_8(engine.cash + delta)
    elif kind == "OPENING_POSITION":
        value, _, _ = engine.data.close_at(code, at)
        if report_started:
            before = engine.mark(at, flow=True)[0]
            if value is None:
                engine.calculator.gap("期初持仓缺少入账时点市价，外部资金流待计算")
            else:
                external = quantize_8(value * qty)
                engine.calculator.flow(external, before)
        engine.holdings.setdefault(code, HoldingState(code)).add_position(qty, px * qty, None)
    elif kind in {"BUY", "SELL"}:
        if px <= 0 or qty <= 0 or fee < 0:
            raise ValueError("实际成交包含非法数量、价格或费用")
        h = engine.holdings.setdefault(code, HoldingState(code))
        cal = engine.data.all_calendar_days.get(day)
        rule = engine.data.find_effective_rule(code, day, at)
        if not cal or not cal.is_trading_day or not (cal.open_time <= at <= cal.close_time):
            engine.diagnostic(at, code, "NON_TRADING_TIME", "保留实际成交，但不在声明交易时段", e["id"])
        if rule is None:
            engine.diagnostic(at, code, "RULE_NOT_FOUND", "缺少当时已公布且生效的规则", e["id"])
        bar = engine.data.get_bar(code, day)
        if bar and bar.status_available_at <= at and bar.is_suspended:
            engine.diagnostic(at, code, "SUSPENSION_TRADE_VIOLATION", "保留停牌日实际成交", e["id"])
        if kind == "BUY":
            if rule and (qty < rule.min_buy_quantity or (qty - rule.min_buy_quantity) % rule.step_size):
                engine.diagnostic(at, code, "STEP_SIZE_VIOLATION", "买入数量违反规则", e["id"])
            cost = quantize_8(px * qty + fee)
            engine.cash = quantize_8(engine.cash - cost)
            h.add_position(qty, cost, day)
        else:
            if rule and qty > h.get_sellable_quantity(day, rule.t_plus, engine.data):
                engine.diagnostic(at, code, "T_PLUS_VIOLATION", "实际卖出超过时点可卖数量", e["id"])
            net = quantize_8(px * qty - fee)
            allocated = h.remove_position(qty)
            engine.cash = quantize_8(engine.cash + net)
            engine.realized_pnl = quantize_8(engine.realized_pnl + net - allocated)
        engine.total_fees = quantize_8(engine.total_fees + fee)
    else:
        raise ValueError("不支持的账本事件")

    engine.invariant()
    return external


def _build_signal_order(
    engine: SimulationEngine, decision: dict[str, Any]
) -> tuple[TradingCalendarDay | None, dict[str, Any]] | None:
    at = aware(decision["signal_available_at"])
    target_day = engine.data.get_next_trading_day(at.astimezone(SHANGHAI).date())
    rating = str(decision.get("rating", "")).upper()
    if rating in {"HOLD", "WATCH"}:
        return None

    side = OrderSide.BUY if rating in {"BUY", "STRONG_BUY"} else OrderSide.SELL
    order: dict[str, Any] = {
        "decision_id": uuid.UUID(str(decision["id"])),
        "stock_code": decision["stock_code"],
        "side": side,
        "signal_time": at,
        "target_amount": Decimal(0),
        "reject": None,
    }
    report = decision.get("report_payload") or {}
    suggestion = report.get("decision") or {}
    pct = suggestion.get("recommended_position_pct")
    if rating not in {"BUY", "STRONG_BUY", "REDUCE", "HIGH_RISK_AVOID"} or pct is None:
        order["reject"] = "INVALID_ARCHIVED_DECISION"
    else:
        ratio = Decimal(str(pct)) / 100
        if not ratio.is_finite() or not 0 <= ratio <= 1:
            order["reject"] = "INVALID_ARCHIVED_DECISION"
        else:
            order["target_position_ratio"] = ratio
            equity, markets = engine.mark(at)
            if equity is None:
                order["reject"] = "INITIAL_VALUATION_UNAVAILABLE"
            else:
                current = markets.get(order["stock_code"], Decimal(0))
                target = equity * ratio
                delta = target - current if side == OrderSide.BUY else current - target
                order["target_amount"] = quantize_8(max(Decimal(0), delta))
                if delta <= 0 and rating != "HIGH_RISK_AVOID":
                    order["reject"] = "NO_ADJUSTMENT"
            order["liquidate"] = rating == "HIGH_RISK_AVOID"
            prefix = "entry" if side == OrderSide.BUY else "exit"
            try:
                for name, key in (("min_price", f"{prefix}_price_low"), ("max_price", f"{prefix}_price_high")):
                    value = suggestion.get(key)
                    order[name] = None if value is None else Decimal(str(value))
                    if order[name] is not None and (not order[name].is_finite() or order[name] <= 0):
                        raise ValueError("非法建议价格")
                stop_val = suggestion.get("stop_loss_price") if side == OrderSide.BUY else None
                order["stop_loss_price"] = None if stop_val is None else Decimal(str(stop_val))
                if order["stop_loss_price"] is not None and (
                    not order["stop_loss_price"].is_finite() or order["stop_loss_price"] <= 0
                ):
                    raise ValueError("非法止损价格")
                if side == OrderSide.BUY and (order["min_price"] is None or order["max_price"] is None):
                    raise ValueError("买入缺少建议价格区间")
                if (
                    order["min_price"] is not None
                    and order["max_price"] is not None
                    and order["min_price"] > order["max_price"]
                ):
                    raise ValueError("区间倒置")
                if (
                    side == OrderSide.BUY
                    and order["stop_loss_price"] is not None
                    and order["min_price"] is not None
                    and order["stop_loss_price"] >= order["min_price"]
                ):
                    raise ValueError("止损价须低于建仓下沿")
            except (ValueError, ArithmeticError):
                order["reject"] = "INVALID_ARCHIVED_DECISION"

    if (report.get("execution_check") or {}).get("status") == "BLOCKED":
        order["reject"] = "SOURCE_EXECUTION_BLOCKED"
    return target_day, order


def _enqueue_signal(
    engine: SimulationEngine,
    decision: dict[str, Any],
    at: datetime,
    local_day: date,
    start: date,
    end: date,
    pending: dict[date, list[dict[str, Any]]],
) -> None:
    signal = _build_signal_order(engine, decision)
    if signal is None:
        return
    day, order = signal
    if day is None or not start <= day.trade_date <= end:
        engine.orders.append(
            SimulatedOrder(
                order_id=uuid.uuid5(uuid.UUID(str(decision["id"])), "EXPIRED"),
                decision_id=decision["id"],
                stock_code=order["stock_code"],
                side=order["side"],
                order_date=day.trade_date if day else local_day,
                target_quantity=0,
                target_amount=order["target_amount"],
                signal_time=at,
                status=OrderStatus.EXPIRED,
                executed_quantity=0,
                rejection_reason="EXPIRED",
            )
        )
        return

    bucket = pending.setdefault(day.trade_date, [])
    # 同一标的同一开盘只保留最新可用信号，防止重复叠加仓位。
    for old in list(bucket):
        if old["stock_code"] == order["stock_code"]:
            bucket.remove(old)
            engine.orders.append(
                SimulatedOrder(
                    order_id=uuid.uuid5(uuid.UUID(str(old["decision_id"])), "SUPERSEDED"),
                    decision_id=old["decision_id"],
                    stock_code=old["stock_code"],
                    side=old["side"],
                    order_date=day.trade_date,
                    target_quantity=0,
                    target_amount=old["target_amount"],
                    signal_time=old["signal_time"],
                    status=OrderStatus.REJECTED,
                    executed_quantity=0,
                    rejection_reason="SUPERSEDED_BY_LATER_SIGNAL",
                )
            )
    bucket.append(order)


def _build_timeline_events(
    data: IndexedDataBundle,
    mode: BacktestMode,
    start: date,
    decisions: list[dict[str, Any]],
    entries: list[dict[str, Any]],
) -> list[tuple[datetime, int, str, str, Any]]:
    events: list[tuple[datetime, int, str, str, Any]] = []
    for e in entries:
        events.append((e["occurred_at"], 30, f"{e['sequence']:020d}", "ledger", e))
    for d in sorted(decisions, key=lambda x: (aware(x["signal_available_at"]), str(x["id"]))):
        events.append((aware(d["signal_available_at"]), 40, str(d["id"]), "signal", d))
    for action in sorted(data.bundle.corporate_actions, key=lambda a: a.action_id):
        for phase, day, priority in (
            ("record", action.record_date, 70),
            ("ex", action.ex_date, 10),
            ("pay", action.payable_date, 20),
            ("list", action.listing_date, 21),
        ):
            if day is None:
                continue
            cal_day = data.all_calendar_days.get(day)
            at = (
                cal_day.close_time
                if phase == "record" and cal_day and cal_day.is_trading_day and cal_day.close_time
                else datetime.combine(day, time.min, SHANGHAI)
            )
            events.append((at, priority, action.action_id, "action", (action, phase)))
    for day in data.days:
        if day.is_trading_day and day.open_time is not None:
            events.append((day.open_time, 25, str(day.trade_date), "open", day))
            if day.close_time is not None:
                events.append((day.close_time, 60, str(day.trade_date), "band_close", day))
        events.append((next_day_start(day.trade_date) - timedelta(microseconds=1), 90, str(day.trade_date), "point", day))

    baseline_at = datetime.combine(start, time.min, SHANGHAI)
    if mode == BacktestMode.DECISION_SIMULATION:
        baseline_at = min([baseline_at, *(aware(d["signal_available_at"]) for d in decisions)])
    events.append((baseline_at, 5, "", "baseline", None))
    events.sort(key=lambda item: item[:3])
    return events


def run_backtest(
    indexed_data: IndexedDataBundle,
    mode: BacktestMode,
    *,
    initial_cash: Decimal = Decimal(0),
    initial_positions: list[dict[str, Any]] | None = None,
    decisions: list[dict[str, Any]] | None = None,
    raw_entries: list[dict[str, Any]] | None = None,
    source_account_id: uuid.UUID | None = None,
    source_account_version: int | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> BacktestResultPayload:
    """运行账本净值回放或投研决策模拟回测。"""
    with localcontext() as ctx:
        ctx.prec = 38
        pos_list = initial_positions or []
        dec_list = decisions or []
        entry_list = raw_entries or []

        start = start_date or indexed_data.days[0].trade_date
        end = end_date or indexed_data.days[-1].trade_date
        if start > end or start < indexed_data.days[0].trade_date or end > indexed_data.days[-1].trade_date:
            raise ValueError("评估区间必须完整包含在日历内且起止合法")

        engine = SimulationEngine(indexed_data, initial_cash, pos_list, start, end)
        entries = _active_entries(entry_list) if entry_list else []
        engine.matched_entries = {str(e["id"]): e for e in entries}
        if mode == BacktestMode.DECISION_SIMULATION and any(
            a.matched_ledger_entry_id for a in indexed_data.bundle.corporate_actions
        ):
            raise ValueError("模拟模式企业行动的真实账本分录字段须为空")

        events = _build_timeline_events(indexed_data, mode, start, dec_list, entries)
        pending: dict[date, list[dict[str, Any]]] = {}
        intraday: dict[date, list[dict[str, Any]]] = {}
        points = []
        flow_today: dict[date, Decimal] = {}
        reporting = False
        horizon = next_day_start(end)
        first_cal_at = datetime.combine(indexed_data.days[0].trade_date, time.min, SHANGHAI)

        for at, _, _, kind, payload in events:
            if at >= horizon:
                continue
            local_day = at.astimezone(SHANGHAI).date()
            if kind == "baseline":
                reporting = True
                equity = engine.mark(at)[0]
                if equity is not None and equity > 0:
                    engine.calculator.initialize(equity)
                elif pos_list or any(h.quantity for h in engine.holdings.values()):
                    engine.calculator.initialize(None)
            elif kind == "ledger":
                flow = _apply_ledger_entry(engine, payload, reporting)
                flow_today[local_day] = flow_today.get(local_day, Decimal(0)) + flow
            elif kind == "signal":
                _enqueue_signal(engine, payload, at, local_day, start, end, pending)
            elif kind == "open" and start <= local_day <= end:
                opened, deferred = engine.match_orders_at_open(
                    local_day, pending.pop(local_day, [])
                )
                engine.orders.extend(opened)
                if deferred:
                    intraday[local_day] = deferred
            elif kind == "band_close" and start <= local_day <= end:
                deferred = intraday.pop(local_day, [])
                if deferred:
                    engine.orders.extend(engine.match_orders_at_close(local_day, deferred))
            elif kind == "action" and at >= first_cal_at:
                action, phase = payload
                engine.corporate(action, phase, at)
            elif kind == "point" and start <= local_day <= end:
                points.append(
                    engine.calculator.process_day(
                        trade_date=local_day,
                        is_trading_day=payload.is_trading_day,
                        cash=engine.cash,
                        positions=engine.snapshots(payload),
                        receivable_cash=engine.receivable_cash,
                        external_cashflow=flow_today.get(local_day, Decimal(0)),
                        realized_pnl=engine.realized_pnl,
                        fees=engine.total_fees,
                        dividend_income=engine.dividend_income,
                    )
                )

        fills = sum(o.status == OrderStatus.FILLED for o in engine.orders)
        actual_trades = sum(
            e["kind"] in {"BUY", "SELL"} and start <= e["occurred_at"].astimezone(SHANGHAI).date() <= end
            for e in entries
        )
        summary = engine.calculator.summarize(
            start,
            end,
            engine.total_fees,
            engine.realized_pnl,
            engine.dividend_income,
            actual_trades if mode == BacktestMode.LEDGER_REPLAY else len(engine.orders),
            actual_trades if mode == BacktestMode.LEDGER_REPLAY else fills,
            len(engine.orders) - fills,
        )
        engine.invariant()
        return BacktestResultPayload(
            mode=mode,
            data_version=indexed_data.bundle_version,
            source_account_id=source_account_id,
            source_account_version=source_account_version,
            daily_equity=points,
            orders=engine.orders,
            diagnostics=engine.diagnostics,
            performance=summary,
        )
