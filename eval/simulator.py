"""确定性 A 股周频组合撮合与日频止损模拟器。"""

from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.records.schema import (
    AccountMode,
    AccountPositionsSnapshot,
    AccountValuationPosition,
)

_COMMISSION_RATE = Decimal("0.00025")
_MIN_COMMISSION = Decimal("5.00")
_TRANSFER_FEE_RATE = Decimal("0.00001")
_STAMP_TAX_RATE = Decimal("0.0005")


def _q2(val: Decimal) -> Decimal:
    return val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def calculate_fees(side: str, price: Decimal, shares: int) -> Decimal:
    """计算 A 股标准交易费用（佣金万2.5最低5元 + 过户费万0.1 + 卖出印花税万5）。"""
    if shares <= 0 or price <= 0:
        return Decimal(0)
    gross = price * Decimal(shares)
    commission = max(_MIN_COMMISSION, _q2(gross * _COMMISSION_RATE))
    transfer = _q2(gross * _TRANSFER_FEE_RATE)
    stamp = _q2(gross * _STAMP_TAX_RATE) if side == "SELL" else Decimal(0)
    return commission + transfer + stamp


@dataclass
class HoldingLot:
    stock_code: str
    shares: int
    total_cost: Decimal
    acquired_date: date
    stop_loss_price: float | None = None
    target_profit_price: float | None = None
    last_close: float | None = None
    tranches: dict[date, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.tranches and self.shares > 0:
            self.tranches[self.acquired_date] = self.shares

    def sellable_shares(self, td: date) -> int:
        if not self.tranches:
            return self.shares if self.acquired_date < td else 0
        return sum(q for d, q in self.tranches.items() if d < td and q > 0)

    def deduct_sellable(self, qty: int, td: date) -> None:
        remain = qty
        for d in sorted(self.tranches.keys()):
            if d >= td or remain <= 0:
                continue
            avail = self.tranches[d]
            take = min(avail, remain)
            if take >= avail:
                del self.tranches[d]
            else:
                self.tranches[d] = avail - take
            remain -= take
        if self.tranches:
            self.acquired_date = min(self.tranches.keys())

    @property
    def avg_cost(self) -> Decimal:
        return (self.total_cost / Decimal(self.shares)) if self.shares > 0 else Decimal(0)


@dataclass
class TradeRecord:
    trade_date: str
    stock_code: str
    side: str
    shares: int
    price: float | None
    fees: float
    reason: str
    status: str  # FILLED / REJECTED
    realized_pnl: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "trade_date": self.trade_date,
            "stock_code": self.stock_code,
            "side": self.side,
            "shares": self.shares,
            "price": self.price,
            "fees": self.fees,
            "reason": self.reason,
            "status": self.status,
            "realized_pnl": self.realized_pnl,
        }


class PortfolioSimulator:
    """支持 T+1、100 股整手、涨跌停拦截、限价区间与盘中止损保护的组合模拟器。"""

    def __init__(
        self,
        *,
        initial_cash: Decimal = Decimal(1000000),
        max_holdings: int = 5,
        trading_days: list[date],
        bars: dict[str, dict[date, dict[str, float]]],
    ) -> None:
        self.initial_cash = Decimal(initial_cash)
        self.cash = Decimal(initial_cash)
        self.max_holdings = max_holdings
        self.trading_days = sorted(trading_days)
        self.bars = bars
        self.holdings: dict[str, HoldingLot] = {}
        self.active_buy_orders: list[dict[str, Any]] = []
        self.total_fees = Decimal(0)
        self.trades: list[TradeRecord] = []
        self.equity_curve: list[dict[str, Any]] = []
        self._peak_nav = 1.0
        self._prev_equity = float(self.initial_cash)

    def _bar(self, code: str, td: date) -> dict[str, float] | None:
        return (self.bars.get(code) or {}).get(td)

    def update_bars(self, bars: dict[str, dict[date, dict[str, float]]]) -> None:
        for code, day_map in bars.items():
            target = self.bars.setdefault(code, {})
            target.update(day_map)

    def total_equity(self, td: date) -> Decimal:
        mv = Decimal(0)
        for code, lot in self.holdings.items():
            bar = self._bar(code, td)
            price = Decimal(str(bar["close"])) if bar else Decimal(str(lot.last_close or float(lot.avg_cost)))
            mv += price * Decimal(lot.shares)
        return self.cash + mv

    def get_holding_context(
        self,
        stock_code: str,
        current_price: float,
        *,
        td: date,
        sell_td: date | None = None,
        alias: str | None = None,
    ) -> StockHoldingContext:
        """构造供 LLM 消费的持仓上下文（stock_code 可传脱敏代号）。"""
        display_code = alias or stock_code
        equity = float(self.total_equity(td))
        cash_val = float(self.cash)
        holdings_count = len(self.holdings)
        if equity > 0:
            cash_pct = round(max(0.0, min(100.0, (cash_val / equity) * 100.0)), 2)
            total_pos_pct = round(max(0.0, min(100.0, ((equity - cash_val) / equity) * 100.0)), 2)
        else:
            cash_pct = None
            total_pos_pct = None

        lot = self.holdings.get(stock_code)
        if lot is None or lot.shares <= 0:
            return StockHoldingContext(
                stock_code=display_code,
                is_holding=False,
                source="ACCOUNT",
                cost_price=0.0,
                holding_shares=0,
                unrealized_pnl_pct=0.0,
                current_position_pct=0.0,
                sellable_shares=0,
                account_holdings_count=holdings_count,
                account_total_position_pct=total_pos_pct,
                account_cash_pct=cash_pct,
            )
        avg_cost = float(lot.avg_cost)
        mv = current_price * lot.shares
        pnl_pct = round(((current_price - avg_cost) / avg_cost) * 100.0, 2) if avg_cost > 0 else 0.0
        pos_pct = round(min(100.0, (mv / equity) * 100.0), 2) if equity > 0 else 0.0
        sellable = lot.sellable_shares(sell_td or td)
        return StockHoldingContext(
            stock_code=display_code,
            is_holding=True,
            source="ACCOUNT",
            cost_price=round(avg_cost, 4),
            holding_shares=lot.shares,
            unrealized_pnl_pct=pnl_pct,
            current_position_pct=pos_pct,
            sellable_shares=sellable,
            account_holdings_count=holdings_count,
            account_total_position_pct=total_pos_pct,
            account_cash_pct=cash_pct,
        )

    def build_account_snapshot(
        self,
        td: date,
        price_overrides: dict[str, float] | None = None,
        *,
        sell_td: date | None = None,
    ) -> AccountPositionsSnapshot:
        """构造供 check_execution_constraints 校验的真实代码账户快照。"""
        prices = price_overrides or {}
        positions: list[AccountValuationPosition] = []
        total_mv = Decimal(0)
        for code, lot in self.holdings.items():
            bar = self._bar(code, td)
            px = Decimal(str(prices.get(code) or (bar["close"] if bar else lot.last_close or float(lot.avg_cost))))
            mv = _q2(px * Decimal(lot.shares))
            total_mv += mv
            sellable = lot.sellable_shares(sell_td or td)
            positions.append(
                AccountValuationPosition(
                    stock_code=code,
                    quantity=lot.shares,
                    sellable_shares=sellable,
                    average_cost=lot.avg_cost,
                    remaining_total_cost=lot.total_cost,
                    current_price=px,
                    market_value=mv,
                )
            )
        total_eq = self.cash + total_mv
        if total_eq > 0:
            for pos in positions:
                if pos.market_value is not None:
                    pos.position_pct = _q2(pos.market_value / total_eq * Decimal(100))
        return AccountPositionsSnapshot(
            account_id=uuid.uuid4(),
            account_name="eval_sim",
            mode=AccountMode.BACKTEST,
            account_version=1,
            cash=self.cash,
            positions=positions,
            total_market_value=total_mv,
            total_equity=total_eq,
            valuation_complete=True,
            as_of=datetime(td.year, td.month, td.day, 15, 0, tzinfo=UTC),
        )

    def _execute_sell(
        self,
        code: str,
        td: date,
        target_shares: int,
        price: float,
        reason: str,
    ) -> bool:
        lot = self.holdings.get(code)
        if lot is None or lot.shares <= 0:
            return False
        sellable = lot.sellable_shares(td)
        if sellable <= 0:
            self.trades.append(
                TradeRecord(td.isoformat(), code, "SELL", target_shares, None, 0.0, "T_PLUS_1_LOCKED", "REJECTED")
            )
            return False
        bar = self._bar(code, td)
        if bar is None:
            self.trades.append(
                TradeRecord(td.isoformat(), code, "SELL", target_shares, None, 0.0, "MARKET_DATA_MISSING", "REJECTED")
            )
            return False
        if bar["high"] <= bar["limit_down"] + 1e-6:
            self.trades.append(
                TradeRecord(td.isoformat(), code, "SELL", target_shares, None, 0.0, "LIMIT_DOWN_RESTRICTED", "REJECTED")
            )
            return False

        sell_qty = min(target_shares, sellable)
        px = Decimal(str(round(price, 4)))
        fees = calculate_fees("SELL", px, sell_qty)
        gross = px * Decimal(sell_qty)
        cost_portion = lot.total_cost if sell_qty == lot.shares else _q2(lot.total_cost * Decimal(sell_qty) / Decimal(lot.shares))
        pnl = gross - fees - cost_portion

        self.cash = _q2(self.cash + gross - fees)
        self.total_fees = _q2(self.total_fees + fees)
        if sell_qty == lot.shares:
            del self.holdings[code]
        else:
            lot.shares -= sell_qty
            lot.total_cost = _q2(lot.total_cost - cost_portion)
            lot.deduct_sellable(sell_qty, td)

        self.trades.append(
            TradeRecord(
                td.isoformat(),
                code,
                "SELL",
                sell_qty,
                float(px),
                float(fees),
                reason,
                "FILLED",
                round(float(pnl), 2),
            )
        )
        return True

    def _execute_buy(
        self,
        code: str,
        td: date,
        target_budget: Decimal,
        price: float,
        reason: str,
        *,
        stop_loss_price: float | None = None,
        target_profit_price: float | None = None,
    ) -> bool:
        bar = self._bar(code, td)
        if bar is None:
            self.trades.append(
                TradeRecord(td.isoformat(), code, "BUY", 0, None, 0.0, "MARKET_DATA_MISSING", "REJECTED")
            )
            return False
        if bar["low"] >= bar["limit_up"] - 1e-6:
            self.trades.append(
                TradeRecord(td.isoformat(), code, "BUY", 0, None, 0.0, "LIMIT_UP_RESTRICTED", "REJECTED")
            )
            return False
        if code not in self.holdings and len(self.holdings) >= self.max_holdings:
            self.trades.append(
                TradeRecord(td.isoformat(), code, "BUY", 0, None, 0.0, "MAX_HOLDINGS_REACHED", "REJECTED")
            )
            return False

        px = Decimal(str(round(price, 4)))
        spend_cap = min(self.cash, max(Decimal(0), target_budget))
        raw_qty = int(spend_cap / px)
        qty = (raw_qty // 100) * 100
        while qty >= 100:
            fees = calculate_fees("BUY", px, qty)
            if px * Decimal(qty) + fees <= spend_cap:
                break
            qty -= 100
        if qty < 100:
            self.trades.append(
                TradeRecord(td.isoformat(), code, "BUY", 0, float(px), 0.0, "INSUFFICIENT_FUNDS", "REJECTED")
            )
            return False

        fees = calculate_fees("BUY", px, qty)
        cost = _q2(px * Decimal(qty) + fees)
        self.cash = _q2(self.cash - cost)
        self.total_fees = _q2(self.total_fees + fees)

        existing = self.holdings.get(code)
        if existing is None:
            self.holdings[code] = HoldingLot(
                stock_code=code,
                shares=qty,
                total_cost=cost,
                acquired_date=td,
                stop_loss_price=stop_loss_price,
                target_profit_price=target_profit_price,
                last_close=bar["close"],
            )
        else:
            existing.shares += qty
            existing.total_cost = _q2(existing.total_cost + cost)
            existing.tranches[td] = existing.tranches.get(td, 0) + qty
            if stop_loss_price is not None:
                existing.stop_loss_price = stop_loss_price
            if target_profit_price is not None:
                existing.target_profit_price = target_profit_price

        self.trades.append(
            TradeRecord(td.isoformat(), code, "BUY", qty, float(px), float(fees), reason, "FILLED")
        )
        return True

    def expire_pending_buys(self, td: date) -> None:
        """撤销上一调仓周期内未成交的限价买单并记录拒单原因。"""
        for order in self.active_buy_orders:
            self.trades.append(
                TradeRecord(
                    td.isoformat(),
                    order["stock_code"],
                    "BUY",
                    0,
                    None,
                    0.0,
                    order.get("_last_reject_reason", "PRICE_OUT_OF_RANGE"),
                    "REJECTED",
                )
            )
        self.active_buy_orders = []

    def process_pending_buys(self, td: date) -> None:
        """按当周有效（GTC）口径尝试撮合活跃限价买单，未触及价格的继续挂起。"""
        remaining: list[dict[str, Any]] = []
        for order in self.active_buy_orders:
            code = order["stock_code"]
            bar = self._bar(code, td)
            if bar is None:
                order["_last_reject_reason"] = "MARKET_DATA_MISSING"
                remaining.append(order)
                continue
            entry_high = order.get("entry_price_high")
            entry_low = order.get("entry_price_low")
            fill_price: float | None
            reason = order.get("reason", "BUY")
            if order.get("open_only"):
                if entry_high is not None and bar["open"] > entry_high:
                    self.trades.append(
                        TradeRecord(td.isoformat(), code, "BUY", 0, None, 0.0, "OPEN_GAP_ABOVE_CAP", "REJECTED")
                    )
                    continue
                if entry_low is not None and bar["open"] < entry_low * 0.92:
                    self.trades.append(
                        TradeRecord(td.isoformat(), code, "BUY", 0, None, 0.0, "GAP_BELOW_SAFETY_FLOOR", "REJECTED")
                    )
                    continue
                fill_price = bar["open"]
                reason = order.get("reason", "OPEN_STARTER")
            elif entry_high is None:
                fill_price = bar["open"]
            elif bar["open"] <= entry_high:
                if entry_low is not None and bar["open"] < entry_low * 0.92:
                    fill_price = None
                    reason = "GAP_BELOW_SAFETY_FLOOR"
                else:
                    fill_price = bar["open"]
                    reason = "OPEN_IN_LIMIT"
            elif bar["low"] <= entry_high:
                fill_price = float(entry_high)
                reason = "INTRADAY_LIMIT_HIT"
            else:
                fill_price = None
                reason = "PRICE_OUT_OF_RANGE"

            if fill_price is None:
                order["_last_reject_reason"] = reason
                remaining.append(order)
                continue

            equity = self.total_equity(td)
            target_pct = Decimal(str(order.get("target_position_pct", 20.0)))
            target_val = equity * target_pct / Decimal(100)
            existing = self.holdings.get(code)
            cur_val = Decimal(str(fill_price)) * Decimal(existing.shares) if existing else Decimal(0)
            budget = target_val - cur_val
            if budget <= Decimal(0):
                continue
            self._execute_buy(
                code,
                td,
                budget,
                fill_price,
                reason,
                stop_loss_price=order.get("stop_loss_price"),
                target_profit_price=order.get("target_profit_price"),
            )
        self.active_buy_orders = remaining

    def execute_rebalance_orders(
        self,
        td: date,
        orders: list[dict[str, Any]],
        *,
        gtc: bool = True,
    ) -> None:
        """在调仓执行日先处理卖单，再挂载并撮合本周买单（默认当周 GTC 有效）。"""
        sells = [o for o in orders if o["side"] == "SELL"]
        buys = [o for o in orders if o["side"] == "BUY"]

        for order in sells:
            code = order["stock_code"]
            bar = self._bar(code, td)
            lot = self.holdings.get(code)
            if lot is None or lot.shares <= 0:
                continue
            if bar is None:
                self._execute_sell(code, td, lot.shares, float(lot.avg_cost), order.get("reason", "REBALANCE_SELL"))
                continue
            if order.get("liquidate", False):
                self._execute_sell(code, td, lot.shares, bar["open"], order.get("reason", "HIGH_RISK_AVOID"))
            else:
                equity = self.total_equity(td)
                target_val = equity * Decimal(str(order.get("target_position_pct", 0.0))) / Decimal(100)
                cur_val = Decimal(str(bar["open"])) * Decimal(lot.shares)
                delta = cur_val - target_val
                if delta <= 0:
                    continue
                qty = int(delta / Decimal(str(bar["open"])))
                if qty < 100:
                    continue
                qty = min(lot.shares, (qty // 100) * 100)
                self._execute_sell(code, td, qty, bar["open"], order.get("reason", "REDUCE"))

        self.expire_pending_buys(td)
        self.active_buy_orders = [dict(o) for o in buys]
        self.process_pending_buys(td)
        if not gtc:
            self.expire_pending_buys(td)

    def check_intraday_exits(self, td: date) -> None:
        """在每个交易日检查存量可卖持仓是否触发止损保护，触发后撤销同标的未成交买单。"""
        for code in list(self.holdings.keys()):
            lot = self.holdings[code]
            sellable = lot.sellable_shares(td)
            if sellable <= 0:
                continue
            bar = self._bar(code, td)
            if bar is None:
                continue
            if lot.stop_loss_price is not None and bar["low"] <= lot.stop_loss_price:
                exit_px = min(bar["open"], lot.stop_loss_price)
                if self._execute_sell(code, td, sellable, exit_px, "STOP_LOSS"):
                    self.active_buy_orders = [
                        o for o in self.active_buy_orders if o.get("stock_code") != code
                    ]

    def mark_end_of_day(self, td: date) -> dict[str, Any]:
        """更新持仓最新收盘价并记录当日权益与净值。"""
        for code, lot in self.holdings.items():
            bar = self._bar(code, td)
            if bar is not None:
                lot.last_close = bar["close"]

        eq = float(self.total_equity(td))
        init = float(self.initial_cash)
        nav = eq / init if init > 0 else 1.0
        daily_ret = (eq / self._prev_equity - 1.0) if self._prev_equity > 0 else 0.0
        self._prev_equity = eq
        self._peak_nav = max(self._peak_nav, nav)
        drawdown = (nav / self._peak_nav - 1.0) if self._peak_nav > 0 else 0.0
        point = {
            "trade_date": td.isoformat(),
            "equity": round(eq, 2),
            "cash": round(float(self.cash), 2),
            "nav": round(nav, 6),
            "daily_return": round(daily_ret, 6),
            "cumulative_return_pct": round((nav - 1.0) * 100.0, 2),
            "drawdown_pct": round(drawdown * 100.0, 2),
            "holdings_count": len(self.holdings),
        }
        self.equity_curve.append(point)
        return point

    def summarize(self, benchmark_nav_end: float | None = None) -> dict[str, Any]:
        """计算组合收益、超额收益、回撤、夏普比率与成交统计。"""
        final_nav = self.equity_curve[-1]["nav"] if self.equity_curve else 1.0
        total_ret_pct = (final_nav - 1.0) * 100.0
        bench_ret_pct = ((benchmark_nav_end - 1.0) * 100.0) if benchmark_nav_end is not None else None
        excess_pct = (total_ret_pct - bench_ret_pct) if bench_ret_pct is not None else None
        max_dd_pct = min((p["drawdown_pct"] for p in self.equity_curve), default=0.0)

        daily_rets = [p["daily_return"] for p in self.equity_curve[1:]] if len(self.equity_curve) > 1 else []
        sharpe: float | None = None
        if len(daily_rets) >= 2:
            rf_daily = 0.02 / 252.0
            mean_r = sum(daily_rets) / len(daily_rets)
            var_r = sum((r - mean_r) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
            std_r = math.sqrt(var_r)
            if std_r > 1e-12:
                sharpe = round(((mean_r - rf_daily) / std_r) * math.sqrt(252.0), 2)

        filled = [t for t in self.trades if t.status == "FILLED"]
        buy_attempts = [
            t for t in self.trades
            if t.side == "BUY" and t.reason not in {"MAX_HOLDINGS_REACHED", "INSUFFICIENT_FUNDS"}
        ]
        buy_filled = [t for t in filled if t.side == "BUY"]
        closed_sells = [t for t in filled if t.side == "SELL" and t.realized_pnl is not None]
        wins = [t for t in closed_sells if (t.realized_pnl or 0.0) > 0]

        return {
            "final_equity": round(self.equity_curve[-1]["equity"], 2) if self.equity_curve else float(self.initial_cash),
            "total_return_pct": round(total_ret_pct, 2),
            "excess_return_pct": round(excess_pct, 2) if excess_pct is not None else None,
            "max_drawdown_pct": round(max_dd_pct, 2),
            "sharpe": sharpe,
            "filled_trades": len(filled),
            "buy_attempts": len(buy_attempts),
            "buy_filled": len(buy_filled),
            "limit_fill_rate_pct": round((len(buy_filled) / len(buy_attempts)) * 100.0, 1) if buy_attempts else None,
            "closed_trades": len(closed_sells),
            "win_rate_pct": round((len(wins) / len(closed_sells)) * 100.0, 1) if closed_sells else None,
            "total_fees": round(float(self.total_fees), 2),
            "ending_holdings": {
                code: {
                    "shares": lot.shares,
                    "avg_cost": round(float(lot.avg_cost), 4),
                    "stop_loss_price": lot.stop_loss_price,
                    "target_profit_price": lot.target_profit_price,
                }
                for code, lot in self.holdings.items()
            },
        }
