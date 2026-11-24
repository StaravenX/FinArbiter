"""事件时点份额净值法核算与绩效指标计算。"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from fin_arbiter.backtest.schema import (
    DailyEquityPoint,
    DailyPositionSnapshot,
    PerformanceSummary,
)
from fin_arbiter.records.ledger import quantize_8


class PerformanceCalculator:
    """事件时点资金份额与回撤核算器；估值不完整时不发布收益指标。"""

    def __init__(self) -> None:
        self.units = Decimal(0)
        self.peak_nav = Decimal(1)
        self.max_drawdown = Decimal(0)
        self.prev_nav = Decimal(1)
        self.initial_equity: Decimal | None = None
        self.final_equity: Decimal | None = None
        self.final_nav: Decimal | None = None
        self.final_unrealized: Decimal | None = None
        self.gaps: list[str] = []
        self.net_flows = Decimal(0)

    def gap(self, reason: str) -> None:
        if reason not in self.gaps:
            self.gaps.append(reason)

    def initialize(self, equity: Decimal | None) -> None:
        if equity is None:
            self.gap("期初权益缺少当时可用价格")
        elif equity > 0:
            self.units = quantize_8(equity)
            self.initial_equity = quantize_8(equity)

    def flow(self, amount: Decimal, before_equity: Decimal | None) -> None:
        """按外部资金流发生前的既有权益折算份额，消除出入金对净值的扰动。"""
        if not amount:
            return
        self.net_flows = quantize_8(self.net_flows + amount)
        if before_equity is None:
            self.gap("外部资金流时点估值缺失，无法精确折算份额")
            return
        if self.initial_equity is None and self.units == 0 and amount > 0:
            self.initialize(before_equity + amount)
            return
        if self.units <= 0 or before_equity <= 0:
            self.gap("资金流发生时份额或权益非正")
            return
        nav = before_equity / self.units
        self.units = quantize_8(self.units + amount / nav)
        if self.units < 0:
            self.gap("外部资金流导致负份额")

    def process_day(
        self,
        trade_date: date,
        is_trading_day: bool,
        cash: Decimal,
        positions: list[DailyPositionSnapshot],
        receivable_cash: Decimal,
        external_cashflow: Decimal,
        realized_pnl: Decimal,
        fees: Decimal,
        dividend_income: Decimal,
    ) -> DailyEquityPoint:
        """计算单日持仓市值、总权益、单位净值与最大回撤。"""
        values: list[Decimal] = []
        pending_values: list[Decimal] = []
        unrealized = Decimal(0)
        missing = False

        for p in positions:
            if p.close_price is None:
                missing = True
                continue
            p.market_value = quantize_8(p.close_price * (p.quantity + p.pending_quantity))
            p.unrealized_pnl = quantize_8(p.market_value - p.total_cost)
            values.append(p.close_price * p.quantity)
            pending_values.append(p.close_price * p.pending_quantity)
            unrealized += p.unrealized_pnl

        reason: str | None = None
        if missing:
            reason = f"{trade_date}: 持仓收盘估值缺失"
            self.gap(reason)

        market = None if missing else quantize_8(sum(values, Decimal(0)))
        pending = None if missing else quantize_8(sum(pending_values, Decimal(0)))
        equity = None if missing else quantize_8(cash + market + pending + receivable_cash)

        if self.initial_equity is None:
            self.gap("缺少交易前基准权益，净值待计算")

        nav = daily_return = cumulative = drawdown = None
        if not self.gaps and equity is not None and self.units > 0:
            nav = quantize_8(equity / self.units)
            daily_return = quantize_8(nav / self.prev_nav - 1) if self.prev_nav else None
            cumulative = quantize_8(nav - 1)
            self.peak_nav = max(self.peak_nav, nav)
            drawdown = quantize_8(1 - nav / self.peak_nav)
            self.max_drawdown = max(self.max_drawdown, drawdown)
            self.prev_nav = nav

        self.final_equity = equity
        self.final_nav = nav
        self.final_unrealized = None if missing else quantize_8(unrealized)

        return DailyEquityPoint(
            trade_date=trade_date,
            is_trading_day=is_trading_day,
            cash=cash,
            positions=positions,
            total_market_value=market,
            receivable_cash=receivable_cash,
            receivable_shares_value=pending,
            total_equity=equity,
            units=self.units,
            nav=nav,
            daily_return=daily_return,
            cumulative_return=cumulative,
            max_drawdown=self.max_drawdown if nav is not None else None,
            realized_pnl=realized_pnl,
            unrealized_pnl=self.final_unrealized,
            fees=fees,
            dividend_income=dividend_income,
            external_cashflow=external_cashflow,
            has_valuation_gap=bool(self.gaps),
            gap_reason=reason or ("; ".join(self.gaps) or None),
        )

    def summarize(
        self,
        start_date: date,
        end_date: date,
        total_fees: Decimal,
        total_realized_pnl: Decimal,
        total_dividend_income: Decimal,
        total_trades: int,
        filled_trades: int,
        rejected_trades: int,
    ) -> PerformanceSummary:
        """汇总区间绩效；存在估值或规则缺口时不发布收益与回撤。"""
        complete = not self.gaps and self.final_nav is not None
        unrealized = self.final_unrealized
        return PerformanceSummary(
            is_complete=complete,
            data_gaps=list(self.gaps),
            start_date=start_date,
            end_date=end_date,
            initial_equity=self.initial_equity,
            final_equity=self.final_equity,
            total_return=quantize_8(self.final_nav - 1) if complete and self.final_nav is not None else None,
            max_drawdown=self.max_drawdown if complete else None,
            total_fees=total_fees,
            total_realized_pnl=total_realized_pnl,
            total_unrealized_pnl=unrealized,
            total_pnl=(
                quantize_8(total_realized_pnl + unrealized + total_dividend_income)
                if complete and unrealized is not None
                else None
            ),
            total_dividend_income=total_dividend_income,
            total_trades=total_trades,
            filled_trades=filled_trades,
            rejected_trades=rejected_trades,
        )
