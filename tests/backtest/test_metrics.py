"""事件时点资金份额核算与回撤指标测试。"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

from fin_arbiter.backtest.metrics import PerformanceCalculator


def _point(calc: PerformanceCalculator, cash: int | str, day: int = 20):
    return calc.process_day(
        date(2026, 4, day),
        True,
        Decimal(cash),
        [],
        Decimal(0),
        Decimal(0),
        Decimal(0),
        Decimal(0),
        Decimal(0),
    )


def test_trade_before_first_close_included_in_return_and_drawdown():
    calc = PerformanceCalculator()
    calc.initialize(Decimal(1000))
    result = _point(calc, 990)
    assert result.nav == Decimal("0.99")
    assert result.cumulative_return == Decimal("-0.01")
    assert result.max_drawdown == Decimal("0.01")


def test_flow_uses_actual_pre_flow_equity():
    calc = PerformanceCalculator()
    calc.initialize(Decimal(1000))
    _point(calc, 1100)
    calc.flow(Decimal(600), Decimal(1200))
    result = _point(calc, 1800, 21)
    assert calc.units == Decimal(1500)
    assert result.nav == Decimal("1.2")
    calc.flow(Decimal(-600), Decimal(1800))
    assert _point(calc, 1200, 22).nav == Decimal("1.2")


def test_drawdown_uses_unitized_peak():
    calc = PerformanceCalculator()
    calc.initialize(Decimal(1000))
    _point(calc, 1200)
    assert _point(calc, 960, 21).max_drawdown == Decimal("0.2")


def test_missing_flow_valuation_latches_incomplete():
    calc = PerformanceCalculator()
    calc.initialize(Decimal(1000))
    calc.flow(Decimal(100), None)
    assert _point(calc, 1100).nav is None
    result = calc.summarize(
        date(2026, 4, 20), date(2026, 4, 20), Decimal(0), Decimal(0), Decimal(0), 0, 0, 0
    )
    assert not result.is_complete
    assert result.total_return is None
    assert result.max_drawdown is None


def test_no_close_price_never_invents_initial_nav():
    calc = PerformanceCalculator()
    assert _point(calc, 1000).nav is None
