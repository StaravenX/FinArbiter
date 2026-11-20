"""Tests for technical indicator calculation."""

import numpy as np
import pandas as pd
import pytest

from fin_arbiter.core.schema import TechnicalFact
from fin_arbiter.research.data.indicators import calculate_technical_indicators
from fin_arbiter.research.data.market_data import fetch_daily_kline


def _generate_synthetic_kline(num_days: int = 70) -> pd.DataFrame:
    """生成确定性的合成K线数据用于单元测试。"""
    dates = pd.date_range("2026-01-01", periods=num_days).strftime("%Y-%m-%d").tolist()
    # 模拟稳步上升的走势：基准价从 100 涨到 100 + num_days
    base_prices = np.linspace(100.0, 100.0 + num_days, num_days)

    records = []
    for i in range(num_days):
        p = base_prices[i]
        records.append(
            {
                "date": dates[i],
                "open": round(p - 0.5, 2),
                "high": round(p + 1.5, 2),
                "low": round(p - 1.0, 2),
                "close": round(p, 2),
                "volume": 10000.0 + i * 100,
                "amount": (10000.0 + i * 100) * p,
                "pct_change": 1.0,
                "turnover_rate": 1.5,
            }
        )
    return pd.DataFrame(records)


def test_calculate_technical_indicators_validation():
    # 测试列缺失
    df_missing = pd.DataFrame({"date": ["2026-01-01"], "close": [10.0]})
    with pytest.raises(ValueError, match="缺少必要的数据列"):
        calculate_technical_indicators(df_missing, stock_code="600519")

    # 测试行数不足
    short_df = _generate_synthetic_kline(15)
    with pytest.raises(ValueError, match="至少需要20个交易日"):
        calculate_technical_indicators(short_df, stock_code="600519")


def test_calculate_technical_indicators_mock_uptrend():
    df = _generate_synthetic_kline(70)
    fact = calculate_technical_indicators(df, stock_code="600519")

    assert isinstance(fact, TechnicalFact)
    assert fact.stock_code == "600519"
    assert fact.current_price == round(float(df["close"].iloc[-1]), 2)
    assert fact.trade_date == df["date"].iloc[-1]

    # 上升趋势均线多头排列: ma5 > ma10 > ma20 > ma60
    assert fact.ma5 is not None
    assert fact.ma10 is not None
    assert fact.ma20 is not None
    assert fact.ma60 is not None
    assert fact.ma5 > fact.ma10 > fact.ma20 > fact.ma60
    assert "多头排列" in fact.ma_trend
    assert fact.bias_ma20 is not None and fact.bias_ma20 > 0

    # 动量与量比
    assert fact.pct_change_1d is not None
    assert fact.pct_change_5d is not None
    assert fact.pct_change_20d is not None
    assert fact.vol_ratio_5d is not None

    # RSI与MACD
    assert 0 <= fact.rsi_14 <= 100
    assert fact.macd_signal != ""
    assert fact.bollinger_status is not None

    # 价格区间与波动
    assert fact.recent_20d_low is not None
    assert fact.recent_20d_high is not None
    assert fact.recent_20d_low <= fact.current_price <= fact.recent_20d_high
    assert fact.atr_14_pct is not None and fact.atr_14_pct > 0

    # 总结文本完整
    assert "多头排列" in fact.summary
    assert "RSI" in fact.summary
    assert "MACD" in fact.summary


def test_calculate_technical_indicators_short_history():
    # 测试次新股（25天数据，无 MA60）
    df = _generate_synthetic_kline(25)
    fact = calculate_technical_indicators(df, stock_code="000001")

    assert fact.ma60 is None
    assert fact.ma5 is not None
    assert fact.ma20 is not None
    assert fact.pct_change_20d is not None
    assert fact.recent_20d_low is not None


def test_calculate_technical_indicators_live(sample_stock_code):
    df = fetch_daily_kline(sample_stock_code, days=90)
    fact = calculate_technical_indicators(df, stock_code=sample_stock_code)

    assert fact.stock_code == sample_stock_code
    assert fact.current_price > 0
    assert fact.ma5 > 0
    assert fact.ma20 > 0
    assert fact.ma60 is not None and fact.ma60 > 0
    assert 0 <= fact.rsi_14 <= 100
    assert len(fact.summary) > 20
