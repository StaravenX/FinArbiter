"""沪深场内 ETF 代码映射、行情精度与分析师优雅降级单元测试。"""

from __future__ import annotations

from unittest.mock import patch

import pandas as pd

from fin_arbiter.research.data.financial_data import fetch_fundamental_fact
from fin_arbiter.research.data.ftshare import to_ftshare_symbol
from fin_arbiter.research.data.indicators import calculate_technical_indicators
from fin_arbiter.research.data.market_data import (
    get_exchange_prefix,
    is_etf_code,
    price_decimals,
    to_market_symbol,
)
from fin_arbiter.research.data.sentiment_data import fetch_sentiment_fact


def _make_etf_kline(days: int = 30) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="B").strftime("%Y-%m-%d")
    closes = [round(0.851 + i * 0.003, 3) for i in range(days)]
    return pd.DataFrame(
        {
            "date": dates,
            "open": [round(c - 0.002, 3) for c in closes],
            "high": [round(c + 0.005, 3) for c in closes],
            "low": [round(c - 0.004, 3) for c in closes],
            "close": closes,
            "volume": [1_000_000.0 + i * 20_000.0 for i in range(days)],
            "amount": [c * (1_000_000.0 + i * 20_000.0) for i, c in enumerate(closes)],
            "pct_change": [0.35] * days,
            "turnover_rate": [1.2] * days,
        }
    )


def test_etf_symbol_classification_and_prefixes() -> None:
    assert is_etf_code("510300") is True
    assert is_etf_code("518880.SH") is True
    assert is_etf_code("588000") is True
    assert is_etf_code("159915") is True
    assert is_etf_code("161725") is True
    assert is_etf_code("600519") is False
    assert is_etf_code("000001") is False

    assert get_exchange_prefix("510300") == "sh"
    assert get_exchange_prefix("563000") == "sh"
    assert get_exchange_prefix("159915") == "sz"
    assert to_market_symbol("510300") == "sh510300"
    assert to_market_symbol("159915") == "sz159915"
    assert to_ftshare_symbol("510300") == "510300.SH"
    assert to_ftshare_symbol("159915") == "159915.SZ"
    assert price_decimals("510300") == 3
    assert price_decimals("600519") == 2


def test_etf_technical_indicators_keep_three_decimals() -> None:
    df = _make_etf_kline(30)
    fact = calculate_technical_indicators(df, stock_code="510300")
    assert fact.current_price == round(float(df["close"].iloc[-1]), 3)
    assert fact.ma5 == round(float(df["close"].rolling(5).mean().iloc[-1]), 3)
    assert fact.recent_20d_low == round(float(df.tail(20)["low"].min()), 3)
    assert fact.recent_20d_high == round(float(df.tail(20)["high"].max()), 3)


def test_etf_fundamental_graceful_boundary() -> None:
    with patch(
        "fin_arbiter.research.data.financial_data.fetch_tencent_realtime_quote",
        return_value={
            "stock_code": "510300",
            "stock_name": "沪深300ETF",
            "current_price": 4.123,
            "industry": "场内ETF",
            "pct_change_1d": 0.45,
        },
    ):
        fact = fetch_fundamental_fact("510300")
    assert "沪深300ETF" in fact.stock_code
    assert fact.industry == "场内ETF"
    assert fact.pe_ttm is None
    assert "4.123" in fact.summary
    assert "场内基金" in fact.summary


def test_etf_sentiment_graceful_fallback_without_stock_flow() -> None:
    df = _make_etf_kline(30)
    with (
        patch(
            "fin_arbiter.research.data.sentiment_data.fetch_stock_fund_flow",
            side_effect=ValueError("ETF 无个股资金流"),
        ),
        patch(
            "fin_arbiter.research.data.sentiment_data.fetch_daily_kline",
            return_value=df,
        ),
    ):
        fact = fetch_sentiment_fact("159915")
    assert fact.stock_code == "159915"
    assert fact.main_net_inflow_1d is None
    assert "场内 ETF" in fact.summary
    assert "成交额" in fact.summary
