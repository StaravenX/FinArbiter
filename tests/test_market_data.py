"""Tests for market data fetching and normalization."""

from unittest.mock import patch

import pandas as pd
import pytest

from fin_arbiter.tools.market_data import (
    fetch_daily_kline,
    fetch_intraday_kline,
    normalize_stock_code,
    to_market_symbol,
)


def test_normalize_stock_code():
    assert normalize_stock_code("600519") == "600519"
    assert normalize_stock_code("600519.SH") == "600519"
    assert normalize_stock_code(" sz000001 ") == "000001"

    with pytest.raises(ValueError, match="必须包含6位数字"):
        normalize_stock_code("12345")

    with pytest.raises(ValueError, match="必须包含6位数字"):
        normalize_stock_code("ABCDEF")


def test_to_market_symbol():
    assert to_market_symbol("600519") == "sh600519"
    assert to_market_symbol("688981") == "sh688981"
    assert to_market_symbol("000001") == "sz000001"
    assert to_market_symbol("300750") == "sz300750"
    assert to_market_symbol("830832") == "bj830832"


def test_fetch_daily_kline_mock():
    mock_raw = pd.DataFrame(
        {
            "date": ["2026-10-10", "2026-10-11", "2026-10-12"],
            "open": [100.0, 102.0, 105.0],
            "high": [103.0, 106.0, 108.0],
            "low": [99.0, 101.0, 104.0],
            "close": [102.0, 105.0, 106.0],
            "volume": [10000.0, 12000.0, 11000.0],
            "amount": [1000000.0, 1250000.0, 1150000.0],
            "outstanding_share": [1000000.0, 1000000.0, 1000000.0],
            "turnover": [0.01, 0.012, 0.011],
        }
    )

    with patch("akshare.stock_zh_a_daily", return_value=mock_raw):
        df = fetch_daily_kline("600519", days=2)

    assert len(df) == 2
    assert list(df.columns) == [
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "pct_change",
        "turnover_rate",
    ]
    assert df.iloc[-1]["turnover_rate"] == 1.1
    # 验证第二行涨跌幅计算: (105 - 102) / 102 * 100 ≈ 2.94%
    assert df.iloc[0]["pct_change"] == 2.94


def test_fetch_daily_kline_live(sample_stock_code):
    df = fetch_daily_kline(sample_stock_code, days=30)
    assert len(df) == 30
    assert not df.empty
    assert df.iloc[-1]["close"] > 0
    assert "pct_change" in df.columns
    assert "turnover_rate" in df.columns


def test_fetch_intraday_kline_mock():
    with pytest.raises(ValueError, match="不支持的周期"):
        fetch_intraday_kline("600519", period="10")

    mock_raw = pd.DataFrame(
        {
            "day": [
                "2026-10-13 14:59:00",
                "2026-10-13 15:00:00",
                "2026-10-14 09:31:00",
                "2026-10-14 09:32:00",
            ],
            "open": ["10.0", "10.2", "10.1", "10.3"],
            "high": ["10.3", "10.4", "10.4", "10.5"],
            "low": ["9.9", "10.1", "10.0", "10.2"],
            "close": ["10.2", "10.3", "10.2", "10.4"],
            "volume": ["1000", "2000", "1000", "1000"],
            "amount": ["10200", "20600", "10200", "10400"],
        }
    )

    with patch("akshare.stock_zh_a_minute", return_value=mock_raw):
        df = fetch_intraday_kline("600519", period="1", days=1)

    assert len(df) == 2
    assert list(df.columns) == [
        "datetime",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "vwap",
    ]
    # 第一分钟 vwap: 10200 / 1000 = 10.20
    assert df.iloc[0]["vwap"] == 10.20
    # 第二分钟 vwap: (10200 + 10400) / (1000 + 1000) = 10.30
    assert df.iloc[1]["vwap"] == 10.30


def test_fetch_intraday_kline_live(sample_stock_code):
    df = fetch_intraday_kline(sample_stock_code, period="1", days=1)
    assert not df.empty
    assert "vwap" in df.columns
    assert df.iloc[-1]["close"] > 0
    assert df.iloc[-1]["vwap"] > 0