"""Tests for TechnicalAnalyst agent node."""

from pathlib import Path

import pandas as pd

from fin_arbiter.analysts.technical import TechnicalAnalyst, analyze_technical
from fin_arbiter.core.schema import TechnicalFact


def _make_mock_kline(num_days: int = 50) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=num_days).strftime("%Y-%m-%d").tolist()
    records = []
    base_price = 100.0
    for i in range(num_days):
        p = base_price + i * 0.8
        records.append(
            {
                "date": dates[i],
                "open": round(p - 0.5, 2),
                "high": round(p + 1.2, 2),
                "low": round(p - 1.0, 2),
                "close": round(p + 0.3, 2),
                "volume": 50000.0 + i * 200,
                "amount": (50000.0 + i * 200) * p,
                "pct_change": 1.0,
                "turnover_rate": 1.2,
            }
        )
    return pd.DataFrame(records)


def test_technical_analyst_mock_without_chart():
    df = _make_mock_kline(40)
    fact = analyze_technical("600519", df=df, generate_chart=False)

    assert isinstance(fact, TechnicalFact)
    assert fact.stock_code == "600519"
    assert fact.chart_path is None
    assert fact.ma5 > 0
    assert fact.ma20 > 0
    assert fact.rsi_14 > 0
    assert fact.summary != ""


def test_technical_analyst_mock_with_chart(tmp_path):
    df = _make_mock_kline(50)
    analyst = TechnicalAnalyst(chart_dir=tmp_path)
    fact = analyst.analyze("600519", df=df, generate_chart=True)

    assert isinstance(fact, TechnicalFact)
    assert fact.chart_path is not None
    chart_file = Path(fact.chart_path)
    assert chart_file.exists()
    assert chart_file.is_file()
    assert chart_file.stat().st_size > 10000


def test_technical_analyst_live(sample_stock_code, tmp_path):
    fact = analyze_technical(
        stock_code=sample_stock_code,
        days=90,
        generate_chart=True,
        chart_dir=tmp_path,
    )

    assert isinstance(fact, TechnicalFact)
    assert fact.stock_code == sample_stock_code
    assert fact.current_price > 0
    assert fact.chart_path is not None
    assert Path(fact.chart_path).exists()
    assert "价格区间" in fact.summary
