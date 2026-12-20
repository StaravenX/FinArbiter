"""Tests for TechnicalAnalyst agent node."""

from pathlib import Path

import pandas as pd

from fin_arbiter.core.schema import TechnicalFact
from fin_arbiter.research.analysts.technical import TechnicalAnalyst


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
    fact = TechnicalAnalyst().analyze("600519", df=df, generate_chart=False)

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
    fact = TechnicalAnalyst(chart_dir=tmp_path).analyze(
        stock_code=sample_stock_code,
        days=90,
        generate_chart=True,
    )

    assert isinstance(fact, TechnicalFact)
    assert fact.stock_code == sample_stock_code
    assert fact.current_price > 0
    assert fact.chart_path is not None
    assert Path(fact.chart_path).exists()
    assert "价格区间" in fact.summary


def test_technical_indicators_weekly_multiframe_features():
    import pytest

    from fin_arbiter.research.data.indicators import calculate_technical_indicators

    df = _make_mock_kline(30)
    df["turnover_rate"] = [1.0 + i * 0.1 for i in range(len(df))]
    fact = calculate_technical_indicators(df, stock_code="600519")

    # 原有日频字段完整保留
    assert fact.pct_change_1d is not None
    assert fact.turnover_rate == pytest.approx(3.9, abs=1e-4)
    assert fact.vol_ratio_5d is not None
    # 新增周频聚合字段正确输出且不包含绝对日期
    assert fact.turnover_rate_5d_avg == pytest.approx(3.7, abs=1e-4)
    assert fact.weekly_volume_ratio is not None and fact.weekly_volume_ratio > 0
    assert fact.weekly_kline_summary is not None
    assert "近5日聚合周K" in fact.weekly_kline_summary
    assert "2026-" not in fact.weekly_kline_summary


def test_technical_indicators_objective_labels():
    from fin_arbiter.research.data.indicators import (
        _evaluate_bollinger_status,
        _evaluate_ma_trend,
        _evaluate_volume_price_pattern,
    )

    assert _evaluate_ma_trend(105.0, 100.0, 95.0, 90.0, 80.0) == "全多头排列(价在MA5上方)"
    assert _evaluate_ma_trend(98.0, 100.0, 95.0, 90.0, 80.0) == "全多头排列(价在MA5下方)"
    assert _evaluate_ma_trend(75.0, 80.0, 85.0, 90.0, 100.0) == "全空头排列(价在MA5下方)"
    assert _evaluate_ma_trend(82.0, 80.0, 85.0, 90.0, 100.0) == "全空头排列(价在MA5上方)"
    assert _evaluate_volume_price_pattern(3.5, 0.5) == "大涨缩量"

    up_series = pd.Series([100.0] * 19 + [120.0])
    down_series = pd.Series([100.0] * 19 + [80.0])
    assert _evaluate_bollinger_status(up_series, float(up_series.mean())) == "位于上轨上方"
    assert _evaluate_bollinger_status(down_series, float(down_series.mean())) == "位于下轨下方"


def test_analyst_prompts_avoid_leading_words():
    from fin_arbiter.research.analysts.fundamental import FUNDAMENTAL_ANALYST_SYSTEM_PROMPT
    from fin_arbiter.research.analysts.technical import TECHNICAL_ANALYST_SYSTEM_PROMPT

    forbidden = ("避免", "防止", "建议", "警惕", "勿")
    for name, prompt in (
        ("TECHNICAL_ANALYST_SYSTEM_PROMPT", TECHNICAL_ANALYST_SYSTEM_PROMPT),
        ("FUNDAMENTAL_ANALYST_SYSTEM_PROMPT", FUNDAMENTAL_ANALYST_SYSTEM_PROMPT),
    ):
        hits = [w for w in forbidden if w in prompt]
        assert not hits, f"{name} contains leading words: {hits}"
