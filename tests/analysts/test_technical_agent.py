"""Tests for TechnicalAnalystAgent."""

from unittest.mock import MagicMock

import pytest

from fin_arbiter.analysts.technical import TechnicalAnalystAgent
from fin_arbiter.core.schema import TechnicalFact, TechnicalInterpretation


@pytest.fixture
def sample_fact() -> TechnicalFact:
    return TechnicalFact(
        stock_code="600519",
        trade_date="2026-10-14",
        current_price=1680.0,
        pct_change_1d=1.5,
        pct_change_5d=3.2,
        pct_change_20d=-1.0,
        ma5=1670.0,
        ma10=1660.0,
        ma20=1650.0,
        ma60=1620.0,
        bias_ma20=1.82,
        ma_trend="短期多头(依托10日线)",
        turnover_rate=0.85,
        vol_ratio_5d=1.25,
        volume_price_pattern="放量上涨",
        rsi_14=58.5,
        macd_signal="零轴上方金叉",
        bollinger_status="中轨与上轨间运行",
        recent_20d_low=1620.0,
        recent_20d_high=1710.0,
        atr_14_pct=2.1,
        chart_path=None,
        summary="短期多头(依托10日线)，现价1680.0元；RSI=58.5，MACD金叉；近20日价格区间[1620.0, 1710.0]元。",
    )


def test_agent_reason_mock(sample_fact):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content="""
```json
{
    "stock_code": "600519",
    "trade_date": "2026-10-14",
    "trend_state": "短期多头修复阶段",
    "volume_price_analysis": "温和放量上涨，量能与均线呈健康配合，暂无量价背离征兆。",
    "bullish_signals": ["均线呈短期多头依托10日线发散", "MACD零轴上方金叉形成放量共振"],
    "bearish_signals": ["接近前期阻力位1710元可能遇阻", "若收盘跌破10日均线1660元则短期多头形态证伪"],
    "key_supports": [1660.0, 1620.0],
    "key_resistances": [1710.0, 1750.0],
    "breakdown_level": 1645.0,
    "summary": "标的现价站上MA5/MA10/MA20，短期走势偏强，关键防守参考1645-1660元区间。"
}
```
"""
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_resp

    agent = TechnicalAnalystAgent(client=mock_client)
    report = agent.reason(sample_fact)

    assert isinstance(report, TechnicalInterpretation)
    assert report.stock_code == "600519"
    assert report.trend_state == "短期多头修复阶段"
    assert report.breakdown_level == 1645.0
    assert len(report.bullish_signals) == 2
    assert len(report.bearish_signals) == 2
    assert not hasattr(report, "tactical_advice")


def test_agent_consult_mock(sample_fact):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content="技术面看，茅台当前未破位，均线呈短期多头形态；但作为分析师我不直接提供买卖建议，最终操作需结合基本面与评估结果层统筹。"
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_resp

    agent = TechnicalAnalystAgent(client=mock_client)
    ans = agent.consult(sample_fact, "茅台破位了吗？现在能买吗？")

    assert "茅台当前未破位" in ans
    assert "不直接提供买卖建议" in ans
