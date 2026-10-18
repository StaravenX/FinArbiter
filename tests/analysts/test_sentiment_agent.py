"""Tests for SentimentAnalystAgent."""

from unittest.mock import MagicMock

import pytest

from fin_arbiter.analysts.sentiment import (
    SentimentAnalystAgent,
    analyze_sentiment,
)
from fin_arbiter.core.schema import SentimentFact, SentimentInterpretation


@pytest.fixture
def sample_sentiment_fact() -> SentimentFact:
    return SentimentFact(
        stock_code="300750",
        trade_date="2026-10-15",
        main_net_inflow_1d=9025.14,
        main_net_inflow_3d=-10702.96,
        main_inflow_pct_3d=-3.55,
        retail_net_inflow_3d=10702.96,
        margin_net_buy_3d=None,
        lhb_summary="近1个月未现身龙虎榜异动名单，交投以常规博弈为主",
        hot_rank=18,
        hot_rank_change=-3,
        sector_sentiment="所属板块当日主力净流入 -68613.55 万元，净流入占比 -0.62%",
        market_sentiment="BEARISH",
        summary="标的 300750 交易日 2026-10-15：当日主力净流入 +9025.14 万元；近3日主力累计净流入 -10702.96 万元(占比 -3.55%)，散户累计净流入 +10702.96 万元；情绪倾向 BEARISH；所属板块当日主力净流入 -68613.55 万元；近1个月未现身龙虎榜异动名单。全市场人气排名第 18 位。",
    )


def test_sentiment_agent_reason_mock(sample_sentiment_fact):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content="""
```json
{
    "stock_code": "300750",
    "trade_date": "2026-10-15",
    "main_force_intent": "当日主力单日逆势净买入9025万元，但近3日累计净流出超1亿元，呈现脉冲式资金试探。",
    "retail_divergence": "近3日散户资金持续承接净买入超1亿元，与近3日主力净撤离形成负向剪刀差，筹码短期有向散户分散倾向。",
    "market_heat_cycle": "全市场人气排名第18位，但较前日回落3位，叠加所属行业板块整体净流出6.8亿元，情绪面处于热度分歧降温期。",
    "bullish_signals": [
        "当日主力资金由流出转为净流入9025万元，出现短期抵抗信号",
        "全市场人气依然维持在前20名较高热度区间"
    ],
    "bearish_signals": [
        "近3日主力资金整体净流出1.07亿元，中短期流向偏弱",
        "散户近3日持续接盘，筹码稳定性有所稀释",
        "所属板块整体资金承压净流出"
    ],
    "summary": "单日主力试探性回流难掩近3日主力净撤离与散户接盘格局，情绪面面临板块协同流出与退潮分歧考验。"
}
```
"""
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_resp

    agent = SentimentAnalystAgent(client=mock_client)
    report = agent.reason(sample_sentiment_fact)

    assert isinstance(report, SentimentInterpretation)
    assert report.stock_code == "300750"
    assert "9025" in report.main_force_intent
    assert len(report.bullish_signals) == 2
    assert len(report.bearish_signals) == 3
    assert not hasattr(report, "trading_action")


def test_sentiment_agent_consult_mock(sample_sentiment_fact):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content="近3日散户累计净流入 1.07 亿元，而主力近3日净撤出 1.07 亿元，呈现典型的散户逆势接盘与主力减持剪刀差。"
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_resp

    agent = SentimentAnalystAgent(client=mock_client)
    ans = agent.consult(
        fact=sample_sentiment_fact,
        query="散户接盘情况严重吗？主力有没有出货？",
    )

    assert "1.07" in ans
    assert "散户" in ans


def test_analyze_sentiment_convenience_function():
    mock_flows = [
        {
            "opendate": "2026-10-15",
            "trade": "100.0",
            "netamount": "10000000.0",
            "ratioamount": "0.05",
            "cate_na": "0.0",
            "cate_ra": "0.0",
        }
    ]
    import pandas as pd

    fact = analyze_sentiment(
        stock_code="600000",
        flow_data=mock_flows,
        df_lhb=pd.DataFrame(),
    )
    assert fact.stock_code == "600000"
    assert fact.main_net_inflow_1d == 1000.0
