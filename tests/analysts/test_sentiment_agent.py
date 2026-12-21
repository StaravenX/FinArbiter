"""Tests for SentimentAnalystAgent."""

from unittest.mock import MagicMock

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from fin_arbiter.core.schema import SentimentFact, SentimentInterpretation
from fin_arbiter.research.analysts.sentiment import (
    SentimentAnalyst,
    SentimentAnalystAgent,
)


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
        summary="标的 300750 交易日 2026-10-15：当日主力净流入 +9025.14 万元；近3日主力累计净流入 -10702.96 万元。",
    )


def test_sentiment_agent_reason_mock(sample_sentiment_fact):
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "SentimentInterpretation",
                    "args": {
                        "stock_code": "300750",
                        "trade_date": "2026-10-15",
                        "main_force_intent": "当日主力单日逆势净买入9025万元，但近3日累计净流出超1亿元，呈现脉冲式资金试探。",
                        "retail_divergence": "近3日散户资金持续承接净买入超1亿元，与近3日主力净撤离形成负向剪刀差。",
                        "market_heat_cycle": "全市场人气排名第18位，但较前日回落3位，情绪面处于热度分歧降温期。",
                        "bullish_signals": [
                            "当日主力资金由流出转为净流入9025万元，出现短期抵抗信号",
                            "全市场人气依然维持在前20名较高热度区间",
                        ],
                        "bearish_signals": [
                            "近3日主力资金整体净流出1.07亿元，中短期流向偏弱",
                            "散户近3日持续接盘，筹码稳定性有所稀释",
                            "所属板块整体资金承压净流出",
                        ],
                        "summary": "单日主力试探性回流难掩近3日主力净撤离与散户接盘格局。",
                    },
                    "id": "call_sent",
                    "type": "tool_call",
                }
            ],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured

    agent = SentimentAnalystAgent(model=mock_model)
    report = agent.reason(sample_sentiment_fact)

    assert isinstance(report, SentimentInterpretation)
    assert report.stock_code == "300750"
    assert "9025" in report.main_force_intent
    assert len(report.bullish_signals) == 2
    assert len(report.bearish_signals) == 3
    assert not hasattr(report, "trading_action")


def test_sentiment_analyst_analyze():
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
    fact = SentimentAnalyst.analyze(
        stock_code="600000",
        flow_data=mock_flows,
        df_lhb=pd.DataFrame(),
    )
    assert fact.stock_code == "600000"
    assert fact.main_net_inflow_1d == 1000.0


def test_sentiment_multiframe_5d_and_20d_and_prompt(monkeypatch):
    mock_flows = [
        {
            "opendate": f"2026-10-{20 - i:02d}",
            "trade": "100.0",
            "netamount": str(10_000_000.0 if i < 3 else -2_000_000.0),
            "ratioamount": "0.02" if i < 3 else "-0.01",
            "cate_na": "0.0",
            "cate_ra": "0.0",
        }
        for i in range(6)
    ]
    fact = SentimentAnalyst.analyze(
        stock_code="600000",
        flow_data=mock_flows,
        df_lhb=pd.DataFrame(),
    )
    assert fact.main_net_inflow_1d == 1000.0
    assert fact.main_net_inflow_3d == 3000.0
    assert fact.main_net_inflow_5d == 2600.0
    assert fact.main_inflow_days_5d == 3
    assert fact.main_inflow_pct_5d == pytest.approx(0.8, abs=1e-2)
    assert fact.main_net_inflow_20d == 2400.0

    captured: dict = {}

    def _fake_gen(**kwargs):
        captured.update(kwargs)
        return SentimentInterpretation(
            stock_code="600000",
            trade_date="2026-10-20",
            main_force_intent="多周期分析",
            retail_divergence="无明显背离",
            market_heat_cycle="温和",
            bullish_signals=[],
            bearish_signals=[],
            summary="测试摘要",
        )

    monkeypatch.setattr("fin_arbiter.research.analysts.sentiment.generate_structured_output", _fake_gen)
    SentimentAnalystAgent(model=MagicMock()).reason(fact)
    assert "当日主力净流入" in captured["user_prompt"]
    assert "近3日主力净流入" in captured["user_prompt"]
    assert "近5日主力净流入" in captured["user_prompt"]
    assert "近20日主力净流入" in captured["user_prompt"]
    assert "净流入天数 3 天" in captured["user_prompt"]
    assert "两融净买入(5日/20日)" in captured["user_prompt"]
    for word in ("避免", "防止", "建议", "警惕", "勿"):
        assert word not in captured["system_prompt"]
