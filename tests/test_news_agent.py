"""Tests for NewsAnalystAgent."""

from unittest.mock import MagicMock

import pytest

from fin_arbiter.analysts.news import (
    NewsAnalystAgent,
    analyze_news,
)
from fin_arbiter.core.schema import NewsFact, NewsInterpretation


@pytest.fixture
def sample_news_fact() -> NewsFact:
    return NewsFact(
        stock_code="300750",
        as_of_date="2026-10-15",
        headline_summaries=[
            "[财联社 2026-10-15] 宁德时代成功注册“宁的易购”商标",
            "[财联社 2026-10-13] 宁德时代：拟出资4亿元参与投资上海时代宸远创投基金",
        ],
        official_announcements=[
            "[投资设立公司 2026-10-14] 宁德时代:关于参与投资的基金完成私募投资基金备案的公告",
            "[其他 2026-10-15] 宁德时代:H股公告(翌日披露报表)",
        ],
        industry_macro_events=[
            "[国信证券 2026-10-09] 评级:增持 观点:A股估值分析：极端悲观情景下的盈利推演",
            "[爱建证券 2026-10-09] 评级:买入 观点:首次覆盖：盈利下行担忧被放大，技术领先+规模优势铸就高性价比",
        ],
        positive_catalysts=[
            "[财联社 2026-10-13] 宁德时代：拟出资4亿元参与投资上海时代宸远创投基金",
            "[爱建证券 2026-10-09] 评级:买入 观点:首次覆盖：盈利下行担忧被放大，技术领先+规模优势铸就高性价比",
        ],
        risk_warnings=[],
        upcoming_calendar_events=[],
        has_positive_catalyst=True,
        has_risk_warning=False,
        summary="标的 300750 截至基准日 2026-10-15：抓取核心新闻 2 条，官方公告 2 条，机构研报 2 篇；正面催化事件 2 项，潜在排雷警示 0 项；主要事件: [财联社 2026-10-15] 宁德时代成功注册商标；最新公告: [投资设立公司 2026-10-14] 参与投资的基金完成备案。",
    )


def test_news_agent_reason_mock(sample_news_fact):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content="""
```json
{
    "stock_code": "300750",
    "as_of_date": "2026-10-15",
    "macro_policy_impact": "新能源动力与储能电池受国家双碳转型支持，产业链地位稳固，主流券商给予增持及买入评级，行业基本盘平稳。",
    "company_announcement_impact": "出资4亿元参与设立时代宸远创投基金并快速完成备案，彰显公司围绕产业链上下游前沿技术的资本赋能意图。",
    "catalysts_and_risks": "产业基金设立强化前沿生态协同为正面催化，近期未现减持质押等监管警示，合规风险较低。",
    "bullish_signals": [
        "出资4亿元参与投资创投基金完成备案，深化前沿生态孵化",
        "主流券商密集覆盖并给予买入/增持评级，估值性价比获得认可",
        "近期无大额减持与质押风险警示公告"
    ],
    "bearish_signals": [
        "券商研报提示行业阶段性盈利增速有所放缓",
        "创投基金投资收益存在周期性不确定性"
    ],
    "summary": "消息面整体偏暖，公司通过设立产业基金强化生态布局，券商评级维持积极，近期未现重大合规与排雷警示事件。"
}
```
"""
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_resp

    agent = NewsAnalystAgent(client=mock_client)
    report = agent.reason(sample_news_fact)

    assert isinstance(report, NewsInterpretation)
    assert report.stock_code == "300750"
    assert "时代宸远" in report.company_announcement_impact
    assert len(report.bullish_signals) == 3
    assert len(report.bearish_signals) == 2
    assert not hasattr(report, "trading_action")


def test_news_agent_consult_mock(sample_news_fact):
    mock_client = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [
        MagicMock(
            message=MagicMock(
                content="宁德时代出资4亿元投资创投基金主要目的是前瞻性布局储能与锂电新技术生态，资金规模占其庞大现金流比重极小，对经营流动性的影响较小。"
            )
        )
    ]
    mock_client.chat.completions.create.return_value = mock_resp

    agent = NewsAnalystAgent(client=mock_client)
    ans = agent.consult(
        fact=sample_news_fact,
        query="公司设立时代宸远创投基金对其主业有什么影响？",
    )

    assert "4亿元" in ans
    assert "创投基金" in ans


def test_analyze_news_convenience_function():
    mock_news = [{"title": "测试新闻", "source": "测试来源", "date": "2026-10-15"}]
    fact = analyze_news(
        stock_code="600519",
        df_news=mock_news,
        df_notices=[],
        df_researches=[],
    )
    assert fact.stock_code == "600519"
    assert len(fact.headline_summaries) == 1
