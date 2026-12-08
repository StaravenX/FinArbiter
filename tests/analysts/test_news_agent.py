"""Tests for NewsAnalystAgent."""

from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from fin_arbiter.core.schema import NewsFact, NewsInterpretation
from fin_arbiter.research.analysts.news import (
    NewsAnalyst,
    NewsAnalystAgent,
)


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
        upcoming_calendar_events=[],
        summary="标的 300750 截至基准日 2026-10-15：抓取核心新闻 2 条，官方公告 2 条，机构研报 2 篇。",
    )


def test_news_agent_reason_mock(sample_news_fact):
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "NewsInterpretation",
                    "args": {
                        "stock_code": "300750",
                        "as_of_date": "2026-10-15",
                        "macro_policy_impact": "新能源动力与储能电池受国家双碳转型支持，主流券商给予增持及买入评级。",
                        "company_announcement_impact": "出资4亿元参与设立时代宸远创投基金并快速完成备案，彰显资本赋能意图。",
                        "catalysts_and_risks": "产业基金设立强化前沿生态协同为正面催化，近期未现减持质押等监管警示。",
                        "bullish_signals": [
                            "出资4亿元参与投资创投基金完成备案，深化前沿生态孵化",
                            "主流券商密集覆盖并给予买入/增持评级",
                            "近期无大额减持与质押风险警示公告",
                        ],
                        "bearish_signals": [
                            "券商研报提示行业阶段性盈利增速有所放缓",
                            "创投基金投资收益存在周期性不确定性",
                        ],
                        "summary": "消息面整体偏暖，公司通过设立产业基金强化生态布局，近期未现重大风险警示。",
                    },
                    "id": "call_news",
                    "type": "tool_call",
                }
            ],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured

    agent = NewsAnalystAgent(model=mock_model)
    report = agent.reason(sample_news_fact)

    assert isinstance(report, NewsInterpretation)
    assert report.stock_code == "300750"
    assert "时代宸远" in report.company_announcement_impact
    assert len(report.bullish_signals) == 3
    assert len(report.bearish_signals) == 2
    assert not hasattr(report, "trading_action")


def test_news_analyst_analyze():
    mock_news = [{"title": "测试新闻", "source": "测试来源", "date": "2026-10-15"}]
    fact = NewsAnalyst.analyze(
        stock_code="600519",
        df_news=mock_news,
        df_notices=[],
        df_researches=[],
    )
    assert fact.stock_code == "600519"
    assert len(fact.headline_summaries) == 1


def test_news_agent_reason_injects_global_snapshot_and_flashes(monkeypatch, sample_news_fact):
    """验证 NewsAnalystAgent 将外盘基准与全球财经快讯注入模型提示词由模型自主筛选。"""
    import fin_arbiter.research.analysts.news as news_mod

    captured: dict[str, str] = {}

    def _fake_structured(system_prompt: str, user_prompt: str, response_model, model=None):
        captured["system_prompt"] = system_prompt
        captured["user_prompt"] = user_prompt
        return NewsInterpretation(
            stock_code=sample_news_fact.stock_code,
            as_of_date=sample_news_fact.as_of_date,
            macro_policy_impact="已筛选相关海外映射。",
            company_announcement_impact="正常。",
            catalysts_and_risks="关注海外流动性传导。",
            bullish_signals=[],
            bearish_signals=["纳斯达克回调引发板块情绪传导"],
            summary="完成解读",
        )

    monkeypatch.setattr(news_mod, "generate_structured_output", _fake_structured)
    fact = sample_news_fact.model_copy(
        update={
            "global_market_snapshot": ["纳斯达克综指: 23826.04 (-1.49%)"],
            "global_macro_flashes": ["[财联社 08:10] 英伟达盘后下跌影响算力链风险偏好"],
        }
    )

    agent = NewsAnalystAgent(model=MagicMock())
    report = agent.reason(fact)

    assert report.summary == "完成解读"
    assert "【核心外盘基准快照】" in captured["user_prompt"]
    assert "纳斯达克综指: 23826.04 (-1.49%)" in captured["user_prompt"]
    assert "【最新全球财经快讯】" in captured["user_prompt"]
    assert "英伟达盘后下跌影响算力链风险偏好" in captured["user_prompt"]
