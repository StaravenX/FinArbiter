"""Tests for news_data tools."""

import pandas as pd

from fin_arbiter.core.schema import NewsFact
from fin_arbiter.research.data.news_data import fetch_news_fact


def _make_mock_positive_news_df() -> pd.DataFrame:
    """构造包含利好催化剂的模拟新闻。"""
    return pd.DataFrame(
        [
            {
                "新闻标题": "宁德时代与全球知名车企签订战略投资与扩产合作协议",
                "文章来源": "财联社",
                "发布时间": "2026-10-15 10:00:00",
            },
            {
                "新闻标题": "动力电池技术取得重大突破，能量密度显著提升",
                "文章来源": "证券时报",
                "发布时间": "2026-10-14 15:30:00",
            },
        ]
    )


def _make_mock_risk_notices_df() -> pd.DataFrame:
    """构造包含风险警示的模拟公告。"""
    return pd.DataFrame(
        [
            {
                "公告标题": "关于持股5%以上股东拟减持股份计划的预披露公告",
                "公告类型": "持股变动",
                "公告日期": "2026-10-12",
            },
            {
                "公告标题": "关于控股股东部分股份质押及解押的公告",
                "公告类型": "融资公告",
                "公告日期": "2026-10-10",
            },
        ]
    )


def _make_mock_researches_df() -> pd.DataFrame:
    """构造券商研报数据。"""
    return pd.DataFrame(
        [
            {
                "报告名称": "行业龙头壁垒稳固，海外市场扩展超预期",
                "东财评级": "买入",
                "机构": "中信证券",
                "日期": "2026-10-11",
            }
        ]
    )


def test_fetch_news_fact_positive_and_risk():
    """测试包含催化与风险事件的综合场景。"""
    df_news = _make_mock_positive_news_df()
    df_notices = _make_mock_risk_notices_df()
    df_research = _make_mock_researches_df()

    fact = fetch_news_fact(
        stock_code="300750",
        df_news=df_news,
        df_notices=df_notices,
        df_researches=df_research,
        as_of_date="2026-10-15",
    )

    assert isinstance(fact, NewsFact)
    assert fact.stock_code == "300750"
    assert fact.as_of_date == "2026-10-15"
    assert len(fact.headline_summaries) == 2
    assert len(fact.official_announcements) == 2
    assert len(fact.industry_macro_events) == 1

    # 验证启发式分类
    assert fact.has_positive_catalyst is True
    assert fact.has_risk_warning is True
    assert len(fact.positive_catalysts) >= 2  # 投资/扩产/突破/买入
    assert len(fact.risk_warnings) >= 2  # 减持/质押
    assert "主要事件:" in fact.summary
    assert "最新公告:" in fact.summary


def test_fetch_news_fact_neutral_and_empty():
    """测试空事件时的安全兜底。"""
    fact = fetch_news_fact(
        stock_code="600519",
        df_news=[],
        df_notices=[],
        df_researches=[],
        as_of_date="2026-10-15",
    )

    assert fact.stock_code == "600519"
    assert fact.has_positive_catalyst is False
    assert fact.has_risk_warning is False
    assert len(fact.headline_summaries) == 0
    assert "近期暂无高权重资讯" in fact.summary
