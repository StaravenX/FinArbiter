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
    assert len(fact.headline_summaries) == 0
    assert "近期暂无高权重资讯" in fact.summary


def test_fetch_news_fact_hithink_and_ftshare_live_and_pit(monkeypatch):
    """验证同花顺异动归因/新闻/公告/专题与 FtShare 外盘/排雷整合，且历史基准日严守 PIT。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import fin_arbiter.research.data.news_data as news_mod

    news_mod._global_cache.clear()
    monkeypatch.setattr(news_mod.hithink_client, "_explicit_api_key", "ht-key")
    monkeypatch.setattr(news_mod.ftshare_client, "_explicit_api_key", "ft-key")
    monkeypatch.setattr(
        news_mod.hithink_client,
        "fetch_anomaly_analysis",
        lambda code, begin, end, limit=5: [
            {"date": end, "tag": "大涨", "content": "CPO板块修复反弹", "keywords": ["CPO"]}
        ],
    )
    news_calls = 0

    def _fake_stock_news(code, limit=5):
        nonlocal news_calls
        news_calls += 1
        return [{"date": "2026-12-19", "source": "中国证券报", "title": "光模块反弹", "summary": "主力抢筹"}]

    topic_calls = 0

    def _fake_topics(limit=5):
        nonlocal topic_calls
        topic_calls += 1
        return ["[深度专题 2026-12-18] 美光财报（传导链: HBM产能售罄->估值透支）"]

    monkeypatch.setattr(news_mod.hithink_client, "fetch_stock_news", _fake_stock_news)
    monkeypatch.setattr(news_mod.hithink_client, "fetch_hot_topics", _fake_topics)
    monkeypatch.setattr(
        news_mod.hithink_client,
        "fetch_stock_notices",
        lambda code, limit=5, as_of_date=None: [{"date": as_of_date or "2026-12-18", "category": "公告", "title": "回购注销完成"}],
    )
    monkeypatch.setattr(
        news_mod.ftshare_client,
        "fetch_risk_events",
        lambda code, as_of_date=None: ["[限售解禁 2027-01-10] 首发限售解禁，占总股本 2.00%"],
    )
    monkeypatch.setattr(
        news_mod.ftshare_client,
        "fetch_global_indices",
        lambda as_of_date=None: [f"纳斯达克: 24888.18 (+1.92%) ({as_of_date or '2026-12-18'})"],
    )
    monkeypatch.setattr(news_mod, "fetch_global_macro_flashes", lambda: ["[财联社 08:30] 快讯内容"])

    # 历史基准日：不调用实时个股新闻、热门专题与 7×24 快讯
    hist_fact = fetch_news_fact("300308", as_of_date="2026-10-15")
    assert news_calls == 0
    assert topic_calls == 0
    assert hist_fact.headline_summaries == ["[异动归因 2026-10-15 · 大涨] CPO板块修复反弹"]
    assert hist_fact.official_announcements == ["[公告 2026-10-15] 回购注销完成"]
    assert hist_fact.industry_macro_events == []
    assert hist_fact.global_macro_flashes == []
    assert hist_fact.global_market_snapshot == ["纳斯达克: 24888.18 (+1.92%) (2026-10-15)"]
    assert len(hist_fact.upcoming_calendar_events) == 1

    # 当日实时基准日：整合全通道
    news_mod._global_cache.clear()
    today_str = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")
    live_fact = fetch_news_fact("300308", as_of_date=today_str)
    assert news_calls == 1
    assert topic_calls == 1
    assert len(live_fact.headline_summaries) == 2
    assert len(live_fact.industry_macro_events) == 1
    assert live_fact.global_macro_flashes == ["[财联社 08:30] 快讯内容"]
    assert "外盘基准 1 项，全球快讯 1 条" in live_fact.summary


def test_fetch_global_macro_flashes_fallback_without_keyword_filter(monkeypatch):
    """验证 7×24 快讯源按序降级且保留全行业快讯，不做关键词过滤。"""
    import fin_arbiter.research.data.news_data as news_mod

    news_mod._global_cache.clear()
    monkeypatch.setattr(
        news_mod.ak,
        "stock_info_global_cls",
        lambda: (_ for _ in ()).throw(RuntimeError("cls unavailable")),
    )
    monkeypatch.setattr(
        news_mod.ak,
        "stock_info_global_ths",
        lambda: pd.DataFrame(
            [
                {
                    "标题": "美联储议息纪要释放偏鹰信号",
                    "内容": "市场下调明年降息预期。",
                    "发布时间": "2026-12-08 06:30:00",
                },
                {
                    "标题": "国内黄金消费迎旺季",
                    "内容": "【国内黄金消费迎旺季】近期金饰销量同比回升。",
                    "发布时间": "2026-12-08 09:15:00",
                },
            ]
        ),
    )

    flashes = news_mod.fetch_global_macro_flashes(max_items=10)
    assert len(flashes) == 2
    assert flashes[0] == "[同花顺 12-08 06:30] 美联储议息纪要释放偏鹰信号：市场下调明年降息预期。"
    assert flashes[1] == "[同花顺 12-08 09:15] 【国内黄金消费迎旺季】近期金饰销量同比回升。"


def test_fetch_stock_notices_backfills_from_ftshare_announcements(monkeypatch):
    import fin_arbiter.research.data.news_data as news_mod

    monkeypatch.setattr(news_mod.hithink_client, "_explicit_api_key", "ht-key")
    monkeypatch.setattr(news_mod.ftshare_client, "_explicit_api_key", "ft-key")
    monkeypatch.setattr(
        news_mod.hithink_client,
        "fetch_stock_notices",
        lambda code, limit=5, as_of_date=None: [{"date": "2026-04-08", "category": "公告", "title": "董事会决议"}],
    )
    monkeypatch.setattr(
        news_mod.ftshare_client,
        "fetch_stock_announcements",
        lambda code, as_of_date=None, lookback_days=30, limit=8: [
            {"date": "2026-04-08", "category": "board", "title": "董事会决议"},
            {"date": "2026-04-07", "category": "buyback", "title": "回购进展公告"},
        ],
    )

    notices = news_mod.fetch_stock_notices("300308", max_items=5, as_of_date="2026-04-09")
    assert len(notices) == 2
    assert [n["title"] for n in notices] == ["董事会决议", "回购进展公告"]


def test_fetch_news_fact_zero_key_akshare_fallback(monkeypatch):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import fin_arbiter.research.data.news_data as news_mod

    news_mod._global_cache.clear()
    monkeypatch.setattr(news_mod.hithink_client, "_explicit_api_key", "")
    monkeypatch.setattr(news_mod.ftshare_client, "_explicit_api_key", "")
    monkeypatch.setattr(
        news_mod.akshare_fallback_client,
        "fetch_stock_news",
        lambda code, limit=5: [{"date": "2026-12-27", "source": "东财", "title": "无Key新闻", "summary": "摘要"}],
    )
    monkeypatch.setattr(
        news_mod.akshare_fallback_client,
        "fetch_stock_notices",
        lambda code, limit=5, as_of_date=None: [{"date": "2026-12-20", "category": "公告", "title": "巨潮公告"}],
    )
    monkeypatch.setattr(
        news_mod.akshare_fallback_client,
        "fetch_global_indices",
        lambda as_of_date=None: ["纳斯达克: 25000.00 (+1.00%) (2026-12-26)"],
    )
    monkeypatch.setattr(news_mod, "fetch_global_macro_flashes", lambda: ["[财联社 09:00] 宏观快讯"])

    today_str = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")
    fact = fetch_news_fact("600519", as_of_date=today_str)
    assert len(fact.headline_summaries) == 1 and "无Key新闻" in fact.headline_summaries[0]
    assert fact.official_announcements == ["[公告 2026-12-20] 巨潮公告"]
    assert fact.global_market_snapshot == ["纳斯达克: 25000.00 (+1.00%) (2026-12-26)"]
    assert fact.global_macro_flashes == ["[财联社 09:00] 宏观快讯"]
