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


def test_fetch_news_fact_prefers_iwencai_and_falls_back_per_channel(monkeypatch):
    """验证启用同花顺时优先取商业源，空缺通道自动回退免费源并保留事件排雷。"""
    import fin_arbiter.research.data.news_data as news_mod

    monkeypatch.setattr(news_mod.iwencai_client, "_explicit_api_key", "test-key")
    monkeypatch.setattr(
        news_mod.iwencai_client,
        "fetch_news_bundle",
        lambda code, as_of_date=None: {
            "headline_summaries": ["[证券时报 2026-11-30] 同花顺实时资讯"],
            "official_announcements": [],
            "industry_macro_events": ["[同花顺研报 2026-11-29] 维持买入"],
            "upcoming_calendar_events": ["[事件排雷] 实际解禁股数:2274825股"],
        },
    )
    monkeypatch.setattr(
        news_mod,
        "fetch_stock_news",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("新闻命中问财时不应重复请求免费源")),
    )
    monkeypatch.setattr(
        news_mod,
        "fetch_stock_notices",
        lambda *args, **kwargs: [{"title": "免费兜底公告", "category": "回购", "date": "2026-11-28"}],
    )

    fact = fetch_news_fact(stock_code="300308", as_of_date="2026-12-01")

    assert fact.headline_summaries == ["[证券时报 2026-11-30] 同花顺实时资讯"]
    assert fact.official_announcements == ["[回购 2026-11-28] 免费兜底公告"]
    assert fact.industry_macro_events == ["[同花顺研报 2026-11-29] 维持买入"]
    assert fact.upcoming_calendar_events == ["[事件排雷] 实际解禁股数:2274825股"]
    assert "风险事件 1 条" in fact.summary


def test_fetch_global_market_snapshot_sina_primary_and_iwencai_fallback(monkeypatch):
    """验证外盘基准快照以新浪免费源为主（零问财额度）、不足时问财兜底并支持 TTL 缓存。"""
    from datetime import datetime
    from zoneinfo import ZoneInfo

    import fin_arbiter.research.data.news_data as news_mod

    news_mod._live_cache.clear()
    monkeypatch.setattr(news_mod.iwencai_client, "_explicit_api_key", "test-key")
    iw_calls = 0

    def _fake_iw_indices():
        nonlocal iw_calls
        iw_calls += 1
        return ["道琼斯工业平均: 50486.11 (+0.13%)", "纳斯达克综指: 23915.40 (+0.38%)"]

    monkeypatch.setattr(news_mod.iwencai_client, "fetch_global_indices", _fake_iw_indices)

    class _FullSinaResp:
        text = (
            'var hq_str_gb_ixic="纳斯达克,23826.04,-1.49,2026-12-08";\n'
            'var hq_str_gb_inx="标普500指数,7222.54,-1.02,2026-12-08";\n'
            'var hq_str_rt_hkHSI="HSI,恒生指数,0,0,0,0,22552.78,0,0.90";\n'
        )

        def raise_for_status(self):
            return None

    sina_calls = 0

    def _fake_get_full(self, url, **kwargs):
        nonlocal sina_calls
        sina_calls += 1
        return _FullSinaResp()

    monkeypatch.setattr(news_mod.requests.Session, "get", _fake_get_full)

    snap1 = news_mod.fetch_global_market_snapshot()
    snap2 = news_mod.fetch_global_market_snapshot()

    assert sina_calls == 1
    assert iw_calls == 0
    assert snap1 == snap2
    assert snap1 == [
        "纳斯达克: 23826.04 (-1.49%)",
        "标普500指数: 7222.54 (-1.02%)",
        "恒生指数: 22552.78 (+0.90%)",
    ]

    # 当新浪返回不足 3 项时触发问财补充，按核心标签去重
    news_mod._live_cache.clear()

    class _PartialSinaResp:
        text = 'var hq_str_gb_ixic="纳斯达克,23826.04,-1.49,2026-12-08";\n'

        def raise_for_status(self):
            return None

    monkeypatch.setattr(news_mod.requests.Session, "get", lambda self, url, **kw: _PartialSinaResp())
    merged = news_mod.fetch_global_market_snapshot()
    assert iw_calls == 1
    assert merged == [
        "纳斯达克: 23826.04 (-1.49%)",
        "道琼斯工业平均: 50486.11 (+0.13%)",
    ]

    # 历史基准日不拉取实时外盘与快讯（PIT 防穿越），当日基准日自动附带
    news_mod._live_cache.clear()
    monkeypatch.setattr(news_mod, "fetch_stock_news", lambda *a, **kw: [])
    monkeypatch.setattr(news_mod, "fetch_stock_notices", lambda *a, **kw: [])
    monkeypatch.setattr(news_mod, "fetch_stock_researches", lambda *a, **kw: [])
    monkeypatch.setattr(news_mod.iwencai_client, "fetch_news_bundle", lambda *a, **kw: {})
    monkeypatch.setattr(news_mod, "fetch_global_market_snapshot", lambda: ["纳斯达克: 23826.04 (-1.49%)"])
    monkeypatch.setattr(news_mod, "fetch_global_macro_flashes", lambda: ["[财联社 08:30] 快讯内容"])

    hist_fact = fetch_news_fact("300308", as_of_date="2026-10-15")
    assert hist_fact.global_market_snapshot == []
    assert hist_fact.global_macro_flashes == []

    today_str = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d")
    live_fact = fetch_news_fact("300308", as_of_date=today_str)
    assert live_fact.global_market_snapshot == ["纳斯达克: 23826.04 (-1.49%)"]
    assert live_fact.global_macro_flashes == ["[财联社 08:30] 快讯内容"]
    assert "外盘基准 1 项，全球快讯 1 条" in live_fact.summary


def test_fetch_global_macro_flashes_fallback_without_keyword_filter(monkeypatch):
    """验证 7×24 快讯源按序降级且保留全行业快讯，不做关键词过滤。"""
    import fin_arbiter.research.data.news_data as news_mod

    news_mod._live_cache.clear()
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
