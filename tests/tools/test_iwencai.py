"""同花顺问财 OpenAPI 数据增强客户端单元测试。"""

from unittest.mock import MagicMock

import pytest

from fin_arbiter.research.data.iwencai import IwencaiClient


def _mock_resp(status_code: int, payload: dict) -> MagicMock:
    resp = MagicMock(status_code=status_code)
    resp.json.return_value = payload
    resp.raise_for_status = MagicMock()
    return resp


def test_iwencai_disabled_skips_http_requests(monkeypatch: pytest.MonkeyPatch):
    """未配置 API Key 时禁用，不发起任何 HTTP 请求。"""
    client = IwencaiClient(api_key="")
    post_mock = MagicMock()
    monkeypatch.setattr("fin_arbiter.research.data.iwencai.requests.post", post_mock)

    assert client.is_enabled is False
    assert client.search("300308", channel="announcement", skill_id="announcement-search") is None
    assert client.query2data("300308", skill_id="event-data") is None
    assert client.fetch_news_bundle("300308") is None
    assert client.fetch_fundamental_enrichment("300308") is None
    assert client.fetch_sentiment_enrichment("300308") is None
    post_mock.assert_not_called()


def test_iwencai_search_filters_future_dates_and_caches(monkeypatch: pytest.MonkeyPatch):
    """验证时间戳解析、as_of_date 防未来函数过滤与 TTL 缓存命中。"""
    client = IwencaiClient(api_key="test-key", cache_ttl_seconds=600)
    post_mock = MagicMock(
        return_value=_mock_resp(
            200,
            {
                "status_code": 0,
                "data": [
                    {"title": "历史回购公告", "summary": "上限600元回购。", "publish_time": 1763942400, "source_original": "巨潮资讯"},
                    {"title": "未来公告", "summary": "应被过滤。", "publish_date": "2026-12-31"},
                ],
            },
        )
    )
    monkeypatch.setattr("fin_arbiter.research.data.iwencai.requests.post", post_mock)

    first = client.search("300308 公告", channel="announcement", skill_id="announcement-search", as_of_date="2026-12-01")
    second = client.search("300308 公告", channel="announcement", skill_id="announcement-search", as_of_date="2026-12-01")

    assert first is not None and len(first) == 1
    assert first[0]["date"] == "2025-11-24"
    assert second == first
    assert post_mock.call_count == 1


def test_iwencai_rate_limit_cooldown_isolated_by_skill(monkeypatch: pytest.MonkeyPatch):
    """验证 429 仅使对应 skill_id 冷却，不影响其他 skill。"""
    client = IwencaiClient(api_key="test-key")
    post_mock = MagicMock(
        side_effect=lambda url, headers=None, json=None, timeout=None: (
            _mock_resp(429, {"status_code": 429})
            if (headers or {}).get("X-Claw-Skill-Id") == "announcement-search"
            else _mock_resp(200, {"status_code": 0, "data": [{"title": "机构研报", "summary": "买入", "publish_date": "2026-11-30"}]})
        )
    )
    monkeypatch.setattr("fin_arbiter.research.data.iwencai.requests.post", post_mock)

    assert client.search("300308", channel="announcement", skill_id="announcement-search") is None
    assert client.search("300308", channel="announcement", skill_id="announcement-search") is None
    reports = client.search("300308", channel="report", skill_id="research-report-search")

    assert reports is not None and len(reports) == 1
    assert post_mock.call_count == 2


def test_iwencai_enrichment_parsers(monkeypatch: pytest.MonkeyPatch):
    """验证消息包、基本面与资金两融增强字段的统一解析。"""
    client = IwencaiClient(api_key="test-key")
    payloads = {
        "event-data": {
            "status_code": 0,
            "columns": [{"key": "实际解禁股数", "unit": "股"}],
            "datas": [{"股票代码": "300308.SZ", "最新公告日": "20260908", "实际解禁股数": 2274825.0}],
        },
        "industry-data": {
            "status_code": 0,
            "columns": [{"key": "总户数[20261201]", "unit": "户"}],
            "datas": [{"所属同花顺二级行业": "通信设备", "市盈率行业中值": 38.518, "总户数[20261201]": 237107.0, "主营产品": ["高速光通信模块"]}],
        },
        "institution-research": {
            "status_code": 0,
            "columns": [],
            "datas": [{"研究机构": "国盛证券", "原始评级": "买入", "预测净利润中值[20261231]": 33694000000.0}],
        },
        "market-data": {
            "status_code": 0,
            "columns": [],
            "datas": [{"主力资金流向": "-263230000", "融资余额": 15880000000.0, "融资净买入额[20261130]": 87000000.0, "融资净买入额[20261127]": -27000000.0}],
        },
    }

    def _fake_post(url, headers=None, json=None, timeout=None):
        sid = (headers or {}).get("X-Claw-Skill-Id")
        if url.endswith("/v1/comprehensive/search"):
            return _mock_resp(200, {"status_code": 0, "data": [{"title": f"{sid}标题", "summary": f"{sid}摘要", "publish_date": "2026-11-30"}]})
        return _mock_resp(200, payloads[sid])

    monkeypatch.setattr("fin_arbiter.research.data.iwencai.requests.post", _fake_post)

    news_bundle = client.fetch_news_bundle("300308", as_of_date="2026-12-01")
    assert news_bundle is not None and "实际解禁股数" in news_bundle["upcoming_calendar_events"][0]

    fund_extra = client.fetch_fundamental_enrichment("300308")
    assert fund_extra is not None
    assert fund_extra["industry"] == "通信设备"
    assert fund_extra["industry_pe_median"] == 38.52
    assert "高速光通信模块" in fund_extra["governance_and_business"]
    assert "336.94亿元" in fund_extra["consensus_summary"]

    sent_extra = client.fetch_sentiment_enrichment("300308")
    assert sent_extra == {
        "main_net_inflow_1d_wan": -26323.0,
        "margin_balance_bn": 158.8,
        "margin_net_buy_3d_wan": 6000.0,
        "trade_date": "2026-11-30",
        "summary_line": "最新融资余额 158.80 亿元，近2日融资净买入 +6000.00 万元，问财主力资金流向 -26323.00 万元",
    }


def test_iwencai_news_bundle_single_news_call_cleans_source_and_filters_stale(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证资讯采掘单次并发合并新闻与归因、清洗过长来源名并按日期倒序剔除过期旧文与旧研报。"""
    client = IwencaiClient(api_key="test-key")
    news_search_calls = 0

    def _fake_post(url, headers=None, json=None, timeout=None):
        nonlocal news_search_calls
        sid = (headers or {}).get("X-Claw-Skill-Id")
        if url.endswith("/v1/comprehensive/search"):
            if sid == "news-search":
                news_search_calls += 1
                return _mock_resp(
                    200,
                    {
                        "status_code": 0,
                        "data": [
                            {
                                "title": "旧归因报道",
                                "summary": "应被90天过滤",
                                "publish_date": "2024-10-25",
                                "source_original": "新浪财经",
                            },
                            {
                                "title": "海外算力产业链整理",
                                "summary": "英伟达链动态",
                                "publish_date": "2026-11-26",
                                "source_original": "这是一个错误塞入正文导致长度超过二十个字的网页原始内容而不是媒体来源名称",
                                "data_source": "财联社",
                            },
                            {
                                "title": "常规新闻",
                                "summary": "公司最新动态",
                                "publish_date": "2026-12-07",
                                "source_original": "证券时报",
                            },
                        ],
                    },
                )
            if sid == "research-report-search":
                return _mock_resp(
                    200,
                    {
                        "status_code": 0,
                        "data": [
                            {"title": "两年前旧研报", "summary": "过时目标价", "publish_date": "2025-08-28"},
                            {"title": "近期深度研报", "summary": "28年订单可见", "publish_date": "2026-11-01"},
                        ],
                    },
                )
            return _mock_resp(200, {"status_code": 0, "data": []})
        return _mock_resp(200, {"status_code": 0, "columns": [], "datas": []})

    monkeypatch.setattr("fin_arbiter.research.data.iwencai.requests.post", _fake_post)

    bundle = client.fetch_news_bundle("300308", as_of_date="2026-12-08")
    assert news_search_calls == 1
    assert bundle is not None
    assert len(bundle["headline_summaries"]) == 2
    # 按日期倒序排列且清洗脏来源
    assert bundle["headline_summaries"][0].startswith("[证券时报 2026-12-07] 常规新闻")
    assert bundle["headline_summaries"][1].startswith("[财联社 2026-11-26] 海外算力产业链整理")
    assert len(bundle["industry_macro_events"]) == 1
    assert "近期深度研报" in bundle["industry_macro_events"][0]


def test_iwencai_fetch_global_indices_dedups_and_skips_incomplete(monkeypatch: pytest.MonkeyPatch):
    """验证外盘指数查询跳过缺失行并对同名多代码指数去重。"""
    client = IwencaiClient(api_key="test-key")
    payload = {
        "status_code": 0,
        "columns": [],
        "datas": [
            {"指数代码": "HSI.GI", "指数简称": "恒生指数", "收盘价[20261208]": "22552.780", "涨跌幅[20261208]": 0.899},
            {"指数代码": "HSI.HK", "指数简称": "恒生指数", "收盘价[20261208]": "22552.78", "涨跌幅[20261208]": 0.90},
            {"指数代码": "@CCO.NQI", "指数简称": "纳斯达克综指"},
            {"指数代码": "IXIC.GI", "指数简称": "纳斯达克综指", "收盘价": "23826.040", "涨跌幅": -1.492},
        ],
    }
    monkeypatch.setattr(
        "fin_arbiter.research.data.iwencai.requests.post",
        lambda *args, **kwargs: _mock_resp(200, payload),
    )

    indices = client.fetch_global_indices()
    assert indices == [
        "恒生指数: 22552.78 (+0.90%)",
        "纳斯达克综指: 23826.04 (-1.49%)",
    ]
