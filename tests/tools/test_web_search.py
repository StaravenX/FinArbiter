"""中文联网资讯检索、时间窗过滤与摘要直出单元测试。"""

from __future__ import annotations

from datetime import date, timedelta
from unittest.mock import MagicMock

import pytest
import requests

from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.core import config as config_module
from fin_arbiter.research.data.web_search import (
    HttpSearchProvider,
    RawSearchHit,
    WebSearchUnavailableError,
    build_default_search_provider,
    filter_hits_by_date_window,
    is_web_search_configured,
    parse_published_date,
    run_web_fact_search,
)


def _mock_response(payload: dict, *, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    if status_code >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"HTTP {status_code}")
    else:
        resp.raise_for_status.return_value = None
    return resp


def test_parse_published_date_formats():
    assert parse_published_date("2026-10-15T09:30:00+08:00") == date(2026, 10, 15)
    assert parse_published_date("2026年3月5日") == date(2026, 3, 5)
    assert parse_published_date("2026/04/01") == date(2026, 4, 1)
    assert parse_published_date(1700000000) == date(2023, 11, 15)
    assert parse_published_date("暂无日期") is None


def test_providers_parse_and_error_handling(monkeypatch):
    def _fake_request(method, url, **kwargs):
        assert method == "POST"
        if "mkapi2.dfcfs.com" in url:
            assert kwargs["headers"]["apikey"] == "em-key"
            assert kwargs["json"] == {"query": "中际旭创"}
            if kwargs.get("json", {}).get("query") == "err":
                raise requests.ConnectionError("network down")
            return _mock_response(
                {
                    "status": 0,
                    "message": "ok",
                    "data": {
                        "data": {
                            "llmSearchResponse": {
                                "data": [
                                    {
                                        "title": "回购注销落地\n",
                                        "content": "完成 565 万股   回购注销",
                                        "date": "2026-12-08 15:31:20",
                                        "informationType": "NEWS",
                                        "source": "山东财经报道",
                                        "jumpUrl": "https://em.example.com/1",
                                    },
                                    {
                                        "title": "光模块行业深度",
                                        "content": "1.6T 需求持续放量",
                                        "date": "2026-12-01 09:00:00",
                                        "informationType": "REPORT",
                                        "insName": "中信证券",
                                        "jumpUrl": "",
                                    },
                                    {
                                        "title": "临时股东会决议公告",
                                        "trunk": "审议通过减资议案",
                                        "date": "2026-11-26 18:00:00",
                                        "informationType": "ANNOUNCEMENT",
                                        "source": "巨潮资讯",
                                    },
                                ]
                            }
                        }
                    },
                }
            )
        if "qianfan.baidubce.com" in url:
            assert kwargs["headers"]["Authorization"] == "Bearer bd-key"
            body = kwargs["json"]
            if body.get("search_recency_filter") == "error_case":
                return _mock_response({"code": 113, "message": "quota exceeded"})
            return _mock_response(
                {
                    "references": [
                        {
                            "title": "接口原生带日期",
                            "url": "https://bd.example.com/b",
                            "content": "纳斯达克延长交易时长",
                            "website": "东方财富网",
                            "date": "2026-12-06 19:18:00",
                        },
                        {
                            "title": "URL 日期兜底",
                            "url": "https://news.sina.com.cn/c/2026-04-03/doc-123.shtml",
                            "content": "产能爬坡",
                            "website": "新浪财经",
                            "date": "",
                        },
                        {
                            "title": "正文头部日期兜底",
                            "url": "https://www.stcn.com/article/p1.html",
                            "snippet": "证券时报网 2026-10-08 22:34 公告摘要",
                            "date": None,
                        },
                    ]
                }
            )
        if "bochaai.com" in url:
            assert kwargs["headers"]["Authorization"] == "Bearer k1"
            if kwargs["json"].get("freshness"):
                assert kwargs["json"]["freshness"] == "2026-10-01..2026-10-10"
            return _mock_response(
                {
                    "data": {
                        "webPages": {
                            "value": [
                                {
                                    "name": "茅台扩产项目投产",
                                    "url": "https://news.example.com/a",
                                    "summary": "新增基酒产能 1.2 万吨",
                                    "siteName": "证券时报",
                                    "datePublished": "2026-10-10T08:00:00+08:00",
                                }
                            ]
                        }
                    }
                }
            )
        raise requests.ConnectionError("network down")

    monkeypatch.setattr("fin_arbiter.research.data.web_search.requests.request", _fake_request)

    em_hits = HttpSearchProvider("eastmoney", api_key="em-key").search("中际旭创")
    assert len(em_hits) == 3
    assert [(h.category, h.source, h.published_date) for h in em_hits] == [
        ("NEWS", "山东财经报道", "2026-12-08"),
        ("REPORT", "中信证券", "2026-12-01"),
        ("ANNOUNCEMENT", "巨潮资讯", "2026-11-26"),
    ]
    assert em_hits[0].title == "回购注销落地"
    assert em_hits[0].snippet == "完成 565 万股 回购注销"
    assert em_hits[2].snippet == "审议通过减资议案"

    bd_provider = HttpSearchProvider("baidu", api_key="bd-key")
    today = date.today()
    bd_hits = bd_provider.search("美联储", start_date=today - timedelta(days=5), end_date=today)
    assert [h.published_date for h in bd_hits] == ["2026-12-06", "2026-04-03", "2026-10-08"]
    assert bd_hits[0].source == "东方财富网"
    assert bd_hits[2].source == "www.stcn.com"

    bocha_hits = HttpSearchProvider("bocha", api_key="k1").search(
        "茅台 产能",
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 10),
    )
    assert len(bocha_hits) == 1
    assert bocha_hits[0].published_date == "2026-10-10"
    assert bocha_hits[0].source == "证券时报"

    with pytest.raises(WebSearchUnavailableError, match="检索请求失败"):
        HttpSearchProvider("bocha", api_key="k1", base_url="https://bad.local").search("err")

    with pytest.raises(WebSearchUnavailableError, match="不支持的联网检索提供方"):
        HttpSearchProvider("tavily", api_key="k1")

    with pytest.raises(WebSearchUnavailableError, match="不支持的联网检索提供方"):
        HttpSearchProvider("searxng", api_key="k1")

    with pytest.raises(WebSearchUnavailableError, match="必须配置 WEB_SEARCH_API_KEY"):
        HttpSearchProvider("eastmoney", api_key="   ")


def test_eastmoney_and_baidu_api_error_and_recency_window(monkeypatch):
    captured_bodies: list[dict] = []

    def _fake_request(_method, url, **kwargs):
        captured_bodies.append(kwargs["json"])
        if "mkapi2.dfcfs.com" in url:
            return _mock_response({"status": 113, "message": "今日调用次数已达上限"})
        return _mock_response({"code": 336003, "message": "param error"})

    monkeypatch.setattr("fin_arbiter.research.data.web_search.requests.request", _fake_request)

    with pytest.raises(WebSearchUnavailableError, match="Eastmoney 检索返回异常"):
        HttpSearchProvider("eastmoney", api_key="em-key").search("中际旭创")

    today = date.today()
    bd = HttpSearchProvider("baidu", api_key="bd-key")
    with pytest.raises(WebSearchUnavailableError, match="Baidu 检索返回异常"):
        bd.search("宏观", start_date=today - timedelta(days=20), end_date=today)
    assert captured_bodies[-1]["search_recency_filter"] == "month"

    with pytest.raises(WebSearchUnavailableError, match="Baidu 检索返回异常"):
        bd.search("历史回放", start_date=today - timedelta(days=500), end_date=today - timedelta(days=400))
    assert "search_recency_filter" not in captured_bodies[-1]


def test_build_default_search_provider_and_configured_check(monkeypatch):
    monkeypatch.setattr(config_module.settings, "web_search_provider", "")
    monkeypatch.setattr(config_module.settings, "web_search_api_key", "")
    monkeypatch.setattr(config_module.settings, "web_search_base_url", "")
    assert is_web_search_configured() is False
    with pytest.raises(WebSearchUnavailableError, match="未配置联网检索后端"):
        build_default_search_provider()

    monkeypatch.setattr(config_module.settings, "web_search_base_url", "https://custom.proxy/search")
    with pytest.raises(WebSearchUnavailableError, match="未配置联网检索后端"):
        build_default_search_provider()

    monkeypatch.setattr(config_module.settings, "web_search_api_key", "secret-key")
    monkeypatch.setattr(config_module.settings, "web_search_base_url", "")
    assert is_web_search_configured() is True
    default_provider = build_default_search_provider()
    assert isinstance(default_provider, HttpSearchProvider)
    assert default_provider.provider_name == "eastmoney"
    assert default_provider.base_url == "https://mkapi2.dfcfs.com/finskillshub/api/claw/news-search"

    monkeypatch.setattr(config_module.settings, "web_search_provider", "baidu")
    monkeypatch.setattr(config_module.settings, "web_search_base_url", "https://my-baidu-proxy.local/search")
    assert is_web_search_configured() is True
    custom_baidu = build_default_search_provider()
    assert isinstance(custom_baidu, HttpSearchProvider)
    assert custom_baidu.provider_name == "baidu"
    assert custom_baidu.base_url == "https://my-baidu-proxy.local/search"

    monkeypatch.setattr(config_module.settings, "web_search_provider", "tavily")
    assert is_web_search_configured() is False
    with pytest.raises(WebSearchUnavailableError, match="不支持的联网检索提供方"):
        build_default_search_provider()


def test_filter_hits_by_date_window_enforces_pit_dedup_and_sort():
    hits = [
        RawSearchHit(title="较早命中", url="https://a/1", published_date="2026-10-05"),
        RawSearchHit(title="重复", url="https://a/1", published_date="2026-10-05"),
        RawSearchHit(title="最新命中", url="https://a/2", published_date="2026-10-12"),
        RawSearchHit(title="空URL条目", url="", snippet="同一段摘要", published_date="2026-10-10"),
        RawSearchHit(title="空URL条目", url="", snippet="同一段摘要", published_date="2026-10-10"),
        RawSearchHit(title="太早", url="https://a/3", published_date="2026-09-15"),
        RawSearchHit(title="未来穿越", url="https://a/4", published_date="2026-10-25"),
        RawSearchHit(title="无日期", url="https://a/5", published_date=None),
    ]

    # 历史窗口（end_date < today）或 strict_pit=True 时丢弃无日期与超期文章，并按日期降序排列
    kept_hist, dropped_hist = filter_hits_by_date_window(
        hits,
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 15),
        today=date(2026, 11, 1),
    )
    assert [h.title for h in kept_hist] == ["最新命中", "空URL条目", "较早命中"]
    assert dropped_hist == 3

    # 实时窗口（end_date == today 且未启用 strict_pit）可保留无日期命中，仍过滤未来日期
    kept_live, dropped_live = filter_hits_by_date_window(
        hits,
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 20),
        strict_pit=False,
        today=date(2026, 10, 20),
    )
    assert [h.title for h in kept_live] == ["最新命中", "空URL条目", "较早命中", "无日期"]
    assert dropped_live == 2


def test_run_web_fact_search_returns_cleaned_facts_without_llm():
    long_snippet = "三期产线获环评批复，产能提升 30%。" + ("详细条款" * 200)
    provider = MagicMock()
    provider.provider_name = "eastmoney"
    provider.search.return_value = [
        RawSearchHit(
            title="新建产线获批",
            url="https://example.com/p1",
            snippet=long_snippet,
            source="财联社",
            published_date="2026-10-05",
            category="ANNOUNCEMENT",
        )
    ]

    result = run_web_fact_search(
        "三期产线",
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 10),
        strict_pit=True,
        provider=provider,
    )
    assert result.provider == "eastmoney"
    assert len(result.facts) == 1
    assert result.facts[0].category == "ANNOUNCEMENT"
    assert result.facts[0].event_date == "2026-10-05"
    assert len(result.facts[0].fact) == 480
    assert result.facts[0].fact.endswith("...")
    assert "三期产线" in result.facts[0].fact


@pytest.mark.asyncio
async def test_executor_web_search_handles_unavailable_and_bad_dates():
    def _unavail(*_args, **_kwargs):
        raise WebSearchUnavailableError("未配置 API KEY")

    executor = DispatchToolExecutor(web_search_handler=_unavail)

    summary_bad, art_bad = await executor.web_search(query="芯片", start_date="2026/99/99")
    assert "日期格式无效" in summary_bad
    assert art_bad is None

    summary_unavail, art_unavail = await executor.web_search(query="芯片")
    assert "【联网检索不可用】" in summary_unavail
    assert art_unavail is None
