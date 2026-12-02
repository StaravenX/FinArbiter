"""联网客观事实检索、时间窗过滤与去观点化提炼单元测试。"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest
import requests
from langchain_core.messages import AIMessage

from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.core import config as config_module
from fin_arbiter.core.execution import ExecutionContext, TaskCancelledError, execution_context_scope
from fin_arbiter.research.data.web_search import (
    HttpSearchProvider,
    RawSearchHit,
    WebSearchUnavailableError,
    build_default_search_provider,
    distill_objective_facts,
    filter_hits_by_date_window,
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
        if "bochaai.com" in url:
            assert kwargs["headers"]["Authorization"] == "Bearer k1"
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
        if "tavily" in url:
            assert kwargs["json"]["start_date"] == "2026-10-01"
            assert kwargs["json"]["end_date"] == "2026-10-20"
            return _mock_response(
                {
                    "results": [
                        {
                            "title": "接口原生带日期",
                            "url": "https://tavily.example.com/b",
                            "content": "飞天批价稳定在 2200 元",
                            "published_date": "2026-10-12",
                        },
                        {
                            "title": "URL 连字符日期兜底",
                            "url": "https://news.sina.com.cn/c/2026-04-03/doc-123.shtml",
                            "content": "产能爬坡",
                            "published_date": None,
                        },
                        {
                            "title": "URL 紧凑路径日期兜底",
                            "url": "https://www.zqr.com.cn/20260402/c667.shtml",
                            "content": "新签订单",
                            "published_date": None,
                        },
                        {
                            "title": "URL 字母粘连日期兜底",
                            "url": "https://news.qq.com/rain/a/20260403A04X2B00",
                            "content": "渠道库存下降",
                            "published_date": None,
                        },
                        {
                            "title": "URL 年/月日格式兜底",
                            "url": "https://finance.example.com/news/2026/0403/1001.html",
                            "content": "分红预案",
                            "published_date": None,
                        },
                        {
                            "title": "忽略 query 参数与非法日期",
                            "url": "https://news.example.com/news/20260230/a.html?pub=2026-04-03",
                            "content": "无合法日期",
                            "published_date": None,
                        },
                    ]
                }
            )
        raise requests.ConnectionError("network down")

    monkeypatch.setattr("fin_arbiter.research.data.web_search.requests.request", _fake_request)

    bocha_hits = HttpSearchProvider("bocha", api_key="k1").search("茅台 产能")
    assert len(bocha_hits) == 1
    assert bocha_hits[0].published_date == "2026-10-10"
    assert bocha_hits[0].source == "证券时报"

    tavily = HttpSearchProvider("tavily", api_key="k2", base_url="https://proxy.example.com/tavily")
    assert tavily.base_url == "https://proxy.example.com/tavily"
    tavily_hits = tavily.search(
        "茅台 批价",
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 20),
    )
    assert [h.published_date for h in tavily_hits] == [
        "2026-10-12",
        "2026-04-03",
        "2026-04-02",
        "2026-04-03",
        "2026-04-03",
        None,
    ]
    assert tavily_hits[0].source == "tavily.example.com"

    with pytest.raises(WebSearchUnavailableError, match="检索请求失败"):
        HttpSearchProvider("bocha", api_key="k1", base_url="https://bad.local").search("err")

    with pytest.raises(WebSearchUnavailableError, match="不支持的联网检索提供方"):
        HttpSearchProvider("searxng", api_key="k1")

    with pytest.raises(WebSearchUnavailableError, match="必须配置 WEB_SEARCH_API_KEY"):
        HttpSearchProvider("tavily", api_key="   ")


def test_build_default_search_provider_selection(monkeypatch):
    monkeypatch.setattr(config_module.settings, "web_search_provider", "")
    monkeypatch.setattr(config_module.settings, "web_search_api_key", "")
    monkeypatch.setattr(config_module.settings, "web_search_base_url", "")
    with pytest.raises(WebSearchUnavailableError, match="未配置联网检索后端"):
        build_default_search_provider()

    monkeypatch.setattr(config_module.settings, "web_search_base_url", "https://custom.proxy/search")
    with pytest.raises(WebSearchUnavailableError, match="未配置联网检索后端"):
        build_default_search_provider()

    monkeypatch.setattr(config_module.settings, "web_search_api_key", "secret-key")
    monkeypatch.setattr(config_module.settings, "web_search_base_url", "")
    default_provider = build_default_search_provider()
    assert isinstance(default_provider, HttpSearchProvider)
    assert default_provider.provider_name == "bocha"
    assert default_provider.base_url == "https://api.bochaai.com/v1/web-search"

    monkeypatch.setattr(config_module.settings, "web_search_provider", "tavily")
    monkeypatch.setattr(config_module.settings, "web_search_base_url", "https://my-tavily-proxy.local/search")
    custom_tavily = build_default_search_provider()
    assert isinstance(custom_tavily, HttpSearchProvider)
    assert custom_tavily.provider_name == "tavily"
    assert custom_tavily.base_url == "https://my-tavily-proxy.local/search"

    monkeypatch.setattr(config_module.settings, "web_search_provider", "searxng")
    with pytest.raises(WebSearchUnavailableError, match="不支持的联网检索提供方"):
        build_default_search_provider()


def test_filter_hits_by_date_window_enforces_pit():
    hits = [
        RawSearchHit(title="历史内", url="https://a/1", published_date="2026-10-10"),
        RawSearchHit(title="重复", url="https://a/1", published_date="2026-10-10"),
        RawSearchHit(title="太早", url="https://a/2", published_date="2026-09-15"),
        RawSearchHit(title="未来穿越", url="https://a/3", published_date="2026-10-25"),
        RawSearchHit(title="无日期", url="https://a/4", published_date=None),
    ]

    # 历史窗口（end_date < today）或 strict_pit=True 时必须丢弃无日期文章与超期文章
    kept_hist, dropped_hist = filter_hits_by_date_window(
        hits,
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 15),
        today=date(2026, 11, 1),
    )
    assert [h.url for h in kept_hist] == ["https://a/1"]
    assert dropped_hist == 3

    # 实时窗口（end_date == today 且未启用 strict_pit）可保留无日期命中，仍过滤未来日期
    kept_live, dropped_live = filter_hits_by_date_window(
        hits,
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 20),
        strict_pit=False,
        today=date(2026, 10, 20),
    )
    assert [h.url for h in kept_live] == ["https://a/1", "https://a/4"]
    assert dropped_live == 2


def test_distill_objective_facts_validates_urls_dates_and_fallback():
    hits = [
        RawSearchHit(
            title="公司签订 10 亿元大单",
            url="https://news.example.com/real",
            snippet="公告签署 10 亿元供货协议，看多目标价 50 元",
            source="上证报",
            published_date="2026-10-10",
        )
    ]

    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "_DistilledFactsOutput",
                    "args": {
                        "facts": [
                            {
                                "event_date": "2026-10-10",
                                "category": "COMPANY_EVENT",
                                "fact": "公司签署 10 亿元年度供货协议。",
                                "source": "上证报",
                                "url": "https://news.example.com/real",
                            },
                            {
                                "event_date": "2026-10-10",
                                "category": "OTHER",
                                "fact": "大模型幻觉捏造的链接",
                                "source": "野鸡站",
                                "url": "https://hallucinated.example.com/fake",
                            },
                            {
                                "event_date": "2026-10-25",
                                "category": "OTHER",
                                "fact": "超期未来事件",
                                "source": "上证报",
                                "url": "https://news.example.com/real",
                            },
                        ],
                        "filtered_opinion_count": 1,
                        "summary": "已提炼签署供货协议的客观事实。",
                    },
                    "id": "call_distill",
                    "type": "tool_call",
                }
            ],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured

    facts, summary, limitations = distill_objective_facts(
        "大单",
        hits,
        end_date=date(2026, 10, 15),
        model=mock_model,
    )
    assert len(facts) == 1
    assert facts[0].url == "https://news.example.com/real"
    assert "供货协议" in summary
    assert any("过滤 1 条" in note for note in limitations)

    # 验证 ExecutionControlSignal 不被吞没
    cancelled_ctx = ExecutionContext(task_id="ws-cancel")
    cancelled_ctx.mark_cancelled()
    with execution_context_scope(cancelled_ctx), pytest.raises(TaskCancelledError):
        distill_objective_facts("大单", hits, model=mock_model)

    # LLM 调用普通异常时降级保留原始命中
    broken_model = MagicMock()
    broken_model.with_structured_output.side_effect = RuntimeError("llm down")
    fb_facts, _, fb_limits = distill_objective_facts("大单", hits, model=broken_model)
    assert len(fb_facts) == 1
    assert any("降级" in note for note in fb_limits)


def test_run_web_fact_search_with_custom_provider():
    provider = MagicMock()
    provider.provider_name = "custom"
    provider.search.return_value = [
        RawSearchHit(
            title="新建产线获批",
            url="https://example.com/p1",
            snippet="三期产线获环评批复，产能提升 30%",
            source="财联社",
            published_date="2026-10-05",
        )
    ]

    result = run_web_fact_search(
        "三期产线",
        start_date=date(2026, 10, 1),
        end_date=date(2026, 10, 10),
        strict_pit=True,
        provider=provider,
        use_llm=False,
    )
    assert result.provider == "custom"
    assert len(result.facts) == 1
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
