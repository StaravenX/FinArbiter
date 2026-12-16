"""中文联网资讯检索与 Point-in-Time 时间窗过滤模块。"""

from __future__ import annotations

import re
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import Any, Literal, Protocol
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests
from pydantic import BaseModel, Field

from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import (
    ExecutionControlSignal,
    check_execution_active,
    emit_tool_progress,
    get_current_tool_call,
)

_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_WEB_SEARCH_TIMEOUT = 15.0
_MAX_FACT_CHARS = 480
_MAX_OUTPUT_FACTS = 8
_WHITESPACE_RE = re.compile(r"\s+")
_ZH_DATE_RE = re.compile(r"(20\d{2}|19\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_SEP_DATE_RE = re.compile(r"(20\d{2}|19\d{2})[-/](\d{1,2})[-/](\d{1,2})")
_COMPACT_DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})(\d{2})(\d{2})\b")

FactCategory = Literal[
    "NEWS",
    "REPORT",
    "ANNOUNCEMENT",
    "INDUSTRY",
    "COMPANY_EVENT",
    "POLICY",
    "SUPPLY_CHAIN",
    "OTHER",
]

_DEFAULT_URLS: dict[str, str] = {
    "eastmoney": "https://mkapi2.dfcfs.com/finskillshub/api/claw/news-search",
    "baidu": "https://qianfan.baidubce.com/v2/ai_search/web_search",
    "bocha": "https://api.bochaai.com/v1/web-search",
}

_EASTMONEY_TYPE_MAP: dict[str, FactCategory] = {
    "REPORT": "REPORT",
    "ANNOUNCEMENT": "ANNOUNCEMENT",
}


class WebSearchUnavailableError(RuntimeError):
    """联网检索服务未配置或请求失败异常。"""


class RawSearchHit(BaseModel):
    """原始网页检索命中条目。"""

    title: str = Field(default="")
    url: str = Field(default="")
    snippet: str = Field(default="")
    source: str = Field(default="")
    published_date: str | None = Field(default=None, description="标准化发布日期 YYYY-MM-DD")
    category: FactCategory = Field(default="NEWS")


class ExtractedWebFact(BaseModel):
    """按时间窗过滤与清洗去重后的联网检索摘要条目。"""

    event_date: str = Field(default="未知", description="事件发生日期 YYYY-MM-DD 或 '未知'")
    category: FactCategory = Field(default="NEWS", description="资讯类别")
    fact: str = Field(..., min_length=1, description="清洗裁剪后的标题与摘要正文")
    source: str = Field(default="", description="信源站点或发布方")
    url: str = Field(default="", description="原文链接")


class WebSearchResult(BaseModel):
    """联网资讯检索最终产物。"""

    query: str
    provider: str
    start_date: str | None = None
    end_date: str | None = None
    raw_hit_count: int = 0
    time_filtered_out: int = 0
    facts: list[ExtractedWebFact] = Field(default_factory=list)
    summary: str = Field(default="")
    limitations: list[str] = Field(default_factory=list)


class SearchProvider(Protocol):
    """联网搜索源适配器协议。"""

    provider_name: str

    def search(
        self,
        query: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        max_results: int = 8,
    ) -> list[RawSearchHit]:
        """执行检索并返回原始命中列表。"""


def _normalize_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _extract_host(url: str) -> str:
    try:
        return urlparse(url).netloc or ""
    except ValueError:
        return ""


_URL_SEP_DATE_RE = re.compile(r"(?:^|[/_-])(20\d{2}|19\d{2})[-/_](\d{1,2})[-/_](\d{1,2})(?=$|[/_.-])")
_URL_SLASH_MMDD_RE = re.compile(r"/(20\d{2}|19\d{2})/(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?=$|[/_.-])")
_URL_COMPACT_DATE_RE = re.compile(
    r"/(?:[a-zA-Z]{0,2})(20\d{2}|19\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?=$|[/_.-]|[A-Za-z])"
)


def _extract_date_from_url(url: str) -> date | None:
    """从 URL 路径段兜底提取发布日期，忽略查询参数与主机端口。"""
    if not url:
        return None
    try:
        path = urlparse(url).path
    except ValueError:
        return None
    if not path:
        return None

    for pattern in (_URL_SEP_DATE_RE, _URL_SLASH_MMDD_RE, _URL_COMPACT_DATE_RE):
        if m := pattern.search(path):
            try:
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                return None
    return None


def parse_published_date(raw: Any) -> date | None:
    """将各类发布时间表达解析为日历日期，失败返回 None。"""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, datetime):
        return raw.astimezone(_SHANGHAI_TZ).date() if raw.tzinfo else raw.date()
    if isinstance(raw, date):
        return raw

    text = str(raw).strip()
    if not text:
        return None

    if isinstance(raw, (int, float)) or re.fullmatch(r"\d{10,13}(?:\.\d+)?", text):
        ts = float(raw) if isinstance(raw, (int, float)) else float(text)
        if not isfinite(ts) or ts <= 0:
            return None
        if ts > 1e12:
            ts /= 1000.0
        try:
            return datetime.fromtimestamp(ts, tz=_SHANGHAI_TZ).date()
        except (OverflowError, OSError, ValueError):
            return None

    for pattern in (_SEP_DATE_RE, _ZH_DATE_RE, _COMPACT_DATE_RE):
        if m := pattern.search(text):
            try:
                return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            except ValueError:
                return None

    try:
        dt = parsedate_to_datetime(text)
        return dt.astimezone(_SHANGHAI_TZ).date() if dt.tzinfo else dt.date()
    except (TypeError, ValueError, IndexError):
        return None


def _request_json(
    url: str,
    *,
    headers: dict[str, str],
    json_body: dict[str, Any],
    provider_label: str,
) -> dict[str, Any]:
    check_execution_active()
    try:
        resp = requests.request(
            "POST",
            url,
            headers=headers,
            json=json_body,
            timeout=_WEB_SEARCH_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
    except ExecutionControlSignal:
        raise
    except (requests.RequestException, ValueError) as exc:
        raise WebSearchUnavailableError(f"{provider_label} 检索请求失败: {exc}") from exc

    if not isinstance(data, dict):
        raise WebSearchUnavailableError(f"{provider_label} 返回格式异常")
    return data


def _baidu_recency_filter(start_date: date | None) -> str | None:
    if start_date is None:
        return None
    days_ago = (datetime.now(_SHANGHAI_TZ).date() - start_date).days
    if days_ago <= 7:
        return "week"
    if days_ago <= 31:
        return "month"
    if days_ago <= 183:
        return "semiyear"
    if days_ago <= 366:
        return "year"
    # 超过 1 年的历史 PIT 窗口不传 recency 过滤器，避免近端窗口提前截断历史条目
    return None


class HttpSearchProvider:
    """统一 HTTP 中文联网搜索适配器（支持 Eastmoney / Baidu / Bocha）。"""

    def __init__(self, provider_name: str, api_key: str, base_url: str = "") -> None:
        key = provider_name.strip().lower()
        if key not in _DEFAULT_URLS:
            raise WebSearchUnavailableError(f"不支持的联网检索提供方: {provider_name}")
        clean_key = api_key.strip()
        if not clean_key:
            raise WebSearchUnavailableError(f"使用 {key} 搜索必须配置 WEB_SEARCH_API_KEY")

        self.provider_name = key
        self.api_key = clean_key
        self.base_url = base_url.strip() or _DEFAULT_URLS[key]

    def _build_request(
        self,
        query: str,
        *,
        start_date: date | None,
        end_date: date | None,
        max_results: int,
    ) -> tuple[dict[str, str], dict[str, Any]]:
        if self.provider_name == "eastmoney":
            return (
                {"Content-Type": "application/json", "apikey": self.api_key},
                {"query": query},
            )
        if self.provider_name == "baidu":
            body: dict[str, Any] = {
                "messages": [{"role": "user", "content": query}],
                "edition": "standard",
                "search_source": "baidu_search_v2",
                "resource_type_filter": [{"type": "web", "top_k": max_results}],
            }
            if recency := _baidu_recency_filter(start_date):
                body["search_recency_filter"] = recency
            return (
                {"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
                body,
            )

        bocha_body: dict[str, Any] = {"query": query, "summary": True, "count": max_results}
        if start_date is not None:
            eff_end = end_date or datetime.now(_SHANGHAI_TZ).date()
            bocha_body["freshness"] = (
                start_date.isoformat()
                if start_date == eff_end
                else f"{start_date.isoformat()}..{eff_end.isoformat()}"
            )
        return (
            {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            bocha_body,
        )

    def _parse_response(self, data: dict[str, Any], *, max_results: int) -> list[RawSearchHit]:
        if self.provider_name == "eastmoney":
            status = data.get("status")
            if status not in (0, None):
                msg = data.get("message") or f"status={status}"
                raise WebSearchUnavailableError(f"Eastmoney 检索返回异常: {msg}")
            d1 = data.get("data") if isinstance(data.get("data"), dict) else {}
            d2 = d1.get("data") if isinstance(d1.get("data"), dict) else {}
            llm_resp = d2.get("llmSearchResponse") if isinstance(d2.get("llmSearchResponse"), dict) else {}
            raw_items = llm_resp.get("data")
        elif self.provider_name == "baidu":
            if data.get("code") and "references" not in data:
                msg = data.get("message") or f"code={data.get('code')}"
                raise WebSearchUnavailableError(f"Baidu 检索返回异常: {msg}")
            raw_items = data.get("references")
        else:
            inner = data.get("data") if isinstance(data.get("data"), dict) else data
            pages = inner.get("webPages") if isinstance(inner.get("webPages"), dict) else {}
            raw_items = pages.get("value")

        items = raw_items if isinstance(raw_items, list) else []
        hits: list[RawSearchHit] = []
        for item in items[:max_results]:
            if not isinstance(item, dict):
                continue
            if self.provider_name == "eastmoney":
                url = str(item.get("jumpUrl") or item.get("url") or "").strip()
                title = _normalize_whitespace(str(item.get("title") or ""))
                snippet = _normalize_whitespace(str(item.get("content") or item.get("trunk") or ""))
                source = str(item.get("insName") or item.get("source") or _extract_host(url)).strip()
                pub = parse_published_date(item.get("date")) or _extract_date_from_url(url)
                info_type = str(item.get("informationType") or "").strip().upper()
                category: FactCategory = _EASTMONEY_TYPE_MAP.get(info_type, "NEWS")
            elif self.provider_name == "baidu":
                url = str(item.get("url") or "").strip()
                title = _normalize_whitespace(str(item.get("title") or ""))
                snippet = _normalize_whitespace(str(item.get("content") or item.get("snippet") or ""))
                source = str(item.get("website") or _extract_host(url)).strip()
                pub = (
                    parse_published_date(item.get("date"))
                    or _extract_date_from_url(url)
                    or parse_published_date(snippet[:160])
                )
                category = "NEWS"
            else:
                url = str(item.get("url") or "").strip()
                title = _normalize_whitespace(str(item.get("name") or item.get("title") or ""))
                snippet = _normalize_whitespace(
                    str(item.get("summary") or item.get("content") or item.get("snippet") or "")
                )
                source = str(item.get("siteName") or item.get("source") or _extract_host(url)).strip()
                pub = (
                    next(
                        (
                            d
                            for v in (item.get("datePublished"), item.get("dateLastCrawled"))
                            if (d := parse_published_date(v))
                        ),
                        None,
                    )
                    or _extract_date_from_url(url)
                    or parse_published_date(snippet[:160])
                )
                category = "NEWS"

            hits.append(
                RawSearchHit(
                    title=title,
                    url=url,
                    snippet=snippet,
                    source=source,
                    published_date=pub.isoformat() if pub else None,
                    category=category,
                )
            )
        return hits

    def search(
        self,
        query: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        max_results: int = 8,
    ) -> list[RawSearchHit]:
        headers, body = self._build_request(
            query,
            start_date=start_date,
            end_date=end_date,
            max_results=max_results,
        )
        data = _request_json(
            self.base_url,
            headers=headers,
            json_body=body,
            provider_label=self.provider_name.capitalize(),
        )
        return self._parse_response(data, max_results=max_results)


def is_web_search_configured() -> bool:
    """判断当前是否配置了可用的联网检索后端与 API Key。"""
    api_key = settings.web_search_api_key.strip()
    if not api_key:
        return False
    provider = settings.web_search_provider.strip().lower() or "eastmoney"
    return provider in _DEFAULT_URLS


def build_default_search_provider() -> SearchProvider:
    """依据配置推断并构造联网检索后端。"""
    provider = settings.web_search_provider.strip().lower()
    api_key = settings.web_search_api_key.strip()
    base_url = settings.web_search_base_url.strip()

    if not provider:
        if not api_key:
            raise WebSearchUnavailableError(
                "未配置联网检索后端（请设置 WEB_SEARCH_PROVIDER 与 WEB_SEARCH_API_KEY）"
            )
        provider = "eastmoney"

    return HttpSearchProvider(provider_name=provider, api_key=api_key, base_url=base_url)


def filter_hits_by_date_window(
    hits: list[RawSearchHit],
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    strict_pit: bool = False,
    today: date | None = None,
) -> tuple[list[RawSearchHit], int]:
    """按时间窗与 Point-in-Time 规则过滤网页结果、去重并按日期降序排列。"""
    ref_today = today or datetime.now(_SHANGHAI_TZ).date()
    require_known_date = end_date is not None and (strict_pit or end_date < ref_today)

    kept: list[RawSearchHit] = []
    seen_keys: set[str | tuple[str, str]] = set()
    filtered_out = 0

    for hit in hits:
        norm_url = hit.url.strip()
        norm_title = _normalize_whitespace(hit.title)
        norm_snippet = _normalize_whitespace(hit.snippet)
        dedup_key: str | tuple[str, str] = norm_url if norm_url else (norm_title, norm_snippet[:80])
        if dedup_key and dedup_key in seen_keys:
            continue

        pub = parse_published_date(hit.published_date)
        if pub is None:
            if require_known_date:
                filtered_out += 1
                continue
        else:
            if start_date is not None and pub < start_date:
                filtered_out += 1
                continue
            if end_date is not None and pub > end_date:
                filtered_out += 1
                continue

        if dedup_key:
            seen_keys.add(dedup_key)
        kept.append(
            hit.model_copy(
                update={
                    "title": norm_title,
                    "snippet": norm_snippet,
                    "url": norm_url,
                    "published_date": pub.isoformat() if pub else None,
                }
            )
        )

    kept.sort(key=lambda h: h.published_date or "", reverse=True)
    return kept, filtered_out


def _build_facts_from_hits(hits: list[RawSearchHit], *, limit: int) -> list[ExtractedWebFact]:
    facts: list[ExtractedWebFact] = []
    cap = max(1, min(limit, _MAX_OUTPUT_FACTS))
    for hit in hits:
        title = _normalize_whitespace(hit.title)
        snippet = _normalize_whitespace(hit.snippet)
        if title and snippet:
            body = f"{title}：{snippet}"
        else:
            body = title or snippet
        if not body:
            continue
        if len(body) > _MAX_FACT_CHARS:
            body = body[: _MAX_FACT_CHARS - 3] + "..."
        facts.append(
            ExtractedWebFact(
                event_date=hit.published_date or "未知",
                category=hit.category,
                fact=body,
                source=hit.source or _extract_host(hit.url) or "未知来源",
                url=hit.url,
            )
        )
        if len(facts) >= cap:
            break
    return facts


def format_web_search_summary(result: WebSearchResult) -> str:
    """将 WebSearchResult 渲染为面向模型与终端的简洁摘要。"""
    window = ""
    if result.start_date or result.end_date:
        window = f"（时间窗: {result.start_date or '不限'} ~ {result.end_date or '不限'}）"
    lines = [f"【联网资讯检索: {result.query}】{window} 来源={result.provider}"]
    if result.summary:
        lines.append(result.summary)
    if result.facts:
        for item in result.facts:
            lines.append(f"- [{item.event_date}][{item.category}] {item.fact}（来源: {item.source}）")
    else:
        lines.append("未检索到符合时间条件的联网资讯。")
    if result.time_filtered_out > 0:
        lines.append(f"已按时间窗过滤 {result.time_filtered_out} 条越界或缺少日期的记录。")
    for note in result.limitations:
        lines.append(f"注意: {note}")
    return "\n".join(lines)


def run_web_fact_search(
    query: str,
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    max_results: int = 8,
    strict_pit: bool = False,
    provider: SearchProvider | None = None,
) -> WebSearchResult:
    """执行联网检索、时间窗过滤去重与原文摘要直出的完整流程。"""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("联网检索关键词 query 不能为空")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("检索起止日期无效：start_date 不能晚于 end_date")

    check_execution_active()
    active_provider = provider or build_default_search_provider()
    effective_limit = max(1, min(max_results, 15))
    raw_hits = active_provider.search(
        clean_query,
        start_date=start_date,
        end_date=end_date,
        max_results=effective_limit,
    )
    kept_hits, filtered_out = filter_hits_by_date_window(
        raw_hits,
        start_date=start_date,
        end_date=end_date,
        strict_pit=strict_pit,
    )
    facts = _build_facts_from_hits(kept_hits, limit=min(effective_limit, _MAX_OUTPUT_FACTS))
    summary = (
        f"检索到 {len(facts)} 条符合时间条件的联网资讯摘要。"
        if facts
        else "未检索到符合时间条件的联网资讯。"
    )
    result = WebSearchResult(
        query=clean_query,
        provider=active_provider.provider_name,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        raw_hit_count=len(raw_hits),
        time_filtered_out=filtered_out,
        facts=facts,
        summary=summary,
        limitations=[],
    )
    scope = get_current_tool_call()
    if scope is not None and scope.tool_name != "web_search":
        emit_tool_progress(
            sub_stage="web_search_done",
            stage="联网检索",
            message=f"联网检索「{result.query}」命中 {len(result.facts)} 条事实",
            data={
                "card": {
                    "type": "web_search_facts",
                    "query": result.query,
                    "provider": result.provider,
                    "start_date": result.start_date,
                    "end_date": result.end_date,
                    "facts": [f.model_dump(mode="json") for f in result.facts],
                    "limitations": list(result.limitations),
                }
            },
        )
    return result
