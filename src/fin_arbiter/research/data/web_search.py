"""模型无关的联网客观事实检索、时间窗防穿越过滤与去观点化提炼模块。"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from typing import Any, Literal, Protocol
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import requests
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import ExecutionControlSignal, check_execution_active
from fin_arbiter.core.llm import generate_structured_output

logger = logging.getLogger(__name__)

_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_WEB_SEARCH_TIMEOUT = 15.0
_MAX_DISTILL_SNIPPET_CHARS = 1000
_MAX_DISTILLED_FACTS = 8
_ZH_DATE_RE = re.compile(r"(20\d{2}|19\d{2})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日")
_SEP_DATE_RE = re.compile(r"(20\d{2}|19\d{2})[-/](\d{1,2})[-/](\d{1,2})")
_COMPACT_DATE_RE = re.compile(r"\b(20\d{2}|19\d{2})(\d{2})(\d{2})\b")

FactCategory = Literal["INDUSTRY", "COMPANY_EVENT", "POLICY", "SUPPLY_CHAIN", "OTHER"]


class WebSearchUnavailableError(RuntimeError):
    """联网检索服务未配置或请求失败异常。"""


class RawSearchHit(BaseModel):
    """原始网页检索命中条目。"""

    title: str = Field(default="")
    url: str = Field(default="")
    snippet: str = Field(default="")
    source: str = Field(default="")
    published_date: str | None = Field(default=None, description="标准化发布日期 YYYY-MM-DD")


class ExtractedWebFact(BaseModel):
    """经去观点化提炼的可核验联网客观事实。"""

    event_date: str = Field(default="未知", description="事件发生日期 YYYY-MM-DD 或 '未知'")
    category: FactCategory = Field(default="OTHER", description="事实类别")
    fact: str = Field(..., min_length=1, description="客观事件或数据描述，剥离看多/看空观点")
    source: str = Field(default="", description="信源站点或发布方")
    url: str = Field(default="", description="可核验原文链接")


class WebSearchResult(BaseModel):
    """联网客观事实检索最终产物。"""

    query: str
    provider: str
    start_date: str | None = None
    end_date: str | None = None
    raw_hit_count: int = 0
    time_filtered_out: int = 0
    facts: list[ExtractedWebFact] = Field(default_factory=list)
    summary: str = Field(default="")
    limitations: list[str] = Field(default_factory=list)


class _DistilledFactItem(BaseModel):
    hit_index: int | None = Field(default=None, ge=1, description="对应原始条目序号 [1..N]")
    event_date: str = Field(default="未知", description="事件发生日期 YYYY-MM-DD 或 '未知'")
    category: FactCategory = Field(default="OTHER", description="事实类别")
    fact: str = Field(..., min_length=1, description="客观事件或数据描述，剥离看多/看空观点")
    source: str = Field(default="", description="信源站点或发布方")
    url: str = Field(default="", description="可核验原文链接")


class _DistilledFactsOutput(BaseModel):
    facts: list[_DistilledFactItem] = Field(default_factory=list)
    filtered_opinion_count: int = Field(default=0, ge=0)
    summary: str = Field(default="")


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
        """执行网页检索并返回原始命中列表。"""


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


_DEFAULT_URLS: dict[str, str] = {
    "bocha": "https://api.bochaai.com/v1/web-search",
    "tavily": "https://api.tavily.com/search",
}


class HttpSearchProvider:
    """统一 HTTP 联网搜索适配器（支持 Bocha / Tavily）。"""

    def __init__(self, provider_name: str, api_key: str, base_url: str = "") -> None:
        key = provider_name.strip().lower()
        if key not in _DEFAULT_URLS:
            raise WebSearchUnavailableError(f"不支持的联网检索提供方: {provider_name}")
        clean_key = api_key.strip()
        if not clean_key:
            raise WebSearchUnavailableError(f"使用 {key.capitalize()} 搜索必须配置 WEB_SEARCH_API_KEY")

        self.provider_name = key
        self.api_key = clean_key
        self.base_url = base_url.strip() or _DEFAULT_URLS[key]

    def search(
        self,
        query: str,
        *,
        start_date: date | None = None,
        end_date: date | None = None,
        max_results: int = 8,
    ) -> list[RawSearchHit]:
        is_bocha = self.provider_name == "bocha"
        if is_bocha:
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            }
            body: dict[str, Any] = {"query": query, "summary": True, "count": max_results}
        else:
            headers = {"Content-Type": "application/json"}
            body = {
                "api_key": self.api_key,
                "query": query,
                "max_results": max_results,
                "include_answer": False,
            }
            if start_date is not None:
                body["start_date"] = start_date.isoformat()
            if end_date is not None:
                body["end_date"] = end_date.isoformat()

        data = _request_json(
            self.base_url,
            headers=headers,
            json_body=body,
            provider_label=self.provider_name.capitalize(),
        )
        if is_bocha:
            inner = data.get("data") if isinstance(data.get("data"), dict) else data
            pages = inner.get("webPages") if isinstance(inner.get("webPages"), dict) else {}
            raw_items = pages.get("value")
        else:
            raw_items = data.get("results")
        items = raw_items if isinstance(raw_items, list) else []

        hits: list[RawSearchHit] = []
        for item in items[:max_results]:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "").strip()
            raw_dates = (
                (item.get("datePublished"), item.get("dateLastCrawled"))
                if is_bocha
                else (item.get("published_date"),)
            )
            pub = next((d for v in raw_dates if (d := parse_published_date(v))), None) or _extract_date_from_url(url)
            hits.append(
                RawSearchHit(
                    title=str(item.get("name") or item.get("title") or "").strip(),
                    url=url,
                    snippet=str(item.get("summary") or item.get("content") or item.get("snippet") or "").strip(),
                    source=str(item.get("siteName") or item.get("source") or _extract_host(url)).strip(),
                    published_date=pub.isoformat() if pub else None,
                )
            )
        return hits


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
        provider = "bocha"

    return HttpSearchProvider(provider_name=provider, api_key=api_key, base_url=base_url)


def filter_hits_by_date_window(
    hits: list[RawSearchHit],
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    strict_pit: bool = False,
    today: date | None = None,
) -> tuple[list[RawSearchHit], int]:
    """按时间窗与 Point-in-Time 规则过滤网页结果并按 URL 去重。"""
    ref_today = today or datetime.now(_SHANGHAI_TZ).date()
    require_known_date = end_date is not None and (strict_pit or end_date < ref_today)

    kept: list[RawSearchHit] = []
    seen_urls: set[str] = set()
    filtered_out = 0

    for hit in hits:
        norm_url = hit.url.strip()
        if norm_url and norm_url in seen_urls:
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

        if norm_url:
            seen_urls.add(norm_url)
        kept.append(
            hit.model_copy(update={"url": norm_url, "published_date": pub.isoformat() if pub else None})
        )

    return kept, filtered_out


_DISTILL_SYSTEM_PROMPT = """你是一名客观金融情报信息清洗员。
你的唯一任务是从原始网页搜索命中中提炼最多 8 条高信息量的可核验客观事件、数字、公告、订单、产能、上下游动向与政策变化。

【规则】：
1. 严禁输出任何网文情绪词、看多/看空观点、投资建议、买入/卖出呼吁、分析师主观目标价或情绪推测；
2. 纯情绪评论贴或无实质事实的网文直接丢弃并计入 filtered_opinion_count；相同事件合并去重；
3. 每条事实必须填写 hit_index（对应输入条目编号 [1]、[2]...），不得合并多个无关来源或编造编号；
4. event_date 优先从输入日期或正文披露的明确年月日提取（YYYY-MM-DD），无明确日期统一填 '未知'；
5. category 仅可选: INDUSTRY（行业供需景气）、COMPANY_EVENT（公司订单产能公告）、POLICY（监管宏观政策）、SUPPLY_CHAIN（上下游原料价格）、OTHER（其他）。"""


def _fallback_facts_from_hits(hits: list[RawSearchHit]) -> list[ExtractedWebFact]:
    facts: list[ExtractedWebFact] = []
    for hit in hits:
        body = f"{hit.title}：{hit.snippet}" if hit.title and hit.snippet else (hit.title or hit.snippet)
        if not body.strip():
            continue
        facts.append(
            ExtractedWebFact(
                event_date=hit.published_date or "未知",
                category="OTHER",
                fact=body.strip()[:220],
                source=hit.source or _extract_host(hit.url) or "未知来源",
                url=hit.url,
            )
        )
    return facts


def distill_objective_facts(
    query: str,
    hits: list[RawSearchHit],
    *,
    end_date: date | None = None,
    model: BaseChatModel | ChatOpenAI | Any | None = None,
    model_name: str | None = None,
    use_llm: bool = True,
) -> tuple[list[ExtractedWebFact], str, list[str]]:
    """将原始检索条目提炼为剥离观点情绪的客观事实清单，并校验日期与来源边界。"""
    if not hits:
        return [], "未检索到符合时间条件的可核验联网客观事实。", []

    limitations: list[str] = []
    if not use_llm:
        facts = _fallback_facts_from_hits(hits)
        summary = f"保留 {len(facts)} 条原始联网检索摘要（未启用模型去观点提炼）。"
        return facts, summary, limitations

    allowed_hits = {h.url: h for h in hits if h.url}
    lines = []
    for idx, hit in enumerate(hits, start=1):
        snippet = hit.snippet.strip()
        if len(snippet) > _MAX_DISTILL_SNIPPET_CHARS:
            snippet = snippet[:_MAX_DISTILL_SNIPPET_CHARS] + "..."
        lines.append(
            f"[{idx}] 日期={hit.published_date or '未知'} | 来源={hit.source or '未知'} | URL={hit.url}\n"
            f"标题={hit.title}\n摘要={snippet}"
        )
    user_prompt = (
        f"【检索主题】: {query}\n"
        f"{f'【截止日期上限】: {end_date.isoformat()}\n' if end_date else ''}\n"
        f"【原始检索条目】:\n" + "\n\n".join(lines)
    )

    try:
        distilled = generate_structured_output(
            system_prompt=_DISTILL_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=_DistilledFactsOutput,
            model=model,
            model_name=model_name or settings.quick_model,
            temperature=0.1,
            max_tokens=2048,
        )
    except ExecutionControlSignal:
        raise
    except Exception as exc:
        logger.warning("联网事实去观点化提炼失败，降级返回原始命中摘要: %s", exc)
        facts = _fallback_facts_from_hits(hits)
        limitations.append("模型去观点提炼失败，已降级展示原始网页摘要")
        return facts, f"检索到 {len(facts)} 条联网信息（模型提炼降级）。", limitations

    valid_facts: list[ExtractedWebFact] = []
    for item in distilled.facts:
        if len(valid_facts) >= _MAX_DISTILLED_FACTS:
            break
        matched_hit: RawSearchHit | None = None
        if item.hit_index is not None:
            if not 1 <= item.hit_index <= len(hits):
                continue
            matched_hit = hits[item.hit_index - 1]
            resolved_url = matched_hit.url
            resolved_source = matched_hit.source or item.source or _extract_host(resolved_url)
        else:
            if allowed_hits and item.url not in allowed_hits:
                continue
            matched_hit = allowed_hits.get(item.url)
            resolved_url = item.url
            resolved_source = item.source or (matched_hit.source if matched_hit else "")

        raw_date = item.event_date
        if (not raw_date or raw_date == "未知") and matched_hit is not None and matched_hit.published_date:
            raw_date = matched_hit.published_date
        parsed_ev_date = parse_published_date(raw_date)
        if end_date is not None and parsed_ev_date is not None and parsed_ev_date > end_date:
            continue
        clean_date = parsed_ev_date.isoformat() if parsed_ev_date else "未知"
        valid_facts.append(
            ExtractedWebFact(
                event_date=clean_date,
                category=item.category,
                fact=item.fact,
                source=resolved_source or "未知来源",
                url=resolved_url,
            )
        )

    if distilled.filtered_opinion_count > 0:
        limitations.append(f"已过滤 {distilled.filtered_opinion_count} 条偏观点/情绪类信息")

    if not valid_facts and distilled.filtered_opinion_count < len(hits):
        valid_facts = _fallback_facts_from_hits(hits[:6])
        limitations.append("模型提炼结果未命中有效条目索引，已降级展示原始网页摘要")

    summary = distilled.summary.strip() or f"提炼出 {len(valid_facts)} 条可核验客观事实。"
    return valid_facts, summary, limitations


def format_web_search_summary(result: WebSearchResult) -> str:
    """将 WebSearchResult 渲染为面向模型与终端的简洁客观摘要。"""
    window = ""
    if result.start_date or result.end_date:
        window = f"（时间窗: {result.start_date or '不限'} ~ {result.end_date or '不限'}）"
    lines = [f"【联网客观事实检索: {result.query}】{window} 来源={result.provider}"]
    if result.summary:
        lines.append(result.summary)
    if result.facts:
        for item in result.facts:
            lines.append(f"- [{item.event_date}][{item.category}] {item.fact}（来源: {item.source}）")
    else:
        lines.append("未获取符合条件的可核验客观事实。")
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
    max_results: int = 6,
    strict_pit: bool = False,
    provider: SearchProvider | None = None,
    model: BaseChatModel | ChatOpenAI | Any | None = None,
    use_llm: bool = True,
) -> WebSearchResult:
    """执行宽召回、时间窗硬过滤与去观点化客观事实提炼的完整流程。"""
    clean_query = query.strip()
    if not clean_query:
        raise ValueError("联网检索关键词 query 不能为空")
    if start_date is not None and end_date is not None and start_date > end_date:
        raise ValueError("检索起止日期无效：start_date 不能晚于 end_date")

    check_execution_active()
    active_provider = provider or build_default_search_provider()
    raw_hits = active_provider.search(
        clean_query,
        start_date=start_date,
        end_date=end_date,
        max_results=max(1, min(max_results, 15)),
    )
    kept_hits, filtered_out = filter_hits_by_date_window(
        raw_hits,
        start_date=start_date,
        end_date=end_date,
        strict_pit=strict_pit,
    )
    facts, summary, limitations = distill_objective_facts(
        clean_query,
        kept_hits,
        end_date=end_date,
        model=model,
        use_llm=use_llm,
    )
    return WebSearchResult(
        query=clean_query,
        provider=active_provider.provider_name,
        start_date=start_date.isoformat() if start_date else None,
        end_date=end_date.isoformat() if end_date else None,
        raw_hit_count=len(raw_hits),
        time_filtered_out=filtered_out,
        facts=facts,
        summary=summary,
        limitations=limitations,
    )
