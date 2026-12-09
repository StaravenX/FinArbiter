"""消息与宏观政策数据采掘工具。对接权威新闻、官方公告与研报观点。"""

import logging
import re
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from math import isfinite
from threading import Lock
from typing import Any
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd
import requests

from fin_arbiter.research.analysts.schema import NewsFact
from fin_arbiter.research.data.iwencai import iwencai_client
from fin_arbiter.research.data.market_data import normalize_stock_code

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_LIVE_CACHE_TTL = 300.0
_live_cache_lock = Lock()
_live_cache: dict[str, tuple[float, list[str]]] = {}
_SINA_GLOBAL_INDEX_URL = "https://hq.sinajs.cn/list=gb_ixic,gb_inx,gb_dji,rt_hkHSI,rt_hkHSTECH"
_INDEX_TAGS: tuple[tuple[str, str], ...] = (
    ("gb_ixic", "纳斯达克"),
    ("gb_inx", "标普500"),
    ("gb_dji", "道琼斯"),
    ("rt_hkHSI", "恒生指数"),
    ("rt_hkHSTECH", "恒生科技"),
)


def _cached_list(key: str, loader: Callable[[], list[str]]) -> list[str]:
    now = time.monotonic()
    with _live_cache_lock:
        entry = _live_cache.get(key)
        if entry is not None and (now - entry[0]) < _LIVE_CACHE_TTL:
            return list(entry[1])
        _live_cache.pop(key, None)

    items = loader()
    if items:
        with _live_cache_lock:
            _live_cache[key] = (time.monotonic(), list(items))
    return items


def _is_historical_as_of(as_of_date: str | None) -> bool:
    if not as_of_date:
        return False
    try:
        target_day = date.fromisoformat(str(as_of_date).strip()[:10])
    except ValueError:
        return False
    return target_day < datetime.now(_SHANGHAI_TZ).date()


def _fetch_sina_global_indices() -> list[tuple[str, str]]:
    """从新浪免费行情接口拉取外盘核心基准指数最新点位与涨跌幅。"""
    session = requests.Session()
    session.trust_env = False
    try:
        resp = session.get(
            _SINA_GLOBAL_INDEX_URL,
            headers={
                "Referer": "https://finance.sina.com.cn",
                "User-Agent": "Mozilla/5.0",
            },
            timeout=5.0,
        )
        resp.raise_for_status()
        body = resp.text
    except Exception as exc:
        logger.debug("获取新浪外盘指数快照失败: %s", exc)
        return []

    parsed: list[tuple[str, str]] = []
    for sym, tag in _INDEX_TAGS:
        match = re.search(rf"hq_str_{re.escape(sym)}\s*=\s*\"([^\"]*)\"", body)
        if not match or not match.group(1):
            continue
        parts = match.group(1).split(",")
        try:
            if sym.startswith("gb_") and len(parts) >= 3:
                name, price, pct = parts[0].strip(), float(parts[1]), float(parts[2])
            elif sym.startswith("rt_hk") and len(parts) >= 9:
                name, price, pct = parts[1].strip(), float(parts[6]), float(parts[8])
            else:
                continue
        except ValueError:
            continue
        if name and isfinite(price) and isfinite(pct):
            parsed.append((tag, f"{name}: {price:.2f} ({pct:+.2f}%)"))
    return parsed


def _match_index_tag(text: str) -> str:
    for _, tag in _INDEX_TAGS:
        if tag in text:
            return tag
    return text.split(":", 1)[0].strip()


def fetch_global_market_snapshot() -> list[str]:
    """获取跨行业通用外盘基准指数最新快照（新浪免费接口为主、问财兜底）。"""

    def _load() -> list[str]:
        items = [text for _, text in _fetch_sina_global_indices()]
        if len(items) >= 3 or not iwencai_client.is_enabled:
            return items

        iw_items = iwencai_client.fetch_global_indices() or []
        if not items:
            return iw_items

        covered_tags = {_match_index_tag(text) for text in items}
        merged = list(items)
        for text in iw_items:
            tag = _match_index_tag(text)
            if tag not in covered_tags:
                covered_tags.add(tag)
                merged.append(text)
        return merged

    return _cached_list("global_market_snapshot", _load)


def _format_flash_row(row: Any, *, source_tag: str) -> str | None:
    """将不同 7×24 快讯源的 DataFrame 行统一清洗为精简电报条目。"""
    title = re.sub(r"\s+", " ", str(row.get("标题") or "")).strip()
    body = re.sub(r"\s+", " ", str(row.get("内容") or row.get("摘要") or "")).strip()

    if body and (not title or body.startswith((title, f"【{title}】"))):
        text = body
    elif title and body:
        text = f"{title}：{body}"
    else:
        text = title or body
    if not text:
        return None
    if len(text) > 140:
        text = text[:139] + "…"

    raw_date = str(row.get("发布日期") or "").strip()
    raw_time = str(row.get("发布时间") or row.get("时间") or "").strip()
    ts = f"{raw_date} {raw_time}".strip() if raw_date and ":" in raw_time else raw_time
    ts_match = re.search(r"(\d{2}-\d{2}\s+\d{2}:\d{2}|\d{2}:\d{2})", ts)
    label = f"{source_tag} {ts_match.group(1)}" if ts_match else source_tag
    return f"[{label}] {text}"


def fetch_global_macro_flashes(max_items: int = 20) -> list[str]:
    """拉取按时间倒序的 7×24 全球财经快讯流。"""
    limit = max(1, max_items)

    def _load() -> list[str]:
        sources: tuple[tuple[str, str], ...] = (
            ("stock_info_global_cls", "财联社"),
            ("stock_info_global_ths", "同花顺"),
            ("stock_info_global_em", "东财快讯"),
            ("stock_info_global_sina", "新浪7×24"),
        )
        for fn_name, tag in sources:
            fn = getattr(ak, fn_name, None)
            if fn is None:
                continue
            try:
                df = fn()
            except Exception as exc:
                logger.debug("拉取全球财经快讯 %s 失败: %s", fn_name, exc)
                continue
            if df is None or df.empty:
                continue

            flashes: list[str] = []
            seen: set[str] = set()
            for _, row in df.iterrows():
                formatted = _format_flash_row(row, source_tag=tag)
                if not formatted or formatted in seen:
                    continue
                seen.add(formatted)
                flashes.append(formatted)
                if len(flashes) >= limit:
                    break
            if flashes:
                return flashes
        return []

    return _cached_list(f"global_macro_flashes:{limit}", _load)


def fetch_stock_news(stock_code: str, max_items: int = 5) -> list[dict[str, Any]]:
    """获取标的权威财经新闻列表。

    Args:
        stock_code: 股票代码。
        max_items: 最多保留的新闻条数。

    Returns:
        包含标题、来源、发布时间的新闻字典列表。
    """
    clean_code = normalize_stock_code(stock_code)
    try:
        df_news = ak.stock_news_em(symbol=clean_code)
        if df_news is None or df_news.empty:
            return []
        items: list[dict[str, Any]] = []
        for _, row in df_news.head(max_items).iterrows():
            items.append(
                {
                    "title": str(row.get("新闻标题", "")),
                    "source": str(row.get("文章来源", "")),
                    "date": str(row.get("发布时间", ""))[:16],
                }
            )
        return items
    except Exception as exc:
        logger.debug("获取股票 %s 新闻异常: %s", clean_code, exc)
        return []


def fetch_stock_notices(
    stock_code: str,
    max_items: int = 5,
    days: int = 60,
) -> list[dict[str, Any]]:
    """获取标的近期官方公告列表。

    Args:
        stock_code: 股票代码。
        max_items: 最多保留的公告条数。
        days: 回溯天数。

    Returns:
        包含标题、类型、日期的公告字典列表。
    """
    clean_code = normalize_stock_code(stock_code)
    begin_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    try:
        df_notices = ak.stock_individual_notice_report(
            security=clean_code,
            begin_date=begin_date,
        )
        if df_notices is None or df_notices.empty:
            return []
        items: list[dict[str, Any]] = []
        for _, row in df_notices.head(max_items).iterrows():
            items.append(
                {
                    "title": str(row.get("公告标题", "")),
                    "category": str(row.get("公告类型", "")),
                    "date": str(row.get("公告日期", "")),
                }
            )
        return items
    except Exception as exc:
        logger.debug("获取股票 %s 公告异常: %s", clean_code, exc)
        return []


def fetch_stock_researches(
    stock_code: str,
    max_items: int = 3,
) -> list[dict[str, Any]]:
    """获取标的券商机构研报观点。

    Args:
        stock_code: 股票代码。
        max_items: 最多保留的研报条数。

    Returns:
        包含机构、报告名称、评级、日期的字典列表。
    """
    clean_code = normalize_stock_code(stock_code)
    try:
        df_research = ak.stock_research_report_em(symbol=clean_code)
        if df_research is None or df_research.empty:
            return []
        items: list[dict[str, Any]] = []
        for _, row in df_research.head(max_items).iterrows():
            items.append(
                {
                    "title": str(row.get("报告名称", "")),
                    "org": str(row.get("机构", "")),
                    "rating": str(row.get("东财评级", "")),
                    "date": str(row.get("日期", "")),
                }
            )
        return items
    except Exception as exc:
        logger.debug("获取股票 %s 研报异常: %s", clean_code, exc)
        return []


def fetch_news_fact(
    stock_code: str,
    df_news: pd.DataFrame | list[dict[str, Any]] | None = None,
    df_notices: pd.DataFrame | list[dict[str, Any]] | None = None,
    df_researches: pd.DataFrame | list[dict[str, Any]] | None = None,
    as_of_date: str | None = None,
    global_market_snapshot: list[str] | None = None,
    global_macro_flashes: list[str] | None = None,
) -> NewsFact:
    """提取消息、公告、行业宏观及实时外盘快讯客观事实。

    Args:
        stock_code: 股票代码。
        df_news: 可选的新闻数据(DataFrame 或字典列表)。
        df_notices: 可选的公告数据(DataFrame 或字典列表)。
        df_researches: 可选的研报数据(DataFrame 或字典列表)。
        as_of_date: 统计基准日(YYYY-MM-DD)。
        global_market_snapshot: 可选显式注入的外盘基准快照。
        global_macro_flashes: 可选显式注入的 7×24 全球财经快讯。

    Returns:
        结构化 NewsFact 实体。
    """
    clean_code = normalize_stock_code(stock_code)
    current_date = as_of_date or datetime.now().strftime("%Y-%m-%d")

    iw_bundle: dict[str, list[str]] = {}
    if (df_news is None or df_notices is None or df_researches is None) and iwencai_client.is_enabled:
        iw_bundle = iwencai_client.fetch_news_bundle(clean_code, as_of_date=as_of_date) or {}

    # 1. 新闻数据清洗
    headline_summaries: list[str] = []
    if df_news is not None:
        if isinstance(df_news, pd.DataFrame):
            for _, r in df_news.head(5).iterrows():
                headline_summaries.append(
                    f"[{r.get('文章来源', '资讯')} {str(r.get('发布时间', ''))[:10]}] {r.get('新闻标题', '')}"
                )
        else:
            for item in df_news[:5]:
                headline_summaries.append(
                    f"[{item.get('source', '资讯')} {item.get('date', '')[:10]}] {item.get('title', '')}"
                )
    else:
        headline_summaries = list(iw_bundle.get("headline_summaries") or [])
        if not headline_summaries:
            raw_news = fetch_stock_news(clean_code, max_items=5)
            for n in raw_news:
                headline_summaries.append(f"[{n['source']} {n['date'][:10]}] {n['title']}")

    # 2. 公告数据清洗
    official_announcements: list[str] = []
    if df_notices is not None:
        if isinstance(df_notices, pd.DataFrame):
            for _, r in df_notices.head(5).iterrows():
                official_announcements.append(
                    f"[{r.get('公告类型', '公告')} {r.get('公告日期', '')}] {r.get('公告标题', '')}"
                )
        else:
            for item in df_notices[:5]:
                official_announcements.append(
                    f"[{item.get('category', '公告')} {item.get('date', '')}] {item.get('title', '')}"
                )
    else:
        official_announcements = list(iw_bundle.get("official_announcements") or [])
        if not official_announcements:
            raw_notices = fetch_stock_notices(clean_code, max_items=5)
            for no in raw_notices:
                official_announcements.append(f"[{no['category']} {no['date']}] {no['title']}")

    # 3. 研报与行业宏观观点清洗
    industry_macro_events: list[str] = []
    if df_researches is not None:
        if isinstance(df_researches, pd.DataFrame):
            for _, r in df_researches.head(3).iterrows():
                industry_macro_events.append(
                    f"[{r.get('机构', '机构')} {r.get('日期', '')}] 评级:{r.get('东财评级', '未评级')} 观点:{r.get('报告名称', '')}"
                )
        else:
            for item in df_researches[:3]:
                industry_macro_events.append(
                    f"[{item.get('org', '机构')} {item.get('date', '')}] 评级:{item.get('rating', '未评级')} 观点:{item.get('title', '')}"
                )
    else:
        industry_macro_events = list(iw_bundle.get("industry_macro_events") or [])
        if not industry_macro_events:
            raw_researches = fetch_stock_researches(clean_code, max_items=3)
            for re_item in raw_researches:
                industry_macro_events.append(
                    f"[{re_item['org']} {re_item['date']}] 评级:{re_item['rating']} 观点:{re_item['title']}"
                )

    upcoming_calendar_events = list(iw_bundle.get("upcoming_calendar_events") or [])
    allow_live_global = df_news is None and not _is_historical_as_of(as_of_date)
    resolved_snapshot = (
        list(global_market_snapshot)
        if global_market_snapshot is not None
        else (fetch_global_market_snapshot() if allow_live_global else [])
    )
    resolved_flashes = (
        list(global_macro_flashes)
        if global_macro_flashes is not None
        else (fetch_global_macro_flashes() if allow_live_global else [])
    )

    event_note = f"，风险事件 {len(upcoming_calendar_events)} 条" if upcoming_calendar_events else ""
    global_note = (
        f"，外盘基准 {len(resolved_snapshot)} 项，全球快讯 {len(resolved_flashes)} 条"
        if resolved_snapshot or resolved_flashes
        else ""
    )

    # 4. 客观事实摘要合成
    summary_parts = [
        f"标的 {clean_code} 截至基准日 {current_date}：",
        f"抓取核心新闻 {len(headline_summaries)} 条，官方公告 {len(official_announcements)} 条，机构研报 {len(industry_macro_events)} 篇{event_note}{global_note}；",
        f"主要事件: {headline_summaries[0] if headline_summaries else '近期暂无高权重资讯'}；",
        f"最新公告: {official_announcements[0] if official_announcements else '近期暂无重大公告'}。",
    ]
    summary = "".join(summary_parts)

    return NewsFact(
        stock_code=clean_code,
        as_of_date=current_date,
        headline_summaries=headline_summaries,
        official_announcements=official_announcements,
        industry_macro_events=industry_macro_events,
        upcoming_calendar_events=upcoming_calendar_events,
        global_market_snapshot=resolved_snapshot,
        global_macro_flashes=resolved_flashes,
        summary=summary,
    )
