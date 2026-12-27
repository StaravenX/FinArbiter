"""消息面新闻、公告、异动归因与全球快讯数据获取工具。"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from threading import Lock
from typing import Any
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd

from fin_arbiter.research.analysts.schema import NewsFact
from fin_arbiter.research.data.akshare_fallback import akshare_fallback_client
from fin_arbiter.research.data.ftshare import _normalize_date_str, ftshare_client
from fin_arbiter.research.data.hithink import hithink_client
from fin_arbiter.research.data.market_data import normalize_stock_code

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_GLOBAL_CACHE_TTL = 300.0
_global_cache: dict[str, tuple[float, list[str]]] = {}
_global_cache_lock = Lock()


def _cached_list(key: str, loader: Callable[[], list[str]]) -> list[str]:
    now = time.monotonic()
    with _global_cache_lock:
        hit = _global_cache.get(key)
        if hit is not None and (now - hit[0]) < _GLOBAL_CACHE_TTL:
            return list(hit[1])
    items = loader()
    if items:
        with _global_cache_lock:
            _global_cache[key] = (time.monotonic(), items)
    return list(items)


def _is_historical_as_of(as_of_date: str | None) -> bool:
    if not as_of_date:
        return False
    try:
        return date.fromisoformat(as_of_date[:10]) < datetime.now(_SHANGHAI_TZ).date()
    except ValueError:
        return False


def fetch_global_market_snapshot(as_of_date: str | None = None) -> list[str]:
    """获取核心外盘基准指数涨跌幅快照（未配置 FtShare 或异常时降级 AkShare 新浪外盘）。"""
    cache_key = f"global_market_snapshot:{as_of_date or 'latest'}"

    def _load() -> list[str]:
        if ftshare_client.is_enabled:
            try:
                res = ftshare_client.fetch_global_indices(as_of_date=as_of_date)
                if res:
                    return res
            except Exception as exc:
                logger.warning("FtShare 外盘指数获取失败，降级至 AkShare: %s", exc)
        return akshare_fallback_client.fetch_global_indices(as_of_date=as_of_date)

    return _cached_list(cache_key, _load)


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
    """拉取按时间倒序的 7×24 全球财经快讯流（零配置四源容错）。"""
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
    """获取标的权威财经新闻列表（未配置同花顺或异常时降级 AkShare 东财个股新闻）。"""
    clean_code = normalize_stock_code(stock_code)
    if hithink_client.is_enabled:
        try:
            items = hithink_client.fetch_stock_news(clean_code, limit=max_items)
            if items:
                return items
        except Exception as exc:
            logger.warning("同花顺个股新闻获取 %s 失败，降级至 AkShare: %s", clean_code, exc)
    return akshare_fallback_client.fetch_stock_news(clean_code, limit=max_items)


def fetch_stock_notices(
    stock_code: str,
    max_items: int = 5,
    max_pages: int = 2,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """获取标的官方公告列表，按同花顺 -> FtShare -> AkShare 巨潮顺序补齐。"""
    _ = max_pages
    clean_code = normalize_stock_code(stock_code)
    items: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _merge(candidates: list[dict[str, Any]]) -> None:
        for x in candidates:
            key = (str(x.get("date") or ""), str(x.get("title") or "").strip())
            if key not in seen:
                seen.add(key)
                items.append(x)
            if len(items) >= max_items:
                break

    if hithink_client.is_enabled:
        try:
            _merge(list(hithink_client.fetch_stock_notices(clean_code, limit=max_items, as_of_date=as_of_date)))
        except Exception as exc:
            logger.debug("同花顺公告获取 %s 失败，尝试备源公告: %s", clean_code, exc)
    if len(items) < max_items and ftshare_client.is_enabled:
        try:
            _merge(
                ftshare_client.fetch_stock_announcements(
                    clean_code,
                    as_of_date=as_of_date,
                    limit=max_items,
                )
            )
        except Exception as exc:
            logger.debug("FtShare 公告补齐 %s 失败: %s", clean_code, exc)
    if not items:
        _merge(akshare_fallback_client.fetch_stock_notices(clean_code, limit=max_items, as_of_date=as_of_date))
    return items[:max_items]


def fetch_news_fact(
    stock_code: str,
    df_news: pd.DataFrame | list[dict[str, Any]] | None = None,
    df_notices: pd.DataFrame | list[dict[str, Any]] | None = None,
    df_researches: pd.DataFrame | list[dict[str, Any]] | None = None,
    as_of_date: str | None = None,
    global_market_snapshot: list[str] | None = None,
    global_macro_flashes: list[str] | None = None,
) -> NewsFact:
    """提取消息、公告、异动归因、风险事件及实时外盘快讯客观事实。"""
    clean_code = normalize_stock_code(stock_code)
    current_date = _normalize_date_str(as_of_date) or datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
    is_historical = _is_historical_as_of(current_date)

    # 1. 新闻与异动归因（历史基准日严格走 PIT 异动区间，不混入实时新闻）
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
                    f"[{item.get('source', '资讯')} {str(item.get('date', ''))[:10]}] {item.get('title', '')}"
                )
    elif hithink_client.is_enabled:
        end_dt = date.fromisoformat(current_date)
        begin_iso = (end_dt - timedelta(days=30)).isoformat()
        anomalies = hithink_client.fetch_anomaly_analysis(clean_code, begin_iso, current_date, limit=5)
        for item in anomalies:
            headline_summaries.append(f"[异动归因 {item['date']} · {item['tag']}] {item['content']}")
        if not is_historical:
            for n in fetch_stock_news(clean_code, max_items=5):
                head = f"[{n['source']} {n['date'][:10]}] {n['title']}"
                headline_summaries.append(f"{head}（{n['summary']}）" if n.get("summary") else head)
    elif not is_historical:
        for n in fetch_stock_news(clean_code, max_items=5):
            head = f"[{n['source']} {n['date'][:10]}] {n['title']}"
            headline_summaries.append(f"{head}（{n['summary']}）" if n.get("summary") else head)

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
        raw_notices = fetch_stock_notices(
            clean_code,
            max_items=5,
            as_of_date=current_date if is_historical else None,
        )
        for no in raw_notices:
            official_announcements.append(f"[{no['category']} {no['date']}] {no['title']}")

    # 3. 研报或市场深度专题传导链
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
    elif not is_historical and hithink_client.is_enabled:
        industry_macro_events = hithink_client.fetch_hot_topics(limit=5)

    # 4. 股权质押与限售解禁排雷
    upcoming_calendar_events: list[str] = []
    if df_news is None and ftshare_client.is_enabled:
        upcoming_calendar_events = ftshare_client.fetch_risk_events(
            clean_code,
            as_of_date=current_date if is_historical else None,
        )

    # 5. 外盘基准与 7×24 全球实时快讯
    resolved_snapshot = (
        list(global_market_snapshot)
        if global_market_snapshot is not None
        else (fetch_global_market_snapshot(as_of_date=current_date if is_historical else None) if df_news is None else [])
    )
    allow_live_flashes = df_news is None and not is_historical
    resolved_flashes = (
        list(global_macro_flashes)
        if global_macro_flashes is not None
        else (fetch_global_macro_flashes() if allow_live_flashes else [])
    )

    event_note = f"，风险事件 {len(upcoming_calendar_events)} 条" if upcoming_calendar_events else ""
    global_note = (
        f"，外盘基准 {len(resolved_snapshot)} 项，全球快讯 {len(resolved_flashes)} 条"
        if resolved_snapshot or resolved_flashes
        else ""
    )
    summary = "".join(
        [
            f"标的 {clean_code} 截至基准日 {current_date}：",
            f"抓取核心资讯/归因 {len(headline_summaries)} 条，官方公告 {len(official_announcements)} 条，深度专题/研报 {len(industry_macro_events)} 条{event_note}{global_note}；",
            f"主要事件: {headline_summaries[0] if headline_summaries else '近期暂无高权重资讯'}；",
            f"最新公告: {official_announcements[0] if official_announcements else '近期暂无重大公告'}。",
        ]
    )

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
