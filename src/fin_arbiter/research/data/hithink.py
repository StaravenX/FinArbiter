"""同花顺 Financial-API 客户端。

提供支持历史时间窗的个股异动归因、权威个股新闻、历史公告、热门深度专题传导链
与五类预计算财务指标的统一访问。
"""

from __future__ import annotations

import logging
import re
import time
from datetime import datetime
from threading import Lock
from typing import Any
from zoneinfo import ZoneInfo

import requests

from fin_arbiter.core.config import register_settings_listener, settings
from fin_arbiter.core.execution import check_execution_active
from fin_arbiter.research.data.ftshare import _normalize_date_str, _to_float, to_ftshare_symbol

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_WHITESPACE_RE = re.compile(r"\s+")


def _clean_text(raw: Any, max_len: int = 240) -> str:
    text = _WHITESPACE_RE.sub(" ", str(raw or "")).strip()
    if max_len > 0 and len(text) > max_len:
        return text[: max_len - 1] + "…"
    return text


class HithinkClient:
    """同花顺 Financial-API REST 客户端，内置 TTL 内存缓存与限流降级。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 15.0,
        cache_ttl_seconds: int = 1800,
    ) -> None:
        self._explicit_api_key = api_key
        self._explicit_base_url = base_url
        self.timeout = timeout
        self.cache_ttl = cache_ttl_seconds
        self._lock = Lock()
        self._cache: dict[tuple[Any, ...], tuple[float, Any]] = {}

    @property
    def api_key(self) -> str:
        raw = self._explicit_api_key if self._explicit_api_key is not None else settings.hithink_api_key
        return (raw or "").strip()

    @property
    def base_url(self) -> str:
        raw = self._explicit_base_url if self._explicit_base_url is not None else settings.hithink_base_url
        return (raw or "https://fuyao.aicubes.cn").strip().rstrip("/")

    @property
    def is_enabled(self) -> bool:
        return bool(self.api_key)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def _get_cached(self, key: tuple[Any, ...]) -> tuple[bool, Any]:
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None and (time.monotonic() - hit[0]) < self.cache_ttl:
                return True, hit[1]
        return False, None

    def _set_cached(self, key: tuple[Any, ...], value: Any) -> None:
        with self._lock:
            self._cache[key] = (time.monotonic(), value)

    def _request(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        if not self.is_enabled:
            raise RuntimeError("未配置 HITHINK_FINANCE_API_KEY，无法调用同花顺数据接口")
        check_execution_active()
        url = f"{self.base_url}/{path.lstrip('/')}"
        headers = {"X-api-key": self.api_key}
        resp = requests.get(url, headers=headers, params=params or {}, timeout=self.timeout)
        if resp.status_code == 429:
            logger.warning("同花顺 Financial-API 触发限流: %s", path)
            raise RuntimeError(f"同花顺接口限流 (HTTP 429): {path}")
        resp.raise_for_status()
        body = resp.json()
        if not isinstance(body, dict):
            raise TypeError(f"同花顺接口响应格式异常: {path}")
        code = body.get("code")
        if code != 0:
            raise RuntimeError(f"同花顺接口异常 [{code}] {path}: {body.get('message')}")
        return body

    def fetch_anomaly_analysis(
        self,
        stock_code: str,
        begin_date: str,
        end_date: str,
        *,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """获取指定时间区间内的个股涨跌异动结构化归因（严格 PIT）。"""
        if not self.is_enabled:
            return []
        thscode = to_ftshare_symbol(stock_code)
        start_iso = _normalize_date_str(begin_date)
        end_iso = _normalize_date_str(end_date)
        if not start_iso or not end_iso or start_iso > end_iso:
            return []

        key = ("anomaly_analysis", thscode, start_iso, end_iso)
        ok, cached = self._get_cached(key)
        if ok:
            return list(cached)[:limit]

        try:
            body = self._request(
                "/api/news/anomaly/analysis",
                {"thscode": thscode, "begin_date": start_iso, "end_date": end_iso},
            )
            raw_items = (body.get("data") or {}).get("items") or []
        except Exception as exc:
            logger.warning("获取 %s 异动归因失败: %s", thscode, exc)
            return []

        items: list[dict[str, Any]] = []
        for row in raw_items:
            if not isinstance(row, dict):
                continue
            pub_date = _normalize_date_str(row.get("first_publish_time") or row.get("create_time"))
            if pub_date and not (start_iso <= pub_date <= end_iso):
                continue
            content = _clean_text(row.get("analysis_content"), max_len=280)
            if not content:
                continue
            items.append(
                {
                    "date": pub_date or end_iso,
                    "tag": str(row.get("tag_name") or "异动归因").strip(),
                    "content": content,
                    "keywords": [str(k).strip() for k in (row.get("key_word_list") or []) if str(k).strip()],
                }
            )
        items.sort(key=lambda x: x["date"], reverse=True)
        self._set_cached(key, items)
        return list(items)[:limit]

    def fetch_stock_news(self, stock_code: str, *, limit: int = 8) -> list[dict[str, Any]]:
        """获取个股最新权威财经媒体新闻列表。"""
        if not self.is_enabled:
            return []
        thscode = to_ftshare_symbol(stock_code)
        key = ("stock_news", thscode, limit)
        ok, cached = self._get_cached(key)
        if ok:
            return list(cached)

        try:
            body = self._request(
                "/api/news/stock/timeline-list",
                {"thscode": thscode, "offset": "first", "size": max(1, min(limit, 20))},
            )
            raw_items = (body.get("data") or {}).get("items") or []
        except Exception as exc:
            logger.warning("获取 %s 个股新闻失败: %s", thscode, exc)
            return []

        items: list[dict[str, Any]] = []
        for row in raw_items:
            if not isinstance(row, dict):
                continue
            title = _clean_text(row.get("title"), max_len=120)
            if not title:
                continue
            items.append(
                {
                    "date": _normalize_date_str(row.get("publish_time_ms")),
                    "source": str(row.get("source") or "同花顺财经").strip(),
                    "title": title,
                    "summary": _clean_text(row.get("summary"), max_len=160),
                    "url": str(row.get("jump_url") or "").strip(),
                }
            )
            if len(items) >= limit:
                break
        self._set_cached(key, items)
        return list(items)

    def fetch_stock_notices(
        self,
        stock_code: str,
        *,
        limit: int = 8,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取个股公告列表，支持按 as_of_date 截断。"""
        if not self.is_enabled:
            return []
        thscode = to_ftshare_symbol(stock_code)
        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        key = ("stock_notices", thscode, limit, cutoff or "latest")
        ok, cached = self._get_cached(key)
        if ok:
            return list(cached)

        items: list[dict[str, Any]] = []
        ctime = "0"
        fetch_size = max(limit, 20) if cutoff else max(1, min(limit, 50))
        try:
            for _ in range(3):
                body = self._request(
                    "/api/news/notice/list",
                    {"thscode": thscode, "ctime": ctime, "limit": fetch_size, "classify": "all"},
                )
                data = body.get("data") or {}
                raw_items = data.get("items") or []
                if not raw_items:
                    break
                for row in raw_items:
                    if not isinstance(row, dict):
                        continue
                    pub_date = _normalize_date_str(row.get("date") or row.get("time"))
                    if cutoff and pub_date and pub_date > cutoff:
                        continue
                    title = _clean_text(row.get("title"), max_len=140)
                    if not title:
                        continue
                    items.append(
                        {
                            "date": pub_date or datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d"),
                            "category": "公告",
                            "title": title,
                            "url": str(row.get("pc_url") or "").strip(),
                        }
                    )
                    if len(items) >= limit:
                        break
                next_ctime = str(data.get("next_ctime") or "").strip()
                if len(items) >= limit or not next_ctime or next_ctime == ctime:
                    break
                ctime = next_ctime
        except Exception as exc:
            logger.warning("获取 %s 公告列表失败: %s", thscode, exc)
            return []

        self._set_cached(key, items)
        return list(items)

    def fetch_hot_topics(self, *, limit: int = 6) -> list[str]:
        """获取市场与海外主线深度专题及传导链摘要。"""
        if not self.is_enabled:
            return []
        key = ("hot_topics", limit)
        ok, cached = self._get_cached(key)
        if ok:
            return list(cached)

        try:
            body = self._request("/api/news/topic/hot-list", {"limit": max(1, min(limit, 20))})
            raw_items = (body.get("data") or {}).get("items") or []
        except Exception as exc:
            logger.warning("获取热门深度专题失败: %s", exc)
            return []

        lines: list[str] = []
        for row in raw_items:
            if not isinstance(row, dict):
                continue
            title = _clean_text(row.get("title"), max_len=100)
            chain = _clean_text(row.get("propagation_chain"), max_len=80)
            pub_date = _normalize_date_str(row.get("source_created_at"))
            if not title:
                continue
            prefix = f"[深度专题 {pub_date}] " if pub_date else "[深度专题] "
            line = f"{prefix}{title}（传导链: {chain}）" if chain else f"{prefix}{title}"
            lines.append(line)
            if len(lines) >= limit:
                break
        self._set_cached(key, lines)
        return list(lines)

    def fetch_income_statements(
        self,
        stock_code: str,
        *,
        period: str = "quarterly",
        limit: int = 8,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取个股合并利润表多期序列，支持按 report_date_ms <= as_of_date 过滤。"""
        if not self.is_enabled:
            return []
        thscode = to_ftshare_symbol(stock_code)
        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        key = ("income_statements", thscode, period, limit, cutoff or "latest")
        ok, cached = self._get_cached(key)
        if ok:
            return list(cached)

        try:
            body = self._request(
                "/api/a-share/financials/income-statements",
                {"thscode": thscode, "period": period, "limit": max(1, min(limit, 20))},
            )
            raw_items = (body.get("data") or {}).get("item") or []
        except Exception as exc:
            logger.debug("获取 %s 合并利润表失败: %s", thscode, exc)
            return []

        items: list[dict[str, Any]] = []
        for row in raw_items:
            if not isinstance(row, dict):
                continue
            pub_date = _normalize_date_str(row.get("report_date_ms"))
            if cutoff and pub_date and pub_date > cutoff:
                continue
            items.append({**row, "publish_date": pub_date})
        self._set_cached(key, items)
        return list(items)

    def fetch_financial_indicators(
        self,
        stock_code: str,
        report: str,
    ) -> dict[str, float | None]:
        """获取指定报告期（如 2026-3）的五类预计算财务指标映射表。"""
        if not self.is_enabled:
            return {}
        thscode = to_ftshare_symbol(stock_code)
        key = ("financial_indicators", thscode, report)
        ok, cached = self._get_cached(key)
        if ok:
            return dict(cached)

        try:
            body = self._request(
                "/api/a-share/financials/indicators",
                {"thscode": thscode, "report": report},
            )
            abilities = (body.get("data") or {}).get("abilities") or []
        except Exception as exc:
            logger.debug("获取 %s 报告期 %s 财务指标失败: %s", thscode, report, exc)
            return {}

        metrics: dict[str, float | None] = {}
        for block in abilities:
            if not isinstance(block, dict):
                continue
            for ind in block.get("indicators") or []:
                if not isinstance(ind, dict):
                    continue
                idx_id = str(ind.get("index_id") or "").strip()
                if idx_id:
                    metrics[idx_id] = _to_float(ind.get("value"))
        self._set_cached(key, metrics)
        return dict(metrics)


hithink_client = HithinkClient()
register_settings_listener(hithink_client.clear_cache)
