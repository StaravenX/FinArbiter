"""同花顺问财 OpenAPI 可选数据增强客户端。"""

from __future__ import annotations

import contextvars
import logging
import re
import secrets
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from math import isfinite
from threading import Lock
from typing import Any
from zoneinfo import ZoneInfo

import requests

from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import check_execution_active
from fin_arbiter.research.data.market_data import normalize_stock_code

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_BASE_SKIP_KEYS = frozenset({"股票代码", "股票简称", "最新价", "最新涨跌幅", "研报链接"})
_MARGIN_BUY_RE = re.compile(r"融资净买入额\[(\d{8})\]")


def _to_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(str(val).replace(",", "").strip())
    except (ValueError, TypeError):
        return None
    return num if isfinite(num) else None


def _extract_row_float(
    row: dict[str, Any],
    exact_keys: tuple[str, ...],
    prefix_keys: tuple[str, ...],
) -> float | None:
    for key in exact_keys:
        if (val := _to_float(row.get(key))) is not None:
            return val
    for k, raw in row.items():
        if any(k.startswith(prefix) for prefix in prefix_keys) and (val := _to_float(raw)) is not None:
            return val
    return None


def _normalize_date(raw: Any) -> str:
    if raw is None or isinstance(raw, bool):
        return ""
    text = str(raw).strip()
    if isinstance(raw, (int, float)) or re.fullmatch(r"\d{10,13}(?:\.\d+)?", text):
        ts = float(raw) if isinstance(raw, (int, float)) else float(text)
        if not isfinite(ts) or ts <= 0:
            return ""
        return datetime.fromtimestamp(ts / 1000.0 if ts > 1e12 else ts, tz=_SHANGHAI_TZ).strftime("%Y-%m-%d")
    if re.fullmatch(r"\d{8}", text):
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    return text[:10] if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", text) else ""


def _clean_source_name(item: dict[str, Any]) -> str:
    for key in ("source_original", "data_source"):
        cleaned = re.sub(r"\s+", " ", str(item.get(key) or "")).strip()
        if cleaned and len(cleaned) <= 20 and "http" not in cleaned.lower():
            return cleaned
    return "同花顺"


def _is_within_days(item_date: str, ref_date: date, max_days: int) -> bool:
    if not item_date:
        return True
    try:
        return (ref_date - date.fromisoformat(item_date)).days <= max_days
    except ValueError:
        return True


def _run_parallel(tasks: dict[str, Callable[[], Any]]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=len(tasks)) as pool:
        futs = {name: pool.submit(contextvars.copy_context().run, fn) for name, fn in tasks.items()}
        for name, fut in futs.items():
            try:
                results[name] = fut.result()
            except Exception as exc:
                logger.debug("问财并发采掘 %s 失败: %s", name, exc)
                results[name] = None
    return results


def _format_row(
    row: dict[str, Any],
    columns: list[dict[str, Any]],
    *,
    extra_skip: frozenset[str] = frozenset(),
    max_fields: int = 6,
) -> str:
    unit_map = {str(c.get("key") or ""): str(c.get("unit") or "").strip() for c in columns}
    skip = _BASE_SKIP_KEYS | extra_skip
    parts: list[str] = []
    for k, v in row.items():
        if k in skip or v is None or v == "":
            continue
        unit = unit_map.get(k, "")
        if isinstance(v, float):
            val_str = f"{round(v / 1e8, 2)}亿元" if abs(v) >= 1e8 and unit in ("", "元") else f"{v:.2f}{unit}"
        elif isinstance(v, list):
            val_str = "、".join(str(x).strip() for x in v[:6] if str(x).strip())
        else:
            cleaned = re.sub(r"\s+", " ", str(v)).strip()
            val_str = (cleaned[:79] + "…") if len(cleaned) > 80 else cleaned
            if unit and not val_str.endswith(unit):
                val_str += unit
        if val_str:
            parts.append(f"{k}:{val_str}")
        if len(parts) >= max_fields:
            break
    return "；".join(parts)


class IwencaiClient:
    """同花顺问财 OpenAPI 统一客户端，支持 TTL 缓存与按 Skill 冷却降级。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        cache_ttl_seconds: int = 1800,
        timeout: float = 20.0,
    ) -> None:
        self._explicit_api_key = api_key
        self._explicit_base_url = base_url
        self.cache_ttl = cache_ttl_seconds
        self.timeout = timeout
        self._lock = Lock()
        self._cache: dict[tuple[Any, ...], tuple[float, Any]] = {}
        self._cooldown_until: dict[str, float] = {}

    @property
    def api_key(self) -> str:
        raw = self._explicit_api_key if self._explicit_api_key is not None else settings.iwencai_api_key
        return (raw or "").strip()

    @property
    def base_url(self) -> str:
        raw = self._explicit_base_url if self._explicit_base_url is not None else settings.iwencai_base_url
        return (raw or "https://openapi.iwencai.com").strip().rstrip("/")

    @property
    def is_enabled(self) -> bool:
        return bool(self.api_key)

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()
            self._cooldown_until.clear()

    def _post_json(self, path: str, *, skill_id: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        if not self.is_enabled:
            return None
        with self._lock:
            until = self._cooldown_until.get(skill_id, 0.0)
            if until > time.monotonic():
                return None
            self._cooldown_until.pop(skill_id, None)

        check_execution_active()
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
            "X-Claw-Call-Type": "normal",
            "X-Claw-Skill-Id": skill_id,
            "X-Claw-Skill-Version": "1.0.0",
            "X-Claw-Plugin-Id": "none",
            "X-Claw-Plugin-Version": "none",
            "X-Claw-Trace-Id": secrets.token_hex(32),
        }
        try:
            resp = requests.post(
                f"{self.base_url}/{path.lstrip('/')}",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            if resp.status_code in (401, 403, 429):
                logger.warning("问财接口 %s (skill=%s) 状态 %s，进入降级冷却", path, skill_id, resp.status_code)
                with self._lock:
                    self._cooldown_until[skill_id] = time.monotonic() + (300.0 if resp.status_code == 429 else 900.0)
                return None
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            logger.debug("问财接口 %s (skill=%s) 调用异常: %s", path, skill_id, exc)
            return None
        return data if isinstance(data, dict) and data.get("status_code") == 0 else None

    def _cached(self, key: tuple[Any, ...], loader: Callable[[], Any]) -> Any:
        with self._lock:
            entry = self._cache.get(key)
            if entry is not None and (time.monotonic() - entry[0]) < self.cache_ttl:
                return entry[1]
            self._cache.pop(key, None)
        value = loader()
        if value is not None:
            with self._lock:
                self._cache[key] = (time.monotonic(), value)
        return value

    def search(
        self,
        query: str,
        *,
        channel: str,
        skill_id: str,
        size: int = 5,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]] | None:
        """检索同花顺资讯、公告或研报并按截止日截断。"""
        if not self.is_enabled:
            return None
        cutoff = _normalize_date(as_of_date) if as_of_date else ""

        def _load() -> list[dict[str, Any]] | None:
            body = self._post_json(
                "/v1/comprehensive/search",
                skill_id=skill_id,
                payload={"query": query, "channels": [channel], "app_id": "AIME_SKILL", "size": size},
            )
            raw_items = (body or {}).get("data")
            if not isinstance(raw_items, list):
                return None
            items: list[dict[str, Any]] = []
            for item in raw_items:
                if not isinstance(item, dict):
                    continue
                item_date = _normalize_date(item.get("publish_time")) or _normalize_date(item.get("publish_date"))
                if cutoff and item_date and item_date > cutoff:
                    continue
                title = re.sub(r"\s+", " ", str(item.get("title") or "")).strip()[:80]
                summary = re.sub(r"\s+", " ", str(item.get("summary") or "")).strip()[:200]
                if title or summary:
                    items.append(
                        {
                            "title": title,
                            "summary": summary,
                            "date": item_date,
                            "source": _clean_source_name(item),
                            "url": str(item.get("url") or "").strip(),
                        }
                    )
            return items or None

        res = self._cached(("search", skill_id, channel, query, size, cutoff), _load)
        return [dict(item) for item in res] if res is not None else None

    def query2data(
        self,
        query: str,
        *,
        skill_id: str,
        limit: int = 5,
        page: int = 1,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
        """执行自然语言宽表查数，返回 (columns, datas)。"""
        if not self.is_enabled:
            return None

        def _load() -> tuple[list[dict[str, Any]], list[dict[str, Any]]] | None:
            body = self._post_json(
                "/v1/query2data",
                skill_id=skill_id,
                payload={"query": query, "page": str(page), "limit": str(limit), "is_cache": "1", "expand_index": "true"},
            )
            datas = (body or {}).get("datas")
            columns = (body or {}).get("columns") or []
            if isinstance(datas, list) and datas and isinstance(columns, list):
                return columns, datas
            return None

        res = self._cached(("query2data", skill_id, query, page, limit), _load)
        return (list(res[0]), [dict(r) for r in res[1]]) if res is not None else None

    def fetch_news_bundle(self, stock_code: str, *, as_of_date: str | None = None) -> dict[str, list[str]] | None:
        """并发采集单只股票的新闻、公告、研报与事件排雷信息。"""
        if not self.is_enabled:
            return None
        code = normalize_stock_code(stock_code)
        cutoff = _normalize_date(as_of_date) if as_of_date else ""
        raw = _run_parallel(
            {
                "news": lambda: self.search(
                    f"{code} 最新财经新闻 涨跌原因 产业链",
                    channel="news",
                    skill_id="news-search",
                    size=8,
                    as_of_date=as_of_date,
                ),
                "notices": lambda: self.search(f"{code} 公告", channel="announcement", skill_id="announcement-search", size=5, as_of_date=as_of_date),
                "reports": lambda: self.search(f"{code} 研报 盈利预测 目标价", channel="report", skill_id="research-report-search", size=4, as_of_date=as_of_date),
                "events": lambda: self.query2data(f"{code} 股权质押 限售解禁 业绩预告 监管函", skill_id="event-data", limit=3),
            }
        )

        ref_date = date.fromisoformat(cutoff or datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d"))

        headlines: list[str] = []
        seen_titles: set[str] = set()
        sorted_news = sorted(raw["news"] or [], key=lambda x: x.get("date") or "", reverse=True)
        for item in sorted_news:
            if not _is_within_days(item.get("date") or "", ref_date, 90):
                continue
            title_key = item["title"].strip()
            if title_key and title_key in seen_titles:
                continue
            if title_key:
                seen_titles.add(title_key)
            head = f"[{item['source']} {item['date'] or '近期'}] {item['title']}"
            headlines.append(f"{head}（{item['summary']}）" if item["summary"] else head)
            if len(headlines) >= 8:
                break

        notices = [f"[同花顺公告 {i['date'] or '近期'}] {i['title']}：{i['summary']}" if i["summary"] else f"[同花顺公告 {i['date'] or '近期'}] {i['title']}" for i in (raw["notices"] or [])]
        sorted_reports = sorted(raw["reports"] or [], key=lambda x: x.get("date") or "", reverse=True)
        reports = [
            f"[同花顺研报 {i['date'] or '近期'}] {i['title']}（{i['summary']}）"
            if i["summary"]
            else f"[同花顺研报 {i['date'] or '近期'}] {i['title']}"
            for i in sorted_reports
            if _is_within_days(i.get("date") or "", ref_date, 180)
        ][:4]

        events: list[str] = []
        if ev := raw.get("events"):
            cols, rows = ev
            for row in rows:
                row_date = _normalize_date(row.get("最新公告日") or row.get("公告日期"))
                if cutoff and row_date and row_date > cutoff:
                    continue
                if text := _format_row(row, cols):
                    events.append(f"[事件排雷] {text}")

        if not any((headlines, notices, reports, events)):
            return None
        return {
            "headline_summaries": headlines,
            "official_announcements": notices,
            "industry_macro_events": reports,
            "upcoming_calendar_events": events,
        }

    def fetch_fundamental_enrichment(self, stock_code: str) -> dict[str, Any] | None:
        """并发采集行业估值中位数、机构一致预期与股东经营补充信息。"""
        if not self.is_enabled:
            return None
        code = normalize_stock_code(stock_code)
        raw = _run_parallel(
            {
                "ind": lambda: self.query2data(f"{code} 所属行业 行业市盈率 股东户数 主营业务", skill_id="industry-data", limit=1),
                "cons": lambda: self.query2data(f"{code} 机构评级 一致预期 预测净利润 目标价", skill_id="institution-research", limit=3),
            }
        )

        out: dict[str, Any] = {}
        if ind := raw.get("ind"):
            cols, rows = ind
            row = rows[0]
            ind_name = str(row.get("所属同花顺二级行业") or "").strip()
            if not ind_name and isinstance(row.get("所属同花顺行业"), list) and row["所属同花顺行业"]:
                ind_name = str(row["所属同花顺行业"][-1]).strip()
            if ind_name:
                out["industry"] = ind_name
            if (ind_pe := _to_float(row.get("市盈率行业中值"))) and ind_pe > 0:
                out["industry_pe_median"] = round(ind_pe, 2)
            if gov := _format_row(row, cols, extra_skip=frozenset({"所属同花顺行业", "所属同花顺二级行业", "市盈率行业中值"}), max_fields=6):
                out["governance_and_business"] = gov

        if cons := raw.get("cons"):
            cols, rows = cons
            lines = [_format_row(r, cols, max_fields=6) for r in rows[:2]]
            if text := " | ".join(line for line in lines if line):
                out["consensus_summary"] = text

        return out or None

    def fetch_global_indices(self) -> list[str] | None:
        """查询核心外盘基准指数最新收盘或实时涨跌幅快照。"""
        if not self.is_enabled:
            return None
        res = self.query2data(
            "纳斯达克 标普500 道琼斯 恒生指数 恒生科技 最新价 涨跌幅",
            skill_id="market-data",
            limit=10,
        )
        if not res:
            return None

        items: list[str] = []
        seen_names: set[str] = set()
        for row in res[1]:
            name = str(row.get("指数简称") or row.get("指数名称") or "").strip()
            if not name or name in seen_names:
                continue
            price = _extract_row_float(row, ("最新价", "收盘价"), ("最新价[", "收盘价["))
            pct = _extract_row_float(row, ("涨跌幅",), ("涨跌幅[",))
            if price is None or pct is None:
                continue
            seen_names.add(name)
            items.append(f"{name}: {price:.2f} ({pct:+.2f}%)")
        return items or None

    def fetch_sentiment_enrichment(self, stock_code: str) -> dict[str, Any] | None:
        """采集最新主力资金与两融余额/净买入增强信息。"""
        if not self.is_enabled:
            return None
        code = normalize_stock_code(stock_code)
        res = self.query2data(f"{code} 主力资金流向 融资余额 近3日融资净买入", skill_id="market-data", limit=1)
        if not res:
            return None

        row = res[1][0]
        main_wan = round(v / 10000.0, 2) if (v := _to_float(row.get("主力资金流向"))) is not None else None
        bal_bn = round(v / 1e8, 2) if (v := _to_float(row.get("融资余额"))) is not None else None

        buys = sorted(
            ((m.group(1), num) for k, val in row.items() if (m := _MARGIN_BUY_RE.search(k)) and (num := _to_float(val)) is not None),
            key=lambda x: x[0],
            reverse=True,
        )[:3]
        buy_3d_wan = round(sum(v for _, v in buys) / 10000.0, 2) if buys else None
        trade_date = _normalize_date(buys[0][0]) if buys else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")

        parts = [
            f"最新融资余额 {bal_bn:.2f} 亿元" if bal_bn is not None else "",
            f"近{len(buys)}日融资净买入 {buy_3d_wan:+.2f} 万元" if buy_3d_wan is not None else "",
            f"问财主力资金流向 {main_wan:+.2f} 万元" if main_wan is not None else "",
        ]
        summary_line = "，".join(p for p in parts if p)
        if not summary_line:
            return None
        return {
            "main_net_inflow_1d_wan": main_wan,
            "margin_balance_bn": bal_bn,
            "margin_net_buy_3d_wan": buy_3d_wan,
            "trade_date": trade_date,
            "summary_line": summary_line,
        }


iwencai_client = IwencaiClient()
