"""FtShare 统一结构化金融数据客户端。

提供行情、全市场历史与实时快照、三大报表、估值、分红、资金流、两融、
龙虎榜、人气排名、股权质押/限售解禁与外盘指数的统一访问，支持按基准日
Point-in-Time 过滤与 TTL 内存缓存。
"""

from __future__ import annotations

import contextvars
import json
import logging
import math
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from math import isfinite
from pathlib import Path
from threading import Lock
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from fin_arbiter.core.config import register_settings_listener, settings
from fin_arbiter.core.execution import check_execution_active

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_CACHE_DIR = Path("cache/ftshare_snapshots")
_MAX_PAGE_SIZE = 200
_DEFAULT_GLOBAL_INDICES = (
    ("100.NDX", "纳斯达克"),
    ("100.SPX", "标普500"),
    ("100.DJIA", "道琼斯"),
    ("100.HSI", "恒生指数"),
    ("100.N225", "日经225"),
)


def normalize_code(stock_code: str) -> str:
    """提取 6 位 A 股纯数字代码。"""
    cleaned = re.sub(r"\D", "", str(stock_code or "").strip())
    if len(cleaned) != 6:
        raise ValueError(f"无效的股票代码: {stock_code}，必须包含6位数字")
    return cleaned


def to_ftshare_symbol(stock_code: str) -> str:
    """转换为带交易所后缀的 FtShare 标准代码（如 300308.SZ、600519.SH）。"""
    code = normalize_code(stock_code)
    if code.startswith(("60", "68", "90")):
        return f"{code}.SH"
    if code.startswith(("00", "30", "20")):
        return f"{code}.SZ"
    return f"{code}.BJ"


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, dict, list)):
        return None
    text = str(value).replace(",", "").strip()
    if not text:
        return None
    try:
        num = float(text)
    except (ValueError, TypeError):
        return None
    return num if isfinite(num) else None


def _normalize_date_str(raw: Any) -> str:
    """标准化任意日期值为 YYYY-MM-DD；失败返回空字符串。"""
    if raw is None or isinstance(raw, bool):
        return ""
    if isinstance(raw, (int, float)):
        num = float(raw)
        if not isfinite(num) or num <= 0:
            return ""
        if 19000101 <= num <= 29991231:
            text = str(int(num))
            return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
        ts = num / 1000.0 if num > 1e12 else num
        return datetime.fromtimestamp(ts, tz=_SHANGHAI_TZ).strftime("%Y-%m-%d")
    text = str(raw).strip()
    if re.fullmatch(r"\d{8}", text):
        return f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}.*", text):
        return text[:10]
    if re.fullmatch(r"\d{10,13}(?:\.\d+)?", text):
        ts = float(text)
        return datetime.fromtimestamp(ts / 1000.0 if ts > 1e12 else ts, tz=_SHANGHAI_TZ).strftime(
            "%Y-%m-%d"
        )
    return ""


def _to_compact_date(raw: str | date | None) -> str:
    if raw is None:
        return ""
    if isinstance(raw, date):
        return raw.strftime("%Y%m%d")
    iso = _normalize_date_str(raw)
    return iso.replace("-", "") if iso else ""


def _extract_rows_and_pages(payload: Any) -> tuple[list[dict[str, Any]], int, int]:
    """从 FtShare 标准响应中提取行列表、总条数与总页数。"""
    if not isinstance(payload, dict):
        return [], 0, 1
    data = payload.get("data")
    if isinstance(data, list):
        return [r for r in data if isinstance(r, dict)], len(data), 1
    if isinstance(data, dict):
        total = int(data.get("total") or 0)
        pages = int(data.get("pages") or data.get("total_pages") or 0)
        for key in ("records", "items", "list", "rows"):
            value = data.get(key)
            if isinstance(value, list):
                rows = [r for r in value if isinstance(r, dict)]
                if pages <= 0 and total > 0:
                    page_size = int(data.get("pageSize") or len(rows) or _MAX_PAGE_SIZE)
                    pages = math.ceil(total / max(1, page_size))
                return rows, total, max(1, pages)
    items = payload.get("items")
    if isinstance(items, list):
        return [r for r in items if isinstance(r, dict)], len(items), 1
    return [], 0, 1


_STATEMENT_DISCLOSURE_WINDOWS: dict[str, tuple[int, str, str]] = {
    "q1": (0, "05-31", "05-01"),
    "q2": (0, "09-30", "09-01"),
    "half": (0, "09-30", "09-01"),
    "q3": (0, "11-30", "11-01"),
    "q4": (1, "05-31", "05-01"),
    "annual": (1, "05-31", "05-01"),
}


def _resolve_statement_effective_publish_date(
    year: Any,
    report_type: Any,
    publish_date: str,
) -> str:
    """校正被后续年度同期比较列覆盖的公告日，保留法定披露窗内的原始公告日。"""
    if not publish_date:
        return publish_date
    rt = str(report_type or "").lower()
    window = _STATEMENT_DISCLOSURE_WINDOWS.get(rt)
    if window is None:
        return publish_date
    try:
        y = int(year)
    except (TypeError, ValueError):
        return publish_date
    year_offset, grace_md, effective_md = window
    grace_cutoff = f"{y + year_offset}-{grace_md}"
    if publish_date > grace_cutoff:
        return f"{y + year_offset}-{effective_md}"
    return publish_date


class FtShareClient:
    """FtShare REST API 统一客户端，内置 TTL 内存缓存与历史快照磁盘缓存。"""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 20.0,
        cache_ttl_seconds: int = 1800,
        snapshot_cache_dir: Path | None = _CACHE_DIR,
    ) -> None:
        self._explicit_api_key = api_key
        self._explicit_base_url = base_url
        self.timeout = timeout
        self.cache_ttl = cache_ttl_seconds
        self.snapshot_cache_dir = snapshot_cache_dir
        self._lock = Lock()
        self._cache: dict[tuple[Any, ...], tuple[float, Any]] = {}

    @property
    def api_key(self) -> str:
        raw = self._explicit_api_key if self._explicit_api_key is not None else settings.ftshare_api_key
        return (raw or "").strip()

    @property
    def base_url(self) -> str:
        raw = self._explicit_base_url if self._explicit_base_url is not None else settings.ftshare_base_url
        return (raw or "https://market.ft.tech/gateway/").strip().rstrip("/") + "/"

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
            raise RuntimeError("未配置 FTSHARE_API_KEY，无法调用 FtShare 数据接口")
        check_execution_active()
        url = self.base_url + path.lstrip("/")
        headers = {"FTSHARE_API_KEY": self.api_key}
        last_exc: Exception | None = None
        for attempt in range(3):
            try:
                resp = requests.get(url, headers=headers, params=params or {}, timeout=self.timeout)
                if resp.status_code == 429:
                    last_exc = RuntimeError(f"FtShare 限流 (HTTP 429): {path}")
                    time.sleep(0.6 * (attempt + 1))
                    continue
                if resp.status_code == 403:
                    raise PermissionError(f"FtShare 接口无权限 (HTTP 403): {path}")
                resp.raise_for_status()
                body = resp.json()
                if not isinstance(body, dict):
                    raise TypeError(f"FtShare 响应格式异常: {path}")
                code = body.get("code")
                if code not in (None, 0, 200):
                    raise RuntimeError(f"FtShare 接口异常 [{code}] {path}: {body.get('message')}")
                return body
            except PermissionError:
                raise
            except (requests.Timeout, requests.ConnectionError) as exc:
                last_exc = exc
                if attempt < 2:
                    time.sleep(0.4 * (attempt + 1))
            except Exception:
                raise
        raise RuntimeError(f"FtShare 请求失败 ({path}): {last_exc}") from last_exc

    def _fetch_all_pages(
        self,
        path: str,
        params: dict[str, Any],
        *,
        page_size: int = _MAX_PAGE_SIZE,
        max_workers: int = 8,
    ) -> list[dict[str, Any]]:
        first_params = {**params, "page": 1, "page_size": page_size}
        first_body = self._request(path, first_params)
        rows, _, total_pages = _extract_rows_and_pages(first_body)
        if total_pages <= 1:
            return rows

        def _load_page(page_num: int) -> list[dict[str, Any]]:
            body = self._request(path, {**params, "page": page_num, "page_size": page_size})
            page_rows, _, _ = _extract_rows_and_pages(body)
            return page_rows

        all_rows = list(rows)
        with ThreadPoolExecutor(max_workers=min(max_workers, total_pages - 1)) as pool:
            futs = [pool.submit(contextvars.copy_context().run, _load_page, p) for p in range(2, total_pages + 1)]
            for fut in futs:
                all_rows.extend(fut.result())
        return all_rows

    def get_latest_trade_date(self) -> str:
        """获取最近已完成交易日（YYYY-MM-DD）。"""
        key = ("latest_trade_date",)
        ok, val = self._get_cached(key)
        if ok:
            return val
        body = self._request("api/v1/market/data/time/get-nth-trade-date", {"n": 1})
        data = body.get("data") or {}
        iso = _normalize_date_str(data.get("nth_trade_date"))
        if not iso:
            # 若接口缺字段，回退到交易日历查询近 15 天
            today = datetime.now(_SHANGHAI_TZ).date()
            cal = self.fetch_trading_calendar(today - timedelta(days=15), today)
            if cal:
                iso = cal[-1]
        if not iso:
            raise RuntimeError("无法解析最近交易日")
        self._set_cached(key, iso)
        return iso

    def fetch_trading_calendar(
        self,
        start_date: str | date,
        end_date: str | date,
    ) -> list[str]:
        """获取 A 股区间交易日列表（YYYY-MM-DD 升序）。"""
        start_c = _to_compact_date(start_date)
        end_c = _to_compact_date(end_date)
        key = ("trading_calendar", start_c, end_c)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request(
            "api/v1/market/data/time/trading-calendar",
            {"market": "cn", "start_date": start_c, "end_date": end_c},
        )
        raw_dates = (body.get("data") or {}).get("trade_dates") or []
        dates = sorted(d for raw in raw_dates if (d := _normalize_date_str(raw)))
        self._set_cached(key, dates)
        return list(dates)

    def fetch_daily_kline(
        self,
        stock_code: str,
        days: int = 180,
        adjust: str = "qfq",
        as_of_date: str | None = None,
    ) -> pd.DataFrame:
        """获取单只股票历史日 K 线。"""
        symbol = to_ftshare_symbol(stock_code)
        adjust_map = {"qfq": "forward", "hfq": "backward", "": "none", "none": "none"}
        adjust_kind = adjust_map.get(adjust, "forward")
        if as_of_date:
            iso = _normalize_date_str(as_of_date)
            dt_end = datetime.fromisoformat(f"{iso}T23:59:59").replace(tzinfo=_SHANGHAI_TZ)
        else:
            dt_end = datetime.now(_SHANGHAI_TZ)
        until_ms = int(dt_end.timestamp() * 1000)

        limit = max(int(days) + 5, 2)
        body = self._request(
            "api/v1/market/data/stock-candlesticks",
            {
                "symbol": symbol,
                "interval_unit": "day",
                "adjust_kind": adjust_kind,
                "until_ts_millis": until_ms,
                "limit": limit,
            },
        )
        rows, _, _ = _extract_rows_and_pages(body)
        if not rows:
            return pd.DataFrame()

        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        records: list[dict[str, Any]] = []
        for row in rows:
            d_str = _normalize_date_str(row.get("ts_millis"))
            open_p = _to_float(row.get("open"))
            high_p = _to_float(row.get("high"))
            low_p = _to_float(row.get("low"))
            close_p = _to_float(row.get("close"))
            vol = _to_float(row.get("volume"))
            if not d_str or None in (open_p, high_p, low_p, close_p, vol):
                continue
            if cutoff and d_str > cutoff:
                continue
            amt = _to_float(row.get("turnover"))
            tr = _to_float(row.get("turnover_rate"))
            records.append(
                {
                    "date": d_str,
                    "open": open_p,
                    "high": high_p,
                    "low": low_p,
                    "close": close_p,
                    "volume": vol,
                    "amount": amt if amt is not None else close_p * vol,
                    "turnover_rate": tr * 100.0 if tr is not None and abs(tr) <= 1.0 else tr,
                }
            )
        return pd.DataFrame(records)

    def _snapshot_cache_path(self, trade_date_iso: str) -> Path | None:
        if self.snapshot_cache_dir is None:
            return None
        return self.snapshot_cache_dir / f"market_{trade_date_iso}.json"

    def fetch_market_snapshot(self, trade_date: str | None = None) -> pd.DataFrame:
        """获取指定交易日全市场横截面快照（含行情、估值、行业/概念、涨跌停与 ST 状态）。"""
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        if not iso:
            raise ValueError(f"无效的交易日: {trade_date}")

        mem_key = ("market_snapshot", iso)
        ok, cached_df = self._get_cached(mem_key)
        if ok:
            return cached_df.copy()

        cache_file = self._snapshot_cache_path(iso)
        if cache_file is not None and cache_file.exists():
            try:
                raw_payload = json.loads(cache_file.read_text(encoding="utf-8"))
                df = pd.DataFrame(raw_payload)
                if not df.empty:
                    df.attrs["source"] = "FtShare"
                    df.attrs["pe_basis"] = "TTM"
                    df.attrs["trade_date"] = iso
                    self._set_cached(mem_key, df)
                    return df.copy()
            except Exception as exc:
                logger.warning("读取本地行情快照缓存失败 %s: %s", cache_file, exc)

        compact = iso.replace("-", "")
        hist_rows = self._fetch_all_pages(
            "api/v1/market/data/stock-history-list",
            {"trade_date": compact},
        )
        if not hist_rows:
            return pd.DataFrame()

        val_map: dict[str, dict[str, Any]] = {}
        try:
            val_rows = self._fetch_all_pages(
                "api/v1/market/data/eastmoney-stock-valuation",
                {"trade_date": compact},
            )
            for v in val_rows:
                raw_code = str(v.get("stock_code") or "").strip()
                if raw_code:
                    try:
                        val_map[normalize_code(raw_code)] = v
                    except ValueError:
                        continue
        except Exception as exc:
            logger.warning("获取 %s 全市场估值快照失败，将仅使用基础行情表: %s", iso, exc)

        records: list[dict[str, Any]] = []
        for item in hist_rows:
            raw_sym = str(item.get("symbol") or "").strip()
            if not raw_sym:
                continue
            try:
                code = normalize_code(raw_sym)
            except ValueError:
                continue
            close_p = _to_float(item.get("close"))
            chg_raw = _to_float(item.get("change_rate"))
            if close_p is None or close_p <= 0 or chg_raw is None:
                continue
            val = val_map.get(code) or {}
            tr_raw = _to_float(item.get("turnover_rate"))
            amp_raw = _to_float(item.get("amplitude"))
            mcap = _to_float(item.get("market_cap"))
            fmcap = _to_float(item.get("tradable_a_market_cap"))
            pe = _to_float(item.get("pe_ttm"))
            if pe is None:
                pe = _to_float(val.get("pe_ttm"))
            pb = _to_float(val.get("pb_mrq"))
            ps = _to_float(val.get("ps_ttm"))
            concepts_raw = item.get("concept_sectors")
            concepts = [str(c).strip() for c in concepts_raw if str(c).strip()] if isinstance(concepts_raw, list) else []
            industry_raw = str(item.get("industry_sector") or "").strip()
            records.append(
                {
                    "stock_code": code,
                    "stock_name": str(item.get("name") or code).strip() or code,
                    "current_price": close_p,
                    "pct_change_1d": round(chg_raw * 100.0, 2),
                    "amount": _to_float(item.get("turnover")),
                    "volume": _to_float(item.get("volume")),
                    "turnover_rate": round(tr_raw * 100.0, 4) if tr_raw is not None else None,
                    "amplitude_1d": round(amp_raw * 100.0, 2) if amp_raw is not None else None,
                    "pe_ttm": pe,
                    "pb": pb,
                    "ps_ttm": ps,
                    "market_cap_bn": round(mcap / 1e8, 2) if mcap is not None and mcap > 0 else None,
                    "float_market_cap_bn": round(fmcap / 1e8, 2) if fmcap is not None and fmcap > 0 else None,
                    "industry": industry_raw or None,
                    "concept_sectors": concepts,
                    "is_st": bool(item.get("st")),
                    "limit_up": _to_float(item.get("limit_up")),
                    "limit_down": _to_float(item.get("limit_down")),
                    "snapshot_trade_date": iso,
                    "pct_change_5d_snap": round(v * 100.0, 2) if (v := _to_float(item.get("change_rate_day5"))) is not None else None,
                    "pct_change_20d_snap": round(v * 100.0, 2) if (v := _to_float(item.get("change_rate_day20"))) is not None else None,
                }
            )

        df = pd.DataFrame(records)
        if df.empty:
            return df
        df.attrs["source"] = "FtShare"
        df.attrs["pe_basis"] = "TTM"
        df.attrs["trade_date"] = iso

        # 附加当日停牌标记（失败时默认为空集合，不影响快照主流程）
        suspended_codes: set[str] = set()
        try:
            suspended_codes = self.fetch_suspension_list(iso)
        except Exception as exc:
            logger.debug("获取 %s 停牌列表失败: %s", iso, exc)
        df["is_suspended"] = df["stock_code"].isin(suspended_codes)

        # 仅将已收盘的历史快照写入本地文件，避免盘中快照被固化
        if cache_file is not None and trade_date is not None:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(json.dumps(df.to_dict(orient="records"), ensure_ascii=False), encoding="utf-8")
            except Exception as exc:
                logger.warning("写入行情快照缓存失败 %s: %s", cache_file, exc)

        self._set_cached(mem_key, df)
        return df.copy()

    def get_cached_market_snapshot(self, trade_date: str | None = None) -> pd.DataFrame | None:
        """仅读取内存或本地磁盘缓存的全市场快照，不发起网络请求。"""
        iso = _normalize_date_str(trade_date) if trade_date else ""
        if iso:
            mem_key = ("market_snapshot", iso)
            ok, cached_df = self._get_cached(mem_key)
            if ok and isinstance(cached_df, pd.DataFrame) and not cached_df.empty:
                return cached_df.copy()
            cache_file = self._snapshot_cache_path(iso)
            if cache_file is not None and cache_file.exists():
                try:
                    raw_payload = json.loads(cache_file.read_text(encoding="utf-8"))
                    df = pd.DataFrame(raw_payload)
                    if not df.empty:
                        self._set_cached(mem_key, df)
                        return df.copy()
                except Exception as exc:
                    logger.debug("读取本地行情快照缓存失败 %s: %s", cache_file, exc)
            return None

        # 未指定日期时仅复用内存中最新一份已缓存快照
        with self._lock:
            now = time.monotonic()
            candidates = [
                (key[1], val)
                for key, (ts, val) in self._cache.items()
                if len(key) == 2
                and key[0] == "market_snapshot"
                and (now - ts) < self.cache_ttl
                and isinstance(val, pd.DataFrame)
                and not val.empty
            ]
        if not candidates:
            return None
        candidates.sort(key=lambda pair: str(pair[0]), reverse=True)
        return candidates[0][1].copy()

    def fetch_stock_valuation_history(
        self,
        stock_code: str,
        *,
        years: int = 5,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取单只股票近 N 年每日估值历史（升序）。"""
        code = normalize_code(stock_code)
        end_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        end_dt = date.fromisoformat(end_iso)
        start_dt = end_dt - timedelta(days=int(years * 366))
        key = ("valuation_history", code, start_dt.isoformat(), end_iso)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)

        rows = self._fetch_all_pages(
            "api/v1/market/data/eastmoney-stock-valuation",
            {
                "symbol": code,
                "start_date": start_dt.strftime("%Y%m%d"),
                "end_date": end_dt.strftime("%Y%m%d"),
            },
            max_workers=4,
        )
        cleaned = []
        for r in rows:
            td = _normalize_date_str(r.get("trade_date"))
            if not td or td > end_iso:
                continue
            cleaned.append({**r, "trade_date": td})
        cleaned.sort(key=lambda x: x["trade_date"])
        self._set_cached(key, cleaned)
        return list(cleaned)

    def _fetch_statement(
        self,
        endpoint: str,
        stock_param: str,
        *,
        years: list[int],
        cutoff_iso: str,
    ) -> list[dict[str, Any]]:
        items_map: dict[tuple[Any, Any], dict[str, Any]] = {}
        for y in years:
            try:
                body = self._request(endpoint, {"stock_code": stock_param, "year": y, "page": 1, "page_size": 100})
                rows, _, _ = _extract_rows_and_pages(body)
            except Exception as exc:
                logger.debug("拉取 %s (%s, %s) 失败: %s", endpoint, stock_param, y, exc)
                continue
            for r in rows:
                pub = _normalize_date_str(r.get("publish_date"))
                eff_pub = _resolve_statement_effective_publish_date(
                    r.get("year"), r.get("report_type"), pub
                )
                if cutoff_iso and (not eff_pub or eff_pub > cutoff_iso):
                    continue
                dedup_key = (r.get("year"), str(r.get("report_type") or "").lower())
                items_map[dedup_key] = {**r, "publish_date": eff_pub}
        items = list(items_map.values())
        # 按年份与报告期排序，保证最后一条为截止日内最新合并报表
        order_map = {"q1": 1, "q2": 2, "half": 2, "q3": 3, "q4": 4, "annual": 4}
        items.sort(
            key=lambda x: (
                int(x.get("year") or 0),
                order_map.get(str(x.get("report_type") or "").lower(), 0),
                str(x.get("publish_date") or ""),
            )
        )
        return items

    def fetch_financial_statements(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """并发拉取单股三大合并报表，并严格按 publish_date <= as_of_date 过滤。"""
        code = normalize_code(stock_code)
        symbol = to_ftshare_symbol(code)
        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        ref_year = date.fromisoformat(cutoff).year if cutoff else datetime.now(_SHANGHAI_TZ).year
        years = [ref_year - 1, ref_year]

        key = ("financial_statements", code, cutoff or "latest")
        ok, val = self._get_cached(key)
        if ok:
            return {k: list(v) for k, v in val.items()}

        tasks = {
            "income": lambda: self._fetch_statement(
                "api/v1/market/data/finance/income", code, years=years, cutoff_iso=cutoff
            ),
            "balance": lambda: self._fetch_statement(
                "api/v1/market/data/finance/balance", symbol, years=years, cutoff_iso=cutoff
            ),
            "cashflow": lambda: self._fetch_statement(
                "api/v1/market/data/finance/cashflow", symbol, years=years, cutoff_iso=cutoff
            ),
        }
        res: dict[str, list[dict[str, Any]]] = {}
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = {k: pool.submit(contextvars.copy_context().run, fn) for k, fn in tasks.items()}
            for k, fut in futs.items():
                res[k] = fut.result()

        self._set_cached(key, res)
        return {k: list(v) for k, v in res.items()}

    def fetch_dividends(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取单只股票历史分红送转记录（按 ann_date <= as_of_date 过滤）。"""
        symbol = to_ftshare_symbol(stock_code)
        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        key = ("dividends", symbol, cutoff or "latest")
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request("api/v1/market/data/stock-dividends", {"symbol": symbol, "page": 1, "page_size": 20})
        rows, _, _ = _extract_rows_and_pages(body)
        filtered: list[dict[str, Any]] = []
        for r in rows:
            ann = _normalize_date_str(r.get("ann_date"))
            if cutoff and (not ann or ann > cutoff):
                continue
            filtered.append({**r, "ann_date": ann})
        self._set_cached(key, filtered)
        return list(filtered)

    def fetch_stock_fund_flow(
        self,
        stock_code: str,
        *,
        days: int = 20,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取个股每日资金流向（按日期降序），优先东方财富口径，失败降级同花顺口径。"""
        code = normalize_code(stock_code)
        end_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        end_dt = date.fromisoformat(end_iso)
        start_dt = end_dt - timedelta(days=max(int(days) * 2, 20))
        key = ("fund_flow", code, start_dt.isoformat(), end_iso, days)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)

        records: list[dict[str, Any]] = []
        try:
            body = self._request(
                "api/v1/market/data/eastmoney-stock-flow",
                {
                    "symbol": code,
                    "start_date": start_dt.strftime("%Y%m%d"),
                    "end_date": end_dt.strftime("%Y%m%d"),
                    "page": 1,
                    "page_size": min(100, max(days, 10)),
                },
            )
            rows, _, _ = _extract_rows_and_pages(body)
            for r in rows:
                td = _normalize_date_str(r.get("trade_date"))
                if not td or td > end_iso:
                    continue
                main_net = _to_float(r.get("main_net")) or 0.0
                main_pct = _to_float(r.get("main_pct")) or 0.0
                records.append(
                    {
                        "opendate": td,
                        "netamount": main_net,
                        "ratioamount": main_pct / 100.0,
                        "super_large_net": _to_float(r.get("super_large_net")),
                        "large_net": _to_float(r.get("large_net")),
                        "medium_net": _to_float(r.get("medium_net")),
                        "small_net": _to_float(r.get("small_net")),
                    }
                )
        except Exception as exc:
            logger.debug("东方财富口径资金流 %s 失败，尝试同花顺口径: %s", code, exc)

        if not records:
            body = self._request(
                "api/v1/market/data/ths-stock-daily-flow",
                {
                    "code": code,
                    "start_date": start_dt.strftime("%Y%m%d"),
                    "end_date": end_dt.strftime("%Y%m%d"),
                    "page": 1,
                    "page_size": min(100, max(days, 10)),
                },
            )
            rows, _, _ = _extract_rows_and_pages(body)
            for r in rows:
                td = _normalize_date_str(r.get("trade_date"))
                if not td or td > end_iso:
                    continue
                net_amt = _to_float(r.get("net_amount")) or 0.0
                turnover_amt = _to_float(r.get("turnover_amount")) or 0.0
                ratio = (net_amt / turnover_amt) if turnover_amt > 0 else 0.0
                records.append({"opendate": td, "netamount": net_amt, "ratioamount": ratio})

        records.sort(key=lambda x: x["opendate"], reverse=True)
        result = records[:days]
        self._set_cached(key, result)
        return list(result)

    def fetch_margin_details(
        self,
        stock_code: str,
        *,
        days: int = 10,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取个股两融交易明细（按日期降序）。"""
        code = normalize_code(stock_code)
        end_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        end_dt = date.fromisoformat(end_iso)
        start_dt = end_dt - timedelta(days=max(days * 2, 15))
        key = ("margin", code, start_dt.isoformat(), end_iso)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request(
            "api/v1/market/data/margin-trading-details",
            {
                "stock": code,
                "start_date": start_dt.strftime("%Y%m%d"),
                "end_date": end_dt.strftime("%Y%m%d"),
                "page": 1,
                "page_size": 50,
            },
        )
        rows, _, _ = _extract_rows_and_pages(body)
        filtered = []
        for r in rows:
            td = _normalize_date_str(r.get("date"))
            if td and td <= end_iso:
                filtered.append({**r, "date": td})
        filtered.sort(key=lambda x: x["date"], reverse=True)
        self._set_cached(key, filtered)
        return list(filtered)

    def fetch_lhb_overview(self, trade_date: str | None = None) -> list[dict[str, Any]]:
        """获取指定交易日龙虎榜总览。"""
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        key = ("lhb_overview", iso)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        rows = self._fetch_all_pages(
            "api/v1/market/data/abnormal-trading-overview",
            {"date": iso.replace("-", "")},
            max_workers=4,
        )
        self._set_cached(key, rows)
        return list(rows)

    def fetch_hot_rank(
        self,
        stock_code: str,
        *,
        trade_date: str | None = None,
    ) -> tuple[int | None, int | None]:
        """从东方财富人气排名列表中查询单只股票排名与排名变动。"""
        code = normalize_code(stock_code)
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        key = ("hot_rank_list", iso)
        ok, rows = self._get_cached(key)
        if not ok:
            body = self._request("api/v1/market/data/eastmoney-rank", {"trade_date": iso.replace("-", "")})
            rows, _, _ = _extract_rows_and_pages(body)
            self._set_cached(key, rows)
        for item in rows:
            raw_sym = str(item.get("normalized_symbol") or item.get("raw_symbol") or "").strip()
            try:
                item_code = normalize_code(raw_sym)
            except ValueError:
                continue
            if item_code == code:
                rk = int(item["rank_no"]) if item.get("rank_no") is not None else None
                rc = int(item["rank_change"]) if item.get("rank_change") is not None else None
                return rk, rc
        return None, None

    def fetch_risk_events(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> list[str]:
        """采集个股股权质押与限售解禁排雷摘要。"""
        code = normalize_code(stock_code)
        ref_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        key = ("risk_events", code, ref_iso)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)

        events: list[str] = []
        try:
            p_body = self._request(
                "api/v1/market/data/pledge/pledge-detail",
                {"stock_code": code, "is_last": "true", "page": 1, "page_size": 3},
            )
            p_rows, _, _ = _extract_rows_and_pages(p_body)
            for row in p_rows:
                rdate = _normalize_date_str(row.get("report_date"))
                if ref_iso and rdate and rdate > ref_iso:
                    continue
                ratio = _to_float(row.get("pledge_ratio"))
                if ratio is not None and ratio > 0:
                    events.append(f"[股权质押 {rdate or '最新'}] 质押比例 {ratio:.2f}%，质押笔数 {row.get('pledge_n') or '未知'}")
                    break
        except Exception as exc:
            logger.debug("获取 %s 股权质押失败: %s", code, exc)

        try:
            # 该接口不允许与 start_date/end_date 同时传入
            u_body = self._request(
                "api/v1/market/data/unlock/stock_unlock",
                {"stock_code": code, "page": 1, "page_size": 10},
            )
            u_rows, _, _ = _extract_rows_and_pages(u_body)
            ref_dt = date.fromisoformat(ref_iso)
            for row in u_rows:
                udate = _normalize_date_str(row.get("unlock_date"))
                if not udate:
                    continue
                diff_days = (date.fromisoformat(udate) - ref_dt).days
                if -30 <= diff_days <= 180:
                    ratio = _to_float(row.get("total_ratio"))
                    mcap = _to_float(row.get("lift_market_cap"))
                    mcap_str = f"，解禁市值约 {mcap / 1e8:.2f} 亿元" if mcap and mcap > 0 else ""
                    ratio_str = f"，占总股本 {ratio:.2f}%" if ratio is not None else ""
                    events.append(f"[限售解禁 {udate}] {row.get('free_shares_type') or '限售股解禁'}{ratio_str}{mcap_str}")
        except Exception as exc:
            logger.debug("获取 %s 限售解禁失败: %s", code, exc)

        try:
            for row in self.fetch_shareholder_changes(code, as_of_date=ref_iso, lookback_days=90, limit=2):
                adate = str(row.get("announcement_date") or row.get("change_end_date") or "")
                holder = str(row.get("holder_name") or "股东").strip()
                action = str(row.get("shareholding_change_info") or "变动").strip()
                qty = _to_float(row.get("change_quantity"))
                qty_str = f" {qty / 10000.0:.2f} 万股" if qty is not None and qty > 0 else ""
                events.append(f"[股东增减持 {adate}] {holder} {action}{qty_str}")
        except Exception as exc:
            logger.debug("获取 %s 股东增减持失败: %s", code, exc)

        try:
            for row in self.fetch_executive_changes(code, as_of_date=ref_iso, lookback_days=90, limit=2):
                ndate = str(row.get("notice_date") or row.get("change_date") or "")
                exec_name = str(row.get("executive_name") or row.get("changer") or "董监高").strip()
                pos = str(row.get("position") or "").strip()
                direction = str(row.get("change_direction") or "变动").strip()
                shares = _to_float(row.get("change_shares"))
                amt = _to_float(row.get("change_amount"))
                detail_parts = []
                if shares is not None and abs(shares) > 0:
                    detail_parts.append(f"{abs(shares) / 10000.0:.2f} 万股")
                if amt is not None and abs(amt) > 0:
                    detail_parts.append(f"约 {abs(amt) / 10000.0:.1f} 万元")
                detail = f"（{'，'.join(detail_parts)}）" if detail_parts else ""
                pos_str = f"({pos})" if pos else ""
                events.append(f"[董监高变动 {ndate}] {exec_name}{pos_str} {direction}{detail}")
        except Exception as exc:
            logger.debug("获取 %s 董监高变动失败: %s", code, exc)

        try:
            b_rows = self.fetch_stock_block_trades(code, as_of_date=ref_iso)
            if b_rows:
                tot_vol = sum(_to_float(r.get("volume")) or 0.0 for r in b_rows)
                prems = [p for r in b_rows if (p := _to_float(r.get("premium_rate"))) is not None]
                avg_prem = round(sum(prems) / len(prems) * 100.0, 2) if prems else None
                inst_buy = any("机构" in str(r.get("buyer_name") or "") for r in b_rows)
                prem_str = f"，平均折溢价 {avg_prem:+.2f}%" if avg_prem is not None else ""
                inst_str = "，买方含机构专用" if inst_buy else ""
                events.append(
                    f"[大宗交易 {ref_iso}] 共 {len(b_rows)} 笔，合计 {tot_vol / 10000.0:.2f} 万股{prem_str}{inst_str}"
                )
        except Exception as exc:
            logger.debug("获取 %s 大宗交易失败: %s", code, exc)

        try:
            for row in self.fetch_major_contracts(code, as_of_date=ref_iso, lookback_days=180, limit=2):
                rdate = str(row.get("dim_rdate") or row.get("sign_date") or "")
                ctype = str(row.get("contract_type_name") or "重大合同").strip()
                cname = str(row.get("contract_name") or "").strip()
                amt = _to_float(row.get("amounts"))
                amt_str = f"，金额 {amt / 1e8:.2f} 亿元" if amt is not None and amt > 0 else ""
                events.append(f"[重大合同 {rdate}] {ctype}：{cname}{amt_str}")
        except Exception as exc:
            logger.debug("获取 %s 重大合同失败: %s", code, exc)

        self._set_cached(key, events)
        return list(events)

    def fetch_performance_forecast(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取单股业绩预告列表，按 publish_date <= as_of_date 过滤并升序排列。"""
        symbol = to_ftshare_symbol(stock_code)
        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        key = ("performance_forecast", symbol, cutoff or "latest")
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request("api/v1/market/data/finance/stock-performance-forecast", {"stock_code": symbol})
        rows, _, _ = _extract_rows_and_pages(body)
        order_map = {"q1": 1, "q2": 2, "half": 2, "q3": 3, "q4": 4, "annual": 4}
        filtered: list[dict[str, Any]] = []
        for r in rows:
            pub = _normalize_date_str(r.get("publish_date"))
            if cutoff and (not pub or pub > cutoff):
                continue
            filtered.append({**r, "publish_date": pub})
        filtered.sort(
            key=lambda x: (
                int(x.get("year") or 0),
                order_map.get(str(x.get("report_type") or "").lower(), 0),
                str(x.get("publish_date") or ""),
            )
        )
        self._set_cached(key, filtered)
        return list(filtered)

    def fetch_performance_express(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取单股业绩快报列表，按 publish_date <= as_of_date 过滤并升序排列。"""
        symbol = to_ftshare_symbol(stock_code)
        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        key = ("performance_express", symbol, cutoff or "latest")
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request("api/v1/market/data/finance/stock-performance-express", {"stock_code": symbol})
        rows, _, _ = _extract_rows_and_pages(body)
        order_map = {"q1": 1, "q2": 2, "half": 2, "q3": 3, "q4": 4, "annual": 4}
        filtered: list[dict[str, Any]] = []
        for r in rows:
            pub = _normalize_date_str(r.get("publish_date"))
            if cutoff and (not pub or pub > cutoff):
                continue
            filtered.append({**r, "publish_date": pub})
        filtered.sort(
            key=lambda x: (
                int(x.get("year") or 0),
                order_map.get(str(x.get("report_type") or "").lower(), 0),
                str(x.get("publish_date") or ""),
            )
        )
        self._set_cached(key, filtered)
        return list(filtered)

    def fetch_holder_nums(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取单股历次股东人数记录，按 publish_date <= as_of_date 过滤并升序排列。"""
        symbol = to_ftshare_symbol(stock_code)
        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        key = ("holder_nums", symbol, cutoff or "latest")
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request("api/v1/market/data/holder/stock-holder-nums", {"stock_code": symbol})
        rows, _, _ = _extract_rows_and_pages(body)
        filtered: list[dict[str, Any]] = []
        for r in rows:
            pub = _normalize_date_str(r.get("publish_date"))
            rep = _normalize_date_str(r.get("report_date"))
            if cutoff and (not pub or pub > cutoff):
                continue
            filtered.append({**r, "publish_date": pub, "report_date": rep})
        filtered.sort(key=lambda x: (str(x.get("report_date") or ""), str(x.get("publish_date") or "")))
        self._set_cached(key, filtered)
        return list(filtered)

    def fetch_top_float_holders(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取单股十大流通股东历史记录，按 publish_date <= as_of_date 过滤并升序排列。"""
        symbol = to_ftshare_symbol(stock_code)
        cutoff = _normalize_date_str(as_of_date) if as_of_date else ""
        key = ("top_float_holders", symbol, cutoff or "latest")
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request("api/v1/market/data/holder/stock-holder-ften", {"stock_code": symbol})
        rows, _, _ = _extract_rows_and_pages(body)
        filtered: list[dict[str, Any]] = []
        for r in rows:
            pub = _normalize_date_str(r.get("publish_date"))
            if cutoff and (not pub or pub > cutoff):
                continue
            filtered.append({**r, "publish_date": pub})
        filtered.sort(key=lambda x: str(x.get("publish_date") or ""))
        self._set_cached(key, filtered)
        return list(filtered)

    def fetch_shareholder_changes(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
        lookback_days: int = 90,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """获取单股近 lookback_days 天股东增减持公告事件（按日期降序）。"""
        symbol = to_ftshare_symbol(stock_code)
        ref_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        min_iso = (date.fromisoformat(ref_iso) - timedelta(days=max(1, lookback_days))).isoformat()
        key = ("shareholder_changes", symbol, ref_iso, lookback_days, limit)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request(
            "api/v1/market/data/holder/stock-share-chg",
            {"stock_code": symbol, "page": 1, "page_size": 30},
        )
        rows, _, _ = _extract_rows_and_pages(body)
        filtered: list[dict[str, Any]] = []
        for r in rows:
            ann = _normalize_date_str(r.get("announcement_date"))
            end_d = _normalize_date_str(r.get("change_end_date"))
            ev_date = ann or end_d
            if not ev_date or ev_date > ref_iso or ev_date < min_iso:
                continue
            filtered.append({**r, "announcement_date": ann, "change_end_date": end_d})
        filtered.sort(key=lambda x: str(x.get("announcement_date") or x.get("change_end_date") or ""), reverse=True)
        res = filtered[:limit]
        self._set_cached(key, res)
        return list(res)

    def fetch_executive_changes(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
        lookback_days: int = 90,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """获取单股近 lookback_days 天董监高持股变动记录（按公告日降序）。"""
        code = normalize_code(stock_code)
        ref_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        start_dt = date.fromisoformat(ref_iso) - timedelta(days=max(1, lookback_days))
        key = ("executive_changes", code, start_dt.isoformat(), ref_iso, limit)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request(
            "api/v1/market/data/holder/stock-ggmx",
            {
                "stock_code": code,
                "start_date": start_dt.strftime("%Y%m%d"),
                "end_date": ref_iso.replace("-", ""),
                "page": 1,
                "page_size": 20,
            },
        )
        rows, _, _ = _extract_rows_and_pages(body)
        filtered: list[dict[str, Any]] = []
        for r in rows:
            nd = _normalize_date_str(r.get("notice_date"))
            cd = _normalize_date_str(r.get("change_date"))
            ev_date = nd or cd
            if not ev_date or ev_date > ref_iso:
                continue
            filtered.append({**r, "notice_date": nd, "change_date": cd})
        filtered.sort(key=lambda x: str(x.get("notice_date") or x.get("change_date") or ""), reverse=True)
        res = filtered[:limit]
        self._set_cached(key, res)
        return list(res)

    def fetch_block_trades(self, trade_date: str | None = None) -> list[dict[str, Any]]:
        """获取指定交易日全市场大宗交易明细（按日缓存）。"""
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        key = ("block_trades", iso)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        rows = self._fetch_all_pages(
            "api/v1/market/data/block-trades",
            {"date": iso.replace("-", "")},
            page_size=_MAX_PAGE_SIZE,
            max_workers=4,
        )
        self._set_cached(key, rows)
        return list(rows)

    def fetch_stock_block_trades(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """筛选指定股票当日大宗交易记录。"""
        code = normalize_code(stock_code)
        rows = self.fetch_block_trades(trade_date=as_of_date)
        matched: list[dict[str, Any]] = []
        for r in rows:
            raw_sym = str(r.get("symbol") or "").strip()
            try:
                if normalize_code(raw_sym) == code:
                    matched.append(r)
            except ValueError:
                continue
        return matched

    def fetch_major_contracts(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
        lookback_days: int = 180,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """获取单股近 lookback_days 天重大合同记录（按披露日降序）。"""
        code = normalize_code(stock_code)
        ref_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        min_iso = (date.fromisoformat(ref_iso) - timedelta(days=max(1, lookback_days))).isoformat()
        key = ("major_contracts", code, ref_iso, lookback_days, limit)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request(
            "api/v1/market/data/corporate/contract/by-symbol",
            {"symbol": code, "page": 1, "page_size": 20},
        )
        rows, _, _ = _extract_rows_and_pages(body)
        filtered: list[dict[str, Any]] = []
        for r in rows:
            rdate = _normalize_date_str(r.get("dim_rdate"))
            sdate = _normalize_date_str(r.get("sign_date"))
            ev_date = rdate or sdate
            if not ev_date or ev_date > ref_iso or ev_date < min_iso:
                continue
            filtered.append({**r, "dim_rdate": rdate, "sign_date": sdate})
        filtered.sort(key=lambda x: str(x.get("dim_rdate") or x.get("sign_date") or ""), reverse=True)
        res = filtered[:limit]
        self._set_cached(key, res)
        return list(res)

    def fetch_stock_announcements(
        self,
        stock_code: str,
        *,
        as_of_date: str | None = None,
        lookback_days: int = 30,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        """获取单股近 lookback_days 天官方公告列表（strict PIT，按时间降序）。"""
        code = normalize_code(stock_code)
        ref_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        start_dt = date.fromisoformat(ref_iso) - timedelta(days=max(1, lookback_days))
        key = ("stock_announcements", code, start_dt.isoformat(), ref_iso, limit)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request(
            "api/v2/market/data/announcements/market-announcements",
            {
                "stock_code": code,
                "start_date": start_dt.strftime("%Y%m%d"),
                "end_date": ref_iso.replace("-", ""),
                "page": 1,
                "page_size": max(limit, 20),
            },
        )
        rows, _, _ = _extract_rows_and_pages(body)
        items: list[dict[str, Any]] = []
        for r in rows:
            d_str = _normalize_date_str(r.get("announcement_time"))
            if not d_str or d_str > ref_iso:
                continue
            title = str(r.get("announcement_title") or "").strip()
            if not title:
                continue
            cats = r.get("categories")
            cat_str = str(cats[0]).strip() if isinstance(cats, list) and cats else "公告"
            items.append({"date": d_str, "category": cat_str, "title": title})
        items.sort(key=lambda x: x["date"], reverse=True)
        res = items[:limit]
        self._set_cached(key, res)
        return list(res)

    def fetch_lhb_stock_details(
        self,
        stock_code: str,
        *,
        trade_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取指定交易日单股龙虎榜全量买卖席位明细。"""
        symbol = to_ftshare_symbol(stock_code)
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        key = ("lhb_stock_details", symbol, iso)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request(
            "api/v1/market/data/abnormal-trading-details-full",
            {"trade_date": iso.replace("-", ""), "stock_code": symbol, "page": 1, "page_size": 10},
        )
        rows, _, _ = _extract_rows_and_pages(body)
        self._set_cached(key, rows)
        return list(rows)

    def fetch_sector_fund_flow(
        self,
        trade_date: str | None = None,
        *,
        board_type: str = "industry",
    ) -> list[dict[str, Any]]:
        """获取指定交易日东方财富板块资金流列表（main_net 单位为亿元）。"""
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        key = ("sector_fund_flow", board_type, iso)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        rows = self._fetch_all_pages(
            "api/v1/market/data/eastmoney-sector-flow",
            {"board_type": board_type, "trade_date": iso.replace("-", "")},
            page_size=500,
            max_workers=4,
        )
        self._set_cached(key, rows)
        return list(rows)

    def fetch_all_board_daily_ohlc(self, trade_date: str | None = None) -> list[dict[str, Any]]:
        """获取指定交易日东方财富全部板块（行业/概念/地域）日线 OHLC 与涨跌幅。"""
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        compact = iso.replace("-", "")
        key = ("all_board_daily_ohlc", iso)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        rows = self._fetch_all_pages(
            "api/v1/market/data/eastmoney-all-board-daily-ohlc",
            {"start_date": compact, "end_date": compact},
            page_size=500,
            max_workers=4,
        )
        self._set_cached(key, rows)
        return list(rows)

    def fetch_market_sentiment(self, trade_date: str | None = None) -> dict[str, Any] | None:
        """获取指定交易日全市场涨跌停与情绪汇总指标。"""
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        key = ("market_sentiment", iso)
        ok, val = self._get_cached(key)
        if ok:
            return dict(val) if isinstance(val, dict) else None
        body = self._request("api/v1/market/data/market-sentiment", {"trade_date": iso.replace("-", "")})
        data = body.get("data")
        result = dict(data) if isinstance(data, dict) else None
        self._set_cached(key, result)
        return dict(result) if result is not None else None

    def fetch_northbound_flow(self, trade_date: str | None = None) -> dict[str, Any] | None:
        """获取指定交易日北向资金成交总额与分通道明细。"""
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        key = ("northbound_flow", iso)
        ok, val = self._get_cached(key)
        if ok:
            return dict(val) if isinstance(val, dict) else None
        body = self._request("api/v1/market/data/northbound", {"date": iso.replace("-", "")})
        data = body.get("data")
        result = dict(data) if isinstance(data, dict) else None
        self._set_cached(key, result)
        return dict(result) if result is not None else None

    def fetch_exchange_margin_summary(
        self,
        *,
        days: int = 5,
        as_of_date: str | None = None,
    ) -> list[dict[str, Any]]:
        """获取沪深北交易所合并后的日度两融汇总（单位亿元，按日期降序）。"""
        end_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
        start_dt = date.fromisoformat(end_iso) - timedelta(days=max(days * 2 + 5, 15))
        key = ("exchange_margin_summary", start_dt.isoformat(), end_iso, days)
        ok, val = self._get_cached(key)
        if ok:
            return list(val)
        body = self._request(
            "api/v1/market/data/exchange-margin-summaries",
            {
                "start_date": start_dt.strftime("%Y%m%d"),
                "end_date": end_iso.replace("-", ""),
                "page": 1,
                "page_size": 100,
            },
        )
        rows, _, _ = _extract_rows_and_pages(body)
        by_date: dict[str, dict[str, float]] = {}
        for r in rows:
            td = _normalize_date_str(r.get("trade_date"))
            if not td or td > end_iso:
                continue
            bucket = by_date.setdefault(td, {"rzye": 0.0, "rzmre": 0.0})
            if (rzye := _to_float(r.get("rzye"))) is not None:
                bucket["rzye"] += rzye
            if (rzmre := _to_float(r.get("rzmre"))) is not None:
                bucket["rzmre"] += rzmre
        res = [
            {
                "trade_date": td,
                "rzye_bn": round(vals["rzye"] / 1e8, 2),
                "rzmre_bn": round(vals["rzmre"] / 1e8, 2),
            }
            for td, vals in sorted(by_date.items(), key=lambda pair: pair[0], reverse=True)
        ][:days]
        self._set_cached(key, res)
        return list(res)

    def fetch_suspension_list(self, trade_date: str | None = None) -> set[str]:
        """获取指定交易日停牌股票 6 位代码集合。"""
        iso = _normalize_date_str(trade_date) if trade_date else self.get_latest_trade_date()
        key = ("suspension_list", iso)
        ok, val = self._get_cached(key)
        if ok:
            return set(val)
        rows = self._fetch_all_pages(
            "api/v1/market/data/suspension-list",
            {"trade_date": iso.replace("-", "")},
            page_size=_MAX_PAGE_SIZE,
            max_workers=2,
        )
        codes: set[str] = set()
        for r in rows:
            raw_sym = str(r.get("symbol") or "").strip()
            try:
                codes.add(normalize_code(raw_sym))
            except ValueError:
                continue
        self._set_cached(key, codes)
        return set(codes)

    def fetch_global_indices(self, *, as_of_date: str | None = None) -> list[str]:
        """获取全球核心外盘指数最新或截至基准日的收盘涨跌幅快照。"""
        end_iso = _normalize_date_str(as_of_date) if as_of_date else ""
        key = ("global_indices", end_iso or "latest")
        ok, val = self._get_cached(key)
        if ok:
            return list(val)

        def _fetch_one(secid: str, fallback_name: str) -> str | None:
            params: dict[str, Any] = {"secid": secid, "limit": 1}
            if end_iso:
                params["end_date"] = end_iso
            body = self._request("api/v1/market/data/global-index/daily-kline", params)
            rows, _, _ = _extract_rows_and_pages(body)
            if not rows:
                return None
            row = rows[-1]
            name = str(row.get("name") or fallback_name).strip()
            close_p = _to_float(row.get("close"))
            pct = _to_float(row.get("change_pct"))
            td = _normalize_date_str(row.get("trade_date"))
            if close_p is None or pct is None:
                return None
            date_suffix = f" ({td})" if td else ""
            return f"{name}: {close_p:.2f} ({pct:+.2f}%){date_suffix}"

        items: list[str] = []
        with ThreadPoolExecutor(max_workers=len(_DEFAULT_GLOBAL_INDICES)) as pool:
            futs = [
                pool.submit(contextvars.copy_context().run, _fetch_one, sid, nm)
                for sid, nm in _DEFAULT_GLOBAL_INDICES
            ]
            for fut in futs:
                try:
                    if line := fut.result():
                        items.append(line)
                except Exception as exc:
                    logger.debug("获取外盘指数失败: %s", exc)
        self._set_cached(key, items)
        return list(items)


ftshare_client = FtShareClient()
register_settings_listener(ftshare_client.clear_cache)
