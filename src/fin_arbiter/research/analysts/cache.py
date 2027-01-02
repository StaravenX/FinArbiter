"""四路分析师跨会话分时段持久化缓存模块。

提供内存 + 本地磁盘 JSON 两级缓存，按 (标的代码, 维度, 模型名称) 隔离，
结合上海时区与上交所交易日历动态区分盘中短 TTL 与盘后/休市复用周期，并支持过期自动清理。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from fin_arbiter.research.analysts.schema import (
    AnalystDimension,
    FundamentalFact,
    FundamentalInterpretation,
    NewsFact,
    NewsInterpretation,
    SentimentFact,
    SentimentInterpretation,
    TechnicalFact,
    TechnicalInterpretation,
)
from fin_arbiter.research.data.symbols import normalize_stock_code

logger = logging.getLogger(__name__)

_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
_MARKET_OPEN_TIME = dt_time(9, 25)
_MARKET_CLOSE_TIME = dt_time(15, 5)
_INTRADAY_FAST_TTL_SECONDS = 20 * 60
_INTRADAY_FUNDAMENTAL_TTL_SECONDS = 4 * 3600
_OFF_HOURS_NEWS_TTL_SECONDS = 3 * 3600
_MAX_CACHE_TTL_SECONDS = 7 * 24 * 3600
_DEFAULT_CACHE_DIR = Path("cache/analyst_slices")

_DIM_MODELS: dict[AnalystDimension, tuple[type[Any], type[Any]]] = {
    "technical": (TechnicalFact, TechnicalInterpretation),
    "fundamental": (FundamentalFact, FundamentalInterpretation),
    "sentiment": (SentimentFact, SentimentInterpretation),
    "news": (NewsFact, NewsInterpretation),
}


def _is_trading_day(day: date) -> bool:
    from fin_arbiter.memory.settlement import is_exchange_trading_day

    return is_exchange_trading_day(day)


def _next_market_open(now_sh: datetime) -> datetime:
    """计算严格晚于 now_sh 的下一个上交所交易日开盘时刻（09:25 上海时间）。"""
    cur_date = now_sh.date()
    if _is_trading_day(cur_date) and now_sh.time() < _MARKET_OPEN_TIME:
        return datetime.combine(cur_date, _MARKET_OPEN_TIME, tzinfo=_SHANGHAI_TZ)
    for offset in range(1, 20):
        cand = cur_date + timedelta(days=offset)
        if _is_trading_day(cand):
            return datetime.combine(cand, _MARKET_OPEN_TIME, tzinfo=_SHANGHAI_TZ)
    return now_sh + timedelta(hours=24)


def compute_cache_expiry_ts(dimension: AnalystDimension, now_dt: datetime | None = None) -> float:
    """按上海时区与交易时段计算单个分析师维度的缓存过期时间戳。"""
    now_sh = (now_dt or datetime.now(_SHANGHAI_TZ)).astimezone(_SHANGHAI_TZ)
    in_trading_hours = (
        _is_trading_day(now_sh.date())
        and _MARKET_OPEN_TIME <= now_sh.time() < _MARKET_CLOSE_TIME
    )
    if in_trading_hours:
        ttl = (
            _INTRADAY_FUNDAMENTAL_TTL_SECONDS
            if dimension == "fundamental"
            else _INTRADAY_FAST_TTL_SECONDS
        )
        return (now_sh + timedelta(seconds=ttl)).timestamp()

    next_open = _next_market_open(now_sh)
    max_expiry = now_sh + timedelta(seconds=_MAX_CACHE_TTL_SECONDS)
    if dimension == "news":
        target = min(now_sh + timedelta(seconds=_OFF_HOURS_NEWS_TTL_SECONDS), next_open)
    else:
        target = min(next_open, max_expiry)
    return target.timestamp()


def _safe_model_tag(model_name: str | None) -> str:
    raw = (model_name or "default").strip().lower() or "default"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


@dataclass
class _MemorySlice:
    fact: Any
    report: Any
    expires_at: float


class PersistentAnalystCache:
    """线程安全的四路分析师跨会话两级持久化缓存（内存 + 磁盘 JSON）。"""

    def __init__(
        self,
        *,
        cache_dir: str | Path = _DEFAULT_CACHE_DIR,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        self._cache_dir = Path(cache_dir)
        self._now_fn = now_fn or (lambda: datetime.now(_SHANGHAI_TZ))
        self._lock = threading.Lock()
        self._mem: dict[str, _MemorySlice] = {}
        self._last_purge_mono = 0.0

    def _now_ts(self) -> float:
        return self._now_fn().timestamp()

    def _cache_key(self, code: str, dimension: AnalystDimension, model_name: str | None) -> str:
        return f"{code}_{dimension}_{_safe_model_tag(model_name)}"

    def _file_path(self, key: str) -> Path:
        return self._cache_dir / f"{key}.json"

    def get(
        self,
        stock_code: str,
        dimension: AnalystDimension,
        *,
        model_name: str | None = None,
        require_chart: bool = False,
    ) -> tuple[Any, Any] | None:
        """读取未过期的分析师切片；过期、缺失图表或损坏时返回 None。"""
        code = normalize_stock_code(stock_code)
        key = self._cache_key(code, dimension, model_name)
        now_ts = self._now_ts()

        with self._lock:
            hit = self._mem.get(key)
            if hit is not None:
                if now_ts >= hit.expires_at:
                    self._mem.pop(key, None)
                    self._unlink_quietly(self._file_path(key))
                    return None
                if not self._chart_satisfied(dimension, hit.fact, require_chart):
                    return None
                return hit.fact, hit.report

        path = self._file_path(key)
        if not path.is_file():
            return None

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            expires_at = float(payload.get("expires_at") or 0.0)
            if now_ts >= expires_at:
                self._unlink_quietly(path)
                return None
            fact_cls, report_cls = _DIM_MODELS[dimension]
            fact = fact_cls.model_validate(payload["fact"])
            report = report_cls.model_validate(payload["report"])
        except Exception as exc:
            logger.debug("分析师缓存文件 %s 读取失败，自动清理: %s", path.name, exc)
            self._unlink_quietly(path)
            return None

        with self._lock:
            self._mem[key] = _MemorySlice(fact=fact, report=report, expires_at=expires_at)

        if not self._chart_satisfied(dimension, fact, require_chart):
            return None
        return fact, report

    def put(
        self,
        stock_code: str,
        dimension: AnalystDimension,
        fact: Any,
        report: Any,
        *,
        model_name: str | None = None,
    ) -> None:
        """写入单个分析师切片至内存与磁盘，并惰性清理超期条目。"""
        code = normalize_stock_code(stock_code)
        key = self._cache_key(code, dimension, model_name)
        now_dt = self._now_fn()
        expires_at = compute_cache_expiry_ts(dimension, now_dt)

        payload = {
            "stock_code": code,
            "dimension": dimension,
            "model_name": (model_name or "default").strip() or "default",
            "stored_at": now_dt.timestamp(),
            "expires_at": expires_at,
            "fact": fact.model_dump(mode="json"),
            "report": report.model_dump(mode="json"),
        }

        with self._lock:
            self._mem[key] = _MemorySlice(fact=fact, report=report, expires_at=expires_at)

        try:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            target = self._file_path(key)
            tmp_path = target.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp_path, target)
        except Exception as exc:
            logger.debug("分析师缓存落盘 %s 失败: %s", key, exc)

        mono_now = time.monotonic()
        if mono_now - self._last_purge_mono >= 600.0:
            self.purge_expired()

    def purge_expired(self) -> int:
        """清理内存与磁盘上全部已过期或损坏的分析师缓存文件，返回清理文件数。"""
        now_ts = self._now_ts()
        removed = 0
        with self._lock:
            self._last_purge_mono = time.monotonic()
            expired_keys = [k for k, v in self._mem.items() if now_ts >= v.expires_at]
            for k in expired_keys:
                self._mem.pop(k, None)

        if not self._cache_dir.is_dir():
            return 0

        for path in list(self._cache_dir.glob("*.json")):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                expires_at = float(data.get("expires_at") or 0.0)
                if now_ts >= expires_at:
                    self._unlink_quietly(path)
                    removed += 1
            except Exception:
                self._unlink_quietly(path)
                removed += 1
        return removed

    def clear(self) -> None:
        """清空全部内存与磁盘缓存。"""
        with self._lock:
            self._mem.clear()
        if self._cache_dir.is_dir():
            for path in self._cache_dir.glob("*.json"):
                self._unlink_quietly(path)

    @staticmethod
    def _chart_satisfied(dimension: AnalystDimension, fact: Any, require_chart: bool) -> bool:
        if dimension != "technical" or not require_chart:
            return True
        chart_path = getattr(fact, "chart_path", None)
        return bool(chart_path and Path(str(chart_path)).is_file())

    @staticmethod
    def _unlink_quietly(path: Path) -> None:
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


_default_cache = PersistentAnalystCache()


def get_analyst_cache() -> PersistentAnalystCache:
    """获取进程全局四路分析师跨会话持久化缓存单例。"""
    return _default_cache
