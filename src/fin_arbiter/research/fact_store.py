"""同请求及同会话短时效跨工具事实复用上下文模块。"""

from __future__ import annotations

import contextvars
import json
import re
import threading
import time
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from fin_arbiter.research.analysts.schema import (
    ALL_ANALYST_DIMENSIONS,
    AnalystDimension,
    AnalystReportsBundle,
)
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.data.web_search import WebSearchResult
from fin_arbiter.research.sandbox import PythonAnalysisResult

_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

DEFAULT_FACT_STORE_TTL_SECONDS = 900.0
DEFAULT_MAX_SESSION_STORES = 32
_STOCK_CODE_RE = re.compile(r"\b(?:00|1[56]|30|5[0168]|60|68|8[2378]|43|92)\d{4}\b")


def _safe_norm_code(raw: str) -> str:
    try:
        return normalize_stock_code(raw)
    except ValueError:
        return raw.strip()


def _default_today_str() -> str:
    return datetime.now(_SHANGHAI_TZ).date().isoformat()


@dataclass
class _CachedAnalystSlice:
    fact: Any
    report: Any
    stored_at: float


@dataclass
class _CachedWebEntry:
    query: str
    summary_text: str
    mentioned_codes: set[str]
    stored_at: float


@dataclass
class _CachedPythonEntry:
    title: str
    summary_text: str
    stock_codes: set[str]
    stored_at: float


class SessionFactStore:
    """线程安全的短时效跨工具事实复用容器。"""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_FACT_STORE_TTL_SECONDS,
        clock: Callable[[], float] | None = None,
        today_fn: Callable[[], str] | None = None,
    ) -> None:
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._clock = clock or time.monotonic
        self._today_fn = today_fn or _default_today_str
        self._lock = threading.Lock()
        self._analyst_cache: dict[tuple[str, AnalystDimension, str], _CachedAnalystSlice] = {}
        self._stock_names: dict[str, str] = {}
        self._web_entries: list[_CachedWebEntry] = []
        self._python_entries: list[_CachedPythonEntry] = []

    def _is_expired(self, stored_at: float, now: float) -> bool:
        return (now - stored_at) > self._ttl_seconds

    def _purge_expired_locked(self, now: float) -> None:
        expired_keys = [
            k for k, v in self._analyst_cache.items() if self._is_expired(v.stored_at, now)
        ]
        for k in expired_keys:
            self._analyst_cache.pop(k, None)
        self._web_entries = [e for e in self._web_entries if not self._is_expired(e.stored_at, now)]
        self._python_entries = [
            e for e in self._python_entries if not self._is_expired(e.stored_at, now)
        ]

    def record_resolved_stock(self, stock_code: str, stock_name: str) -> None:
        """登记标的 6 位代码与中文简称映射，供后续跨工具相关性过滤使用。"""
        clean_name = stock_name.strip()
        if not stock_code.strip() or not clean_name:
            return
        code = _safe_norm_code(stock_code)
        with self._lock:
            self._stock_names[code] = clean_name

    def get_analyst_slice(
        self,
        stock_code: str,
        dimension: AnalystDimension,
        *,
        trade_date: str | None = None,
        require_chart: bool = False,
    ) -> tuple[Any, Any] | None:
        """按标的代码、维度与交易日读取缓存的分析师事实与研报；过期或缺少图表则返回 None。"""
        code = _safe_norm_code(stock_code)
        eff_date = trade_date or self._today_fn()
        now = self._clock()
        key = (code, dimension, eff_date)
        with self._lock:
            entry = self._analyst_cache.get(key)
            if entry is None:
                return None
            if self._is_expired(entry.stored_at, now):
                self._analyst_cache.pop(key, None)
                return None
            if dimension == "technical" and require_chart and not getattr(entry.fact, "chart_path", None):
                return None
            return entry.fact, entry.report

    def put_analyst_bundle(
        self,
        bundle: AnalystReportsBundle,
        *,
        trade_date: str | None = None,
        dimensions: Sequence[AnalystDimension] | None = None,
    ) -> None:
        """将已完成的局部或全量分析师维度写入复用缓存。"""
        code = _safe_norm_code(bundle.stock_code)
        eff_date = trade_date or self._today_fn()
        now = self._clock()
        target_dims = tuple(dimensions) if dimensions is not None else ALL_ANALYST_DIMENSIONS
        with self._lock:
            for dim in target_dims:
                fact = getattr(bundle, f"{dim}_fact", None)
                report = getattr(bundle, f"{dim}_report", None)
                if fact is None or report is None:
                    continue
                self._analyst_cache[(code, dim, eff_date)] = _CachedAnalystSlice(
                    fact=fact,
                    report=report,
                    stored_at=now,
                )

    def record_web_search(self, result: WebSearchResult) -> None:
        """记录单次联网检索的紧凑净摘要供同会话下游参考。"""
        if not result.facts:
            return
        window = ""
        if result.start_date or result.end_date:
            window = f" ({result.start_date or '不限'}~{result.end_date or '不限'})"
        lines = [f"[联网:{result.provider}] {result.query}{window}"]
        for item in result.facts[:5]:
            body = item.fact.strip()
            if len(body) > 200:
                body = body[:197] + "..."
            lines.append(f"- [{item.event_date}] {body}（{item.source}）")
        summary_text = "\n".join(lines)
        mentioned = set(_STOCK_CODE_RE.findall(f"{result.query}\n{summary_text}"))
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            self._web_entries = [e for e in self._web_entries if e.query != result.query]
            self._web_entries.append(
                _CachedWebEntry(
                    query=result.query,
                    summary_text=summary_text,
                    mentioned_codes=mentioned,
                    stored_at=now,
                )
            )

    def record_python_analysis(
        self,
        result: PythonAnalysisResult,
        *,
        stock_codes: Sequence[str] | None = None,
    ) -> None:
        """记录成功的隔离沙箱量化计算净摘要。"""
        if result.status != "SUCCEEDED":
            return
        lines = [f"[沙箱计算] {result.title}"]
        if result.structured_output is not None:
            raw_out = json.dumps(result.structured_output, ensure_ascii=False, default=str)
            if len(raw_out) > 400:
                raw_out = raw_out[:397] + "..."
            lines.append(f"结构化输出: {raw_out}")
        elif result.stdout.strip():
            raw_stdout = result.stdout.strip()
            if len(raw_stdout) > 400:
                raw_stdout = raw_stdout[:397] + "..."
            lines.append(f"输出: {raw_stdout}")
        if result.charts:
            lines.append("图表: " + ", ".join(c.path for c in result.charts))
        summary_text = "\n".join(lines)
        codes = {_safe_norm_code(c) for c in (stock_codes or ()) if c and c.strip()}
        now = self._clock()
        with self._lock:
            self._purge_expired_locked(now)
            self._python_entries = [
                e for e in self._python_entries if not (e.title == result.title and e.stock_codes == codes)
            ]
            self._python_entries.append(
                _CachedPythonEntry(
                    title=result.title,
                    summary_text=summary_text,
                    stock_codes=codes,
                    stored_at=now,
                )
            )

    def build_supplementary_facts(
        self,
        stock_code: str,
        *,
        explicit_facts: str | None = None,
    ) -> str | None:
        """按标的匹配跨工具联网与沙箱净摘要，与显式传入事实去重合并。"""
        norm_code = _safe_norm_code(stock_code)
        now = self._clock()
        sections: list[str] = []
        if explicit_facts and explicit_facts.strip():
            sections.append(explicit_facts.strip())

        with self._lock:
            self._purge_expired_locked(now)
            target_name = self._stock_names.get(norm_code)
            other_names = [
                name for code, name in self._stock_names.items() if code != norm_code and name
            ]

            for py_entry in self._python_entries:
                if not py_entry.stock_codes or norm_code in py_entry.stock_codes:
                    sections.append(py_entry.summary_text)

            for web_entry in self._web_entries:
                blob = f"{web_entry.query}\n{web_entry.summary_text}"
                hits_target = norm_code in web_entry.mentioned_codes or (
                    bool(target_name) and target_name in blob
                )
                other_codes = web_entry.mentioned_codes - {norm_code}
                hits_other_name = any(name in blob for name in other_names)
                if hits_target or (not other_codes and not hits_other_name):
                    sections.append(web_entry.summary_text)

        deduped = list(dict.fromkeys(sec for sec in sections if sec))
        if not deduped:
            return None
        return "\n\n".join(deduped)


class ThreadFactStoreRegistry:
    """按会话 thread_id 管理的短时效 SessionFactStore 注册表。"""

    def __init__(
        self,
        *,
        ttl_seconds: float = DEFAULT_FACT_STORE_TTL_SECONDS,
        max_sessions: int = DEFAULT_MAX_SESSION_STORES,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._ttl_seconds = max(1.0, float(ttl_seconds))
        self._max_sessions = max(1, int(max_sessions))
        self._clock = clock or time.monotonic
        self._lock = threading.Lock()
        self._stores: dict[str, tuple[SessionFactStore, float]] = {}

    def get_or_create(self, thread_id: str) -> SessionFactStore:
        """获取或创建指定会话的短时效复用容器，自动清理过期与超容旧会话。"""
        now = self._clock()
        with self._lock:
            expired = [
                tid
                for tid, (_, ts) in self._stores.items()
                if (now - ts) > self._ttl_seconds
            ]
            for tid in expired:
                self._stores.pop(tid, None)

            existing = self._stores.get(thread_id)
            if existing is not None:
                store, _ = existing
                self._stores[thread_id] = (store, now)
                return store

            while len(self._stores) >= self._max_sessions:
                oldest_tid = min(self._stores, key=lambda tid: self._stores[tid][1])
                self._stores.pop(oldest_tid, None)

            store = SessionFactStore(ttl_seconds=self._ttl_seconds, clock=self._clock)
            self._stores[thread_id] = (store, now)
            return store

    def clear(self) -> None:
        with self._lock:
            self._stores.clear()

    def remove(self, thread_id: str) -> None:
        with self._lock:
            self._stores.pop(thread_id, None)


_thread_registry = ThreadFactStoreRegistry()
_current_fact_store: contextvars.ContextVar[SessionFactStore | None] = contextvars.ContextVar(
    "current_fact_store", default=None
)


def get_thread_fact_store(thread_id: str) -> SessionFactStore:
    """获取或创建指定会话 ID 绑定的短时效事实复用容器。"""
    return _thread_registry.get_or_create(thread_id)


def clear_thread_fact_stores() -> None:
    """清空全局会话级事实复用注册表。"""
    _thread_registry.clear()


def clear_thread_fact_store(thread_id: str) -> None:
    """清理指定会话的事实复用缓存。"""
    _thread_registry.remove(thread_id)


def get_current_fact_store() -> SessionFactStore | None:
    """获取当前上下文中绑定的事实复用容器。"""
    return _current_fact_store.get()


@contextmanager
def fact_reuse_scope(store: SessionFactStore | None) -> Generator[SessionFactStore | None]:
    """将事实复用容器绑定到当前协程或线程上下文。"""
    token = _current_fact_store.set(store)
    try:
        yield store
    finally:
        _current_fact_store.reset(token)
