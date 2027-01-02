"""投研分析师团队并发调度模块。

协调技术面、基本面、资金情绪、消息面四大分析师并发执行，支持会话短时效按维度复用。
"""

import asyncio
import contextvars
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import emit_tool_progress, get_current_execution_context
from fin_arbiter.research.analysts.cache import PersistentAnalystCache, get_analyst_cache
from fin_arbiter.research.analysts.fundamental import FundamentalAnalystAgent
from fin_arbiter.research.analysts.news import NewsAnalystAgent
from fin_arbiter.research.analysts.schema import (
    ALL_ANALYST_DIMENSIONS,
    AnalystDimension,
    AnalystReportsBundle,
)
from fin_arbiter.research.analysts.sentiment import SentimentAnalystAgent
from fin_arbiter.research.analysts.technical import TechnicalAnalystAgent
from fin_arbiter.research.fact_store import get_current_fact_store

_DIM_LABELS: dict[AnalystDimension, str] = {
    "technical": "技术面分析",
    "fundamental": "基本面分析",
    "sentiment": "资金与情绪面",
    "news": "消息面分析",
}


class AnalystTeam:
    """四大分析师并发团队调度器。"""

    def __init__(
        self,
        technical_agent: TechnicalAnalystAgent | None = None,
        fundamental_agent: FundamentalAnalystAgent | None = None,
        sentiment_agent: SentimentAnalystAgent | None = None,
        news_agent: NewsAnalystAgent | None = None,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
        persistent_cache: PersistentAnalystCache | None = None,
        use_persistent_cache: bool | None = None,
    ) -> None:
        self._custom_injected = any(
            x is not None
            for x in (technical_agent, fundamental_agent, sentiment_agent, news_agent, model)
        )
        self._model_name = model_name or settings.quick_model
        self._persistent_cache = persistent_cache
        self._use_persistent_cache = (
            use_persistent_cache if use_persistent_cache is not None else (not self._custom_injected)
        )
        self.technical_agent = technical_agent or TechnicalAnalystAgent(model=model, model_name=model_name)
        self.fundamental_agent = fundamental_agent or FundamentalAnalystAgent(model=model, model_name=model_name)
        self.sentiment_agent = sentiment_agent or SentimentAnalystAgent(model=model, model_name=model_name)
        self.news_agent = news_agent or NewsAnalystAgent(model=model, model_name=model_name)

    @staticmethod
    def _run_agent(
        agent: Any,
        stock_code: str,
        kwargs: dict[str, Any] | None = None,
    ) -> tuple[Any, Any, float]:
        """执行单个分析师审计并统计耗时。"""
        ctx = get_current_execution_context()
        if ctx is not None:
            ctx.check_active()
        start_t = time.perf_counter()
        fact, report = agent.audit(stock_code=stock_code, **(kwargs or {}))
        return fact, report, round(time.perf_counter() - start_t, 2)

    @staticmethod
    def _normalize_dimensions(
        dimensions: Sequence[AnalystDimension] | None,
    ) -> tuple[AnalystDimension, ...]:
        """校验并去重分析师维度列表，默认执行全量四席。"""
        if dimensions is None:
            return ALL_ANALYST_DIMENSIONS
        selected = tuple(dict.fromkeys(dimensions))
        if not selected or any(dim not in ALL_ANALYST_DIMENSIONS for dim in selected):
            raise ValueError(f"分析师维度列表无效: {dimensions}")
        return selected

    @staticmethod
    def _is_cacheable_kwargs(dim: AnalystDimension, kwargs: dict[str, Any] | None) -> bool:
        if not kwargs:
            return True
        return dim == "technical" and set(kwargs.keys()) <= {"generate_chart"}

    def run_parallel(
        self,
        stock_code: str,
        technical_kwargs: dict[str, Any] | None = None,
        fundamental_kwargs: dict[str, Any] | None = None,
        sentiment_kwargs: dict[str, Any] | None = None,
        news_kwargs: dict[str, Any] | None = None,
        dimensions: Sequence[AnalystDimension] | None = None,
        as_of_date: str | None = None,
        force_refresh: bool = False,
    ) -> AnalystReportsBundle:
        """使用线程池按需并发执行指定维度分析师审计。"""
        selected = self._normalize_dimensions(dimensions)

        def _with_as_of(kw: dict[str, Any] | None) -> dict[str, Any] | None:
            if not as_of_date:
                return kw
            merged = dict(kw or {})
            merged.setdefault("as_of_date", as_of_date)
            return merged

        dim_specs: dict[AnalystDimension, tuple[Any, dict[str, Any] | None]] = {
            "technical": (self.technical_agent, _with_as_of(technical_kwargs)),
            "fundamental": (self.fundamental_agent, _with_as_of(fundamental_kwargs)),
            "sentiment": (self.sentiment_agent, _with_as_of(sentiment_kwargs)),
            "news": (self.news_agent, _with_as_of(news_kwargs)),
        }

        t_start = time.perf_counter()
        bundle_kwargs: dict[str, Any] = {}
        elapsed_times: dict[str, float] = {}
        store = get_current_fact_store()
        pcache = (
            (self._persistent_cache or get_analyst_cache())
            if (self._use_persistent_cache and not as_of_date)
            else None
        )
        effective_model = self._model_name or settings.quick_model

        missing_dims: list[AnalystDimension] = []
        cacheable_missing: list[AnalystDimension] = []
        pcache_missing: list[AnalystDimension] = []
        for dim in selected:
            dim_kwargs = dim_specs[dim][1]
            dim_cacheable = self._is_cacheable_kwargs(dim, dim_kwargs)
            require_chart = bool((dim_kwargs or {}).get("generate_chart")) if dim == "technical" else False

            if not force_refresh and dim_cacheable:
                cached = (
                    store.get_analyst_slice(stock_code, dim, require_chart=require_chart)
                    if store is not None
                    else None
                )
                cache_source = "会话缓存"
                if cached is None and pcache is not None:
                    cached = pcache.get(
                        stock_code,
                        dim,
                        model_name=effective_model,
                        require_chart=require_chart,
                    )
                    cache_source = "跨会话缓存"
                    if cached is not None and store is not None:
                        tmp_bundle = AnalystReportsBundle(
                            stock_code=stock_code,
                            **{f"{dim}_fact": cached[0], f"{dim}_report": cached[1]},
                        )
                        store.put_analyst_bundle(tmp_bundle, dimensions=[dim])

                if cached is not None:
                    fact, report = cached
                    bundle_kwargs[f"{dim}_fact"] = fact
                    bundle_kwargs[f"{dim}_report"] = report
                    elapsed_times[dim] = 0.0
                    label = _DIM_LABELS.get(dim, str(dim))
                    emit_tool_progress(
                        sub_stage="analyst_cached",
                        stage="四维分析",
                        message=f"{label}（命中{cache_source}）",
                        data={
                            "stock_code": stock_code,
                            "dimension": dim,
                            "label": label,
                            "elapsed": 0.0,
                            "cached": True,
                            "summary": str(getattr(report, "summary", "") or "")[:240],
                        },
                    )
                    continue

            if dim_cacheable:
                if store is not None:
                    cacheable_missing.append(dim)
                if pcache is not None:
                    pcache_missing.append(dim)
            missing_dims.append(dim)

        if missing_dims:
            with ThreadPoolExecutor(max_workers=len(missing_dims)) as executor:
                future_to_dim = {
                    executor.submit(
                        contextvars.copy_context().run,
                        self._run_agent,
                        dim_specs[dim][0],
                        stock_code,
                        dim_specs[dim][1],
                    ): dim
                    for dim in missing_dims
                }
                for future in as_completed(future_to_dim):
                    dim = future_to_dim[future]
                    fact, report, elapsed = future.result()
                    bundle_kwargs[f"{dim}_fact"] = fact
                    bundle_kwargs[f"{dim}_report"] = report
                    elapsed_times[dim] = elapsed
                    label = _DIM_LABELS.get(dim, str(dim))
                    emit_tool_progress(
                        sub_stage="analyst_done",
                        stage="四维分析",
                        message=f"{label}完成 ({elapsed:.1f}s)",
                        data={
                            "stock_code": stock_code,
                            "dimension": dim,
                            "label": label,
                            "elapsed": elapsed,
                            "summary": str(getattr(report, "summary", "") or "")[:240],
                        },
                    )

        bundle = AnalystReportsBundle(
            stock_code=stock_code,
            **bundle_kwargs,
            elapsed_times=elapsed_times,
            total_elapsed=round(time.perf_counter() - t_start, 2),
        )
        if store is not None and cacheable_missing:
            store.put_analyst_bundle(bundle, dimensions=cacheable_missing)
        if pcache is not None and pcache_missing:
            for dim in pcache_missing:
                fact = getattr(bundle, f"{dim}_fact", None)
                report = getattr(bundle, f"{dim}_report", None)
                if fact is not None and report is not None:
                    pcache.put(stock_code, dim, fact, report, model_name=effective_model)
        return bundle

    async def run_async(
        self,
        stock_code: str,
        technical_kwargs: dict[str, Any] | None = None,
        fundamental_kwargs: dict[str, Any] | None = None,
        sentiment_kwargs: dict[str, Any] | None = None,
        news_kwargs: dict[str, Any] | None = None,
        dimensions: Sequence[AnalystDimension] | None = None,
        as_of_date: str | None = None,
        force_refresh: bool = False,
    ) -> AnalystReportsBundle:
        """异步按需并发执行指定维度分析师审计。"""
        return await asyncio.to_thread(
            self.run_parallel,
            stock_code=stock_code,
            technical_kwargs=technical_kwargs,
            fundamental_kwargs=fundamental_kwargs,
            sentiment_kwargs=sentiment_kwargs,
            news_kwargs=news_kwargs,
            dimensions=dimensions,
            as_of_date=as_of_date,
            force_refresh=force_refresh,
        )
