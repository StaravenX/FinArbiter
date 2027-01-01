"""历史 PIT 选股、事实采集、反泄露脱敏与前复权行情加载模块。"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any

import pandas as pd

from fin_arbiter.core.execution import (
    ExecutionContext,
    execution_context_scope,
    execution_stage_scope,
)
from fin_arbiter.core.token_budget import TokenUsageSummary
from fin_arbiter.research.analysts.fundamental import FundamentalAnalyst
from fin_arbiter.research.analysts.schema import NewsFact
from fin_arbiter.research.analysts.sentiment import SentimentAnalyst
from fin_arbiter.research.analysts.technical import TechnicalAnalyst
from fin_arbiter.research.data.ftshare import _to_float, ftshare_client
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    fetch_index_daily_kline,
    normalize_stock_code,
)
from fin_arbiter.research.screener.engine import QuantScreenerEngine
from fin_arbiter.research.screener.pipeline import AdaptiveScreenerPipeline
from fin_arbiter.research.screener.planner import ScreenerPlannerAgent
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    ScreenerFactorCriteria,
    ScreenerStrategy,
    ScreeningCandidate,
)

logger = logging.getLogger(__name__)
_MARKET_CACHE_LOCK = threading.Lock()


def _shared_market_cache_dir(cache_dir: Path | None) -> Path | None:
    """解析跨周/跨回测共享历史行情缓存目录；单测临时目录保持隔离不污染仓库。"""
    if cache_dir is None:
        return None
    if cache_dir.parent.parent.name == "eval_runs":
        return cache_dir.parent.parent / "_market_cache"
    return cache_dir / "_market_cache"


def _atomic_write_csv_gz(df: pd.DataFrame, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f".{threading.get_ident()}.tmp.gz")
    df.to_csv(tmp, index=False, compression="gzip")
    tmp.replace(target)


def _fetch_cached_qfq_kline(
    code: str,
    *,
    as_of_date: str,
    min_start_date: date | None = None,
    cache_dir: Path | None = None,
) -> pd.DataFrame:
    """按股票共享缓存前复权日 K 线，避免多周与多轮回测重复拉取相同历史区间。"""
    clean_code = normalize_stock_code(code)
    target_day = date.fromisoformat(as_of_date)
    req_start = min_start_date or (target_day - timedelta(days=260))
    shared_dir = _shared_market_cache_dir(cache_dir)
    cache_file = (shared_dir / "kline_qfq" / f"{clean_code}.csv.gz") if shared_dir else None

    if cache_file is not None and cache_file.exists():
        try:
            cached = pd.read_csv(cache_file, dtype={"date": str})
            if not cached.empty and "date" in cached.columns:
                cached["date"] = cached["date"].astype(str).str.slice(0, 10)
                min_d = date.fromisoformat(str(cached["date"].min()))
                max_d = date.fromisoformat(str(cached["date"].max()))
                if max_d >= target_day and min_d <= req_start:
                    return cached[cached["date"] <= as_of_date].copy()
        except Exception as exc:
            logger.debug("读取共享 K 线缓存 %s 失败，回退重拉: %s", clean_code, exc)

    fetch_end = max(target_day, date.today()) if cache_file is not None else target_day
    span_days = max(
        (date.today() - req_start).days + 60,
        (fetch_end - req_start).days + 60,
        180,
    )
    frame = fetch_daily_kline(clean_code, days=span_days, adjust="qfq", as_of_date=as_of_date)
    if frame is None or frame.empty:
        return pd.DataFrame()

    frame = frame.copy()
    frame["date"] = frame["date"].astype(str).str.slice(0, 10)
    frame = frame.sort_values("date", kind="stable").drop_duplicates(subset=["date"], keep="last")

    if cache_file is not None:
        with _MARKET_CACHE_LOCK:
            merged = frame
            if cache_file.exists():
                try:
                    prev = pd.read_csv(cache_file, dtype={"date": str})
                    if not prev.empty and "date" in prev.columns:
                        prev["date"] = prev["date"].astype(str).str.slice(0, 10)
                        merged = (
                            pd.concat([prev, frame], ignore_index=True)
                            .sort_values("date", kind="stable")
                            .drop_duplicates(subset=["date"], keep="last")
                        )
                except Exception:
                    merged = frame
            try:
                _atomic_write_csv_gz(merged, cache_file)
            except Exception as exc:
                logger.debug("写入共享 K 线缓存 %s 失败: %s", clean_code, exc)

    return frame[frame["date"] <= as_of_date].copy()

_ISO_DATE_RE = re.compile(r"(?<![0-9A-Za-z])(\d{4})-(\d{2})-(\d{2})(?![0-9A-Za-z])")
_COMPACT_DATE_RE = re.compile(r"(?<![0-9A-Za-z])(20\d{2})(\d{2})(\d{2})(?![0-9A-Za-z])")
_REPORT_PERIOD_RE = re.compile(r"(?<![0-9A-Za-z])(20\d{2})(Q[1-4])(?![0-9A-Za-z])", re.IGNORECASE)
_YEAR_RE = re.compile(r"(?<![0-9A-Za-z])(20\d{2})(?![0-9A-Za-z])")
_SECTOR_TAG_RE = re.compile(r"(行业|概念)\[[^\]]+\]")
_TOP_HOLDERS_RE = re.compile(r"；?前(?:三|五|十)大流通股东[:：][^；。]*")


def shift_date_years(value: date, years: int = -4) -> date:
    """将日期按年平移，闰日自动回退至 2 月 28 日。"""
    target_year = value.year + years
    try:
        return value.replace(year=target_year)
    except ValueError:
        return value.replace(year=target_year, day=28)


def _limit_ratio(code: str) -> Decimal:
    if code.startswith(("30", "68")):
        return Decimal("0.20")
    if code.startswith(("8", "4", "92")):
        return Decimal("0.30")
    return Decimal("0.10")


def _round_price(value: Decimal) -> float:
    return float(value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def build_rebalance_schedule(
    start_date: date,
    end_date: date,
    rebalance_every: int = 5,
) -> tuple[list[date], list[date]]:
    """返回区间内全部交易日列表与按交易日步长选取的调仓信号日列表。"""
    if start_date > end_date:
        raise ValueError("回测起止日期倒置")
    if rebalance_every < 1:
        raise ValueError("rebalance_every 必须为正整数")

    trade_dates: list[date] = []
    if ftshare_client.is_enabled:
        try:
            raw_days = ftshare_client.fetch_trading_calendar(start_date - timedelta(days=10), end_date)
            for ds in raw_days:
                d_obj = date.fromisoformat(ds[:10])
                if start_date <= d_obj <= end_date:
                    trade_dates.append(d_obj)
        except Exception as exc:
            logger.warning("FtShare 交易日历获取失败，回退至沪深300指数日期: %s", exc)

    if not trade_dates:
        span_days = max((date.today() - start_date).days, (end_date - start_date).days) + 60
        span_days = max(span_days, 120)
        idx_df = fetch_index_daily_kline("sh000300", days=span_days)
        if idx_df is not None and not idx_df.empty:
            for ds in idx_df["date"].astype(str):
                d_obj = date.fromisoformat(ds[:10])
                if start_date <= d_obj <= end_date:
                    trade_dates.append(d_obj)

    trade_dates = sorted(set(trade_dates))
    if len(trade_dates) < 2:
        raise RuntimeError(f"区间 {start_date} ~ {end_date} 有效交易日不足 2 天")

    rebalance_days = [
        trade_dates[idx]
        for idx in range(0, len(trade_dates) - 1, rebalance_every)
    ]
    return trade_dates, rebalance_days


def _build_default_strategy(
    *,
    min_market_cap: float = 50.0,
) -> ScreenerStrategy:
    return ScreenerStrategy(
        strategy_name=f"PIT全市场流动性动量(市值>={int(min_market_cap)}亿)",
        target_industry=None,
        market_sentiment="NEUTRAL",
        exclude_st=True,
        trend_filter=True,
        sort_by="pct_change_20d",
        sort_ascending=False,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="market_cap_bn",
                operator=FactorOperator.GTE,
                value=min_market_cap,
                description="市值流动性门槛",
            ),
            ScreenerFactorCriteria(
                factor_name="amount",
                operator=FactorOperator.GTE,
                value=1e8,
                description="成交额不低于1亿元",
            ),
        ],
    )


_DYNAMIC_PLANNER_QUERY = (
    "结合当前全市场状态简报，为周频全市场选股生成多因子准入条件与 composite_score 权重（factor_weights）："
    "剔除 ST 及退市警示股，设定流动性下限与单行业集中度上限（max_per_industry），"
    "并在 3 到 5 只范围内结合市场环境自主确定候选数量区间。"
)


def evaluate_pit_market_regime(
    as_of_date: str,
    *,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """基于历史基准日快照与宽基指数计算脱敏 PIT 市场状态简报，支持磁盘缓存。"""
    cache_file = (cache_dir / f"regime_{as_of_date}.json") if cache_dir else None
    if cache_file and cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))

    snapshot = _load_cached_pit_snapshot(as_of_date, cache_dir=cache_dir)
    engine = QuantScreenerEngine()
    std_df = engine.get_market_snapshot(snapshot)
    regime = engine.evaluate_market_breadth(
        std_df,
        as_of_date=as_of_date,
        include_index_trend=True,
        include_industry_names=False,
    )
    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(regime, ensure_ascii=False, indent=2), encoding="utf-8")
    return regime


def _load_filtered_pit_snapshot(as_of_date: str):
    snapshot = ftshare_client.fetch_market_snapshot(trade_date=as_of_date)
    if snapshot is None or snapshot.empty:
        raise RuntimeError(f"未获取到 {as_of_date} 全市场快照")

    # 仅保留沪深主板、创业板与科创板标的，过滤北交所高波动小微盘
    if "stock_code" in snapshot.columns:
        code_col = "stock_code"
    elif "代码" in snapshot.columns:
        code_col = "代码"
    elif "symbol" in snapshot.columns:
        code_col = "symbol"
    else:
        code_col = "code"
    snapshot = snapshot.copy()
    norm_codes = snapshot[code_col].astype(str).str.extract(r"(\d{6})")[0].fillna("")
    return snapshot[norm_codes.str.startswith(("00", "30", "60", "68"))].copy()


def _load_cached_pit_snapshot(as_of_date: str, *, cache_dir: Path | None = None):
    shared_dir = _shared_market_cache_dir(cache_dir)
    cache_file = (shared_dir / "snapshots" / f"{as_of_date}.csv.gz") if shared_dir else None
    if cache_file is not None and cache_file.exists():
        try:
            cached = pd.read_csv(cache_file)
            if not cached.empty:
                return cached
        except Exception as exc:
            logger.debug("读取共享快照缓存 %s 失败，回退重拉: %s", as_of_date, exc)

    filtered = _load_filtered_pit_snapshot(as_of_date)
    if cache_file is not None and not filtered.empty:
        with _MARKET_CACHE_LOCK:
            try:
                _atomic_write_csv_gz(filtered, cache_file)
            except Exception as exc:
                logger.debug("写入共享快照缓存 %s 失败: %s", as_of_date, exc)
    return filtered


def _make_pit_kline_fetcher(as_of_date: str, *, cache_dir: Path | None = None):
    def _pit_kline(code: str):
        return _fetch_cached_qfq_kline(code, as_of_date=as_of_date, cache_dir=cache_dir)

    return _pit_kline


def screen_weekly_candidates(
    as_of_date: str,
    *,
    top_n: int = 3,
    pool_size: int = 15,
    exclude_codes: set[str] | None = None,
    cache_dir: Path | None = None,
) -> tuple[list[ScreeningCandidate], list[str]]:
    """按历史基准日执行静态基线 PIT 全市场选股，支持磁盘缓存。"""
    excluded = {normalize_stock_code(c) for c in (exclude_codes or set())}
    cache_file = (cache_dir / f"screen_static_{as_of_date}.json") if cache_dir else None
    legacy_cache = (cache_dir / f"screen_{as_of_date}.json") if cache_dir else None

    ranked_candidates: list[ScreeningCandidate] = []
    read_file = cache_file if (cache_file and cache_file.exists()) else (
        legacy_cache if (legacy_cache and legacy_cache.exists()) else None
    )
    if read_file is not None:
        raw = json.loads(read_file.read_text(encoding="utf-8"))
        ranked_candidates = [ScreeningCandidate.model_validate(item) for item in raw.get("candidates", [])]
    else:
        snapshot = _load_cached_pit_snapshot(as_of_date, cache_dir=cache_dir)
        engine = QuantScreenerEngine(
            trend_pool_limit=30,
            trend_max_workers=4,
            history_days=180,
            kline_fetcher=_make_pit_kline_fetcher(as_of_date, cache_dir=cache_dir),
        )
        std_df = engine.get_market_snapshot(snapshot)

        for min_mcap in (50.0, 30.0):
            strategy = _build_default_strategy(min_market_cap=min_mcap)
            ranked_candidates, _, _ = engine._run_screening(strategy=strategy, df=std_df)
            if len(ranked_candidates) >= max(top_n, 1):
                break
            logger.info("%s 档位市值>=%s亿 命中 %d 只（不足 %d），放宽重试", as_of_date, min_mcap, len(ranked_candidates), top_n)

        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(
                    {
                        "as_of_date": as_of_date,
                        "candidates": [c.model_dump(mode="json") for c in ranked_candidates],
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    pool_codes = [c.stock_code for c in ranked_candidates[:pool_size]]
    fresh = [c for c in ranked_candidates if c.stock_code not in excluded][:top_n]
    return fresh, pool_codes


def screen_weekly_candidates_dynamic(
    as_of_date: str,
    *,
    top_n: int | None = None,
    pool_size: int = 15,
    exclude_codes: set[str] | None = None,
    cache_dir: Path | None = None,
) -> tuple[list[ScreeningCandidate], list[str], dict[str, Any]]:
    """按历史基准日执行市场状态感知 + 动态权重 Planner 选股，支持磁盘缓存。"""
    excluded = {normalize_stock_code(c) for c in (exclude_codes or set())}
    cache_file = (cache_dir / f"screen_dynamic_{as_of_date}.json") if cache_dir else None

    if cache_file and cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        ranked_candidates = [ScreeningCandidate.model_validate(item) for item in raw.get("candidates", [])]
        raw_strat = raw.get("strategy") or {}
        selected_range = raw.get("selected_range")
        if not selected_range:
            s_min = max(1, min(int(raw_strat.get("min_candidates", 3)), 5))
            s_max = max(s_min, min(int(raw_strat.get("max_candidates", 5)), 5))
            selected_range = [s_min, s_max]
        meta = {
            "regime": raw.get("regime"),
            "strategy": raw_strat,
            "llm_calls": int(raw.get("llm_calls", 0)),
            "elapsed_seconds": float(raw.get("elapsed_seconds", 0.0)),
            "fallback_used": bool(raw.get("fallback_used", False)),
            "adjusted_action": raw.get("adjusted_action"),
            "token_usage": raw.get("token_usage"),
            "selected_range": selected_range,
        }
    else:
        t0 = time.perf_counter()
        llm_calls = 0
        fallback_used = False
        adjusted_action: str | None = None

        snapshot = _load_cached_pit_snapshot(as_of_date, cache_dir=cache_dir)
        engine = QuantScreenerEngine(
            trend_max_workers=4,
            history_days=180,
            kline_fetcher=_make_pit_kline_fetcher(as_of_date, cache_dir=cache_dir),
        )
        std_df = engine.get_market_snapshot(snapshot)
        regime = engine.evaluate_market_breadth(
            std_df,
            as_of_date=as_of_date,
            include_index_trend=True,
            include_industry_names=False,
        )

        planner = ScreenerPlannerAgent()
        planner_ctx = ExecutionContext(task_id=f"eval-planner-{as_of_date}", enforce_budget=False)
        with execution_context_scope(planner_ctx), execution_stage_scope("screener_planner"):
            result = AdaptiveScreenerPipeline(engine=engine, planner=planner).run(
                user_query=_DYNAMIC_PLANNER_QUERY,
                custom_df=std_df,
                max_iterations=1,
                trend_filter=True,
                allow_relaxation=True,
                market_breadth=regime,
                max_candidates_cap=5,
            )
            strategy = result.strategy
            ranked_candidates = list(result.candidates)
            min_c = max(1, min(int(strategy.min_candidates), 5))
            max_c = max(min_c, min(int(strategy.max_candidates), 5))
            for it in result.iterations:
                if it.action in {"LOOSEN", "TIGHTEN"}:
                    adjusted_action = it.action
                    break
            if not ranked_candidates:
                logger.warning(
                    "%s 动态 Planner 放宽后仍命中 0 只，回退静态基线兜底",
                    as_of_date,
                )
                fallback_fresh, _ = screen_weekly_candidates(
                    as_of_date,
                    top_n=max(pool_size, top_n or max_c),
                    pool_size=pool_size,
                    cache_dir=cache_dir,
                )
                ranked_candidates = fallback_fresh
                fallback_used = True
            llm_calls = 1 + (1 if adjusted_action else 0)

        selected_range = [min_c, max_c]
        planner_tok: TokenUsageSummary = planner_ctx.export_token_usage()
        elapsed = round(time.perf_counter() - t0, 2)
        strategy_dict = strategy.model_dump(mode="json")
        tok_dict = planner_tok.model_dump(mode="json")
        meta = {
            "regime": regime,
            "strategy": strategy_dict,
            "llm_calls": planner_tok.total_calls or llm_calls,
            "elapsed_seconds": elapsed,
            "fallback_used": fallback_used,
            "adjusted_action": adjusted_action,
            "token_usage": tok_dict,
            "selected_range": selected_range,
        }
        if cache_file:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps(
                    {
                        "as_of_date": as_of_date,
                        "regime": regime,
                        "strategy": strategy_dict,
                        "candidates": [c.model_dump(mode="json") for c in ranked_candidates],
                        "llm_calls": meta["llm_calls"],
                        "elapsed_seconds": elapsed,
                        "fallback_used": fallback_used,
                        "adjusted_action": adjusted_action,
                        "token_usage": tok_dict,
                        "selected_range": selected_range,
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    pool_codes = [c.stock_code for c in ranked_candidates[:pool_size]]
    max_limit = min(int(meta["selected_range"][1]), 5)
    limit_n = top_n if (top_n is not None and top_n > 0) else max_limit
    fresh = [c for c in ranked_candidates if c.stock_code not in excluded][:limit_n]
    return fresh, pool_codes, meta


def _mask_text(
    text: str,
    *,
    stock_code: str,
    stock_name: str | None,
    alias: str,
    year_shift: int,
) -> str:
    masked = text.replace(stock_code, alias)
    if stock_name and stock_name.strip():
        masked = masked.replace(stock_name.strip(), alias)
    # 同步处理带交易所后缀的代码写法
    for suffix in (".SH", ".SZ", ".BJ", ".sh", ".sz", ".bj"):
        masked = masked.replace(f"{stock_code}{suffix}", alias)

    def _repl_iso(match: re.Match[str]) -> str:
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 2015 <= y <= 2030:
            try:
                shifted = shift_date_years(date(y, m, d), year_shift)
                return shifted.isoformat()
            except ValueError:
                return f"{y + year_shift:04d}-{m:02d}-{d:02d}"
        return match.group(0)

    def _repl_compact(match: re.Match[str]) -> str:
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        if 2015 <= y <= 2030 and 1 <= m <= 12 and 1 <= d <= 31:
            try:
                shifted = shift_date_years(date(y, m, d), year_shift)
                return shifted.strftime("%Y%m%d")
            except ValueError:
                return match.group(0)
        return match.group(0)

    def _repl_rp(match: re.Match[str]) -> str:
        y = int(match.group(1))
        if 2015 <= y <= 2030:
            return f"{y + year_shift}{match.group(2)}"
        return match.group(0)

    masked = _ISO_DATE_RE.sub(_repl_iso, masked)
    masked = _COMPACT_DATE_RE.sub(_repl_compact, masked)
    masked = _REPORT_PERIOD_RE.sub(_repl_rp, masked)
    # 处理如“2026年”或独立年份标记
    def _repl_year(match: re.Match[str]) -> str:
        y = int(match.group(1))
        if 2023 <= y <= 2030:
            return str(y + year_shift)
        return match.group(0)

    masked = _YEAR_RE.sub(_repl_year, masked)
    return masked


def _mask_recursive(
    obj: Any,
    *,
    stock_code: str,
    stock_name: str | None,
    alias: str,
    year_shift: int,
    field_name: str = "",
) -> Any:
    if isinstance(obj, dict):
        return {
            k: _mask_recursive(
                v,
                stock_code=stock_code,
                stock_name=stock_name,
                alias=alias,
                year_shift=year_shift,
                field_name=str(k),
            )
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [
            _mask_recursive(
                v,
                stock_code=stock_code,
                stock_name=stock_name,
                alias=alias,
                year_shift=year_shift,
                field_name=field_name,
            )
            for v in obj
        ]
    if isinstance(obj, str):
        if field_name == "stock_code":
            return alias
        if field_name == "industry":
            return "脱敏行业"
        cleaned = _SECTOR_TAG_RE.sub(lambda m: f"{m.group(1)}[脱敏板块]", obj)
        cleaned = _TOP_HOLDERS_RE.sub("", cleaned)
        return _mask_text(
            cleaned,
            stock_code=stock_code,
            stock_name=stock_name,
            alias=alias,
            year_shift=year_shift,
        )
    return obj


def mask_facts_payload(
    raw_facts: dict[str, dict[str, Any]],
    *,
    stock_code: str,
    alias: str,
    stock_name: str | None = None,
    year_shift: int = -4,
) -> dict[str, dict[str, Any]]:
    """对四维客观事实字典执行反泄露脱敏，保留全部量价与财务数值。"""
    clean_code = normalize_stock_code(stock_code)
    return _mask_recursive(
        raw_facts,
        stock_code=clean_code,
        stock_name=stock_name,
        alias=alias,
        year_shift=year_shift,
    )


def _build_quant_news_fact(stock_code: str, as_of_date: str) -> NewsFact:
    """构造仅包含结构化风控与外盘涨跌幅的 PIT 消息面事实，屏蔽自由文本新闻。"""
    risk_events: list[str] = []
    global_snapshot: list[str] = []
    if ftshare_client.is_enabled:
        try:
            risk_events = ftshare_client.fetch_risk_events(stock_code, as_of_date=as_of_date)
        except Exception as exc:
            logger.debug("获取 %s (%s) 风险事件失败: %s", stock_code, as_of_date, exc)
        try:
            global_snapshot = ftshare_client.fetch_global_indices(as_of_date=as_of_date)
        except Exception as exc:
            logger.debug("获取 %s 外盘指数失败: %s", as_of_date, exc)

    risk_note = f"风险节点 {len(risk_events)} 条" if risk_events else "无近期解禁或高比例质押告警"
    global_note = f"外盘基准 {len(global_snapshot)} 项" if global_snapshot else "外盘基准暂缺"
    summary = (
        f"标的 {stock_code} 截至基准日 {as_of_date}："
        f"仅纳入结构化风控与外盘指标（已屏蔽自由文本新闻、公告与异动正文）；"
        f"{risk_note}，{global_note}。"
    )
    return NewsFact(
        stock_code=stock_code,
        as_of_date=as_of_date,
        headline_summaries=[],
        official_announcements=[],
        industry_macro_events=[],
        upcoming_calendar_events=risk_events,
        global_market_snapshot=global_snapshot,
        global_macro_flashes=[],
        summary=summary,
    )


def fetch_pit_facts(
    stock_code: str,
    as_of_date: str,
    *,
    cache_dir: Path,
    stock_name: str | None = None,
    mask: bool = True,
    alias: str | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """并发采集并缓存单个标的在历史基准日的四维事实，返回 (原始, 脱敏) 二元组。"""
    clean_code = normalize_stock_code(stock_code)
    cache_file = cache_dir / "facts_cache" / f"{as_of_date}_{clean_code}.json"

    if cache_file.exists():
        raw_facts = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        tasks = {
            "technical": lambda: TechnicalAnalyst().analyze(
                clean_code, days=180, generate_chart=False, as_of_date=as_of_date
            ),
            "fundamental": lambda: FundamentalAnalyst().analyze(
                clean_code, stock_name=stock_name, as_of_date=as_of_date
            ),
            "sentiment": lambda: SentimentAnalyst().analyze(
                clean_code, as_of_date=as_of_date
            ),
            "news": lambda: _build_quant_news_fact(clean_code, as_of_date),
        }
        raw_facts: dict[str, dict[str, Any]] = {}
        with ThreadPoolExecutor(max_workers=4) as pool:
            futs = {
                dim: pool.submit(contextvars.copy_context().run, fn)
                for dim, fn in tasks.items()
            }
            for dim, fut in futs.items():
                fact_obj = fut.result()
                raw_facts[dim] = fact_obj.model_dump(mode="json")

        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(raw_facts, ensure_ascii=False, indent=2), encoding="utf-8")

    if not mask:
        return raw_facts, raw_facts
    target_alias = alias or f"STK_{clean_code[-4:]}"
    masked = mask_facts_payload(
        raw_facts,
        stock_code=clean_code,
        alias=target_alias,
        stock_name=stock_name,
    )
    return raw_facts, masked


def load_qfq_bars(
    codes: Sequence[str],
    start_date: date,
    end_date: date,
    *,
    cache_dir: Path,
) -> dict[str, dict[date, dict[str, float]]]:
    """拉取并缓存标的前复权（qfq）日 K 线，并基于板块规则计算涨跌停价。"""
    unique_codes = sorted({normalize_stock_code(c) for c in codes})
    bars_dir = cache_dir / "bars_cache"
    bars_dir.mkdir(parents=True, exist_ok=True)

    result: dict[str, dict[date, dict[str, float]]] = {}
    for code in unique_codes:
        cache_file = bars_dir / f"{code}_{start_date.isoformat()}_{end_date.isoformat()}.json"
        if cache_file.exists():
            raw = json.loads(cache_file.read_text(encoding="utf-8"))
            result[code] = {date.fromisoformat(k): v for k, v in raw.items()}
            continue

        frame = _fetch_cached_qfq_kline(
            code,
            as_of_date=end_date.isoformat(),
            min_start_date=start_date - timedelta(days=20),
            cache_dir=cache_dir,
        )
        ratio = _limit_ratio(code)
        code_bars: dict[str, dict[str, float]] = {}
        prev_close: Decimal | None = None
        if frame is not None and not frame.empty:
            frame = frame.sort_values("date", kind="stable")
            for _, row in frame.iterrows():
                d_str = str(row["date"])[:10]
                d_obj = date.fromisoformat(d_str)
                open_p = _to_float(row.get("open"))
                high_p = _to_float(row.get("high"))
                low_p = _to_float(row.get("low"))
                close_p = _to_float(row.get("close"))
                vol_p = _to_float(row.get("volume"))
                if None in (open_p, high_p, low_p, close_p) or close_p <= 0:
                    continue
                if d_obj >= start_date:
                    limit_up: float | None = None
                    limit_down: float | None = None
                    if prev_close is not None and prev_close > 0:
                        limit_up = _round_price(prev_close * (Decimal(1) + ratio))
                        limit_down = _round_price(prev_close * (Decimal(1) - ratio))
                    bar_item: dict[str, float] = {
                        "open": float(open_p),
                        "high": float(high_p),
                        "low": float(low_p),
                        "close": float(close_p),
                        "limit_up": limit_up if limit_up is not None else float(close_p) * 2.0,
                        "limit_down": limit_down if limit_down is not None else 0.01,
                    }
                    if vol_p is not None and vol_p >= 0:
                        bar_item["volume"] = float(vol_p)
                    code_bars[d_str] = bar_item
                prev_close = Decimal(str(round(float(close_p), 4)))

        cache_file.write_text(json.dumps(code_bars, ensure_ascii=False), encoding="utf-8")
        result[code] = {date.fromisoformat(k): v for k, v in code_bars.items()}
    return result


def load_benchmark_series(
    start_date: date,
    end_date: date,
    *,
    cache_dir: Path,
    benchmark: str = "csi300",
) -> list[tuple[date, float]]:
    """拉取指定宽基指数基准收盘序列（按日期升序）。"""
    from fin_arbiter.backtest.pit_runner import BENCHMARK_SPECS

    bench_key = benchmark if benchmark in BENCHMARK_SPECS else "csi300"
    symbol, _ = BENCHMARK_SPECS[bench_key]
    cache_file = cache_dir / f"{bench_key}_{start_date.isoformat()}_{end_date.isoformat()}.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        if raw:
            return [(date.fromisoformat(d), float(c)) for d, c in raw]

    span_days = max((date.today() - start_date).days, (end_date - start_date).days) + 60
    span_days = max(span_days, 120)
    idx_df = fetch_index_daily_kline(symbol, days=span_days)
    series: list[tuple[date, float]] = []
    if idx_df is not None and not idx_df.empty:
        idx_df = idx_df.sort_values("date", kind="stable")
        for _, row in idx_df.iterrows():
            d_obj = date.fromisoformat(str(row["date"])[:10])
            close_p = _to_float(row.get("close"))
            if start_date <= d_obj <= end_date and close_p and close_p > 0:
                series.append((d_obj, float(close_p)))

    if series:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps([[d.isoformat(), c] for d, c in series], ensure_ascii=False),
            encoding="utf-8",
        )
    return series


def resolve_shifted_datetime(d_obj: date, hour: int = 18, year_shift: int = -4) -> datetime:
    """将真实日期映射为平移后的 UTC 时间戳，供独立记忆库 PIT 检索使用。"""
    from datetime import UTC

    shifted = shift_date_years(d_obj, year_shift)
    return datetime(shifted.year, shifted.month, shifted.day, hour, 0, tzinfo=UTC)
