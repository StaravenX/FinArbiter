"""本地量化初筛执行引擎。

实现基于全市场行情快照的 0 Token 向量化多因子过滤、市场广度统计与中期趋势复筛。
"""

import json
import logging
import math
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from math import isfinite
from threading import Lock
from typing import Any

import pandas as pd
import requests

from fin_arbiter.research.data.indicators import _calculate_atr_14_pct, _calculate_rsi_14
from fin_arbiter.research.data.market_data import fetch_daily_kline, normalize_stock_code
from fin_arbiter.research.screener.industry import EastmoneyIndustryProvider
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    ScreenerFactorCriteria,
    ScreenerStrategy,
    ScreeningCandidate,
)

HISTORY_FACTORS = frozenset(
    {
        "pct_change_5d",
        "pct_change_20d",
        "bias_ma20",
        "rsi_14",
        "vol_ratio_5d",
        "atr_14_pct",
        "drawdown_20d_pct",
        "ma_bullish",
    }
)

SINA_STOCK_COUNT_URL = (
    "http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    "Market_Center.getHQNodeStockCount?node=hs_a"
)
SINA_STOCK_PAGE_URL = (
    "http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    "Market_Center.getHQNodeData"
)
SINA_QUOTE_URL = "https://hq.sinajs.cn/list="
SINA_HEADERS = {"Referer": "https://finance.sina.com.cn/"}
_SINA_TIMEOUT = (5, 15)
_SINA_PAGE_SIZE = 80
_SINA_DATE_BATCH_SIZE = 100
_SYMBOL_PATTERN = re.compile(r"^(sh|sz|bj)(\d{6})$")
_HQ_LINE_PATTERN = re.compile(r'var\s+hq_str_([a-zA-Z0-9]+)="([^"]*)";?')
logger = logging.getLogger(__name__)


def _safe_json_decode(text: str) -> Any:
    """解析 JSON 字符串，非标准格式时回退 demjson 解码。"""
    try:
        return json.loads(text)
    except Exception:
        from akshare.utils import demjson

        return demjson.decode(text)


def _to_finite_float(value: Any) -> float | None:
    """转换为有限浮点数，失败或非有限数值返回 None。"""
    if value is None or isinstance(value, bool):
        return None
    try:
        num = float(value)
    except (ValueError, TypeError):
        return None
    return num if isfinite(num) else None


def _fetch_sina_pages(session: requests.Session) -> list[dict[str, Any]]:
    """分页抓取新浪全市场行情快照条目，跳过格式异常或重复的单条记录。"""
    resp_count = session.get(SINA_STOCK_COUNT_URL, timeout=_SINA_TIMEOUT)
    resp_count.raise_for_status()
    count_data = _safe_json_decode(resp_count.text.strip())
    try:
        total_count = int(count_data)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"全市场股票总数格式异常: {count_data}") from exc
    if total_count <= 0:
        raise ValueError(f"全市场股票总数必须为正整数: {total_count}")

    total_pages = math.ceil(total_count / _SINA_PAGE_SIZE)

    def _fetch_single_page(page: int) -> list[dict[str, Any]]:
        params = {
            "page": str(page),
            "num": str(_SINA_PAGE_SIZE),
            "sort": "symbol",
            "asc": 1,
            "node": "hs_a",
            "symbol": "",
            "_s_r_a": "page",
        }
        resp_page = session.get(SINA_STOCK_PAGE_URL, params=params, timeout=_SINA_TIMEOUT)
        resp_page.raise_for_status()
        page_items = _safe_json_decode(resp_page.text.strip())
        if not isinstance(page_items, list):
            raise TypeError(f"第 {page} 页快照数据格式异常")
        return page_items

    if total_pages <= 1:
        pages_results = [_fetch_single_page(1)]
    else:
        with ThreadPoolExecutor(max_workers=min(6, total_pages)) as pool:
            pages_results = list(pool.map(_fetch_single_page, range(1, total_pages + 1)))

    all_items: list[dict[str, Any]] = []
    seen_symbols: set[str] = set()

    for page, page_items in enumerate(pages_results, start=1):
        if not page_items:
            break

        for item in page_items:
            if not isinstance(item, dict):
                logger.warning("第 %s 页包含非字典行情项，已跳过", page)
                continue
            sym = str(item.get("symbol", "")).strip().lower()
            code = str(item.get("code", "")).strip()
            matched = _SYMBOL_PATTERN.match(sym)
            if not matched or matched.group(2) != code:
                logger.warning("跳过标识与代码不匹配记录: symbol=%s, code=%s", sym, code)
                continue
            if sym in seen_symbols:
                logger.warning("跳过重复股票标识: %s", sym)
                continue
            seen_symbols.add(sym)
            all_items.append(item)

    return all_items


def _fetch_sina_trade_dates(session: requests.Session, symbols: list[str]) -> dict[str, str]:
    """分批并发从新浪实时行情接口提取交易日期，单只日期缺失或格式异常时跳过。"""
    if not symbols:
        return {}

    def _fetch_batch(batch: list[str]) -> dict[str, str]:
        url = f"{SINA_QUOTE_URL}{','.join(batch)}"
        resp_quote = None
        for attempt in range(3):
            try:
                resp_quote = session.get(url, headers=SINA_HEADERS, timeout=_SINA_TIMEOUT)
                resp_quote.raise_for_status()
                break
            except (requests.Timeout, requests.ConnectionError) as exc:
                if attempt == 2:
                    raise RuntimeError("新浪行情日期接口连接失败，已尝试 3 次") from exc
                logger.warning("新浪行情日期接口连接失败，正在重试 (%s/3)", attempt + 1)
                time.sleep(0.5 * (2**attempt))

        assert resp_quote is not None
        content_text = resp_quote.content.decode("gb18030", errors="replace")
        batch_found: dict[str, str] = {}
        for match in _HQ_LINE_PATTERN.finditer(content_text):
            q_sym = match.group(1).lower()
            q_val = match.group(2).strip()
            fields = q_val.split(",") if q_val else []
            if len(fields) <= 30:
                logger.warning("跳过字段不完整的行情日期行: %s", q_sym)
                continue
            date_raw = fields[30].strip()
            try:
                batch_found[q_sym] = date.fromisoformat(date_raw).isoformat()
            except ValueError:
                logger.warning("跳过非法交易日期 %s: %s", q_sym, date_raw)

        batch_dates: dict[str, str] = {}
        for sym in batch:
            if sym in batch_found:
                batch_dates[sym] = batch_found[sym]
            else:
                logger.warning("批次未返回股票 %s 的行情日期", sym)
        return batch_dates

    batches = [
        symbols[idx : idx + _SINA_DATE_BATCH_SIZE]
        for idx in range(0, len(symbols), _SINA_DATE_BATCH_SIZE)
    ]
    if len(batches) == 1:
        return _fetch_batch(batches[0])

    symbol_dates: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=min(6, len(batches))) as pool:
        for batch_dates in pool.map(_fetch_batch, batches):
            symbol_dates.update(batch_dates)
    return symbol_dates


def _build_sina_records(
    items: list[dict[str, Any]],
    symbol_dates: dict[str, str],
) -> list[dict[str, Any]]:
    """清洗并构建标准化行情记录，单只关键字段异常时记录日志并跳过。"""
    records: list[dict[str, Any]] = []
    for item in items:
        sym = str(item.get("symbol", "")).strip().lower()
        code = str(item.get("code", "")).strip()
        current_price = _to_finite_float(item.get("trade"))
        pct_change = _to_finite_float(item.get("changepercent"))
        if not code or current_price is None or pct_change is None:
            logger.warning("跳过核心行情字段缺失或非法股票: %s", sym or code)
            continue

        name = str(item.get("name") or "").strip() or code
        mktcap = _to_finite_float(item.get("mktcap"))
        nmc = _to_finite_float(item.get("nmc"))
        high = _to_finite_float(item.get("high"))
        low = _to_finite_float(item.get("low"))
        settlement = _to_finite_float(item.get("settlement"))
        amplitude_1d = (
            round((high - low) / settlement * 100.0, 2)
            if high is not None and low is not None and settlement is not None and settlement > 0 and high >= low
            else None
        )
        records.append(
            {
                "stock_code": code,
                "stock_name": name,
                "current_price": current_price,
                "pct_change_1d": pct_change,
                "amount": _to_finite_float(item.get("amount")),
                "volume": _to_finite_float(item.get("volume")),
                "turnover_rate": _to_finite_float(item.get("turnoverratio")),
                "pe_ttm": _to_finite_float(item.get("per")),
                "pb": _to_finite_float(item.get("pb")),
                "market_cap_bn": round(mktcap / 10000.0, 2) if mktcap is not None and mktcap > 0 else None,
                "float_market_cap_bn": round(nmc / 10000.0, 2) if nmc is not None and nmc > 0 else None,
                "amplitude_1d": amplitude_1d,
                "snapshot_trade_date": symbol_dates.get(sym),
            }
        )
    return records


def _fetch_sina_market_snapshot() -> pd.DataFrame:
    """从新浪行情中心抓取 A 股全市场快照并补充交易日数据。"""
    with requests.Session() as session:
        items = _fetch_sina_pages(session)
        symbols = [str(item["symbol"]).lower() for item in items]
        symbol_dates = _fetch_sina_trade_dates(session, symbols)
        records = _build_sina_records(items, symbol_dates)

    if not records:
        raise ValueError("未解析到有效全市场行情记录")

    df = pd.DataFrame(records)
    df.attrs["source"] = "新浪"
    df.attrs["pe_basis"] = "STATIC"
    return df


class MarketSnapshotUnavailableError(RuntimeError):
    """全市场行情快照获取失败或行情源服务不可用。"""


class QuantScreenerEngine:
    """本地量化初筛引擎。负责多因子规则的向量化执行与候选标的提取。"""

    def __init__(
        self,
        cache_ttl_seconds: int = 300,
        trend_pool_limit: int = 30,
        trend_max_workers: int = 6,
        trend_cache_ttl_seconds: int | None = None,
        history_days: int = 180,
        kline_fetcher: Callable[[str], pd.DataFrame] | None = None,
        industry_provider: EastmoneyIndustryProvider | None = None,
    ) -> None:
        if type(trend_pool_limit) is not int or trend_pool_limit <= 0:
            raise ValueError("trend_pool_limit 必须为正整数")
        if type(trend_max_workers) is not int or trend_max_workers <= 0:
            raise ValueError("trend_max_workers 必须为正整数")
        self.cache_ttl = cache_ttl_seconds
        self.trend_pool_limit = trend_pool_limit
        self.trend_max_workers = trend_max_workers
        self.trend_cache_ttl = (
            cache_ttl_seconds if trend_cache_ttl_seconds is None else trend_cache_ttl_seconds
        )
        self.history_days = history_days
        self._kline_fetcher = kline_fetcher
        self.industry_provider = industry_provider or EastmoneyIndustryProvider()
        self._cached_market_df: pd.DataFrame | None = None
        self._cache_timestamp: float = 0.0
        self._cache_lock = Lock()
        self._trend_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._trend_cache_lock = Lock()
        self._stock_locks: dict[str, Lock] = {}

    def get_market_snapshot(self, custom_df: pd.DataFrame | None = None) -> pd.DataFrame:
        """获取全市场行情快照 DataFrame，支持内存缓存与自定义数据注入。"""
        if custom_df is not None:
            return self._standardize_dataframe(custom_df)

        with self._cache_lock:
            now = time.monotonic()
            if self._cached_market_df is not None and (now - self._cache_timestamp) < self.cache_ttl:
                return self._cached_market_df.copy()

            try:
                raw_df = _fetch_sina_market_snapshot()
            except MarketSnapshotUnavailableError:
                raise
            except Exception as exc:
                raise MarketSnapshotUnavailableError(f"全市场行情快照获取失败: {exc}") from exc

            if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
                raise MarketSnapshotUnavailableError("全市场行情快照数据源返回空数据，无法执行选股")

            try:
                standardized = self._standardize_dataframe(raw_df)
            except Exception as exc:
                raise MarketSnapshotUnavailableError(f"全市场行情快照数据解析失败: {exc}") from exc

            if standardized.empty:
                raise MarketSnapshotUnavailableError("全市场行情快照为空，无法执行选股")
            self._cached_market_df = standardized
            self._cache_timestamp = time.monotonic()
            return standardized.copy()

    @staticmethod
    def _standardize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        """标准化数据表列名与数值类型。"""
        res = df.copy()
        res.attrs = dict(df.attrs)
        if res.empty:
            return res
        col_map = {
            "代码": "stock_code",
            "symbol": "stock_code",
            "code": "stock_code",
            "名称": "stock_name",
            "name": "stock_name",
            "最新价": "current_price",
            "close": "current_price",
            "price": "current_price",
            "涨跌幅": "pct_change_1d",
            "pct_change": "pct_change_1d",
            "成交额": "amount",
            "amount": "amount",
            "成交量": "volume",
            "volume": "volume",
            "换手率": "turnover_rate",
            "turnover": "turnover_rate",
            "市盈率-动态": "pe_ttm",
            "市盈率": "pe_ttm",
            "pe_ttm": "pe_ttm",
            "市净率": "pb",
            "pb": "pb",
            "总市值": "market_cap_bn",
            "market_cap_bn": "market_cap_bn",
            "流通市值": "float_market_cap_bn",
            "float_market_cap_bn": "float_market_cap_bn",
            "振幅": "amplitude_1d",
            "amplitude": "amplitude_1d",
            "amplitude_1d": "amplitude_1d",
            "行业": "industry",
            "industry": "industry",
        }
        res.rename(columns=col_map, inplace=True)
        if not res.columns.is_unique:
            raise ValueError("行情快照存在重复字段映射，无法安全筛选")
        required = {"stock_code", "current_price", "pct_change_1d"}
        if missing := required - set(res.columns):
            raise ValueError(f"行情快照缺少必要字段: {sorted(missing)}")

        def _clean_code(val: Any) -> str:
            try:
                return normalize_stock_code(str(val).strip())
            except ValueError:
                return ""

        res["stock_code"] = res["stock_code"].apply(_clean_code)

        numeric_cols = [
            "current_price",
            "pct_change_1d",
            "amount",
            "volume",
            "turnover_rate",
            "pe_ttm",
            "pb",
            "market_cap_bn",
            "float_market_cap_bn",
            "amplitude_1d",
        ]
        for col in numeric_cols:
            if col in res.columns:
                res[col] = pd.to_numeric(res[col], errors="coerce").replace(
                    [float("inf"), float("-inf")], float("nan")
                )

        if "stock_name" not in res.columns:
            res["stock_name"] = res["stock_code"]
        else:
            res["stock_name"] = res["stock_name"].fillna(res["stock_code"]).astype(str)

        return res

    def evaluate_market_breadth(self, df: pd.DataFrame) -> dict[str, Any]:
        """评估全市场广度，返回有效样本数、下跌家数与下跌比例。"""
        std_df = self._standardize_dataframe(df) if not df.empty else df
        if std_df.empty or "pct_change_1d" not in std_df.columns:
            return {"total_count": 0, "decline_count": 0, "decline_ratio": 0.0}

        valid_df = std_df[(std_df["current_price"] > 0) & std_df["pct_change_1d"].notna()]
        total_count = len(valid_df)
        if total_count == 0:
            return {"total_count": 0, "decline_count": 0, "decline_ratio": 0.0}

        decline_count = (valid_df["pct_change_1d"] < 0).sum()
        decline_ratio = float(decline_count / total_count)

        return {
            "total_count": total_count,
            "decline_count": int(decline_count),
            "decline_ratio": decline_ratio,
        }

    def resolve_stock_code(
        self,
        keyword: str,
        custom_df: pd.DataFrame | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """根据股票代码或名称检索标的信息。"""
        df = self.get_market_snapshot(custom_df)
        kw = keyword.strip()
        if df.empty or not kw:
            return []

        mask = pd.Series(False, index=df.index)
        if "stock_code" in df.columns:
            mask = mask | df["stock_code"].astype(str).str.contains(
                kw, case=False, na=False, regex=False
            )
        if "stock_name" in df.columns:
            mask = mask | df["stock_name"].astype(str).str.contains(
                kw, case=False, na=False, regex=False
            )

        matched_df = df[mask].head(limit)
        return [
            {
                "stock_code": str(row.get("stock_code", "")),
                "stock_name": str(row.get("stock_name", "")),
                "current_price": float(row.get("current_price", 0.0)),
                "industry": (
                    str(row.get("industry", ""))
                    if "industry" in row and pd.notna(row["industry"])
                    else None
                ),
                "pct_change_1d": float(row.get("pct_change_1d", 0.0)),
            }
            for _, row in matched_df.iterrows()
        ]

    def filter_with_stats(
        self,
        strategy: ScreenerStrategy,
        market_df: pd.DataFrame | None = None,
        preview_limit: int = 10,
    ) -> dict[str, Any]:
        """执行向量化初筛并计算关键因子分位数统计与市场广度。"""
        df = self.get_market_snapshot(market_df)
        market_breadth = self.evaluate_market_breadth(df)
        candidates, trend_diagnostics, industry_meta = self._run_screening(strategy=strategy, df=df)
        matched_count = len(candidates)

        factor_quantiles: dict[str, dict[str, float]] = {}
        if matched_count > 0:
            sub_df = pd.DataFrame(
                [
                    {
                        "amount": c.amount or 0.0,
                        "pct_change_1d": c.pct_change_1d,
                        "pe_ttm": c.pe_ttm or 0.0,
                    }
                    for c in candidates
                ]
            )
            for col in ("amount", "pct_change_1d", "pe_ttm"):
                valid_s = sub_df[col][sub_df[col] > 0] if col in ("amount", "pe_ttm") else sub_df[col]
                if not valid_s.empty:
                    factor_quantiles[col] = {
                        "p20": round(float(valid_s.quantile(0.20)), 2),
                        "p50": round(float(valid_s.quantile(0.50)), 2),
                        "p80": round(float(valid_s.quantile(0.80)), 2),
                    }

        snapshot_metadata = None
        source = df.attrs.get("source")
        pe_basis = df.attrs.get("pe_basis")
        target_ind = industry_meta.get("target_industry")
        ind_source = industry_meta.get("industry_source")
        if source or pe_basis or ("snapshot_trade_date" in df.columns) or target_ind:
            trade_dates: list[str] = []
            if "snapshot_trade_date" in df.columns:
                trade_dates = sorted(
                    {str(d).strip() for d in df["snapshot_trade_date"].dropna() if str(d).strip()}
                )
            snapshot_metadata = {
                "source": source,
                "pe_basis": pe_basis,
                "trade_dates": trade_dates,
            }
            if target_ind:
                snapshot_metadata["target_industry"] = target_ind
                if ind_source:
                    snapshot_metadata["industry_source"] = ind_source

        res: dict[str, Any] = {
            "matched_count": matched_count,
            "market_breadth": market_breadth,
            "factor_quantiles": factor_quantiles,
            "candidates": candidates[:preview_limit],
            "trend_diagnostics": trend_diagnostics,
        }
        if snapshot_metadata is not None:
            res["snapshot_metadata"] = snapshot_metadata
        return res

    def execute_filter(
        self,
        strategy: ScreenerStrategy,
        market_df: pd.DataFrame | None = None,
    ) -> list[ScreeningCandidate]:
        """根据策略规则执行向量化过滤，产出命中候选标的列表。"""
        df = self.get_market_snapshot(market_df)
        candidates, _, _ = self._run_screening(strategy=strategy, df=df)
        return candidates

    def _empty_trend_diagnostics(self, enabled: bool, coarse_count: int = 0) -> dict[str, Any]:
        return {
            "enabled": enabled,
            "coarse_matched_count": coarse_count,
            "pool_limit": self.trend_pool_limit,
            "reviewed_count": 0,
            "passed_count": 0 if enabled else coarse_count,
            "rejected_count": 0,
            "unavailable_count": 0,
            "unreviewed_count": 0,
            "is_partial_pool": False,
            "rejected_reasons": {},
            "unavailable_reasons": {},
        }

    def _filter_by_industry(
        self,
        df: pd.DataFrame,
        target_industry: str,
    ) -> tuple[pd.Series, str | None, str | None]:
        """按表内行业列或东方财富行业成份股构造过滤掩码。"""
        ind = target_industry.strip()
        has_industry_col = (
            "industry" in df.columns
            and df["industry"].fillna("").astype(str).str.strip().ne("").all()
        )
        if has_industry_col:
            mask = df["industry"].astype(str).str.contains(ind, case=False, na=False, regex=False)
            return mask, ind, df.attrs.get("source")

        resolved_name, member_codes = self.industry_provider.get_industry_members(ind)
        mask = df["stock_code"].isin(member_codes)
        return mask, resolved_name, getattr(self.industry_provider, "source_name", "东方财富")

    @staticmethod
    def _build_candidates(
        filtered_df: pd.DataFrame,
        strategy: ScreenerStrategy,
        source: Any,
        pe_basis: Any,
        resolved_industry: str | None,
        industry_source: str | None,
    ) -> list[ScreeningCandidate]:
        """将排序后的行情表转换为候选标的列表。"""
        candidates: list[ScreeningCandidate] = []
        for _, row in filtered_df.iterrows():
            code = str(row["stock_code"])
            name = str(row["stock_name"])
            price = float(row.get("current_price", 0.0))
            pct = float(row.get("pct_change_1d", 0.0))
            turnover = float(row["turnover_rate"]) if pd.notna(row.get("turnover_rate")) else None
            pe_val = row.get("pe_ttm")
            pe = float(pe_val) if pd.notna(pe_val) and float(pe_val) != 0 else None
            amt = float(row["amount"]) if pd.notna(row.get("amount")) else None
            mcap = float(row["market_cap_bn"]) if pd.notna(row.get("market_cap_bn")) else None
            fmcap = (
                float(row["float_market_cap_bn"])
                if pd.notna(row.get("float_market_cap_bn"))
                else None
            )
            amp = float(row["amplitude_1d"]) if pd.notna(row.get("amplitude_1d")) else None
            raw_date = row.get("snapshot_trade_date")
            trade_date = (
                str(raw_date).strip()
                if "snapshot_trade_date" in row and pd.notna(raw_date) and str(raw_date).strip()
                else None
            )

            matched_dict: dict[str, Any] = {"current_price": price, "pct_change_1d": pct}
            if turnover is not None:
                matched_dict["turnover_rate"] = turnover
            if pe is not None:
                matched_dict["pe_ttm"] = pe
            if amt is not None:
                matched_dict["amount"] = amt
            if mcap is not None:
                matched_dict["market_cap_bn"] = mcap
            if fmcap is not None:
                matched_dict["float_market_cap_bn"] = fmcap
            if amp is not None:
                matched_dict["amplitude_1d"] = amp
            if source:
                matched_dict["source"] = source
            if pe_basis:
                matched_dict["pe_basis"] = pe_basis
            if trade_date:
                matched_dict["snapshot_trade_date"] = trade_date

            raw_ind = row.get("industry")
            row_ind = (
                str(raw_ind).strip()
                if "industry" in row and pd.notna(raw_ind) and str(raw_ind).strip()
                else resolved_industry
            )
            if row_ind:
                matched_dict["industry"] = row_ind
                if industry_source:
                    matched_dict["industry_source"] = industry_source

            rationale_parts: list[str] = []
            if source and trade_date:
                rationale_parts.append(f"{source}行情截至 {trade_date}")
            elif trade_date:
                rationale_parts.append(f"行情截至 {trade_date}")
            if strategy.target_industry and row_ind:
                rationale_parts.append(f"所属行业 {row_ind}")

            rationale_parts.extend([f"最新价 {price:.2f}元", f"当日涨幅 {pct:+.2f}%"])
            if turnover:
                rationale_parts.append(f"换手率 {turnover:.2f}%")
            if pe is not None:
                pe_label = "静态市盈率" if pe_basis == "STATIC" else "市盈率"
                rationale_parts.append(f"{pe_label} {pe:.1f}倍")
            if mcap is not None:
                rationale_parts.append(f"总市值 {mcap:.1f}亿元")

            candidates.append(
                ScreeningCandidate(
                    stock_code=code,
                    stock_name=name,
                    current_price=price,
                    pct_change_1d=pct,
                    turnover_rate=turnover,
                    pe_ttm=pe,
                    amount=amt,
                    market_cap_bn=mcap,
                    float_market_cap_bn=fmcap,
                    matched_factors=matched_dict,
                    selection_rationale="；".join(rationale_parts),
                )
            )
        return candidates

    def _run_screening(
        self,
        strategy: ScreenerStrategy,
        df: pd.DataFrame,
    ) -> tuple[list[ScreeningCandidate], dict[str, Any], dict[str, Any]]:
        """执行阶段一快照粗筛，并在启用趋势或历史因子时执行阶段二日 K 线复筛。"""
        snapshot_criteria = [c for c in strategy.criteria if c.factor_name not in HISTORY_FACTORS]
        history_criteria = [c for c in strategy.criteria if c.factor_name in HISTORY_FACTORS]
        need_history = (
            bool(strategy.trend_filter)
            or bool(history_criteria)
            or strategy.sort_by in HISTORY_FACTORS
        )

        if df.empty:
            return (
                [],
                self._empty_trend_diagnostics(need_history),
                {"target_industry": None, "industry_source": None},
            )

        mask = (df["current_price"] > 0) & df["stock_code"].ne("") & df["pct_change_1d"].notna()
        if strategy.exclude_st and "stock_name" in df.columns:
            st_mask = df["stock_name"].str.contains(r"ST|\*ST|退", case=False, regex=True, na=False)
            mask = mask & (~st_mask)

        resolved_industry = None
        industry_source = None
        if strategy.target_industry and strategy.target_industry.strip():
            ind_mask, resolved_industry, industry_source = self._filter_by_industry(
                df, strategy.target_industry
            )
            mask = mask & ind_mask

        for crit in snapshot_criteria:
            col = crit.factor_name
            if col not in df.columns:
                raise ValueError(f"行情快照不支持筛选因子: {col}，该条件未被执行")
            series = df[col]
            cond = self._build_factor_condition(series, crit) & series.notna()
            mask = mask & cond

        filtered_df = df[mask].copy()
        industry_meta = {"target_industry": resolved_industry, "industry_source": industry_source}
        if filtered_df.empty:
            return [], self._empty_trend_diagnostics(need_history), industry_meta

        if strategy.sort_by not in HISTORY_FACTORS and strategy.sort_by in filtered_df.columns:
            sort_col = strategy.sort_by
            sort_asc = strategy.sort_ascending
        else:
            sort_col = "amount" if "amount" in filtered_df.columns else "pct_change_1d"
            sort_asc = False
        filtered_df.sort_values(by=sort_col, ascending=sort_asc, na_position="last", inplace=True)

        coarse_candidates = self._build_candidates(
            filtered_df=filtered_df,
            strategy=strategy,
            source=df.attrs.get("source"),
            pe_basis=df.attrs.get("pe_basis"),
            resolved_industry=resolved_industry,
            industry_source=industry_source,
        )
        if not need_history:
            return (
                coarse_candidates,
                self._empty_trend_diagnostics(False, len(coarse_candidates)),
                industry_meta,
            )

        passed_candidates, trend_diag = self._apply_history_review(
            coarse_candidates,
            strategy=strategy,
            history_criteria=history_criteria,
        )
        if strategy.sort_by in HISTORY_FACTORS and passed_candidates:
            passed_candidates = self._sort_candidates_by_factor(
                passed_candidates,
                strategy.sort_by,
                strategy.sort_ascending,
            )
        return passed_candidates, trend_diag, industry_meta

    @staticmethod
    def _sort_candidates_by_factor(
        candidates: list[ScreeningCandidate],
        sort_by: str,
        ascending: bool,
    ) -> list[ScreeningCandidate]:
        """按指定历史因子排序，缺失该因子的候选用在末尾。"""
        valid = [c for c in candidates if c.matched_factors.get(sort_by) is not None]
        missing = [c for c in candidates if c.matched_factors.get(sort_by) is None]
        valid.sort(key=lambda c: float(c.matched_factors[sort_by]), reverse=not ascending)
        return valid + missing

    def _apply_history_review(
        self,
        coarse_candidates: list[ScreeningCandidate],
        strategy: ScreenerStrategy,
        history_criteria: list[ScreenerFactorCriteria],
    ) -> tuple[list[ScreeningCandidate], dict[str, Any]]:
        """对粗筛前排受限候选池执行历史日 K 线趋势与多维时序因子复筛。"""
        coarse_count = len(coarse_candidates)
        review_pool = coarse_candidates[: self.trend_pool_limit]
        reviewed_count = len(review_pool)
        unreviewed_count = max(0, coarse_count - reviewed_count)

        unique_codes = list(dict.fromkeys(c.stock_code for c in review_pool))
        outcomes: dict[str, tuple[str, dict[str, Any] | None, str | None]] = {}
        if unique_codes:
            workers = min(self.trend_max_workers, len(unique_codes))
            if workers <= 1:
                for code in unique_codes:
                    outcomes[code] = self._evaluate_stock_trend(code)
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = {
                        code: pool.submit(self._evaluate_stock_trend, code)
                        for code in unique_codes
                    }
                    for code, fut in futures.items():
                        outcomes[code] = fut.result()

        passed_candidates: list[ScreeningCandidate] = []
        rejected_reasons: dict[str, str] = {}
        unavailable_reasons: dict[str, str] = {}

        for cand in review_pool:
            status, metrics, err_msg = outcomes[cand.stock_code]
            if status != "ok" or metrics is None:
                unavailable_reasons[cand.stock_code] = err_msg or "历史行情不可用"
                continue

            hist_date = str(metrics["history_trade_date"])
            hist_close = float(metrics["history_close"])
            ma20 = float(metrics["ma20"])
            ma60 = float(metrics["ma60"])
            slope_5d = float(metrics["ma20_slope_5d"])
            ret_20d = float(metrics["pct_change_20d"])

            if strategy.trend_filter and metrics["is_downtrend"]:
                rejected_reasons[cand.stock_code] = (
                    f"处于中期下跌趋势（历史收盘 {hist_close:.2f}元@{hist_date} "
                    f"< MA20 {ma20:.2f} < MA60 {ma60:.2f}，"
                    f"MA20五日斜率 {slope_5d:+.2f}% < 0，20日涨幅 {ret_20d:+.2f}% < 0）"
                )
                continue

            failed_crit = next(
                (
                    crit
                    for crit in history_criteria
                    if not self._matches_scalar_criterion(metrics.get(crit.factor_name), crit)
                ),
                None,
            )
            if failed_crit is not None:
                actual_val = metrics.get(failed_crit.factor_name)
                rejected_reasons[cand.stock_code] = (
                    f"未满足历史因子 {failed_crit.factor_name} "
                    f"({failed_crit.operator.value} {failed_crit.value}，实际={actual_val})"
                )
                continue

            cand.matched_factors.update(
                {
                    k: v
                    for k, v in metrics.items()
                    if k != "is_downtrend" and v is not None
                }
            )
            if strategy.trend_filter:
                cand.matched_factors["trend_filter_passed"] = True

            extra_parts = [
                f"5日涨幅={metrics['pct_change_5d']:+.2f}%",
                f"MA20乖离={metrics['bias_ma20']:+.2f}%",
                f"RSI14={metrics['rsi_14']:.1f}",
            ]
            if metrics.get("vol_ratio_5d") is not None:
                extra_parts.append(f"5日量比={metrics['vol_ratio_5d']:.2f}")
            if strategy.trend_filter:
                rationale_prefix = (
                    f"中期下跌趋势剔除复筛通过（历史收盘 {hist_close:.2f}元@{hist_date}, "
                    f"MA20={ma20:.2f}, MA60={ma60:.2f}, "
                    f"MA20五日斜率={slope_5d:+.2f}%, 20日涨幅={ret_20d:+.2f}%）"
                )
                history_rationale = f"{rationale_prefix}；{'，'.join(extra_parts)}"
            else:
                history_rationale = (
                    f"周期K线复筛通过（{hist_date}, 20日涨幅={ret_20d:+.2f}%, {'，'.join(extra_parts)}）"
                )

            cand.selection_rationale = (
                f"{cand.selection_rationale}；{history_rationale}"
                if cand.selection_rationale
                else history_rationale
            )
            passed_candidates.append(cand)

        diagnostics = {
            "enabled": True,
            "coarse_matched_count": coarse_count,
            "pool_limit": self.trend_pool_limit,
            "reviewed_count": reviewed_count,
            "passed_count": len(passed_candidates),
            "rejected_count": len(rejected_reasons),
            "unavailable_count": len(unavailable_reasons),
            "unreviewed_count": unreviewed_count,
            "is_partial_pool": unreviewed_count > 0,
            "rejected_reasons": rejected_reasons,
            "unavailable_reasons": unavailable_reasons,
        }
        return passed_candidates, diagnostics

    def _evaluate_stock_trend(
        self,
        stock_code: str,
    ) -> tuple[str, dict[str, Any] | None, str | None]:
        """按单股锁与 TTL 缓存获取并计算标的历史趋势与量价指标。"""
        try:
            clean_code = normalize_stock_code(stock_code)
        except ValueError as exc:
            return "unavailable", None, str(exc)

        with self._trend_cache_lock:
            cached = self._trend_cache.get(clean_code)
            if cached is not None and (time.monotonic() - cached[0]) < self.trend_cache_ttl:
                return "ok", dict(cached[1]), None
            stock_lock = self._stock_locks.setdefault(clean_code, Lock())

        with stock_lock:
            with self._trend_cache_lock:
                cached = self._trend_cache.get(clean_code)
                if cached is not None and (time.monotonic() - cached[0]) < self.trend_cache_ttl:
                    return "ok", dict(cached[1]), None

            try:
                raw_df = (
                    self._kline_fetcher(clean_code)
                    if self._kline_fetcher is not None
                    else fetch_daily_kline(clean_code, days=self.history_days)
                )
                metrics = self._compute_trend_metrics_from_df(raw_df)
            except Exception as exc:
                return "unavailable", None, str(exc)

            with self._trend_cache_lock:
                self._trend_cache[clean_code] = (time.monotonic(), dict(metrics))
            return "ok", metrics, None

    @staticmethod
    def _compute_trend_metrics_from_df(df: pd.DataFrame) -> dict[str, Any]:
        """从历史日 K 线序列计算中期趋势与时序量化因子。"""
        if df is None or not isinstance(df, pd.DataFrame) or df.empty:
            raise ValueError("历史K线数据为空")
        if not {"date", "close"}.issubset(df.columns):
            raise ValueError("历史K线缺少 date 或 close 字段")

        parsed_dates = pd.to_datetime(df["date"].astype(str).str.strip(), errors="coerce")
        if parsed_dates.isna().any():
            raise ValueError("历史K线包含无效交易日期")

        closes = pd.to_numeric(df["close"], errors="coerce")
        if closes.isna().any() or not all(isfinite(float(v)) and float(v) > 0 for v in closes):
            raise ValueError("历史K线包含非正或无效收盘价")

        frame_data: dict[str, Any] = {
            "date": parsed_dates.dt.strftime("%Y-%m-%d"),
            "close": closes.astype(float),
        }
        for opt_col in ("high", "low", "volume"):
            if opt_col in df.columns:
                frame_data[opt_col] = pd.to_numeric(df[opt_col], errors="coerce")

        clean_df = (
            pd.DataFrame(frame_data)
            .sort_values("date", kind="stable")
            .drop_duplicates(subset=["date"], keep="last")
            .reset_index(drop=True)
        )
        if len(clean_df) < 60:
            raise ValueError(f"有效不重复历史交易日不足60天（当前 {len(clean_df)} 天）")

        close_s = clean_df["close"]
        trade_date = str(clean_df["date"].iloc[-1])
        raw_close = float(close_s.iloc[-1])

        ma5_val = float(close_s.rolling(5).mean().iloc[-1])
        ma10_val = float(close_s.rolling(10).mean().iloc[-1])
        ma20_s = close_s.rolling(20).mean()
        ma60_s = close_s.rolling(60).mean()
        raw_ma20 = float(ma20_s.iloc[-1])
        raw_ma60 = float(ma60_s.iloc[-1])
        raw_ma20_prev5 = float(ma20_s.iloc[-6])
        raw_ma20_slope_5d = (raw_ma20 - raw_ma20_prev5) / raw_ma20_prev5 * 100.0
        raw_close_prev5 = float(close_s.iloc[-6])
        raw_pct_change_5d = (raw_close - raw_close_prev5) / raw_close_prev5 * 100.0
        raw_close_prev20 = float(close_s.iloc[-21])
        raw_pct_change_20d = (raw_close - raw_close_prev20) / raw_close_prev20 * 100.0

        if not all(isfinite(v) for v in (raw_ma20, raw_ma60, raw_ma20_slope_5d, raw_pct_change_20d)):
            raise ValueError("历史K线无法计算有限趋势指标")

        is_downtrend = bool(
            raw_close < raw_ma20 < raw_ma60
            and raw_ma20_slope_5d < 0
            and raw_pct_change_20d < 0
        )
        ma_bullish = 1.0 if (raw_close >= ma5_val > ma10_val > raw_ma20 > raw_ma60) else 0.0
        bias_ma20 = round((raw_close - raw_ma20) / raw_ma20 * 100.0, 2)
        rsi_14 = _calculate_rsi_14(close_s)

        vol_ratio_5d: float | None = None
        if "volume" in clean_df.columns:
            vol_tail = clean_df["volume"].tail(6)
            if vol_tail.notna().all():
                prior_5d_mean = float(vol_tail.iloc[:5].mean())
                if prior_5d_mean > 0:
                    vol_ratio_5d = round(float(vol_tail.iloc[-1] / prior_5d_mean), 2)

        atr_14_pct: float | None = None
        if (
            {"high", "low"} <= set(clean_df.columns)
            and clean_df["high"].tail(14).notna().all()
            and clean_df["low"].tail(14).notna().all()
        ):
            atr_14_pct = _calculate_atr_14_pct(
                clean_df["high"], clean_df["low"], close_s, raw_close
            )

        recent_high_s = (
            clean_df["high"].tail(20)
            if "high" in clean_df.columns and clean_df["high"].tail(20).notna().all()
            else close_s.tail(20)
        )
        high_20d = float(recent_high_s.max())
        drawdown_20d_pct = round((raw_close - high_20d) / high_20d * 100.0, 2) if high_20d > 0 else None

        return {
            "history_trade_date": trade_date,
            "history_close": round(raw_close, 2),
            "ma20": round(raw_ma20, 2),
            "ma60": round(raw_ma60, 2),
            "ma20_slope_5d": round(raw_ma20_slope_5d, 2),
            "pct_change_5d": round(raw_pct_change_5d, 2),
            "pct_change_20d": round(raw_pct_change_20d, 2),
            "bias_ma20": bias_ma20,
            "rsi_14": rsi_14,
            "ma_bullish": ma_bullish,
            "vol_ratio_5d": vol_ratio_5d,
            "atr_14_pct": atr_14_pct,
            "drawdown_20d_pct": drawdown_20d_pct,
            "is_downtrend": is_downtrend,
        }

    @staticmethod
    def _matches_scalar_criterion(value: Any, crit: ScreenerFactorCriteria) -> bool:
        """校验标量指标值是否满足单条因子规则。"""
        if value is None:
            return False
        op = crit.operator
        val = crit.value
        if op == FactorOperator.EQ and isinstance(val, str):
            return str(value) == val
        num = float(value)
        if not isfinite(num):
            return False
        if op == FactorOperator.BETWEEN and isinstance(val, (list, tuple)) and len(val) == 2:
            return float(val[0]) <= num <= float(val[1])
        target = float(val)  # type: ignore[arg-type]
        comparators = {
            FactorOperator.GT: num > target,
            FactorOperator.GTE: num >= target,
            FactorOperator.LT: num < target,
            FactorOperator.LTE: num <= target,
            FactorOperator.EQ: num == target,
        }
        if op in comparators:
            return comparators[op]
        raise ValueError(f"无效的筛选条件: {crit.factor_name} {op.value} {val}")

    @staticmethod
    def _build_factor_condition(series: pd.Series, crit: ScreenerFactorCriteria) -> pd.Series:
        """根据操作符与阈值构建 Pandas 向量化布尔序列。"""
        op = crit.operator
        val = crit.value

        if op == FactorOperator.GT:
            return series > float(val)  # type: ignore[arg-type]
        if op == FactorOperator.GTE:
            return series >= float(val)  # type: ignore[arg-type]
        if op == FactorOperator.LT:
            return series < float(val)  # type: ignore[arg-type]
        if op == FactorOperator.LTE:
            return series <= float(val)  # type: ignore[arg-type]
        if op == FactorOperator.EQ:
            if isinstance(val, (int, float)):
                return series == val
            return series.astype(str) == str(val)
        if op == FactorOperator.BETWEEN and isinstance(val, (list, tuple)) and len(val) == 2:
            low, high = float(val[0]), float(val[1])
            if low > high:
                raise ValueError("between 区间下限须小于或等于上限")
            return (series >= low) & (series <= high)

        raise ValueError(f"无效的筛选条件: {crit.factor_name} {op.value} {val}")
