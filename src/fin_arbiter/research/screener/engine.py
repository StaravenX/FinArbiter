"""本地量化初筛执行引擎。

实现基于全市场行情快照的 0 Token 向量化多因子过滤、市场广度统计与中期趋势复筛。
"""

import logging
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

from fin_arbiter.research.data.akshare_fallback import akshare_fallback_client
from fin_arbiter.research.data.ftshare import ftshare_client
from fin_arbiter.research.data.indicators import _calculate_atr_14_pct, _calculate_rsi_14
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    fetch_index_daily_kline,
    fetch_tencent_realtime_quote,
    is_etf_code,
    normalize_stock_code,
)
from fin_arbiter.research.screener.industry import IndustryLookupError, match_industry_mask
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    ScreenerFactorCriteria,
    ScreenerStrategy,
    ScreeningCandidate,
)

COMPOSITE_FACTORS = frozenset(
    {
        "implied_roe",
        "value",
        "momentum_20d",
        "momentum_5d",
        "momentum_20d_ex_5d",
        "low_volatility",
    }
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

logger = logging.getLogger(__name__)


def compute_regime_composite(market_breadth: dict[str, Any]) -> dict[str, Any] | None:
    """计算基于全市场趋势、广度与杠杆资金三支柱的扩散指数（范围 [-1, +1]）。"""
    trend_score: float | None = None
    trend_anchor: str | None = None
    index_trends = market_breadth.get("index_trends")
    if isinstance(index_trends, dict) and index_trends:
        if isinstance(index_trends.get("sh000985"), dict):
            selected = [("sh000985", index_trends["sh000985"])]
        else:
            selected = [(k, v) for k, v in index_trends.items() if isinstance(v, dict)]
        trend_vals: list[float] = []
        used_keys: list[str] = []
        for sym, info in selected:
            sym_vals: list[float] = []
            for key in ("above_ma20", "above_ma60"):
                val = info.get(key)
                if isinstance(val, bool):
                    sym_vals.append(1.0 if val else -1.0)
            if sym_vals:
                trend_vals.extend(sym_vals)
                used_keys.append(str(sym))
        if trend_vals:
            trend_score = round(sum(trend_vals) / len(trend_vals), 2)
            trend_anchor = ",".join(used_keys)

    breadth_vals: list[float] = []
    for key in ("adv_5d_ratio", "adv_20d_ratio"):
        raw = market_breadth.get(key)
        if raw is None or isinstance(raw, bool):
            continue
        try:
            fval = float(raw)
        except (TypeError, ValueError):
            continue
        if isfinite(fval):
            breadth_vals.append(max(-1.0, min(1.0, (fval - 0.50) / 0.25)))
    breadth_score = round(sum(breadth_vals) / len(breadth_vals), 2) if breadth_vals else None

    liquidity_score: float | None = None
    margin = market_breadth.get("exchange_margin")
    if isinstance(margin, dict):
        raw_bal = margin.get("balance_bn")
        raw_delta = margin.get("delta_5d_bn")
        if raw_bal is not None and raw_delta is not None and not isinstance(raw_bal, bool) and not isinstance(raw_delta, bool):
            try:
                bal = float(raw_bal)
                delta = float(raw_delta)
            except (TypeError, ValueError):
                bal = 0.0
                delta = 0.0
            if isfinite(bal) and isfinite(delta) and bal > 0:
                delta_5d_pct = (delta / bal) * 100.0
                liquidity_score = round(max(-1.0, min(1.0, delta_5d_pct / 1.0)), 2)

    pillars = [p for p in (trend_score, breadth_score, liquidity_score) if p is not None]
    if len(pillars) < 2:
        return None
    score = round(sum(pillars) / len(pillars), 2)
    if score >= 0.35:
        regime_label = "BULLISH"
    elif score <= -0.35:
        regime_label = "BEARISH"
    else:
        regime_label = "NEUTRAL"
    return {
        "score": score,
        "regime_label": regime_label,
        "trend_score": trend_score,
        "breadth_score": breadth_score,
        "liquidity_score": liquidity_score,
        "trend_anchor": trend_anchor,
    }


def _fetch_ftshare_market_snapshot(trade_date: str | None = None) -> pd.DataFrame:
    """获取全市场行情快照：历史日期强制 FtShare，实时查询支持自动降级 AkShare。"""
    if trade_date:
        if not ftshare_client.is_enabled:
            raise MarketSnapshotUnavailableError(
                "未配置 FTSHARE_API_KEY，无法获取历史交易日的全市场 PIT 行情快照"
            )
        return ftshare_client.fetch_market_snapshot(trade_date=trade_date)

    if ftshare_client.is_enabled:
        try:
            df = ftshare_client.fetch_market_snapshot()
            if df is not None and not df.empty:
                return df
        except Exception as exc:
            logger.warning("FtShare 全市场快照失败，降级至 AkShare: %s", exc)

    df = akshare_fallback_client.fetch_market_snapshot()
    if df is None or df.empty:
        raise MarketSnapshotUnavailableError(
            "未配置 FTSHARE_API_KEY 且 AkShare 全市场行情快照不可用"
        )
    return df


class MarketSnapshotUnavailableError(RuntimeError):
    """全市场行情快照获取失败或行情源服务不可用。"""


class QuantScreenerEngine:
    """本地量化初筛引擎。负责多因子规则的向量化执行与候选标的提取。"""

    def __init__(
        self,
        cache_ttl_seconds: int = 300,
        trend_pool_limit: int = 120,
        trend_batch_size: int = 30,
        trend_max_workers: int = 6,
        trend_cache_ttl_seconds: int | None = None,
        history_days: int = 180,
        kline_fetcher: Callable[[str], pd.DataFrame] | None = None,
    ) -> None:
        if type(trend_pool_limit) is not int or trend_pool_limit <= 0:
            raise ValueError("trend_pool_limit 必须为正整数")
        if type(trend_batch_size) is not int or trend_batch_size <= 0:
            raise ValueError("trend_batch_size 必须为正整数")
        if type(trend_max_workers) is not int or trend_max_workers <= 0:
            raise ValueError("trend_max_workers 必须为正整数")
        self.cache_ttl = cache_ttl_seconds
        self.trend_pool_limit = trend_pool_limit
        self.trend_batch_size = trend_batch_size
        self.trend_max_workers = trend_max_workers
        self.trend_cache_ttl = (
            cache_ttl_seconds if trend_cache_ttl_seconds is None else trend_cache_ttl_seconds
        )
        self.history_days = history_days
        self._kline_fetcher = kline_fetcher
        self._cached_market_df: pd.DataFrame | None = None
        self._cache_timestamp: float = 0.0
        self._cache_lock = Lock()
        self._trend_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._trend_cache_lock = Lock()
        self._stock_locks: dict[str, Lock] = {}

    def get_market_snapshot(
        self,
        custom_df: pd.DataFrame | None = None,
        *,
        trade_date: str | None = None,
    ) -> pd.DataFrame:
        """获取全市场行情快照 DataFrame，支持内存缓存、历史 trade_date 与自定义数据注入。"""
        if custom_df is not None:
            return self._standardize_dataframe(custom_df)

        if trade_date:
            try:
                raw_df = _fetch_ftshare_market_snapshot(trade_date=trade_date)
            except MarketSnapshotUnavailableError:
                raise
            except Exception as exc:
                raise MarketSnapshotUnavailableError(f"全市场历史行情快照获取失败: {exc}") from exc
            if raw_df is None or not isinstance(raw_df, pd.DataFrame) or raw_df.empty:
                raise MarketSnapshotUnavailableError(f"未获取到 {trade_date} 全市场行情快照")
            return self._standardize_dataframe(raw_df)

        with self._cache_lock:
            now = time.monotonic()
            if self._cached_market_df is not None and (now - self._cache_timestamp) < self.cache_ttl:
                return self._cached_market_df.copy()

            try:
                raw_df = _fetch_ftshare_market_snapshot()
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
            "ps_ttm",
            "market_cap_bn",
            "float_market_cap_bn",
            "amplitude_1d",
            "pct_change_5d_snap",
            "pct_change_20d_snap",
        ]
        for col in numeric_cols:
            if col in res.columns:
                res[col] = pd.to_numeric(res[col], errors="coerce").replace(
                    [float("inf"), float("-inf")], float("nan")
                )

        if "pe_ttm" in res.columns and "pb" in res.columns:
            valid_roe = (res["pe_ttm"] > 0) & (res["pb"] > 0)
            implied_roe = pd.Series(float("nan"), index=res.index, dtype=float)
            implied_roe.loc[valid_roe] = (
                res.loc[valid_roe, "pb"] / res.loc[valid_roe, "pe_ttm"] * 100.0
            ).round(2)
            res["implied_roe"] = implied_roe

        if "pct_change_20d_snap" in res.columns:
            res["momentum_20d"] = res["pct_change_20d_snap"].round(2)
        if "pct_change_5d_snap" in res.columns:
            res["momentum_5d"] = res["pct_change_5d_snap"].round(2)
        if "pct_change_20d_snap" in res.columns and "pct_change_5d_snap" in res.columns:
            denom = 1.0 + res["pct_change_5d_snap"] / 100.0
            valid_ex = denom > 0
            mom_ex5 = pd.Series(float("nan"), index=res.index, dtype=float)
            mom_ex5.loc[valid_ex] = (
                ((1.0 + res.loc[valid_ex, "pct_change_20d_snap"] / 100.0) / denom.loc[valid_ex] - 1.0)
                * 100.0
            ).round(2)
            res["momentum_20d_ex_5d"] = mom_ex5

        if "stock_name" not in res.columns:
            res["stock_name"] = res["stock_code"]
        else:
            res["stock_name"] = res["stock_name"].fillna(res["stock_code"]).astype(str)

        return res

    @staticmethod
    def _normalize_industry_bucket(industry: Any) -> str:
        """规范化申万三级行业名称，归并银行等细分子行业用于分散与截面统计。"""
        if industry is None or pd.isna(industry):
            return ""
        text = str(industry).strip()
        if not text:
            return ""
        text = re.sub(r"(?:[ⅠⅡⅢ]|III|II|I)$", "", text).strip()
        if text in {"城商行", "股份制银行", "国有大型银行", "农商行"} or text.endswith("银行"):
            return "银行"
        return text

    @classmethod
    def diversify_by_industry(cls, df: pd.DataFrame, max_per_industry: int = 2) -> pd.DataFrame:
        """保持当前排序，按归并后的行业桶限制单行业最多保留标的数。"""
        if df.empty or max_per_industry < 1 or "industry" not in df.columns:
            return df
        counts: dict[str, int] = {}
        keep_mask: list[bool] = []
        for raw_ind in df["industry"]:
            bucket = cls._normalize_industry_bucket(raw_ind)
            if not bucket:
                keep_mask.append(True)
                continue
            cur = counts.get(bucket, 0)
            if cur < max_per_industry:
                counts[bucket] = cur + 1
                keep_mask.append(True)
            else:
                keep_mask.append(False)
        return df.loc[keep_mask].copy()

    @classmethod
    def compute_multifactor_score(
        cls,
        df: pd.DataFrame,
        factor_weights: dict[str, float] | None = None,
        *,
        industry_neutral: bool = False,
        reference_df: pd.DataFrame | None = None,
        shrinkage_k: float = 10.0,
    ) -> pd.Series:
        """按动态权重对可用因子截面百分位加权打分（0-100 分）；未指定时中性等权。"""
        if df.empty:
            return pd.Series(dtype=float, index=df.index)

        ref_df = (
            reference_df
            if (reference_df is not None and not reference_df.empty and df.index.isin(reference_df.index).all())
            else df
        )
        use_industry = industry_neutral and "industry" in ref_df.columns
        buckets = ref_df["industry"].map(cls._normalize_industry_bucket) if use_industry else None

        def _pct_rank(series: pd.Series, *, neutralize: bool = False) -> pd.Series:
            if neutralize and buckets is not None:
                global_rank = series.rank(pct=True)
                group_rank = series.groupby(buckets).rank(pct=True)
                valid_counts = series.notna().groupby(buckets).transform("sum")
                weight = (valid_counts / (valid_counts + shrinkage_k)).where(buckets != "", 0.0)
                return (weight * group_rank.fillna(global_rank) + (1.0 - weight) * global_rank).reindex(df.index)
            return series.rank(pct=True).reindex(df.index)

        def _pick_series(col: str, *, use_ref: bool = False) -> pd.Series | None:
            src = ref_df if (use_ref and col in ref_df.columns) else df
            return src[col] if col in src.columns else None

        factor_series: dict[str, pd.Series] = {}
        if (roe_s := _pick_series("implied_roe", use_ref=industry_neutral)) is not None:
            factor_series["implied_roe"] = _pct_rank(roe_s, neutralize=industry_neutral)

        val_parts: list[pd.Series] = []
        if (pe_s := _pick_series("pe_ttm", use_ref=industry_neutral)) is not None:
            val_parts.append(_pct_rank(1.0 / pe_s.where(pe_s > 0), neutralize=industry_neutral))
        if (pb_s := _pick_series("pb", use_ref=industry_neutral)) is not None:
            val_parts.append(_pct_rank(1.0 / pb_s.where(pb_s > 0), neutralize=industry_neutral))
        if val_parts:
            factor_series["value"] = pd.concat(val_parts, axis=1).mean(axis=1, skipna=True)

        if "pct_change_20d_snap" in df.columns and df["pct_change_20d_snap"].notna().any():
            factor_series["momentum_20d"] = df["pct_change_20d_snap"].rank(pct=True)
        if "pct_change_5d_snap" in df.columns and df["pct_change_5d_snap"].notna().any():
            factor_series["momentum_5d"] = df["pct_change_5d_snap"].rank(pct=True)
        if "momentum_20d_ex_5d" in df.columns and df["momentum_20d_ex_5d"].notna().any():
            factor_series["momentum_20d_ex_5d"] = df["momentum_20d_ex_5d"].rank(pct=True)
        elif "pct_change_20d_snap" in df.columns and "pct_change_5d_snap" in df.columns:
            denom = 1.0 + df["pct_change_5d_snap"] / 100.0
            ex5 = ((1.0 + df["pct_change_20d_snap"] / 100.0) / denom.where(denom > 0) - 1.0) * 100.0
            if ex5.notna().any():
                factor_series["momentum_20d_ex_5d"] = ex5.rank(pct=True)

        low_vol_parts: list[pd.Series] = []
        if "turnover_rate" in df.columns:
            low_vol_parts.append((-df["turnover_rate"]).rank(pct=True))
        if "amplitude_1d" in df.columns:
            low_vol_parts.append((-df["amplitude_1d"]).rank(pct=True))
        if low_vol_parts:
            factor_series["low_volatility"] = pd.concat(low_vol_parts, axis=1).mean(axis=1, skipna=True)

        if not factor_series:
            return pd.Series(50.0, index=df.index, dtype=float)

        selected_weights: dict[str, float] = {}
        if factor_weights:
            unknown_keys = sorted(k for k in factor_weights if k not in COMPOSITE_FACTORS)
            if unknown_keys:
                logger.warning("composite_score 忽略未识别因子权重键: %s", unknown_keys)
            for key, raw_w in factor_weights.items():
                if key not in factor_series:
                    continue
                try:
                    w = float(raw_w)
                except (TypeError, ValueError):
                    continue
                if isfinite(w) and w > 0:
                    selected_weights[key] = w
            if not selected_weights:
                logger.warning("composite_score 未解析到有效正权重，回退等权打分: %s", factor_weights)
        if not selected_weights:
            selected_weights = {key: 1.0 for key in factor_series}

        weighted_sum = pd.Series(0.0, index=df.index, dtype=float)
        weight_sum = pd.Series(0.0, index=df.index, dtype=float)
        for key, weight in selected_weights.items():
            series = factor_series[key]
            valid = series.notna()
            weighted_sum = weighted_sum + series.fillna(0.0) * weight
            weight_sum = weight_sum + valid.astype(float) * weight

        score = pd.Series(0.0, index=df.index, dtype=float)
        has_weight = weight_sum > 0
        score.loc[has_weight] = (
            weighted_sum.loc[has_weight] / weight_sum.loc[has_weight] * 100.0
        ).round(2)
        return score

    @staticmethod
    def _compute_index_trend_summary(
        symbol: str,
        *,
        as_of_date: str | None = None,
    ) -> dict[str, Any] | None:
        """计算宽基指数近期趋势与均线位置快照，异常时返回 None。"""
        try:
            span_days = 180
            if as_of_date:
                target_day = date.fromisoformat(as_of_date[:10])
                span_days = max((date.today() - target_day).days + 120, 180)
            idx_df = fetch_index_daily_kline(symbol=symbol, days=span_days)
            if idx_df is None or idx_df.empty:
                return None
            frame = idx_df.copy()
            frame["date"] = frame["date"].astype(str).str.slice(0, 10)
            if as_of_date:
                frame = frame[frame["date"] <= as_of_date[:10]]
            frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
            frame = frame.dropna(subset=["close"]).sort_values("date", kind="stable")
            if len(frame) < 21:
                return None

            closes = frame["close"]
            last_close = float(closes.iloc[-1])
            summary: dict[str, Any] = {
                "as_of": str(frame["date"].iloc[-1]),
                "close": round(last_close, 2),
                "pct_20d": round((last_close / float(closes.iloc[-21]) - 1.0) * 100.0, 2),
            }
            if len(frame) >= 6:
                summary["pct_5d"] = round((last_close / float(closes.iloc[-6]) - 1.0) * 100.0, 2)

            ma20 = float(closes.tail(20).mean())
            summary["above_ma20"] = last_close >= ma20
            summary["bias_ma20_pct"] = round((last_close / ma20 - 1.0) * 100.0, 2)

            high_20 = float(closes.tail(20).max())
            summary["drawdown_20d_pct"] = (
                round((last_close / high_20 - 1.0) * 100.0, 2) if high_20 > 0 else 0.0
            )
            if len(frame) >= 60:
                ma60 = float(closes.tail(60).mean())
                summary["above_ma60"] = last_close >= ma60
                summary["ma20_above_ma60"] = ma20 >= ma60
            return summary
        except Exception as exc:
            logger.warning("计算指数 %s 趋势状态失败: %s", symbol, exc)
            return None

    def evaluate_market_breadth(
        self,
        df: pd.DataFrame,
        *,
        as_of_date: str | None = None,
        include_index_trend: bool = False,
        include_industry_names: bool = True,
    ) -> dict[str, Any]:
        """评估全市场广度与截面风格状态，按需附加宽基指数趋势与行业分化。"""
        std_df = self._standardize_dataframe(df) if not df.empty else df
        if std_df.empty or "pct_change_1d" not in std_df.columns:
            return {"total_count": 0, "decline_count": 0, "decline_ratio": 0.0}

        valid_df = std_df[(std_df["current_price"] > 0) & std_df["pct_change_1d"].notna()]
        total_count = len(valid_df)
        if total_count == 0:
            return {"total_count": 0, "decline_count": 0, "decline_ratio": 0.0}

        decline_count = (valid_df["pct_change_1d"] < 0).sum()
        result: dict[str, Any] = {
            "total_count": total_count,
            "decline_count": int(decline_count),
            "decline_ratio": float(decline_count / total_count),
            "median_pct_1d": round(float(valid_df["pct_change_1d"].median()), 2),
        }

        if "pct_change_5d_snap" in valid_df.columns:
            chg5_all = valid_df["pct_change_5d_snap"].dropna()
            if not chg5_all.empty:
                result["median_pct_5d"] = round(float(chg5_all.median()), 2)
                result["adv_5d_ratio"] = round(float((chg5_all > 0).mean()), 4)

        if "pct_change_20d_snap" in valid_df.columns:
            chg20_all = valid_df["pct_change_20d_snap"].dropna()
            if not chg20_all.empty:
                result["median_pct_20d"] = round(float(chg20_all.median()), 2)
                result["adv_20d_ratio"] = round(float((chg20_all > 0).mean()), 4)

        if "turnover_rate" in valid_df.columns and valid_df["turnover_rate"].notna().any():
            result["median_turnover_rate"] = round(float(valid_df["turnover_rate"].median()), 2)

        if "amount" in valid_df.columns and valid_df["amount"].notna().any():
            result["total_amount_bn"] = round(float(valid_df["amount"].sum() / 1e8), 1)

        if "pct_change_20d_snap" in valid_df.columns:
            style_df = valid_df[valid_df["pct_change_20d_snap"].notna()]
            if "amount" in style_df.columns:
                liquid_df = style_df[style_df["amount"] >= 5e7]
                if len(liquid_df) >= 20:
                    style_df = liquid_df

            style_spreads: dict[str, float] = {}
            if "pe_ttm" in style_df.columns:
                growth = style_df[(style_df["pe_ttm"] >= 25.0) & (style_df["pe_ttm"] <= 100.0)][
                    "pct_change_20d_snap"
                ]
                value = style_df[(style_df["pe_ttm"] >= 5.0) & (style_df["pe_ttm"] <= 15.0)][
                    "pct_change_20d_snap"
                ]
                if not growth.empty and not value.empty:
                    style_spreads["growth_vs_value_20d"] = round(
                        float(growth.mean() - value.mean()), 2
                    )

            if "market_cap_bn" in style_df.columns:
                small = style_df[
                    (style_df["market_cap_bn"] >= 50.0) & (style_df["market_cap_bn"] < 200.0)
                ]["pct_change_20d_snap"]
                large = style_df[style_df["market_cap_bn"] >= 500.0]["pct_change_20d_snap"]
                if not small.empty and not large.empty:
                    style_spreads["small_vs_large_20d"] = round(
                        float(small.mean() - large.mean()), 2
                    )

            if "amplitude_1d" in style_df.columns:
                amp_valid = style_df[style_df["amplitude_1d"].notna()]
                if len(amp_valid) >= 4:
                    q_low = amp_valid["amplitude_1d"].quantile(0.30)
                    q_high = amp_valid["amplitude_1d"].quantile(0.70)
                    high_vol = amp_valid[amp_valid["amplitude_1d"] >= q_high]["pct_change_20d_snap"]
                    low_vol = amp_valid[amp_valid["amplitude_1d"] <= q_low]["pct_change_20d_snap"]
                    if not high_vol.empty and not low_vol.empty:
                        style_spreads["high_vol_vs_low_vol_20d"] = round(
                            float(high_vol.mean() - low_vol.mean()), 2
                        )

            if style_spreads:
                result["style_spreads"] = style_spreads

            if "industry" in style_df.columns:
                ind_df = style_df.assign(
                    _ind_bucket=style_df["industry"].apply(self._normalize_industry_bucket)
                )
                ind_df = ind_df[ind_df["_ind_bucket"] != ""]
                if not ind_df.empty:
                    grouped = (
                        ind_df.groupby("_ind_bucket")["pct_change_20d_snap"]
                        .agg(["count", "mean"])
                    )
                    grouped = grouped[grouped["count"] >= 5].sort_values("mean", ascending=False)
                    if len(grouped) >= 2:
                        span = min(5, max(1, len(grouped) // 2))
                        top_k = grouped.head(span)
                        bot_k = grouped.tail(span)
                        result["industry_dispersion_20d"] = round(
                            float(top_k["mean"].mean() - bot_k["mean"].mean()), 2
                        )
                        if include_industry_names:
                            result["top_industries_20d"] = [
                                {"industry": str(idx), "avg_pct_20d": round(float(r["mean"]), 2), "count": int(r["count"])}
                                for idx, r in top_k.iterrows()
                            ]
                            result["bottom_industries_20d"] = [
                                {"industry": str(idx), "avg_pct_20d": round(float(r["mean"]), 2), "count": int(r["count"])}
                                for idx, r in bot_k.sort_values("mean", ascending=True).iterrows()
                            ]

        if include_index_trend:
            index_trends: dict[str, dict[str, Any]] = {}
            for sym, label in (
                ("sh000985", "中证全指"),
                ("sh000300", "沪深300"),
                ("sz399006", "创业板指"),
            ):
                trend = self._compute_index_trend_summary(sym, as_of_date=as_of_date)
                if trend is not None:
                    trend["name"] = label
                    index_trends[sym] = trend
            if index_trends:
                result["index_trends"] = index_trends

            # 补充全市场情绪、北向与两融汇总（单接口异常静默降级）
            from fin_arbiter.research.data.ftshare import _to_float, ftshare_client

            if ftshare_client.is_enabled:
                try:
                    sent_data = ftshare_client.fetch_market_sentiment(trade_date=as_of_date)
                    if sent_data:
                        stats: dict[str, Any] = {}
                        for k in (
                            "limit_up_count",
                            "limit_down_count",
                            "max_boards",
                            "break_rate",
                            "promo_rate_2",
                            "prev_zt_perf",
                        ):
                            if sent_data.get(k) is not None:
                                stats[k] = sent_data[k]
                        if stats:
                            result["market_sentiment_stats"] = stats
                except Exception as exc:
                    logger.debug("获取全市场情绪指标失败: %s", exc)

                try:
                    nb_data = ftshare_client.fetch_northbound_flow(trade_date=as_of_date)
                    if nb_data and (tot_nb := _to_float(nb_data.get("total_amount"))) is not None:
                        result["northbound_amount_bn"] = round(tot_nb / 1e8, 2)
                except Exception as exc:
                    logger.debug("获取北向成交额失败: %s", exc)

                try:
                    mg_rows = ftshare_client.fetch_exchange_margin_summary(days=5, as_of_date=as_of_date)
                    if mg_rows:
                        bal_now = mg_rows[0].get("rzye_bn")
                        bal_prev = mg_rows[-1].get("rzye_bn")
                        result["exchange_margin"] = {
                            "balance_bn": bal_now,
                            "delta_5d_bn": round(bal_now - bal_prev, 2)
                            if (bal_now is not None and bal_prev is not None and len(mg_rows) > 1)
                            else None,
                        }
                except Exception as exc:
                    logger.debug("获取全市场两融汇总失败: %s", exc)

                try:
                    c_flows = ftshare_client.fetch_sector_fund_flow(
                        trade_date=as_of_date, board_type="concept"
                    )
                    if c_flows:
                        ohlc_map: dict[str, dict[str, Any]] = {}
                        try:
                            for r in ftshare_client.fetch_all_board_daily_ohlc(trade_date=as_of_date):
                                bcode = str(r.get("board_code") or "").strip()
                                if bcode:
                                    ohlc_map[bcode] = r
                        except Exception as exc:
                            logger.debug("获取板块日线 OHLC 失败: %s", exc)
                        ranked_c = sorted(
                            (r for r in c_flows if _to_float(r.get("main_net")) is not None),
                            key=lambda r: _to_float(r.get("main_net")) or 0.0,
                            reverse=True,
                        )
                        top_concepts: list[dict[str, Any]] = []
                        for r in ranked_c[:3]:
                            bcode = str(r.get("board_code") or "").strip()
                            ohlc = ohlc_map.get(bcode)
                            item: dict[str, Any] = {
                                "board_name": str(r.get("board_name") or bcode).strip(),
                                "main_net_bn": round(_to_float(r.get("main_net")) or 0.0, 2),
                            }
                            if (mp := _to_float(r.get("main_pct"))) is not None:
                                item["main_pct"] = round(mp, 2)
                            if ohlc and (cr := _to_float(ohlc.get("change_rate"))) is not None:
                                item["change_rate"] = round(cr, 2)
                            top_concepts.append(item)
                        if top_concepts:
                            result["top_concepts_1d"] = top_concepts
                except Exception as exc:
                    logger.debug("获取概念板块资金流前3失败: %s", exc)
            elif not as_of_date:
                extras = akshare_fallback_client.fetch_market_breadth_extras()
                for key in ("market_sentiment_stats", "top_concepts_1d", "exchange_margin"):
                    if key not in result and key in extras:
                        result[key] = extras[key]

        stage1_candidates = (
            "pct_change_1d",
            "amount",
            "turnover_rate",
            "pe_ttm",
            "pb",
            "current_price",
            "market_cap_bn",
            "float_market_cap_bn",
            "amplitude_1d",
            "implied_roe",
            "momentum_20d",
            "momentum_5d",
            "momentum_20d_ex_5d",
        )
        available_factors = [
            col for col in stage1_candidates if col in valid_df.columns and valid_df[col].notna().any()
        ]
        if available_factors and ("pe_ttm" not in available_factors or "market_cap_bn" not in available_factors):
            result["available_snapshot_factors"] = available_factors

        composite = compute_regime_composite(result)
        if composite is not None:
            result["regime_composite"] = composite

        return result

    @staticmethod
    def _resolve_stock_code_fast(keyword: str, limit: int) -> list[dict[str, Any]]:
        """未配置 FtShare 且无全市场缓存时，走新浪联想 + 腾讯单股行情秒级解析 A 股代码。"""
        try:
            resp = requests.get(
                "https://suggest3.sinajs.cn/suggest/type=11,12,13,14,15,203",
                params={"key": keyword},
                headers={"Referer": "https://finance.sina.com.cn"},
                timeout=5.0,
            )
            resp.raise_for_status()
            resp.encoding = "gbk"
        except Exception as exc:
            logger.debug("新浪股票联想接口不可用，回退全市场快照: %s", exc)
            return []

        m = re.search(r'"(.*)"', resp.text)
        if not m or not m.group(1):
            return []

        candidates: list[tuple[str, str, str]] = []
        seen_codes: set[str] = set()
        fetch_cap = max(limit * 3, 15)
        for entry in m.group(1).split(";"):
            parts = entry.split(",")
            if len(parts) < 5:
                continue
            code = parts[2].strip()
            market_sym = parts[3].strip().lower()
            name = parts[4].strip() or parts[0].strip()
            if (
                not re.fullmatch(r"\d{6}", code)
                or not market_sym.startswith(("sh", "sz", "bj"))
                or code in seen_codes
            ):
                continue
            seen_codes.add(code)
            candidates.append((code, market_sym, name))
            if len(candidates) >= fetch_cap:
                break

        if not candidates:
            return []

        # 顺手批量拉取腾讯单股实时价、涨跌幅与当日成交额（万元）
        quotes: dict[str, tuple[float, float, float | None]] = {}
        try:
            q_symbols = ",".join(sym for _, sym, _ in candidates)
            q_resp = requests.get(f"https://qt.gtimg.cn/q={q_symbols}", timeout=5.0)
            q_resp.raise_for_status()
            q_resp.encoding = "gbk"
            for line in q_resp.text.splitlines():
                qm = re.match(r'^v_([a-z]{2}\d{6})="(.*)";?$', line.strip())
                if not qm or not qm.group(2):
                    continue
                fields = qm.group(2).split("~")
                if len(fields) > 32:
                    try:
                        px = float(fields[3]) if fields[3] else 0.0
                        pct = float(fields[32]) if fields[32] else 0.0
                        amt_yuan = (
                            float(fields[37]) * 10000.0
                            if len(fields) > 37 and fields[37]
                            else None
                        )
                        quotes[qm.group(1)] = (px, pct, amt_yuan)
                    except ValueError:
                        continue
        except Exception as exc:
            logger.debug("腾讯实时行情补齐失败，保留基础联想结果: %s", exc)

        items = [
            {
                "stock_code": code,
                "stock_name": name,
                "current_price": quotes.get(sym, (0.0, 0.0, None))[0],
                "industry": "场内ETF" if is_etf_code(code) else None,
                "pct_change_1d": quotes.get(sym, (0.0, 0.0, None))[1],
                "amount": quotes.get(sym, (0.0, 0.0, None))[2],
            }
            for code, sym, name in candidates
        ]
        if any(item["amount"] is not None for item in items):
            items.sort(key=lambda x: float(x["amount"] or 0.0), reverse=True)
        return items[:limit]

    def resolve_stock_code(
        self,
        keyword: str,
        custom_df: pd.DataFrame | None = None,
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """根据股票代码或名称检索标的信息。"""
        kw = keyword.strip()
        if not kw:
            return []

        if custom_df is None and not ftshare_client.is_enabled:
            with self._cache_lock:
                has_fresh_cache = (
                    self._cached_market_df is not None
                    and (time.monotonic() - self._cache_timestamp) < self.cache_ttl
                )
            if not has_fresh_cache:
                fast_hits = self._resolve_stock_code_fast(kw, limit=limit)
                if fast_hits:
                    return fast_hits

        df = self.get_market_snapshot(custom_df)
        if df.empty:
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

        matched_df = df[mask]
        if "amount" in matched_df.columns and len(matched_df) > 1:
            matched_df = matched_df.sort_values(by="amount", ascending=False, na_position="last")
        matched_df = matched_df.head(limit)
        results = [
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
                "amount": (
                    float(row["amount"])
                    if "amount" in row and pd.notna(row["amount"])
                    else None
                ),
            }
            for _, row in matched_df.iterrows()
        ]
        if results or custom_df is not None:
            return results

        # A 股快照未命中时，回退至联想接口与腾讯单标的行情（覆盖沪深场内 ETF）
        fast_hits = self._resolve_stock_code_fast(kw, limit=limit)
        if fast_hits:
            return fast_hits
        cleaned_digits = re.sub(r"\D", "", kw)
        if len(cleaned_digits) == 6 and is_etf_code(cleaned_digits):
            quote = fetch_tencent_realtime_quote(cleaned_digits)
            if quote is not None:
                return [quote]
        return []

    def filter_with_stats(
        self,
        strategy: ScreenerStrategy,
        market_df: pd.DataFrame | None = None,
        preview_limit: int = 10,
        *,
        include_breadth: bool = True,
    ) -> dict[str, Any]:
        """执行向量化初筛并计算关键因子分位数统计与可选市场广度。"""
        df = self.get_market_snapshot(market_df)
        market_breadth = self.evaluate_market_breadth(df) if include_breadth else None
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

    @staticmethod
    def _filter_by_industry(
        df: pd.DataFrame,
        target_industry: str,
    ) -> tuple[pd.Series, str | None, str | None]:
        """基于快照内置行业与概念字段构造过滤掩码，缺失行业列时回退 AkShare 行业成分股。"""
        try:
            mask, resolved_name = match_industry_mask(df, target_industry)
            return mask, resolved_name, df.attrs.get("source") or "FtShare"
        except IndustryLookupError:
            if "industry" in df.columns or "concept_sectors" in df.columns:
                raise
            fallback = akshare_fallback_client.fetch_industry_constituents(target_industry)
            if fallback is None:
                raise
            codes, resolved_name = fallback
            mask = df["stock_code"].astype(str).isin(codes)
            if not mask.any():
                raise IndustryLookupError(f"未在当前快照中匹配到 '{target_industry}' 成分股") from None
            return mask, resolved_name, "AkShare"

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
            for opt_col in (
                "implied_roe",
                "momentum_20d",
                "momentum_5d",
                "momentum_20d_ex_5d",
                "composite_score",
            ):
                if opt_col in row and pd.notna(row.get(opt_col)):
                    matched_dict[opt_col] = float(row[opt_col])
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

        base_mask = (df["current_price"] > 0) & df["stock_code"].ne("") & df["pct_change_1d"].notna()
        if "is_suspended" in df.columns:
            base_mask = base_mask & (~df["is_suspended"].fillna(False).astype(bool))
        if strategy.exclude_st and "stock_name" in df.columns:
            st_mask = df["stock_name"].str.contains(r"ST|\*ST|退", case=False, regex=True, na=False)
            base_mask = base_mask & (~st_mask)
        base_df = df[base_mask]

        mask = base_mask.copy()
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

        is_history_sort = strategy.sort_by in HISTORY_FACTORS
        if strategy.sort_by == "composite_score":
            use_neutral = bool(strategy.industry_neutral) and not bool(
                strategy.target_industry and strategy.target_industry.strip()
            )
            filtered_df["composite_score"] = self.compute_multifactor_score(
                filtered_df,
                factor_weights=strategy.factor_weights,
                industry_neutral=use_neutral,
                reference_df=base_df if use_neutral else None,
            )
            sort_col = "composite_score"
            sort_asc = strategy.sort_ascending
        elif not is_history_sort and strategy.sort_by in filtered_df.columns:
            sort_col = strategy.sort_by
            sort_asc = strategy.sort_ascending
        else:
            # 排序键为二阶段 K 线因子时，阶段一先按成交额降序预筛候选池，复筛后再重排
            sort_col = "amount" if "amount" in filtered_df.columns else "pct_change_1d"
            sort_asc = False
        filtered_df.sort_values(by=sort_col, ascending=sort_asc, na_position="last", inplace=True)
        if strategy.max_per_industry is not None:
            if not need_history:
                filtered_df = self.diversify_by_industry(
                    filtered_df,
                    max_per_industry=strategy.max_per_industry,
                )
            elif is_history_sort:
                filtered_df = self.diversify_by_industry(
                    filtered_df,
                    max_per_industry=max(strategy.max_per_industry * 2, 4),
                )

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
            target_count=(None if is_history_sort else strategy.max_candidates + 1),
        )
        if is_history_sort and passed_candidates:
            passed_candidates = self._sort_candidates_by_factor(
                passed_candidates,
                strategy.sort_by,
                strategy.sort_ascending,
            )
            if strategy.max_per_industry is not None:
                passed_candidates = self._diversify_candidates_by_industry(
                    passed_candidates,
                    max_per_industry=strategy.max_per_industry,
                )
        return passed_candidates, trend_diag, industry_meta

    @classmethod
    def _diversify_candidates_by_industry(
        cls,
        candidates: list[ScreeningCandidate],
        max_per_industry: int,
    ) -> list[ScreeningCandidate]:
        """保持候选排序，按归并后的行业桶限制单行业最多保留标的数。"""
        if max_per_industry < 1:
            return candidates
        counts: dict[str, int] = {}
        kept: list[ScreeningCandidate] = []
        for cand in candidates:
            bucket = cls._normalize_industry_bucket(cand.matched_factors.get("industry"))
            if not bucket:
                kept.append(cand)
                continue
            cur = counts.get(bucket, 0)
            if cur < max_per_industry:
                counts[bucket] = cur + 1
                kept.append(cand)
        return kept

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
        *,
        target_count: int | None = None,
    ) -> tuple[list[ScreeningCandidate], dict[str, Any]]:
        """对粗筛候选按批次递补执行历史日 K 线趋势与多维时序因子复筛。"""
        coarse_count = len(coarse_candidates)
        max_review = min(coarse_count, self.trend_pool_limit)
        batch_size = min(self.trend_batch_size, self.trend_pool_limit)
        apply_industry_quota = target_count is not None and strategy.max_per_industry is not None

        reviewed_indices: set[int] = set()
        passed_pairs: list[tuple[int, ScreeningCandidate]] = []
        passed_bucket_counts: dict[str, int] = {}
        rejected_reasons: dict[str, str] = {}
        unavailable_reasons: dict[str, str] = {}

        while len(reviewed_indices) < max_review and (
            target_count is None or len(passed_pairs) < target_count
        ):
            remaining_budget = max_review - len(reviewed_indices)
            batch_limit = min(batch_size, remaining_budget)
            batch_items: list[tuple[int, ScreeningCandidate]] = []
            batch_bucket_counts: dict[str, int] = {}

            for idx, cand in enumerate(coarse_candidates):
                if idx in reviewed_indices:
                    continue
                if apply_industry_quota and strategy.max_per_industry is not None:
                    bucket = self._normalize_industry_bucket(cand.matched_factors.get("industry"))
                    if bucket:
                        quota = strategy.max_per_industry - passed_bucket_counts.get(bucket, 0)
                        if batch_bucket_counts.get(bucket, 0) >= quota:
                            continue
                        batch_bucket_counts[bucket] = batch_bucket_counts.get(bucket, 0) + 1
                batch_items.append((idx, cand))
                if len(batch_items) >= batch_limit:
                    break

            if not batch_items:
                break

            unique_codes = list(dict.fromkeys(c.stock_code for _, c in batch_items))
            outcomes: dict[str, tuple[str, dict[str, Any] | None, str | None]] = {}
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

            for idx, cand in batch_items:
                reviewed_indices.add(idx)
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

                if apply_industry_quota and strategy.max_per_industry is not None:
                    bucket = self._normalize_industry_bucket(cand.matched_factors.get("industry"))
                    if bucket:
                        if passed_bucket_counts.get(bucket, 0) >= strategy.max_per_industry:
                            continue
                        passed_bucket_counts[bucket] = passed_bucket_counts.get(bucket, 0) + 1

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
                passed_pairs.append((idx, cand))

        passed_pairs.sort(key=lambda item: item[0])
        passed_candidates = [cand for _, cand in passed_pairs]
        reviewed_count = len(reviewed_indices)
        unreviewed_count = max(0, coarse_count - reviewed_count)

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
