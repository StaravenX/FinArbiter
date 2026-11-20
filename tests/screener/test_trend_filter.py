"""选股引擎中期下跌趋势剔除复筛单元测试。"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import pytest

import fin_arbiter.research.screener.engine as engine_module
from fin_arbiter.research.screener.engine import QuantScreenerEngine
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    ScreenerFactorCriteria,
    ScreenerStrategy,
)


def _make_kline_df(
    closes: list[float],
    end_date: str = "2026-10-22",
    dates: list[str] | None = None,
) -> pd.DataFrame:
    """根据收盘价序列构造标准日 K 线测试数据。"""
    if dates is None:
        date_index = pd.bdate_range(end=end_date, periods=len(closes))
        dates = [d.strftime("%Y-%m-%d") for d in date_index]
    return pd.DataFrame(
        {
            "date": dates,
            "open": closes,
            "high": [c * 1.01 if c > 0 else c for c in closes],
            "low": [c * 0.99 if c > 0 else c for c in closes],
            "close": closes,
            "volume": [1000000.0] * len(closes),
            "amount": [10000000.0] * len(closes),
        }
    )


def _uptrend_closes(days: int = 65) -> list[float]:
    return [round(50.0 + i * 0.5, 2) for i in range(days)]


def _downtrend_rebound_closes(days: int = 65) -> list[float]:
    series = [round(100.0 - i * 0.6, 2) for i in range(days - 1)]
    series.append(round(series[-1] + 1.2, 2))
    return series


def _healthy_pullback_closes(days: int = 65) -> list[float]:
    series = [round(40.0 + i * 0.5, 2) for i in range(days - 5)]
    series.extend([68.5, 67.8, 67.0, 66.5, 66.0])
    return series


def test_opt_out_performs_no_history_requests(monkeypatch: pytest.MonkeyPatch):
    """未开启 trend_filter 时不发起任何历史 K 线请求。"""
    market_df = pd.DataFrame(
        [
            {
                "代码": "600001",
                "名称": "测试一号",
                "最新价": 20.0,
                "涨跌幅": 3.2,
                "成交额": 2000000000.0,
                "市盈率-动态": 18.0,
                "行业": "半导体",
            }
        ]
    )

    def _forbidden_fetch(*args, **kwargs):
        raise AssertionError("trend_filter=False 时不应触发历史 K 线请求")

    monkeypatch.setattr(engine_module, "fetch_daily_kline", _forbidden_fetch)
    engine = QuantScreenerEngine()
    strategy = ScreenerStrategy(
        strategy_name="纯估值与涨幅初筛",
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=1.0,
            )
        ],
    )
    assert strategy.trend_filter is False

    candidates = engine.execute_filter(strategy, market_df)
    assert len(candidates) == 1
    assert candidates[0].stock_code == "600001"
    assert "history_close" not in candidates[0].matched_factors

    stats = engine.filter_with_stats(strategy, market_df)
    assert stats["matched_count"] == 1
    assert stats["trend_diagnostics"]["enabled"] is False
    assert stats["trend_diagnostics"]["reviewed_count"] == 0


def test_downtrend_rebound_rejected_while_uptrend_and_healthy_pullback_accepted(
    monkeypatch: pytest.MonkeyPatch,
):
    """下跌反弹剔除，上升趋势与健康回踩保留，且趋势判断仅依赖历史收盘序列。"""
    market_df = pd.DataFrame(
        [
            {"代码": "600001", "名称": "下跌反弹股", "最新价": 200.0, "涨跌幅": 4.5, "成交额": 5e9, "行业": "科技"},
            {"代码": "600002", "名称": "稳健上升股", "最新价": 82.0, "涨跌幅": 3.1, "成交额": 4e9, "行业": "科技"},
            {"代码": "600003", "名称": "健康回踩股", "最新价": 66.0, "涨跌幅": 1.5, "成交额": 3e9, "行业": "科技"},
        ]
    )

    history_map = {
        "600001": _make_kline_df(_downtrend_rebound_closes(), end_date="2026-10-20"),
        "600002": _make_kline_df(_uptrend_closes(), end_date="2026-10-21")
        .sample(frac=1.0, random_state=42)
        .reset_index(drop=True),
        "600003": _make_kline_df(_healthy_pullback_closes(), end_date="2026-10-22"),
    }

    monkeypatch.setattr(
        engine_module,
        "fetch_daily_kline",
        lambda code, *args, **kwargs: history_map[code].copy(),
    )

    engine = QuantScreenerEngine()
    strategy = ScreenerStrategy(
        strategy_name="趋势复筛测试",
        criteria=[ScreenerFactorCriteria(factor_name="pct_change_1d", operator=FactorOperator.GTE, value=1.0)],
        trend_filter=True,
    )

    candidates = engine.execute_filter(strategy, market_df)
    assert [c.stock_code for c in candidates] == ["600002", "600003"]

    up_cand, pullback_cand = candidates[0], candidates[1]
    assert up_cand.matched_factors["history_trade_date"] == "2026-10-21"
    assert up_cand.matched_factors["history_close"] == 82.0
    assert up_cand.matched_factors["ma20"] > up_cand.matched_factors["ma60"]
    assert up_cand.matched_factors["ma20_slope_5d"] > 0
    assert up_cand.matched_factors["pct_change_20d"] > 0
    assert "中期下跌趋势剔除复筛通过" in up_cand.selection_rationale

    assert pullback_cand.matched_factors["history_trade_date"] == "2026-10-22"
    assert pullback_cand.matched_factors["history_close"] < pullback_cand.matched_factors["ma20"]
    assert pullback_cand.matched_factors["ma20"] > pullback_cand.matched_factors["ma60"]
    assert pullback_cand.matched_factors["pct_change_20d"] > 0

    stats = engine.filter_with_stats(strategy, market_df)
    diag = stats["trend_diagnostics"]
    assert stats["matched_count"] == 2
    assert diag["enabled"] is True
    assert diag["coarse_matched_count"] == 3
    assert diag["reviewed_count"] == 3
    assert diag["passed_count"] == 2
    assert diag["rejected_count"] == 1
    assert diag["unavailable_count"] == 0
    assert diag["unreviewed_count"] == 0
    assert diag["is_partial_pool"] is False
    assert "600001" in diag["rejected_reasons"]


def test_good_stock_ranked_after_preview_limit_is_still_reviewed():
    """粗筛排在预览上限之后的优质趋势股仍参与全池复筛并晋级。"""
    rows = []
    history_map: dict[str, pd.DataFrame] = {}
    for idx in range(1, 13):
        code = f"6001{idx:02d}"
        rows.append(
            {
                "代码": code,
                "名称": f"标的{idx}",
                "最新价": 50.0,
                "涨跌幅": 2.0,
                "成交额": float((20 - idx) * 1e8),
                "行业": "机械",
            }
        )
        history_map[code] = (
            _make_kline_df(_downtrend_rebound_closes()) if idx <= 10 else _make_kline_df(_uptrend_closes())
        )

    engine = QuantScreenerEngine(
        trend_pool_limit=100,
        kline_fetcher=lambda code: history_map[code].copy(),
    )
    strategy = ScreenerStrategy(strategy_name="预览截断验证", criteria=[], trend_filter=True)

    res = engine.filter_with_stats(strategy, market_df=pd.DataFrame(rows), preview_limit=10)
    assert res["matched_count"] == 2
    assert [c.stock_code for c in res["candidates"]] == ["600111", "600112"]
    assert res["trend_diagnostics"]["coarse_matched_count"] == 12
    assert res["trend_diagnostics"]["reviewed_count"] == 12
    assert res["trend_diagnostics"]["rejected_count"] == 10


def test_bounded_pool_and_workers_expose_partial_pool_diagnostics():
    """验证候选池上限、并发工作线程数与部分复筛诊断统计。"""
    rows = [
        {"代码": f"6002{idx:02d}", "名称": f"受限标的{idx}", "最新价": 30.0, "涨跌幅": 2.0, "成交额": float((10 - idx) * 1e8)}
        for idx in range(1, 8)
    ]
    market_df = pd.DataFrame(rows)

    lock = threading.Lock()
    active_workers = 0
    max_observed_workers = 0
    fetched_codes: list[str] = []

    def _slow_fetcher(code: str) -> pd.DataFrame:
        nonlocal active_workers, max_observed_workers
        with lock:
            active_workers += 1
            max_observed_workers = max(max_observed_workers, active_workers)
            fetched_codes.append(code)
        try:
            time.sleep(0.03)
            return _make_kline_df(_uptrend_closes())
        finally:
            with lock:
                active_workers -= 1

    engine = QuantScreenerEngine(
        trend_pool_limit=4,
        trend_max_workers=2,
        kline_fetcher=_slow_fetcher,
    )
    strategy = ScreenerStrategy(strategy_name="受限候选池测试", criteria=[], trend_filter=True)

    res = engine.filter_with_stats(strategy, market_df=market_df, preview_limit=10)
    diag = res["trend_diagnostics"]

    assert set(fetched_codes) == {"600201", "600202", "600203", "600204"}
    assert len(fetched_codes) == 4
    assert max_observed_workers <= 2
    assert res["matched_count"] == 4
    assert diag["coarse_matched_count"] == 7
    assert diag["pool_limit"] == 4
    assert diag["reviewed_count"] == 4
    assert diag["passed_count"] == 4
    assert diag["unreviewed_count"] == 3
    assert diag["is_partial_pool"] is True


def test_missing_short_and_invalid_history_reported_unavailable():
    """验证历史数据缺失、交易日不足及非法收盘价的分类统计。"""
    market_df = pd.DataFrame(
        [
            {"代码": "600301", "名称": "接口异常股", "最新价": 10.0, "涨跌幅": 1.0, "成交额": 5e8},
            {"代码": "600302", "名称": "次新不足60日", "最新价": 10.0, "涨跌幅": 1.0, "成交额": 4e8},
            {"代码": "600303", "名称": "重复日期不足60日", "最新价": 10.0, "涨跌幅": 1.0, "成交额": 3e8},
            {"代码": "600304", "名称": "非正收盘价股", "最新价": 10.0, "涨跌幅": 1.0, "成交额": 2e8},
            {"代码": "600305", "名称": "正常多头股", "最新价": 10.0, "涨跌幅": 1.0, "成交额": 1e8},
        ]
    )

    dup_dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-10-22", periods=55)]
    dup_dates.extend(dup_dates[-10:])
    invalid_closes = _uptrend_closes(65)
    invalid_closes[10] = 0.0

    def _fetcher(code: str) -> pd.DataFrame:
        if code == "600301":
            raise RuntimeError("数据源连接超时")
        if code == "600302":
            return _make_kline_df(_uptrend_closes(45))
        if code == "600303":
            return _make_kline_df(_uptrend_closes(65), dates=dup_dates)
        if code == "600304":
            return _make_kline_df(invalid_closes)
        return _make_kline_df(_uptrend_closes(65))

    engine = QuantScreenerEngine(kline_fetcher=_fetcher)
    strategy = ScreenerStrategy(strategy_name="异常历史数据校验", criteria=[], trend_filter=True)

    res = engine.filter_with_stats(strategy, market_df=market_df)
    diag = res["trend_diagnostics"]

    assert res["matched_count"] == 1
    assert [c.stock_code for c in res["candidates"]] == ["600305"]
    assert diag["unavailable_count"] == 4
    assert set(diag["unavailable_reasons"].keys()) == {"600301", "600302", "600303", "600304"}
    assert diag["rejected_reasons"] == {}


def test_trend_cache_hit_expiration_and_batch_deduplication(
    monkeypatch: pytest.MonkeyPatch,
):
    """成功计算的趋势指标按规范代码缓存复用，同批重复代码不重复请求，过期后重拉。"""
    now = 1000.0
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: now)

    call_counts: dict[str, int] = {}

    def _counting_fetcher(code: str) -> pd.DataFrame:
        call_counts[code] = call_counts.get(code, 0) + 1
        return _make_kline_df(_uptrend_closes(65), end_date="2026-10-22")

    engine = QuantScreenerEngine(trend_cache_ttl_seconds=60, kline_fetcher=_counting_fetcher)
    market_df = pd.DataFrame(
        [
            {"代码": "sh600519", "名称": "贵州茅台", "最新价": 1600.0, "涨跌幅": 2.0, "成交额": 5e9},
            {"代码": "600519", "名称": "贵州茅台", "最新价": 1600.0, "涨跌幅": 2.0, "成交额": 4e9},
        ]
    )
    strategy = ScreenerStrategy(strategy_name="缓存验证", criteria=[], trend_filter=True)

    assert len(engine.execute_filter(strategy, market_df=market_df)) == 2
    assert call_counts["600519"] == 1

    now = 1030.0
    assert engine.filter_with_stats(strategy, market_df=market_df)["matched_count"] == 2
    assert call_counts["600519"] == 1

    now = 1065.0
    assert len(engine.execute_filter(strategy, market_df=market_df)) == 2
    assert call_counts["600519"] == 2


def test_concurrent_requests_share_successful_history_cache():
    """同一股票并发请求时单股锁保证只拉取一次并共享缓存结果。"""
    calls = []

    def fetch(code: str) -> pd.DataFrame:
        calls.append(code)
        time.sleep(0.03)
        return _make_kline_df(_uptrend_closes())

    engine = QuantScreenerEngine(kline_fetcher=fetch)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(engine._evaluate_stock_trend, ["sh600519", "600519"]))
    assert [result[0] for result in results] == ["ok", "ok"]
    assert calls == ["600519"]


def test_history_failure_does_not_poison_cache():
    """单次历史拉取失败不写入缓存，后续调用可恢复成功。"""
    calls = 0

    def fetch(code: str) -> pd.DataFrame:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError("temporary data failure")
        return _make_kline_df(_uptrend_closes())

    engine = QuantScreenerEngine(kline_fetcher=fetch)
    assert engine._evaluate_stock_trend("600519")[0] == "unavailable"
    assert engine._evaluate_stock_trend("600519")[0] == "ok"
    assert calls == 2


@pytest.mark.parametrize("bad_close", [float("nan"), float("inf"), -1.0, "invalid"])
def test_invalid_history_never_passes_trend_review(bad_close):
    history = _make_kline_df(_uptrend_closes())
    history["close"] = history["close"].astype(object)
    history.loc[64, "close"] = bad_close
    engine = QuantScreenerEngine(kline_fetcher=lambda code: history)
    assert engine._evaluate_stock_trend("600519")[0] == "unavailable"


def test_invalid_date_and_exact_60_day_metrics():
    """验证恰好 60 日边界计算精度及非法日期拒收。"""
    history = _make_kline_df(_uptrend_closes(60))
    metrics = QuantScreenerEngine._compute_trend_metrics_from_df(history)
    closes = history["close"]
    assert metrics["ma60"] == pytest.approx(closes.mean())
    assert metrics["pct_change_20d"] == round((closes.iloc[-1] / closes.iloc[-21] - 1) * 100, 2)
    expected_slope = (closes.iloc[-20:].mean() / closes.iloc[-25:-5].mean() - 1) * 100
    assert metrics["ma20_slope_5d"] == round(expected_slope, 2)

    history.loc[59, "date"] = "not-a-date"
    with pytest.raises(ValueError, match="日期"):
        QuantScreenerEngine._compute_trend_metrics_from_df(history)


@pytest.mark.parametrize("bad_limit", [0, -1, 1.5, True])
@pytest.mark.parametrize("parameter", ["trend_pool_limit", "trend_max_workers"])
def test_invalid_history_budget_rejected(parameter, bad_limit):
    with pytest.raises(ValueError, match="正整数"):
        QuantScreenerEngine(**{parameter: bad_limit})


def test_stage2_history_factors_and_sort_by():
    """验证二阶段周期因子过滤（5日量比、20日涨幅、乖离率、多头排列等）及按历史因子排序。"""
    market_df = pd.DataFrame(
        [
            {"代码": "600401", "名称": "稳步放量多头", "最新价": 82.0, "涨跌幅": 2.5, "成交额": 1e9},
            {"代码": "600402", "名称": "缩量小幅上涨", "最新价": 66.0, "涨跌幅": 1.0, "成交额": 3e9},
            {"代码": "600403", "名称": "暴涨乖离过大", "最新价": 120.0, "涨跌幅": 8.0, "成交额": 5e9},
        ]
    )

    def _fetcher(code: str) -> pd.DataFrame:
        if code == "600401":
            df = _make_kline_df(_uptrend_closes(65))
            df.loc[df.index[-1], "volume"] = 2000000.0  # 5日量比 = 2.0
            return df
        if code == "600402":
            closes = [round(50.0 + i * 0.2, 2) for i in range(65)]
            df = _make_kline_df(closes)
            df.loc[df.index[-1], "volume"] = 800000.0  # 5日量比 = 0.8
            return df
        # 600403: 末日暴涨拉高乖离率
        closes = [round(50.0 + i * 0.3, 2) for i in range(64)] + [120.0]
        df = _make_kline_df(closes)
        df.loc[df.index[-1], "volume"] = 3000000.0
        return df

    engine = QuantScreenerEngine(kline_fetcher=_fetcher)
    strategy = ScreenerStrategy(
        strategy_name="放量均线多头复筛",
        trend_filter=False,
        sort_by="pct_change_20d",
        sort_ascending=False,
        criteria=[
            ScreenerFactorCriteria(factor_name="vol_ratio_5d", operator=FactorOperator.GTE, value=1.5),
            ScreenerFactorCriteria(factor_name="bias_ma20", operator=FactorOperator.LTE, value=15.0),
            ScreenerFactorCriteria(factor_name="ma_bullish", operator=FactorOperator.EQ, value=1),
            ScreenerFactorCriteria(factor_name="pct_change_20d", operator=FactorOperator.GTE, value=10.0),
        ],
    )

    res = engine.filter_with_stats(strategy, market_df=market_df)
    assert [c.stock_code for c in res["candidates"]] == ["600401"]
    cand = res["candidates"][0]
    assert cand.matched_factors["vol_ratio_5d"] == 2.0
    assert cand.matched_factors["ma_bullish"] == 1.0
    assert cand.matched_factors["bias_ma20"] <= 15.0
    assert res["trend_diagnostics"]["rejected_count"] == 2
    assert "600402" in res["trend_diagnostics"]["rejected_reasons"]
    assert "600403" in res["trend_diagnostics"]["rejected_reasons"]
