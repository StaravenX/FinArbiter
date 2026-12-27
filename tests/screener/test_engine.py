"""量化初筛执行引擎单元测试。"""

import pandas as pd
import pytest

from fin_arbiter.core.config import settings
from fin_arbiter.research.screener.engine import (
    MarketSnapshotUnavailableError,
    QuantScreenerEngine,
    compute_regime_composite,
)
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    FactorPriority,
    ScreenerFactorCriteria,
    ScreenerStrategy,
)


@pytest.fixture
def sample_market_df() -> pd.DataFrame:
    """构造标准测试行情数据集。"""
    return pd.DataFrame(
        [
            {
                "代码": "sh600519",
                "名称": "贵州茅台",
                "最新价": 1600.0,
                "涨跌幅": 2.5,
                "成交额": 5000000000.0,
                "换手率": 0.8,
                "市盈率-动态": 25.0,
                "总市值": 20000.0,
                "振幅": 2.1,
                "行业": "白酒",
                "concept_sectors": ["消费", "核心资产"],
            },
            {
                "代码": "sz000001",
                "名称": "平安银行",
                "最新价": 11.2,
                "涨跌幅": 0.5,
                "成交额": 800000000.0,
                "换手率": 1.2,
                "市盈率-动态": 5.5,
                "总市值": 2200.0,
                "振幅": 1.5,
                "行业": "银行",
                "concept_sectors": ["高股息"],
            },
            {
                "代码": "sh688981",
                "名称": "中芯国际",
                "最新价": 85.0,
                "涨跌幅": 5.8,
                "成交额": 3500000000.0,
                "换手率": 6.5,
                "市盈率-动态": 45.0,
                "总市值": 6800.0,
                "振幅": 7.2,
                "行业": "半导体",
                "concept_sectors": ["芯片", "国产替代"],
            },
            {
                "代码": "sz002049",
                "名称": "*ST紫光",
                "最新价": 15.0,
                "涨跌幅": 4.9,
                "成交额": 300000000.0,
                "换手率": 3.0,
                "市盈率-动态": 12.0,
                "总市值": 120.0,
                "振幅": 5.0,
                "行业": "半导体",
                "concept_sectors": ["芯片"],
            },
            {
                "代码": "sz300750",
                "名称": "宁德时代",
                "最新价": 220.0,
                "涨跌幅": -1.2,
                "成交额": 4000000000.0,
                "换手率": 2.1,
                "市盈率-动态": 22.0,
                "总市值": 9600.0,
                "振幅": 3.3,
                "行业": "电池",
                "concept_sectors": ["新能源"],
            },
        ]
    )


def test_standardize_dataframe(sample_market_df: pd.DataFrame) -> None:
    engine = QuantScreenerEngine()
    df = engine._standardize_dataframe(sample_market_df)
    assert {"stock_code", "current_price", "pct_change_1d"} <= set(df.columns)
    assert df.loc[df["stock_name"] == "贵州茅台", "stock_code"].values[0] == "600519"
    assert df.loc[df["stock_name"] == "中芯国际", "stock_code"].values[0] == "688981"


def test_exclude_st_and_multi_factor_filtering(sample_market_df: pd.DataFrame) -> None:
    engine = QuantScreenerEngine()
    default_strategy = ScreenerStrategy(
        strategy_name="默认包含ST测试",
        target_industry="半导体",
        criteria=[],
    )
    default_codes = [c.stock_code for c in engine.execute_filter(default_strategy, sample_market_df)]
    assert "002049" in default_codes and "688981" in default_codes

    st_strategy = ScreenerStrategy(
        strategy_name="显式排除ST测试",
        target_industry="半导体",
        exclude_st=True,
        criteria=[],
    )
    codes = [c.stock_code for c in engine.execute_filter(st_strategy, sample_market_df)]
    assert "002049" not in codes and "688981" in codes

    factor_strategy = ScreenerStrategy(
        strategy_name="多因子测试",
        exclude_st=True,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=2.0,
                priority=FactorPriority.MANDATORY,
            ),
            ScreenerFactorCriteria(
                factor_name="pe_ttm",
                operator=FactorOperator.BETWEEN,
                value=[10.0, 50.0],
                priority=FactorPriority.MANDATORY,
            ),
        ],
        sort_by="pe_ttm",
        sort_ascending=True,
    )
    res = engine.execute_filter(factor_strategy, sample_market_df)
    assert [c.stock_code for c in res] == ["600519", "688981"]


def test_concept_sector_filtering_and_snapshot_metadata(sample_market_df: pd.DataFrame) -> None:
    df = sample_market_df.copy()
    df["snapshot_trade_date"] = "2026-12-18"
    df.attrs["source"] = "FtShare"
    df.attrs["pe_basis"] = "TTM"

    engine = QuantScreenerEngine()
    strategy = ScreenerStrategy(strategy_name="概念筛选", target_industry="高股息", criteria=[])
    stats = engine.filter_with_stats(strategy=strategy, market_df=df)
    assert [c.stock_code for c in stats["candidates"]] == ["000001"]
    assert stats["snapshot_metadata"]["source"] == "FtShare"
    assert stats["snapshot_metadata"]["trade_dates"] == ["2026-12-18"]


def test_market_snapshot_akshare_fallback_and_historical_pit_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    assert settings.ftshare_api_key == ""
    engine = QuantScreenerEngine()

    # 1. 指定历史 trade_date 时无 FtShare Key 仍必须拒绝降级（防未来数据泄露）
    with pytest.raises(MarketSnapshotUnavailableError, match="FTSHARE_API_KEY"):
        engine.get_market_snapshot(trade_date="2026-07-01")

    # 2. 实时选股无 FtShare Key 时自动降级 AkShare
    fake_snap = pd.DataFrame(
        [{"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1530.0, "pct_change_1d": 0.5}]
    )
    fake_snap.attrs["source"] = "AkShare(Sina)"
    monkeypatch.setattr(
        "fin_arbiter.research.screener.engine.akshare_fallback_client.fetch_market_snapshot",
        lambda: fake_snap,
    )
    df = engine.get_market_snapshot()
    assert len(df) == 1 and df.iloc[0]["stock_code"] == "600519"
    assert df.attrs["source"] == "AkShare(Sina)"

    # 3. AkShare 也为空时抛出 MarketSnapshotUnavailableError
    engine2 = QuantScreenerEngine()
    monkeypatch.setattr(
        "fin_arbiter.research.screener.engine.akshare_fallback_client.fetch_market_snapshot",
        lambda: pd.DataFrame(),
    )
    with pytest.raises(MarketSnapshotUnavailableError, match="AkShare"):
        engine2.get_market_snapshot()


def test_market_snapshot_cache_and_historical_trade_date(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str | None] = []

    def _fake_fetch(trade_date: str | None = None) -> pd.DataFrame:
        calls.append(trade_date)
        df = pd.DataFrame(
            [
                {
                    "stock_code": "600519",
                    "stock_name": "贵州茅台",
                    "current_price": 1600.0,
                    "pct_change_1d": 1.2,
                    "snapshot_trade_date": trade_date or "2026-12-18",
                }
            ]
        )
        df.attrs["source"] = "FtShare"
        return df

    monkeypatch.setattr("fin_arbiter.research.screener.engine._fetch_ftshare_market_snapshot", _fake_fetch)
    engine = QuantScreenerEngine(cache_ttl_seconds=60)
    df1 = engine.get_market_snapshot()
    df2 = engine.get_market_snapshot()
    assert len(df1) == 1 and len(df2) == 1
    assert calls == [None]

    df_hist = engine.get_market_snapshot(trade_date="2026-07-01")
    assert df_hist.iloc[0]["snapshot_trade_date"] == "2026-07-01"
    assert calls == [None, "2026-07-01"]


def test_evaluate_market_breadth_adv_5d_ratio() -> None:
    engine = QuantScreenerEngine()
    df = pd.DataFrame(
        [
            {"stock_code": "600001", "current_price": 10.0, "pct_change_1d": -1.0, "pct_change_5d_snap": 3.0},
            {"stock_code": "600002", "current_price": 20.0, "pct_change_1d": -2.0, "pct_change_5d_snap": 1.5},
            {"stock_code": "600003", "current_price": 30.0, "pct_change_1d": 0.5, "pct_change_5d_snap": 0.8},
            {"stock_code": "600004", "current_price": 40.0, "pct_change_1d": -0.5, "pct_change_5d_snap": -2.0},
        ]
    )
    breadth = engine.evaluate_market_breadth(df)
    assert breadth["decline_ratio"] == 0.75
    assert breadth["median_pct_5d"] == pytest.approx(1.15, abs=1e-2)
    assert breadth["adv_5d_ratio"] == 0.75


def test_compute_multifactor_score_supports_momentum_20d_and_5d() -> None:
    engine = QuantScreenerEngine()
    df = pd.DataFrame(
        [
            {"stock_code": "600001", "current_price": 10.0, "pct_change_1d": 1.0, "pct_change_20d_snap": 25.0, "pct_change_5d_snap": 10.0},
            {"stock_code": "600002", "current_price": 10.0, "pct_change_1d": 0.5, "pct_change_20d_snap": 10.0, "pct_change_5d_snap": 2.0},
            {"stock_code": "600003", "current_price": 10.0, "pct_change_1d": -1.0, "pct_change_20d_snap": -5.0, "pct_change_5d_snap": -3.0},
        ]
    )
    scores_20d = engine.compute_multifactor_score(df, factor_weights={"momentum_20d": 1.0})
    scores_5d = engine.compute_multifactor_score(df, factor_weights={"momentum_5d": 1.0})
    assert list(scores_20d) == sorted(scores_20d, reverse=True)
    assert list(scores_5d) == sorted(scores_5d, reverse=True)
    assert scores_20d.iloc[0] == pytest.approx(100.0)
    assert scores_5d.iloc[2] == pytest.approx(33.33, abs=0.01)


def test_standardize_and_low_volatility_combined_score(caplog: pytest.LogCaptureFixture) -> None:
    engine = QuantScreenerEngine()
    raw = pd.DataFrame(
        [
            {"stock_code": "600001", "current_price": 10.0, "pct_change_1d": 0.5, "turnover_rate": 0.8, "amplitude_1d": 1.5, "pct_change_20d_snap": 5.0, "pct_change_5d_snap": 1.0},
            {"stock_code": "600002", "current_price": 10.0, "pct_change_1d": 1.5, "turnover_rate": 2.5, "amplitude_1d": 3.5, "pct_change_20d_snap": 12.0, "pct_change_5d_snap": 4.0},
            {"stock_code": "600003", "current_price": 10.0, "pct_change_1d": 3.5, "turnover_rate": 8.0, "amplitude_1d": 7.5, "pct_change_20d_snap": 25.0, "pct_change_5d_snap": 9.0},
        ]
    )
    std = engine.get_market_snapshot(raw)
    assert "momentum_20d" in std.columns and "momentum_5d" in std.columns
    assert "momentum_20d_ex_5d" in std.columns
    ex5 = engine.compute_multifactor_score(std, factor_weights={"momentum_20d_ex_5d": 1.0})
    assert ex5.iloc[2] == pytest.approx(100.0)
    assert ex5.iloc[0] == pytest.approx(33.33, abs=0.01)

    lv = engine.compute_multifactor_score(std, factor_weights={"low_volatility": 1.0})
    assert lv.iloc[0] == pytest.approx(100.0)
    assert lv.iloc[2] == pytest.approx(33.33, abs=0.01)

    with caplog.at_level("WARNING", logger="fin_arbiter.research.screener.engine"):
        fallback = engine.compute_multifactor_score(std, factor_weights={"low_turnover": 1.0})
    assert fallback.nunique() == 3
    assert "未识别因子权重键" in caplog.text


def test_compute_multifactor_score_industry_neutral_shrinkage_with_reference_df() -> None:
    """industry_neutral 默认关闭；开启后基于 reference_df 全市场做平滑收缩排名。"""
    rows = []
    # 银行桶（5 只，低 PE/PB 高隐含 ROE）
    for i in range(5):
        rows.append(
            {
                "stock_code": f"60100{i}",
                "current_price": 10.0,
                "pct_change_1d": 0.0,
                "pe_ttm": 5.0 + i,
                "pb": 0.6 + i * 0.1,
                "industry": "国有大型银行" if i < 3 else "城商行",
            }
        )
    # 科技桶（5 只，整体高 PE/PB，但第 0 只在科技内估值最优）
    for i in range(5):
        rows.append(
            {
                "stock_code": f"30000{i}",
                "current_price": 20.0,
                "pct_change_1d": 0.0,
                "pe_ttm": 30.0 + i * 10.0,
                "pb": 4.0 + i * 1.0,
                "industry": "半导体",
            }
        )
    # 小行业桶（2 只，经平滑收缩介于纯行业内排名与全局排名之间）
    for i in range(2):
        rows.append(
            {
                "stock_code": f"60090{i}",
                "current_price": 15.0,
                "pct_change_1d": 0.0,
                "pe_ttm": 200.0 + i * 50.0,
                "pb": 20.0 + i * 5.0,
                "industry": "稀缺行业",
            }
        )
    full_std = QuantScreenerEngine().get_market_snapshot(pd.DataFrame(rows))
    sub_df = full_std.iloc[[5, 10, 11]].copy()

    global_val = QuantScreenerEngine.compute_multifactor_score(
        full_std, factor_weights={"value": 1.0}, industry_neutral=False
    )
    neutral_full = QuantScreenerEngine.compute_multifactor_score(
        full_std, factor_weights={"value": 1.0}, industry_neutral=True, reference_df=full_std
    )
    neutral_sub = QuantScreenerEngine.compute_multifactor_score(
        sub_df, factor_weights={"value": 1.0}, industry_neutral=True, reference_df=full_std
    )
    assert neutral_full.iloc[5] > global_val.iloc[5]
    # reference_df 使过滤后子集得分与全市场预计算一致
    assert neutral_sub.loc[5] == pytest.approx(neutral_full.loc[5])
    assert neutral_sub.loc[10] == pytest.approx(neutral_full.loc[10])
    # 小行业第一名(index 10)平滑收缩后高于全局最低档，但低于 100 分（无硬阈值悬崖）
    assert global_val.iloc[10] < neutral_full.iloc[10] < 100.0


def test_history_review_batched_backfill_skips_filled_industry_and_preserves_order() -> None:
    """分批递补复筛跳过已满额行业，跨批次补齐并维持阶段一优先级顺序。"""
    market_df = pd.DataFrame(
        [
            {"代码": "300001", "名称": "半导体A", "最新价": 50.0, "涨跌幅": 3.0, "成交额": 9e8, "行业": "半导体"},
            {"代码": "300002", "名称": "半导体B", "最新价": 40.0, "涨跌幅": 2.0, "成交额": 8e8, "行业": "半导体"},
            {"代码": "600001", "名称": "医药A", "最新价": 30.0, "涨跌幅": 1.0, "成交额": 7e8, "行业": "医药"},
            {"代码": "600002", "名称": "医药B", "最新价": 28.0, "涨跌幅": 1.0, "成交额": 6e8, "行业": "医药"},
            {"代码": "000001", "名称": "机械A", "最新价": 25.0, "涨跌幅": 1.0, "成交额": 5e8, "行业": "机械"},
        ]
    )
    fetched: list[str] = []

    def _mock_kline(code: str) -> pd.DataFrame:
        fetched.append(code)
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-04-30", periods=80)]
        closes = [100.0 - i * 0.8 for i in range(80)] if code == "600001" else [50.0 + i * 0.5 for i in range(80)]
        return pd.DataFrame({"date": dates, "close": closes})

    engine = QuantScreenerEngine(
        kline_fetcher=_mock_kline,
        trend_pool_limit=10,
        trend_batch_size=2,
        trend_max_workers=1,
    )
    strategy = ScreenerStrategy(
        strategy_name="分批递补测试",
        trend_filter=True,
        sort_by="amount",
        sort_ascending=False,
        max_per_industry=1,
        max_candidates=3,
    )
    candidates = engine.execute_filter(strategy, market_df=market_df)
    assert [c.stock_code for c in candidates] == ["300001", "600002", "000001"]
    assert "300002" not in fetched


def test_two_stage_industry_diversification_allows_backfill() -> None:
    """二阶段趋势复筛踢掉行业第 1 名后，第 2 名可递补进入且最终仍遵守 max_per_industry。"""
    market_df = pd.DataFrame(
        [
            {"代码": "300001", "名称": "半导体A", "最新价": 50.0, "涨跌幅": 3.0, "成交额": 9e8, "行业": "半导体"},
            {"代码": "300002", "名称": "半导体B", "最新价": 40.0, "涨跌幅": 2.0, "成交额": 8e8, "行业": "半导体"},
            {"代码": "300003", "名称": "半导体C", "最新价": 30.0, "涨跌幅": 1.0, "成交额": 7e8, "行业": "半导体"},
            {"代码": "600001", "名称": "医药A", "最新价": 20.0, "涨跌幅": 1.5, "成交额": 6e8, "行业": "医药"},
        ]
    )

    def _mock_kline(code: str) -> pd.DataFrame:
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-04-30", periods=80)]
        if code == "300001":
            # 明确中期下跌趋势：收盘 < MA20 < MA60，MA20 斜率为负，20日跌幅为负
            closes = [100.0 - i * 0.8 for i in range(80)]
        else:
            closes = [50.0 + i * 0.5 for i in range(80)]
        return pd.DataFrame({"date": dates, "close": closes})

    engine = QuantScreenerEngine(kline_fetcher=_mock_kline, trend_pool_limit=10, trend_max_workers=1)
    strategy = ScreenerStrategy(
        strategy_name="两阶段分散递补测试",
        trend_filter=True,
        sort_by="amount",
        sort_ascending=False,
        max_per_industry=1,
    )
    candidates = engine.execute_filter(strategy, market_df=market_df)
    codes = [c.stock_code for c in candidates]
    assert codes == ["300002", "600001"]


def test_compute_regime_composite_anchor_fallback_and_thresholds() -> None:
    bullish = compute_regime_composite(
        {
            "index_trends": {
                "sh000985": {"above_ma20": True, "above_ma60": True},
                "sh000300": {"above_ma20": False, "above_ma60": False},
            },
            "adv_5d_ratio": 0.79,
            "adv_20d_ratio": 0.33,
            "exchange_margin": {"balance_bn": 26489.16, "delta_5d_bn": 534.08},
        }
    )
    assert bullish is not None
    assert bullish["trend_anchor"] == "sh000985"
    assert bullish["trend_score"] == 1.0
    assert bullish["liquidity_score"] == 1.0
    assert bullish["regime_label"] == "BULLISH"
    assert bullish["score"] >= 0.35

    neutral_fallback = compute_regime_composite(
        {
            "index_trends": {
                "sh000300": {"above_ma20": True, "above_ma60": True},
                "sz399006": {"above_ma20": False, "above_ma60": False},
            },
            "adv_5d_ratio": 0.50,
            "adv_20d_ratio": 0.50,
        }
    )
    assert neutral_fallback is not None
    assert neutral_fallback["trend_anchor"] == "sh000300,sz399006"
    assert neutral_fallback["trend_score"] == 0.0
    assert neutral_fallback["breadth_score"] == 0.0
    assert neutral_fallback["liquidity_score"] is None
    assert neutral_fallback["regime_label"] == "NEUTRAL"

    bearish = compute_regime_composite(
        {
            "index_trends": {"sh000985": {"above_ma20": False, "above_ma60": False}},
            "adv_5d_ratio": 0.20,
            "adv_20d_ratio": 0.25,
            "exchange_margin": {"balance_bn": 25000.0, "delta_5d_bn": -500.0},
        }
    )
    assert bearish is not None
    assert bearish["regime_label"] == "BEARISH"
    assert bearish["score"] <= -0.35

    assert compute_regime_composite({"adv_5d_ratio": 0.6}) is None
