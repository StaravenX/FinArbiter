"""量化初筛执行引擎单元测试。"""

import pandas as pd
import pytest

from fin_arbiter.core.config import settings
from fin_arbiter.research.screener.engine import (
    MarketSnapshotUnavailableError,
    QuantScreenerEngine,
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


def test_market_snapshot_unavailable_without_key() -> None:
    assert settings.ftshare_api_key == ""
    engine = QuantScreenerEngine()
    with pytest.raises(MarketSnapshotUnavailableError, match="FTSHARE_API_KEY"):
        engine.get_market_snapshot()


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


def test_standardize_and_low_volatility_combined_score() -> None:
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
    assert "momentum_20d_ex_5d" not in std.columns
    lv = engine.compute_multifactor_score(std, factor_weights={"low_volatility": 1.0})
    assert lv.iloc[0] == pytest.approx(100.0)
    assert lv.iloc[2] == pytest.approx(33.33, abs=0.01)
    assert engine.compute_multifactor_score(std, factor_weights={"low_turnover": 1.0}).nunique() == 3
