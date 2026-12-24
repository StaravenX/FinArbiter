"""自适应选股流水线端到端测试。"""

from unittest.mock import MagicMock

import pandas as pd
import pytest

from fin_arbiter.research.screener.engine import (
    MarketSnapshotUnavailableError,
    QuantScreenerEngine,
)
from fin_arbiter.research.screener.pipeline import AdaptiveScreenerPipeline
from fin_arbiter.research.screener.planner import ScreenerPlannerAgent
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    FactorPriority,
    ScreenerFactorCriteria,
    ScreenerStrategy,
)


@pytest.fixture
def mock_market_dataset() -> pd.DataFrame:
    """构建包含多板块与不同涨幅梯度的行情数据集。"""
    records = [
        {
            "代码": f"6880{i:02d}",
            "名称": f"半导体科技{i}",
            "最新价": 20.0 + i * 5,
            "涨跌幅": 1.0 + i * 0.8,
            "成交额": i * 50000000.0,
            "换手率": 1.0 + i * 0.5,
            "市盈率-动态": 20.0 + i * 2,
            "行业": "半导体",
        }
        for i in range(1, 11)
    ]
    records.extend(
        {
            "代码": f"00000{i}",
            "名称": f"周期股{i}",
            "最新价": 10.0,
            "涨跌幅": -8.5,
            "成交额": 100000000.0,
            "换手率": 4.0,
            "市盈率-动态": 15.0,
            "行业": "钢铁",
        }
        for i in range(1, 6)
    )
    return pd.DataFrame(records)


def test_screener_pipeline_tighten_and_loosen_convergence(mock_market_dataset):
    """验证候选过多触发 TIGHTEN 与候选过少触发 LOOSEN 的反馈收敛轨迹。"""
    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    initial_tighten = ScreenerStrategy(
        strategy_name="半导体动量策略",
        target_industry="半导体",
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=4.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    tightened = ScreenerStrategy(
        strategy_name="半导体加严策略",
        target_industry="半导体",
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=6.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    mock_planner.compile_strategy.return_value = initial_tighten
    mock_planner.adjust_strategy.return_value = tightened

    pipeline = AdaptiveScreenerPipeline(planner=mock_planner)
    res_tight = pipeline.run("寻找高弹性半导体标的", custom_df=mock_market_dataset)

    assert 3 <= len(res_tight.candidates) <= 5
    assert all("半导体" in c.stock_name for c in res_tight.candidates)
    assert [it.action for it in res_tight.iterations] == ["INITIAL", "TIGHTEN"]

    initial_loosen = ScreenerStrategy(
        strategy_name="半导体过严策略",
        target_industry="半导体",
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=9.5,
                priority=FactorPriority.SECONDARY,
            )
        ],
    )
    loosened = ScreenerStrategy(
        strategy_name="半导体放宽策略",
        target_industry="半导体",
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=6.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    mock_planner.compile_strategy.return_value = initial_loosen
    mock_planner.adjust_strategy.return_value = loosened

    res_loose = pipeline.run("寻找半导体标的", custom_df=mock_market_dataset)
    assert 3 <= len(res_loose.candidates) <= 5
    assert [it.action for it in res_loose.iterations] == ["INITIAL", "LOOSEN"]


def test_screener_pipeline_caps_when_not_converged(mock_market_dataset):
    """调参轮次耗尽仍超出上限时，按成交额降序截断并记录 CAP 轨迹。"""
    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    strategy = ScreenerStrategy(
        strategy_name="弹性选股策略",
        target_industry="半导体",
        min_candidates=1,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=2.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    mock_planner.compile_strategy.return_value = strategy
    mock_planner.adjust_strategy.return_value = strategy

    pipeline = AdaptiveScreenerPipeline(planner=mock_planner)
    res = pipeline.run("寻找半导体优质标的", custom_df=mock_market_dataset)

    assert len(res.candidates) == 5
    amounts = [c.amount for c in res.candidates]
    assert amounts == sorted(amounts, reverse=True)
    assert res.iterations[-1].action == "CAP"


def test_screener_pipeline_tighten_overshoot_falls_back_to_capped_previous(mock_market_dataset):
    """加严后命中数跌破期望下限时，回退保留上一轮按排序截断的前 max_candidates 只。"""
    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    initial = ScreenerStrategy(
        strategy_name="半导体初筛策略",
        target_industry="半导体",
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=3.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    overshot = ScreenerStrategy(
        strategy_name="半导体过严策略",
        target_industry="半导体",
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=8.5,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    mock_planner.compile_strategy.return_value = initial
    mock_planner.adjust_strategy.return_value = overshot

    pipeline = AdaptiveScreenerPipeline(planner=mock_planner)
    res = pipeline.run("寻找半导体标的", custom_df=mock_market_dataset)

    assert len(res.candidates) == 5
    assert [it.action for it in res.iterations] == ["INITIAL", "TIGHTEN", "CAP"]
    amounts = [c.amount for c in res.candidates]
    assert amounts == sorted(amounts, reverse=True)


def test_screener_pipeline_passes_breadth_and_quantiles_to_adjust_strategy(mock_market_dataset):
    """触发 TIGHTEN 时向 adjust_strategy 透传市场状态简报与命中池因子分位数。"""
    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    initial = ScreenerStrategy(
        strategy_name="半导体初筛策略",
        target_industry="半导体",
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=3.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    tightened = ScreenerStrategy(
        strategy_name="半导体加严策略",
        target_industry="半导体",
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=6.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    mock_planner.compile_strategy.return_value = initial
    mock_planner.adjust_strategy.return_value = tightened

    pipeline = AdaptiveScreenerPipeline(planner=mock_planner)
    res = pipeline.run("寻找半导体标的", custom_df=mock_market_dataset)

    assert [it.action for it in res.iterations] == ["INITIAL", "TIGHTEN"]
    call_kwargs = mock_planner.adjust_strategy.call_args.kwargs
    assert call_kwargs["action"] == "TIGHTEN"
    assert isinstance(call_kwargs["market_breadth"], dict)
    assert "decline_ratio" in call_kwargs["market_breadth"]
    assert isinstance(call_kwargs["factor_quantiles"], dict)
    assert "amount" in call_kwargs["factor_quantiles"]


def test_screener_pipeline_continues_loosen_on_broad_decline():
    """验证大盘普跌时不触发程序强制熔断或防守提示，仍按正常反馈循环放宽选股。"""
    decline_df = pd.DataFrame(
        [
            {"代码": f"6000{i:02d}", "名称": f"测试股{i}", "最新价": 10.0, "涨跌幅": -9.0 if i < 16 else 1.5, "成交额": 1e7, "行业": "科技"}
            for i in range(20)
        ]
    )
    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    mock_planner.compile_strategy.return_value = ScreenerStrategy(
        strategy_name="逆势策略",
        min_candidates=3,
        max_candidates=8,
        criteria=[ScreenerFactorCriteria(factor_name="pct_change_1d", operator=FactorOperator.GTE, value=3.0)],
    )
    mock_planner.adjust_strategy.return_value = ScreenerStrategy(
        strategy_name="逆势放宽策略",
        min_candidates=3,
        max_candidates=8,
        criteria=[ScreenerFactorCriteria(factor_name="pct_change_1d", operator=FactorOperator.GTE, value=1.0)],
    )

    pipeline = AdaptiveScreenerPipeline(planner=mock_planner)
    res = pipeline.run("挖掘超跌反弹标的", custom_df=decline_df)

    assert [it.action for it in res.iterations] == ["INITIAL", "LOOSEN"]
    assert len(res.candidates) == 4
    assert "恐慌" not in res.summary
    assert "防守" not in res.summary


def test_screener_pipeline_trend_filter_explicit_and_natural_language():
    """验证显式 trend_filter 参数与自然语言趋势诉求均能启用趋势复筛。"""
    offline_model = MagicMock()
    offline_model.with_structured_output.side_effect = RuntimeError("offline")
    planner = ScreenerPlannerAgent(model=offline_model)

    assert planner.compile_strategy("高成长白酒", trend_filter=True).trend_filter is True
    assert planner.compile_strategy("均线多头上升趋势", trend_filter=False).trend_filter is False
    assert planner._build_fallback_strategy("寻找上升趋势均线多头标的").trend_filter is True


def test_screener_pipeline_snapshot_unavailable_raises():
    """验证行情快照不可用异常透传至调用方。"""
    mock_engine = MagicMock()
    mock_engine.get_market_snapshot.side_effect = MarketSnapshotUnavailableError("数据源不可用")

    pipeline = AdaptiveScreenerPipeline(engine=mock_engine)
    with pytest.raises(MarketSnapshotUnavailableError):
        pipeline.run("寻找低估值蓝筹")


def test_screener_pipeline_incomplete_trend_coverage_diagnostics_and_no_loosening():
    """验证趋势复筛覆盖度缺口诊断且不触发自动放宽。"""
    market_df = pd.DataFrame(
        [
            {"代码": "600101", "名称": "下跌反弹股", "最新价": 15.0, "涨跌幅": 2.5, "成交额": 2e8, "行业": "电子"},
            {"代码": "600102", "名称": "历史缺失股", "最新价": 18.0, "涨跌幅": 3.0, "成交额": 1.5e8, "行业": "电子"},
            {"代码": "600103", "名称": "次新不足股", "最新价": 22.0, "涨跌幅": 1.5, "成交额": 1.2e8, "行业": "电子"},
        ]
    )

    def _mock_fetcher(code: str) -> pd.DataFrame:
        if code == "600101":
            series = [round(100.0 - i * 0.6, 2) for i in range(64)]
            series.append(round(series[-1] + 1.2, 2))
            dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-10-22", periods=len(series))]
            return pd.DataFrame({"date": dates, "close": series})
        if code == "600102":
            raise RuntimeError("日K数据网络超时")
        short_series = [20.0 + i * 0.1 for i in range(40)]
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-10-22", periods=len(short_series))]
        return pd.DataFrame({"date": dates, "close": short_series})

    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    mock_planner.compile_strategy.return_value = ScreenerStrategy(
        strategy_name="电子成长动量策略",
        target_industry="电子",
        trend_filter=True,
        min_candidates=2,
        max_candidates=5,
        criteria=[ScreenerFactorCriteria(factor_name="pct_change_1d", operator=FactorOperator.GTE, value=1.0)],
    )

    engine = QuantScreenerEngine(kline_fetcher=_mock_fetcher, trend_pool_limit=10)
    pipeline = AdaptiveScreenerPipeline(engine=engine, planner=mock_planner)

    res = pipeline.run("寻找电子行业上升通道标的", custom_df=market_df, trend_filter=True)

    assert len(res.candidates) == 0
    mock_planner.adjust_strategy.assert_not_called()
    assert len(res.iterations) == 1
    assert res.iterations[0].action == "INITIAL"
    assert "审核 3/3 只" in res.summary
    assert "剔除下跌趋势 1 只" in res.summary
    assert "数据不可用 2 只" in res.summary
    assert "未复筛 0 只" in res.summary
    assert "趋势复筛数据覆盖度不足" in res.summary


def test_original_query_forbids_pipeline_relaxation(monkeypatch, mock_market_dataset):
    """验证策略 allow_relaxation=False 时流水线触发 RETAIN 终止调整。"""
    strategy = ScreenerStrategy(
        strategy_name="严格涨幅筛选",
        target_industry="半导体",
        criteria=[ScreenerFactorCriteria(factor_name="pct_change_1d", value=100)],
        allow_relaxation=False,
    )
    monkeypatch.setattr(
        "fin_arbiter.research.screener.planner.generate_structured_output",
        lambda **kwargs: strategy,
    )
    planner = ScreenerPlannerAgent(model=MagicMock())
    planner.adjust_strategy = MagicMock()
    pipeline = AdaptiveScreenerPipeline(planner=planner)

    result = pipeline.run("半导体涨幅至少100%，禁止放宽条件", custom_df=mock_market_dataset)

    assert result.candidates == []
    assert result.strategy.allow_relaxation is False
    assert result.iterations[-1].action == "RETAIN"
    planner.adjust_strategy.assert_not_called()


def test_screener_pipeline_loosens_on_partial_pool_and_minor_unavailable():
    """验证局部复筛池与少量次新缺失数据时仍可正常触发 LOOSEN 补齐候选。"""
    market_df = pd.DataFrame(
        [
            {"代码": f"6004{i:02d}", "名称": f"科技标的{i}", "最新价": 20.0, "涨跌幅": 2.0, "成交额": float((20 - i) * 1e8), "行业": "电子"}
            for i in range(1, 11)
        ]
    )
    fetch_calls: list[str] = []

    def _mock_fetcher(code: str) -> pd.DataFrame:
        fetch_calls.append(code)
        if code == "600401":
            short = [20.0 + i * 0.1 for i in range(30)]
            dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-10-22", periods=len(short))]
            return pd.DataFrame({"date": dates, "close": short})
        if code == "600402":
            # 构造近20日涨幅超过 20% 的上升序列
            series = [50.0] * 45 + [round(50.0 * (1 + i * 0.015), 2) for i in range(1, 21)]
        else:
            # 构造近20日涨幅约 10% 的稳步上升序列
            series = [50.0] * 45 + [round(50.0 * (1 + i * 0.005), 2) for i in range(1, 21)]
        dates = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(end="2026-10-22", periods=len(series))]
        return pd.DataFrame({"date": dates, "close": series})

    strict_strategy = ScreenerStrategy(
        strategy_name="严苛二阶段策略",
        target_industry="电子",
        trend_filter=True,
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_20d",
                operator=FactorOperator.GTE,
                value=20.0,
                priority=FactorPriority.SECONDARY,
            )
        ],
    )
    loosened_strategy = ScreenerStrategy(
        strategy_name="放宽二阶段策略",
        target_industry="电子",
        trend_filter=True,
        min_candidates=3,
        max_candidates=5,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_20d",
                operator=FactorOperator.GTE,
                value=5.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    mock_planner.compile_strategy.return_value = strict_strategy
    mock_planner.adjust_strategy.return_value = loosened_strategy

    engine = QuantScreenerEngine(kline_fetcher=_mock_fetcher, trend_pool_limit=6)
    pipeline = AdaptiveScreenerPipeline(engine=engine, planner=mock_planner)

    res = pipeline.run("帮我选3个电子行业适合买入的标的", custom_df=market_df, trend_filter=True)

    assert [it.action for it in res.iterations] == ["INITIAL", "LOOSEN"]
    assert len(res.candidates) == 5
    assert [c.stock_code for c in res.candidates] == ["600402", "600403", "600404", "600405", "600406"]
    assert res.trend_diagnostics["unavailable_count"] == 1
    assert res.trend_diagnostics["unreviewed_count"] == 4
    assert all(fetch_calls.count(code) == 1 for code in ("600402", "600403", "600404", "600405", "600406"))
    mock_planner.adjust_strategy.assert_called_once()
    call_args = mock_planner.adjust_strategy.call_args
    assert call_args.args == (strict_strategy, 1)
    assert call_args.kwargs["action"] == "LOOSEN"
    assert isinstance(call_args.kwargs["market_breadth"], dict)
    assert isinstance(call_args.kwargs["factor_quantiles"], dict)


def test_composite_score_skips_tighten_and_caps_directly(mock_market_dataset):
    """composite_score 排序模式下命中超上限直接 CAP 截断，命中不足仍正常触发 LOOSEN。"""
    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    over_strategy = ScreenerStrategy(
        strategy_name="综合打分多头策略",
        target_industry="半导体",
        sort_by="composite_score",
        factor_weights={"momentum_20d": 0.5, "implied_roe": 0.5},
        min_candidates=2,
        max_candidates=4,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="amount",
                operator=FactorOperator.GTE,
                value=50000000.0,
                priority=FactorPriority.MANDATORY,
            )
        ],
    )
    mock_planner.compile_strategy.return_value = over_strategy
    pipeline = AdaptiveScreenerPipeline(planner=mock_planner)

    res = pipeline.run("筛选半导体综合强势标的", custom_df=mock_market_dataset)
    assert len(res.candidates) == 4
    assert [it.action for it in res.iterations] == ["INITIAL", "CAP"]
    mock_planner.adjust_strategy.assert_not_called()

    under_strategy = over_strategy.model_copy(
        update={
            "criteria": [
                ScreenerFactorCriteria(
                    factor_name="amount",
                    operator=FactorOperator.GTE,
                    value=1e12,
                    priority=FactorPriority.SECONDARY,
                )
            ]
        }
    )
    mock_planner.compile_strategy.return_value = under_strategy
    mock_planner.adjust_strategy.return_value = over_strategy
    res_loose = pipeline.run("筛选半导体综合强势标的", custom_df=mock_market_dataset)
    assert len(res_loose.candidates) == 4
    assert [it.action for it in res_loose.iterations] == ["INITIAL", "LOOSEN", "CAP"]
    assert mock_planner.adjust_strategy.call_args.kwargs["action"] == "LOOSEN"


def test_pipeline_reuses_external_breadth_and_caps_candidates(mock_market_dataset):
    """验证 run 复用外部 market_breadth、钳制 max_candidates_cap，且多周期摘要展示上涨占比。"""
    mock_planner = MagicMock(spec=ScreenerPlannerAgent)
    mock_planner.compile_strategy.return_value = ScreenerStrategy(
        strategy_name="外部广度测试",
        target_industry="半导体",
        sort_by="composite_score",
        factor_weights={"implied_roe": 1.0},
        min_candidates=3,
        max_candidates=8,
        criteria=[],
    )
    engine = QuantScreenerEngine()
    engine.evaluate_market_breadth = MagicMock(side_effect=AssertionError("不应重复计算广度"))
    pipeline = AdaptiveScreenerPipeline(engine=engine, planner=mock_planner)

    ext_breadth = {
        "total_count": 5000,
        "decline_ratio": 0.72,
        "adv_20d_ratio": 0.585,
        "adv_5d_ratio": 0.542,
    }
    res = pipeline.run(
        "筛选半导体标的",
        custom_df=mock_market_dataset,
        market_breadth=ext_breadth,
        max_candidates_cap=5,
    )
    assert res.strategy.max_candidates == 5
    assert len(res.candidates) == 5
    assert "20日上涨占比 58.5%" in res.summary
    assert "5日上涨占比 54.2%" in res.summary
    assert "下跌占比" not in res.summary
