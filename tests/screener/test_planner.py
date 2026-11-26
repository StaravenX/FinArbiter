"""策略规划智能体 PlannerAgent 与阈值校验单元测试。"""

from unittest.mock import MagicMock

import pytest

from fin_arbiter.research.screener.planner import ScreenerPlannerAgent
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    FactorPriority,
    ScreenerFactorCriteria,
    ScreenerStrategy,
)


def test_factor_criteria_threshold_validation():
    """验证多因子阈值规则的区间顺序、有限数值及字符串特例校验。"""
    assert (
        ScreenerFactorCriteria(
            factor_name="industry",
            operator=FactorOperator.EQ,
            value="半导体",
        ).value
        == "半导体"
    )
    assert (
        ScreenerFactorCriteria(
            factor_name="pe_ttm",
            operator=FactorOperator.BETWEEN,
            value=[10.0, 30.0],
        ).value
        == [10.0, 30.0]
    )

    with pytest.raises(ValueError, match="between 区间下限"):
        ScreenerFactorCriteria(
            factor_name="pe_ttm",
            operator=FactorOperator.BETWEEN,
            value=[30.0, 10.0],
        )

    with pytest.raises(ValueError, match="有限数值"):
        ScreenerFactorCriteria(
            factor_name="pe_ttm",
            operator=FactorOperator.GTE,
            value=float("nan"),
        )

    with pytest.raises(ValueError, match="between 需要两个数值"):
        ScreenerFactorCriteria(
            factor_name="pe_ttm",
            operator=FactorOperator.GTE,
            value=[1.0, 2.0],
        )


def test_adjustment_preserves_relaxation_and_trend_policy(monkeypatch):
    """验证调参后强制保留原有的 allow_relaxation 与 trend_filter 策略边界。"""
    strategy = ScreenerStrategy(
        strategy_name="严格条件",
        trend_filter=True,
        allow_relaxation=False,
    )
    monkeypatch.setattr(
        "fin_arbiter.research.screener.planner.generate_structured_output",
        lambda **kwargs: ScreenerStrategy(
            strategy_name="加严条件",
            trend_filter=False,
            allow_relaxation=True,
        ),
    )
    planner = ScreenerPlannerAgent(model=MagicMock())

    adjusted = planner.adjust_strategy(strategy, 20, action="TIGHTEN")

    assert adjusted.allow_relaxation is False
    assert adjusted.trend_filter is True


def test_compile_strategy_mock_and_explicit_allow_relaxation(monkeypatch):
    """验证 compile_strategy 尊重模型语义编译结果，并支持显式 allow_relaxation 参数覆盖。"""
    expected = ScreenerStrategy(
        strategy_name="半导体放量突破策略",
        target_industry="半导体",
        market_sentiment="BULLISH",
        macro_reasoning="科技成长赛道处于反弹主升浪",
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=3.0,
                priority=FactorPriority.MANDATORY,
                description="当日涨幅大于等于3%",
            ),
            ScreenerFactorCriteria(
                factor_name="amount",
                operator=FactorOperator.GTE,
                value=100000000.0,
                priority=FactorPriority.MANDATORY,
                description="成交额超1亿元",
            ),
        ],
        exclude_st=True,
        min_candidates=3,
        max_candidates=8,
        allow_relaxation=True,
    )
    monkeypatch.setattr(
        "fin_arbiter.research.screener.planner.generate_structured_output",
        lambda **kwargs: expected.model_copy(deep=True),
    )

    planner = ScreenerPlannerAgent(model=MagicMock())
    strategy = planner.compile_strategy("半导体行业放量突破标的")
    assert strategy.strategy_name == "半导体放量突破策略"
    assert strategy.target_industry == "半导体"
    assert len(strategy.criteria) == 2

    explicit_forbid = planner.compile_strategy("半导体行业", allow_relaxation=False)
    assert explicit_forbid.allow_relaxation is False

    # 自然语言完全由模型语义解析，不因包含“不严格约束/严禁放宽”等词被关键词硬覆盖
    semantic_only = planner.compile_strategy("如果不严格约束选不出就适当放宽")
    assert semantic_only.allow_relaxation is True


def test_fallback_strategy_on_error():
    """验证 LLM 调用失败时触发确定性规则策略生成。"""
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = RuntimeError("API down")
    mock_model.with_structured_output.return_value = structured

    planner = ScreenerPlannerAgent(model=mock_model)
    strategy = planner.compile_strategy("白酒板块绩优股", allow_relaxation=False)

    assert strategy.target_industry == "白酒"
    assert strategy.exclude_st is False
    assert strategy.trend_filter is False
    assert strategy.allow_relaxation is False
    assert len(strategy.criteria) >= 2


def test_rule_based_adjustment():
    """验证规则级加严与放宽微调逻辑。"""
    planner = ScreenerPlannerAgent(model=MagicMock())
    initial_strategy = ScreenerStrategy(
        strategy_name="测试策略",
        criteria=[
            ScreenerFactorCriteria(
                factor_name="amount",
                operator=FactorOperator.GTE,
                value=10000000.0,
                priority=FactorPriority.MANDATORY,
            ),
            ScreenerFactorCriteria(
                factor_name="turnover_rate",
                operator=FactorOperator.GTE,
                value=5.0,
                priority=FactorPriority.SECONDARY,
            ),
        ],
    )

    tightened = planner._apply_rule_based_adjustment(initial_strategy, action="TIGHTEN")
    amount_crit = next(c for c in tightened.criteria if c.factor_name == "amount")
    assert amount_crit.value == 15000000.0

    loosened = planner._apply_rule_based_adjustment(initial_strategy, action="LOOSEN")
    assert len(loosened.criteria) == 1
    assert loosened.criteria[0].factor_name == "amount"


def test_planner_prompts_align_valuation_sorting_and_anti_chase(monkeypatch):
    """验证策略编译与调参提示词包含正值估值区间、风格匹配排序与防追高引导。"""
    captured_calls: list[dict] = []

    def _fake_generate(**kwargs):
        captured_calls.append(kwargs)
        return ScreenerStrategy(
            strategy_name="低估值回踩优选",
            criteria=[
                ScreenerFactorCriteria(
                    factor_name="pe_ttm",
                    operator=FactorOperator.BETWEEN,
                    value=[1.0, 20.0],
                    priority=FactorPriority.MANDATORY,
                )
            ],
            sort_by="pe_ttm",
            sort_ascending=True,
            trend_filter=True,
        )

    monkeypatch.setattr(
        "fin_arbiter.research.screener.planner.generate_structured_output",
        _fake_generate,
    )

    planner = ScreenerPlannerAgent(model=MagicMock())
    strategy = planner.compile_strategy("筛选低估值稳健可买入的蓝筹股")
    planner.adjust_strategy(strategy, current_candidate_count=25, action="TIGHTEN")

    assert len(captured_calls) == 2
    compile_sys = captured_calls[0]["system_prompt"]
    compile_user = captured_calls[0]["user_prompt"]
    adjust_sys = captured_calls[1]["system_prompt"]

    assert "正值下限" in compile_sys and "between" in compile_sys
    assert "pe_ttm" in compile_sys and "bias_ma20" in compile_sys and "rsi_14" in compile_sys
    assert "根据策略风格" in compile_user and "正值 between 区间" in compile_user
    assert "买点质量" in adjust_sys and "超大盘权重股" in adjust_sys
