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

    assert "不设默认硬上下限" in compile_sys and "正值下限" in compile_sys
    assert "pe_ttm" in compile_sys and "bias_ma20" in compile_sys and "rsi_14" in compile_sys
    assert "factor_weights" in compile_sys and "3–5" in compile_sys and "流动性下限" in compile_sys
    assert "industry_neutral" in compile_sys and "momentum_20d_ex_5d" in compile_sys
    assert "根据策略风格" in compile_user and "MANDATORY" in compile_user
    assert "收紧门槛" in adjust_sys and "SECONDARY" in adjust_sys
    for prompt_text in (compile_sys, adjust_sys):
        for word in ("避免", "防止", "建议", "警惕", "勿"):
            assert word not in prompt_text
    for field_info in ScreenerStrategy.model_fields.values():
        assert "防止" not in (field_info.description or "")


def test_format_market_breadth_prompt_includes_adv_5d_ratio():
    rendered = ScreenerPlannerAgent._format_market_breadth_prompt(
        {
            "total_count": 5000,
            "decline_ratio": 0.73,
            "median_pct_1d": -1.5,
            "median_pct_5d": 1.2,
            "adv_5d_ratio": 0.625,
            "median_pct_20d": 2.1,
            "adv_20d_ratio": 0.58,
            "index_trends": {
                "sh000300": {"name": "沪深300", "pct_20d": 6.21, "pct_5d": 0.44, "above_ma20": True}
            },
            "market_sentiment_stats": {"limit_up_count": 78, "break_rate": 0.2},
            "top_concepts_1d": [{"board_name": "CPO概念", "change_rate": 2.35, "main_net_bn": 5.88}],
        }
    )
    assert rendered.index("宽基趋势") < rendered.index("多周期广度与活跃度")
    assert "当日下跌占比" not in rendered
    assert "当日中位涨跌" not in rendered
    assert "短线情绪指标" not in rendered
    assert "当日概念资金前3" not in rendered
    assert "5日上涨占比 62.5%" in rendered
    assert "20日上涨占比 58.0%" in rendered

    single_day = ScreenerPlannerAgent._format_market_breadth_prompt(
        {"total_count": 5000, "decline_ratio": 0.73}
    )
    assert "下跌股票占比 73.0%" in single_day


def test_adjust_strategy_locks_core_fields_and_dedupes_criteria(monkeypatch):
    strategy = ScreenerStrategy(
        strategy_name="原策略",
        target_industry="电子",
        exclude_st=True,
        trend_filter=True,
        allow_relaxation=False,
        sort_by="composite_score",
        factor_weights={"implied_roe": 0.4, "momentum_20d": 0.6},
        industry_neutral=True,
        min_candidates=3,
        max_candidates=5,
    )
    monkeypatch.setattr(
        "fin_arbiter.research.screener.planner.generate_structured_output",
        lambda **kwargs: ScreenerStrategy(
            strategy_name="调参策略",
            target_industry="银行",
            exclude_st=False,
            trend_filter=False,
            allow_relaxation=True,
            sort_by="amount",
            factor_weights={"value": 1.0},
            industry_neutral=False,
            min_candidates=1,
            max_candidates=10,
            criteria=[
                ScreenerFactorCriteria(factor_name="pe_ttm", operator=FactorOperator.GT, value=0),
                ScreenerFactorCriteria(factor_name="amount", operator=FactorOperator.GTE, value=1e8),
                ScreenerFactorCriteria(factor_name="pe_ttm", operator=FactorOperator.GT, value=5),
            ],
        ),
    )
    planner = ScreenerPlannerAgent(model=MagicMock())
    adjusted = planner.adjust_strategy(strategy, 20, action="TIGHTEN")

    assert adjusted.target_industry == "电子"
    assert adjusted.exclude_st is True
    assert adjusted.trend_filter is True
    assert adjusted.allow_relaxation is False
    assert adjusted.sort_by == "composite_score"
    assert adjusted.factor_weights == {"implied_roe": 0.4, "momentum_20d": 0.6}
    assert adjusted.industry_neutral is True
    assert adjusted.min_candidates == 3
    assert adjusted.max_candidates == 5
    assert [(c.factor_name, c.operator, c.value) for c in adjusted.criteria] == [
        ("amount", FactorOperator.GTE, 1e8),
        ("pe_ttm", FactorOperator.GT, 5),
    ]


def test_adjust_strategy_includes_breadth_and_factor_quantiles(monkeypatch):
    captured: dict = {}

    def _fake_generate(**kwargs):
        captured.update(kwargs)
        return ScreenerStrategy(strategy_name="加严策略")

    monkeypatch.setattr(
        "fin_arbiter.research.screener.planner.generate_structured_output",
        _fake_generate,
    )
    planner = ScreenerPlannerAgent(model=MagicMock())
    planner.adjust_strategy(
        ScreenerStrategy(strategy_name="初筛策略"),
        18,
        action="TIGHTEN",
        market_breadth={"total_count": 5000, "decline_ratio": 0.25, "adv_5d_ratio": 0.72},
        factor_quantiles={"pe_ttm": {"p20": 10.0, "p50": 22.5, "p80": 38.0}},
    )
    user_prompt = captured["user_prompt"]
    assert "5日上涨占比 72.0%" in user_prompt
    assert "pe_ttm(P50=22.5, P80=38.0)" in user_prompt


def test_format_market_breadth_prompt_includes_sentiment_and_capital():
    rendered = ScreenerPlannerAgent._format_market_breadth_prompt(
        {
            "total_count": 5000,
            "decline_ratio": 0.4,
            "market_sentiment_stats": {
                "limit_up_count": 53,
                "limit_down_count": 2,
                "max_boards": 5,
                "break_rate": 0.25,
                "promo_rate_2": 0.12,
                "prev_zt_perf": 1.85,
            },
            "northbound_amount_bn": 2593.2,
            "exchange_margin": {"balance_bn": 19000.0, "delta_5d_bn": 120.0},
            "top_concepts_1d": [
                {"board_name": "CPO概念", "change_rate": 2.35, "main_net_bn": 5.88},
            ],
        }
    )
    assert "涨停 53 / 跌停 2" in rendered
    assert "炸板率 25.0%" in rendered
    assert "大盘主力" not in rendered
    assert "北向成交 2593.2亿元" in rendered
    assert "两融余额 19000亿元(5日+120亿元)" in rendered
    assert "当日概念资金前3: CPO概念(+2.35%, 主力+5.88亿)" in rendered


def test_format_market_breadth_prompt_includes_regime_composite():
    rendered = ScreenerPlannerAgent._format_market_breadth_prompt(
        {
            "total_count": 5000,
            "regime_composite": {
                "score": 0.72,
                "regime_label": "BULLISH",
                "trend_score": 1.0,
                "breadth_score": 0.16,
                "liquidity_score": 1.0,
                "trend_anchor": "sh000985",
            },
            "index_trends": {
                "sh000985": {"name": "中证全指", "pct_20d": 1.14, "above_ma20": True, "above_ma60": True},
            },
            "adv_5d_ratio": 0.79,
        }
    )
    assert "三支柱状态扩散指数: 综合 +0.72 (BULLISH) | 趋势(sh000985) +1.00 | 广度 +0.16 | 资金 +1.00" in rendered
    assert "中证全指(sh000985)" in rendered
