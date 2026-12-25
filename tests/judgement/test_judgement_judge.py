"""综合评估人员智能体单元测试。"""

from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from fin_arbiter.core.schema import (
    AnalystReportsBundle,
    DebateMemo,
    FinalArbitrationDecision,
    FundamentalFact,
    FundamentalInterpretation,
    NewsFact,
    NewsInterpretation,
    RatingAction,
    SentimentFact,
    SentimentInterpretation,
    StockHoldingContext,
    TechnicalFact,
    TechnicalInterpretation,
)
from fin_arbiter.research.judgement.judge import JudgementJudge


@pytest.fixture
def mock_bundle():
    tech_fact = TechnicalFact(
        stock_code="600519",
        trade_date="2026-10-16",
        current_price=1680.0,
        pct_change_1d=1.5,
        pct_change_5d=3.0,
        pct_change_20d=5.0,
        ma5=1670.0,
        ma10=1660.0,
        ma20=1650.0,
        ma60=1620.0,
        bias_ma20=1.82,
        ma_trend="多头排列",
        turnover_rate=0.85,
        vol_ratio_5d=1.2,
        volume_price_pattern="放量上涨",
        rsi_14=58.5,
        macd_signal="金叉",
        bollinger_status="中轨与上轨间运行",
        recent_20d_low=1620.0,
        recent_20d_high=1710.0,
        atr_14_pct=2.1,
        summary="多头排列",
    )
    tech_rep = TechnicalInterpretation(
        stock_code="600519",
        trade_date="2026-10-16",
        trend_state="多头向上",
        volume_price_analysis="量价配合健康",
        bullish_signals=["均线多头", "MACD金叉"],
        bearish_signals=["接近前高1710元阻力"],
        key_supports=[1660.0, 1650.0],
        key_resistances=[1710.0, 1750.0],
        breakdown_level=1640.0,
        summary="短期走势稳健",
    )

    fund_fact = FundamentalFact(
        stock_code="600519",
        industry="白酒",
        report_period="2026Q3",
        market_cap_bn=21000.0,
        pe_ttm=25.0,
        roe_ttm=30.0,
        summary="白酒龙头",
    )
    fund_rep = FundamentalInterpretation(
        stock_code="600519",
        report_period="2026Q3",
        valuation_assessment="估值合理",
        profitability_analysis="ROE极高",
        growth_and_cash_flow="现金流充沛",
        solvency_and_debt="无刚性负债",
        fundamental_strengths=["品牌护城河极深"],
        fundamental_risks=["行业需求增速放缓"],
        summary="质地极优",
    )

    sent_fact = SentimentFact(
        stock_code="600519",
        trade_date="2026-10-16",
        main_net_inflow_1d=50000.0,
        summary="主力大幅净流入",
    )
    sent_rep = SentimentInterpretation(
        stock_code="600519",
        trade_date="2026-10-16",
        main_force_intent="主力建仓",
        retail_divergence="散户流出主力承接",
        market_heat_cycle="升温期",
        bullish_signals=["主力持续大单净买入"],
        bearish_signals=[],
        summary="资金面强劲",
    )

    news_fact = NewsFact(
        stock_code="600519",
        as_of_date="2026-10-16",
        headline_summaries=["渠道动销良好"],
        summary="消息面偏多",
    )
    news_rep = NewsInterpretation(
        stock_code="600519",
        as_of_date="2026-10-16",
        macro_policy_impact="消费支持政策出台",
        company_announcement_impact="经营平稳",
        catalysts_and_risks="提价预期与传统旺季催化",
        bullish_signals=["旺季动销良好"],
        bearish_signals=[],
        summary="消息面积极",
    )

    return AnalystReportsBundle(
        stock_code="600519",
        technical_fact=tech_fact,
        technical_report=tech_rep,
        fundamental_fact=fund_fact,
        fundamental_report=fund_rep,
        sentiment_fact=sent_fact,
        sentiment_report=sent_rep,
        news_fact=news_fact,
        news_report=news_rep,
    )


def _make_mock_judge_model(args: dict) -> MagicMock:
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[{"name": "FinalArbitrationDecision", "args": args, "id": "call_judge", "type": "tool_call"}],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured
    return mock_model


def test_judge_bull_dominant_buy(mock_bundle):
    memo = DebateMemo(
        stock_code="600519",
        bullish_arguments=["基本面与资金面共振"],
        bearish_arguments=["估值略有溢价"],
        consensus_strengths=["质地优良"],
        consensus_risk_factors=["短期涨幅较大"],
        key_disagreements=["短期涨幅是否充分计价"],
        dominant_side="BULL_DOMINANT",
        debate_verdict="多方全面占优，具备做多胜率与赔率",
    )

    mock_model = _make_mock_judge_model(
        {
            "stock_code": "999999",
            "current_price": 1.0,
            "rating": "BUY",
            "holding_horizon": "MEDIUM_TERM",
            "confidence_score": 85,
            "entry_price_low": 1660.0,
            "entry_price_high": 1675.0,
            "target_profit_price": 1750.0,
            "exit_price_low": None,
            "exit_price_high": None,
            "stop_loss_price": 1635.0,
            "recommended_position_pct": 20.0,
            "position_sizing_rationale": "标的基本面质地极高，均线多头回踩依托，给予20%建仓配置仓位",
            "executive_summary": "综合评估维持 BUY 评级，依托1660-1675元逢低建仓，止损设在1635元。",
        }
    )

    judge = JudgementJudge(model=mock_model)
    decision = judge.judge(
        stock_code="600519",
        bundle=mock_bundle,
        debate_memo=memo,
    )

    assert isinstance(decision, FinalArbitrationDecision)
    assert decision.stock_code == "600519"
    assert decision.current_price == 1680.0
    assert decision.rating == RatingAction.BUY
    assert decision.recommended_position_pct == 20.0
    assert decision.entry_price_low == 1660.0
    assert decision.entry_price_high == 1675.0
    assert decision.stop_loss_price == 1635.0
    assert decision.target_profit_price == 1750.0
    assert decision.risk_reward_ratio == 2.54


def test_judge_bear_dominant_watch(mock_bundle):
    memo = DebateMemo(
        stock_code="600519",
        bullish_arguments=["品牌价值"],
        bearish_arguments=["动能衰竭与资金撤离"],
        consensus_strengths=[],
        consensus_risk_factors=["增速下移"],
        key_disagreements=["下行风险敞口"],
        dominant_side="BEAR_DOMINANT",
        debate_verdict="空方质询占据主导，赔率恶化",
    )

    mock_model = _make_mock_judge_model(
        {
            "stock_code": "600519",
            "current_price": 1680.0,
            "rating": "WATCH",
            "holding_horizon": "SHORT_TERM",
            "confidence_score": 75,
            "entry_price_low": None,
            "entry_price_high": None,
            "target_profit_price": None,
            "exit_price_low": None,
            "exit_price_high": None,
            "stop_loss_price": 1640.0,
            "recommended_position_pct": 0.0,
            "position_sizing_rationale": "空方占优且赔率受限，空仓保持观望，不配置任何仓位",
            "executive_summary": "判定空方占优，维持 WATCH 评级，等待企稳信号。",
            "review_conditions": ["放量站稳1700元且主力净流出收窄"],
        }
    )

    judge = JudgementJudge(model=mock_model)
    decision = judge.judge(
        stock_code="600519",
        bundle=mock_bundle,
        debate_memo=memo,
    )

    assert isinstance(decision, FinalArbitrationDecision)
    assert decision.rating == RatingAction.WATCH
    assert decision.recommended_position_pct == 0.0
    assert decision.entry_price_low is None
    assert len(decision.review_conditions) == 1


def test_judge_high_risk_avoid(mock_bundle):
    memo = DebateMemo(
        stock_code="600519",
        bullish_arguments=["表面业绩"],
        bearish_arguments=["涉嫌重大财务造假"],
        consensus_strengths=[],
        consensus_risk_factors=[],
        key_disagreements=["财务真实性"],
        dominant_side="BEAR_DOMINANT",
        debate_verdict="触发严重违规风控",
    )

    mock_model = _make_mock_judge_model(
        {
            "stock_code": "600519",
            "current_price": 1680.0,
            "rating": "HIGH_RISK_AVOID",
            "holding_horizon": "SHORT_TERM",
            "confidence_score": 99,
            "entry_price_low": None,
            "entry_price_high": None,
            "target_profit_price": None,
            "exit_price_low": None,
            "exit_price_high": None,
            "stop_loss_price": None,
            "recommended_position_pct": 0.0,
            "position_sizing_rationale": "存在重大合规风险，坚决规避",
            "executive_summary": "触发重大合规与退市风险，评级 HIGH_RISK_AVOID。",
            "review_conditions": ["监管调查澄清并出具无保留审计意见"],
        }
    )

    decision = JudgementJudge(model=mock_model).judge(
        stock_code="600519",
        bundle=mock_bundle,
        debate_memo=memo,
    )

    assert decision.rating == RatingAction.HIGH_RISK_AVOID
    assert decision.recommended_position_pct == 0.0
    assert decision.entry_price_low is None


def test_judge_holding_reduce(mock_bundle):
    memo = DebateMemo(
        stock_code="600519",
        bullish_arguments=["龙头地位"],
        bearish_arguments=["主跌浪形态确认"],
        consensus_strengths=[],
        consensus_risk_factors=[],
        key_disagreements=["破位下坠"],
        dominant_side="BEAR_DOMINANT",
        debate_verdict="破位已成事实，空方主导",
    )

    holding_ctx = StockHoldingContext(
        stock_code="600519",
        is_holding=True,
        cost_price=1750.0,
        holding_shares=1000,
        unrealized_pnl_pct=-4.0,
    )

    mock_model = _make_mock_judge_model(
        {
            "stock_code": "600519",
            "current_price": 1680.0,
            "rating": "REDUCE",
            "holding_horizon": "SHORT_TERM",
            "confidence_score": 80,
            "entry_price_low": None,
            "entry_price_high": None,
            "target_profit_price": None,
            "exit_price_low": 1680.0,
            "exit_price_high": 1700.0,
            "stop_loss_price": 1640.0,
            "recommended_position_pct": 0.0,
            "position_sizing_rationale": "存量持仓已破位，逢反抽1680-1700元坚决减持止损",
            "executive_summary": "裁定 REDUCE 评级，现有持仓逢反抽减持止损。",
        }
    )

    judge = JudgementJudge(model=mock_model)
    decision = judge.judge(
        stock_code="600519",
        bundle=mock_bundle,
        debate_memo=memo,
        holding_context=holding_ctx,
    )

    assert decision.rating == RatingAction.REDUCE
    assert decision.exit_price_low == 1680.0
    assert decision.exit_price_high == 1700.0


def test_decision_buy_price_order_guard():
    with pytest.raises(ValueError, match="止损价 < 建仓下沿 <= 建仓上沿 < 目标价"):
        FinalArbitrationDecision(
            stock_code="600519",
            current_price=1680.0,
            rating=RatingAction.BUY,
            entry_price_low=1660.0,
            entry_price_high=1675.0,
            target_profit_price=1750.0,
            stop_loss_price=1670.0,
            recommended_position_pct=15.0,
            executive_summary="价格区间倒挂校验",
        )


def test_decision_entry_tranches_weighted_risk_reward():
    decision = FinalArbitrationDecision(
        stock_code="600519",
        current_price=100.0,
        rating=RatingAction.BUY,
        entry_price_low=96.0,
        entry_price_high=100.0,
        entry_tranches=[
            {"price": 100.0, "weight": 1.0},
            {"price": 96.0, "weight": 3.0},
        ],
        target_profit_price=117.0,
        stop_loss_price=92.0,
        recommended_position_pct=20.0,
        executive_summary="分批建仓测试",
    )
    assert decision.entry_reference_basis == "分批比例加权均价"
    assert decision.entry_reference_price == 97.0
    assert decision.risk_reward_ratio == 4.0


def test_decision_reduce_requires_exit_band():
    with pytest.raises(ValueError, match="减仓评估结果必须提供完整的减仓价格区间"):
        FinalArbitrationDecision(
            stock_code="600519",
            current_price=1680.0,
            rating=RatingAction.REDUCE,
            recommended_position_pct=10.0,
            exit_price_low=1680.0,
            exit_price_high=None,
            executive_summary="缺失减仓上沿应校验失败",
        )


def test_judge_holding_hold_anchors_position_pct(mock_bundle):
    memo = DebateMemo(
        stock_code="600519",
        bullish_arguments=["趋势结构完好"],
        bearish_arguments=["短期缩量乖离"],
        dominant_side="BALANCED",
        debate_verdict="持仓均衡等待确认",
    )

    mock_model_known = _make_mock_judge_model(
        {
            "stock_code": "600519",
            "current_price": 1680.0,
            "rating": "HOLD",
            "holding_horizon": "MEDIUM_TERM",
            "confidence_score": 70,
            "stop_loss_price": 1640.0,
            "target_profit_price": 1750.0,
            "recommended_position_pct": 0.0,
            "executive_summary": "维持现有持仓，防守 1640 元。",
        }
    )
    ctx_known = StockHoldingContext(
        stock_code="600519",
        is_holding=True,
        cost_price=1600.0,
        holding_shares=200,
        current_position_pct=35.0,
    )
    dec_known = JudgementJudge(model=mock_model_known).judge(
        stock_code="600519",
        bundle=mock_bundle,
        debate_memo=memo,
        holding_context=ctx_known,
    )
    assert dec_known.rating == RatingAction.HOLD
    assert dec_known.recommended_position_pct == 35.0
    assert dec_known.stop_loss_price == 1640.0
    assert dec_known.target_profit_price == 1750.0

    mock_model_unknown = _make_mock_judge_model(
        {
            "stock_code": "600519",
            "current_price": 1680.0,
            "rating": "HOLD",
            "holding_horizon": "MEDIUM_TERM",
            "confidence_score": 70,
            "stop_loss_price": 1640.0,
            "target_profit_price": 1750.0,
            "recommended_position_pct": 0.0,
            "executive_summary": "仅知持股数量，维持现有 100 股。",
        }
    )
    ctx_unknown = StockHoldingContext(
        stock_code="600519",
        is_holding=True,
        cost_price=1600.0,
        holding_shares=100,
    )
    dec_unknown = JudgementJudge(model=mock_model_unknown).judge(
        stock_code="600519",
        bundle=mock_bundle,
        debate_memo=memo,
        holding_context=ctx_unknown,
    )
    assert dec_unknown.rating == RatingAction.HOLD
    assert dec_unknown.recommended_position_pct is None
    assert dec_unknown.stop_loss_price == 1640.0
    assert dec_unknown.target_profit_price == 1750.0


def test_judge_pullback_limit_buy_and_target_beyond_20d_high(mock_bundle):
    """验证健康趋势下的回踩限价 BUY 与突破近 20 日高点的中线目标价规划。"""
    memo = DebateMemo(
        stock_code="600519",
        bullish_arguments=["盈利质量优异且均线多头完好"],
        bearish_arguments=["现价乖离偏高且接近历史估值分位上沿"],
        consensus_strengths=["护城河稳固"],
        consensus_risk_factors=["短线追高盈亏比偏紧"],
        key_disagreements=["买点节奏选择"],
        dominant_side="BALANCED",
        debate_verdict="基本面与趋势健康，等待回踩支撑介入。",
    )

    mock_model = _make_mock_judge_model(
        {
            "stock_code": "600519",
            "current_price": 1680.0,
            "rating": "BUY",
            "holding_horizon": "MEDIUM_TERM",
            "confidence_score": 78,
            "entry_price_low": 1640.0,
            "entry_price_high": 1660.0,
            "target_profit_price": 1780.0,
            "exit_price_low": None,
            "exit_price_high": None,
            "stop_loss_price": 1610.0,
            "recommended_position_pct": 10.0,
            "position_sizing_rationale": "轻仓挂限价等待回踩至支撑区 1640-1660 元介入",
            "executive_summary": "基本面与趋势健康，裁定 BUY 并挂限价回踩建仓，目标看向突破扩展位 1780 元。",
        }
    )

    decision = JudgementJudge(model=mock_model).judge(
        stock_code="600519",
        bundle=mock_bundle,
        debate_memo=memo,
    )

    assert decision.rating == RatingAction.BUY
    assert decision.entry_price_high < decision.current_price
    assert decision.target_profit_price > mock_bundle.technical_fact.recent_20d_high
    assert decision.entry_reference_price == 1650.0
    assert decision.risk_reward_ratio == 3.25

    invoked_messages = mock_model.with_structured_output.return_value.invoke.call_args.args[0]
    sys_prompt = invoked_messages[0].content
    user_prompt = invoked_messages[1].content
    assert "建仓区间由标的当前位置与风险收益比独立决定" in sys_prompt
    assert "回踩限价" not in sys_prompt
    assert "回踩限价" not in user_prompt


def test_decision_buy_plan_derives_bounds_and_reports_missing_fields():
    """验证 BUY 计划支持从分批建仓或单价限价自动补全区间，并在缺项时指明缺失字段名。"""
    from_tranches = FinalArbitrationDecision(
        stock_code="300308",
        current_price=525.45,
        rating=RatingAction.BUY,
        entry_tranches=[
            {"price": 510.0, "weight": 1.0},
            {"price": 490.0, "weight": 3.0},
        ],
        stop_loss_price=470.0,
        target_profit_price=585.0,
        recommended_position_pct=10.0,
        executive_summary="分批回踩建仓",
    )
    assert from_tranches.entry_price_low == 490.0
    assert from_tranches.entry_price_high == 510.0
    assert from_tranches.entry_reference_price == 495.0
    assert from_tranches.risk_reward_ratio == 3.6

    single_limit = FinalArbitrationDecision(
        stock_code="300308",
        current_price=525.45,
        rating=RatingAction.BUY,
        entry_price_high=505.0,
        stop_loss_price=480.0,
        target_profit_price=580.0,
        recommended_position_pct=10.0,
        executive_summary="单一限价回踩买入",
    )
    assert single_limit.entry_price_low == 505.0
    assert single_limit.entry_price_high == 505.0
    assert single_limit.risk_reward_ratio == 3.0

    with pytest.raises(ValueError, match="缺失字段: stop_loss_price, target_profit_price"):
        FinalArbitrationDecision(
            stock_code="300308",
            current_price=525.45,
            rating=RatingAction.BUY,
            entry_price_low=500.0,
            entry_price_high=515.0,
            recommended_position_pct=10.0,
            executive_summary="缺少止损与目标价",
        )

    with pytest.raises(ValueError, match="缺失字段: entry_price_low, entry_price_high"):
        FinalArbitrationDecision(
            stock_code="300308",
            current_price=525.45,
            rating=RatingAction.BUY,
            stop_loss_price=480.0,
            target_profit_price=580.0,
            recommended_position_pct=10.0,
            executive_summary="缺少建仓区间",
        )


def test_decision_json_schema_groups_core_prices_before_tranches_and_exits():
    """验证核心买卖止损止盈价格在工具 Schema 中连续紧邻且位于分批与减仓字段之前。"""
    props = FinalArbitrationDecision.model_json_schema()["properties"]
    keys = list(props.keys())

    low_idx = keys.index("entry_price_low")
    high_idx = keys.index("entry_price_high")
    stop_idx = keys.index("stop_loss_price")
    target_idx = keys.index("target_profit_price")
    tranches_idx = keys.index("entry_tranches")
    exit_idx = keys.index("exit_price_low")

    assert [low_idx, high_idx, stop_idx, target_idx] == [
        low_idx,
        low_idx + 1,
        low_idx + 2,
        low_idx + 3,
    ]
    assert target_idx < tranches_idx < exit_idx
    assert "risk_reward_ratio" not in props
    assert "entry_reference_price" not in props


def test_judge_prompt_avoids_leading_words():
    from fin_arbiter.research.judgement.judge import JUDGEMENT_JUDGE_SYSTEM

    forbidden = ("避免", "防止", "建议", "警惕", "勿")
    hits = [w for w in forbidden if w in JUDGEMENT_JUDGE_SYSTEM]
    assert not hits, f"JUDGEMENT_JUDGE_SYSTEM contains leading words: {hits}"


def test_judge_formats_dual_dimensions_and_market_regime(mock_bundle):
    memo = DebateMemo(
        stock_code="600519",
        bullish_arguments=["基本面扎实"],
        bearish_arguments=["短期乖离偏高"],
        dominant_side="BULL_DOMINANT",
        thesis_status="INTACT",
        timing_pressure="HIGH",
        debate_verdict="底层逻辑完好，仅位置偏高。",
    )
    mock_model = _make_mock_judge_model(
        {
            "stock_code": "600519",
            "current_price": 1680.0,
            "rating": "BUY",
            "holding_horizon": "MEDIUM_TERM",
            "confidence_score": 78,
            "entry_price_low": 1640.0,
            "entry_price_high": 1665.0,
            "target_profit_price": 1760.0,
            "stop_loss_price": 1600.0,
            "recommended_position_pct": 18.0,
            "executive_summary": "逻辑完好、位置偏高，限价回踩介入。",
        }
    )
    regime = {
        "total_count": 5200,
        "decline_ratio": 0.73,
        "adv_20d_ratio": 0.59,
        "index_trends": {"sh000300": {"name": "沪深300", "pct_20d": 6.21, "above_ma20": True}},
    }
    judge = JudgementJudge(model=mock_model)
    judge.judge(stock_code="600519", bundle=mock_bundle, debate_memo=memo, market_regime=regime)
    messages = mock_model.with_structured_output.return_value.invoke.call_args.args[0]
    user_text = messages[1].content
    assert "底层逻辑状态(thesis_status): INTACT" in user_text
    assert "位置与节奏压力(timing_pressure): HIGH" in user_text
    assert "宽基趋势" in user_text
    assert "当日下跌占比" not in user_text

