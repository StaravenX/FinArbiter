"""调度智能体测试公共夹具。"""

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel

from fin_arbiter.core.schema import (
    AnalystReportsBundle,
    ArbitrationResult,
    DebateMemo,
    DebateRound,
    FinalArbitrationDecision,
    FullDebateRecord,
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


class BindableFakeChatModel(GenericFakeChatModel):
    """支持 bind_tools 的测试用 FakeChatModel。"""

    def bind_tools(self, tools, **kwargs):
        return self


@pytest.fixture
def mock_analyst_bundle() -> AnalystReportsBundle:
    """构造完整的四维分析师聚合底稿样本。"""
    return AnalystReportsBundle(
        stock_code="600519",
        technical_fact=TechnicalFact(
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
        ),
        technical_report=TechnicalInterpretation(
            stock_code="600519",
            trade_date="2026-10-16",
            trend_state="多头向上",
            volume_price_analysis="量价配合",
            bullish_signals=["均线多头"],
            bearish_signals=[],
            key_supports=[1660.0],
            key_resistances=[1710.0],
            breakdown_level=1640.0,
            summary="稳健",
        ),
        fundamental_fact=FundamentalFact(
            stock_code="600519",
            report_period="2026Q3",
            pe_ttm=22.5,
            pe_ttm_source="eastmoney",
            pe_ttm_date="2026-10-16",
            summary="龙头",
        ),
        fundamental_report=FundamentalInterpretation(
            stock_code="600519",
            report_period="2026Q3",
            valuation_assessment="合理",
            profitability_analysis="高ROE",
            growth_and_cash_flow="现金流充沛",
            solvency_and_debt="稳健",
            fundamental_strengths=["品牌"],
            fundamental_risks=[],
            summary="质地优",
        ),
        sentiment_fact=SentimentFact(
            stock_code="600519",
            trade_date="2026-10-16",
            summary="净流入",
        ),
        sentiment_report=SentimentInterpretation(
            stock_code="600519",
            trade_date="2026-10-16",
            main_force_intent="流入",
            retail_divergence="背离",
            market_heat_cycle="升温",
            bullish_signals=["净买入"],
            bearish_signals=[],
            summary="资金强",
        ),
        news_fact=NewsFact(
            stock_code="600519",
            as_of_date="2026-10-16",
            summary="偏多",
        ),
        news_report=NewsInterpretation(
            stock_code="600519",
            as_of_date="2026-10-16",
            macro_policy_impact="支持消费",
            company_announcement_impact="平稳",
            catalysts_and_risks="旺季",
            bullish_signals=["旺季催化"],
            bearish_signals=[],
            summary="积极",
        ),
    )


@pytest.fixture
def mock_arbitration_result(mock_analyst_bundle: AnalystReportsBundle) -> ArbitrationResult:
    """构造综合评估报告样本。"""
    debate_record = FullDebateRecord(
        stock_code="600519",
        rounds=[
            DebateRound(
                round_num=1,
                bull_statement="多头成立",
                bear_statement="估值偏高",
            )
        ],
        memo=DebateMemo(
            stock_code="600519",
            bullish_arguments=["基本面与资金面共振"],
            bearish_arguments=["估值略有溢价"],
            consensus_strengths=["质地优良"],
            consensus_risk_factors=["短期涨幅较大"],
            key_disagreements=["估值是否充分计价"],
            dominant_side="BULL_DOMINANT",
            debate_verdict="多方占优",
        ),
    )
    decision = FinalArbitrationDecision(
        stock_code="600519",
        current_price=1680.0,
        rating=RatingAction.BUY,
        holding_horizon="MEDIUM_TERM",
        confidence_score=85,
        entry_price_low=1660.0,
        entry_price_high=1675.0,
        target_profit_price=1750.0,
        stop_loss_price=1635.0,
        recommended_position_pct=20.0,
        position_sizing_rationale="建仓配置20%",
        executive_summary="裁定 BUY 评级",
    )
    return ArbitrationResult(
        stock_code="600519",
        bundle=mock_analyst_bundle,
        debate_record=debate_record,
        decision=decision,
        holding_context=StockHoldingContext(stock_code="600519", is_holding=False),
        stage_elapsed={"analysts": 1.0, "debate": 1.2, "judgement": 0.8},
        total_elapsed=3.0,
    )
