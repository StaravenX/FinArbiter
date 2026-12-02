"""总综合评估引擎 FinArbiter 单元测试。"""

from unittest.mock import AsyncMock, MagicMock

import pytest

from fin_arbiter.core.execution import ExecutionContext, TaskCancelledError, execution_context_scope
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
from fin_arbiter.research.workflow import FinArbiter


@pytest.fixture
def mock_pipeline_data():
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
    bundle = AnalystReportsBundle(
        stock_code="600519",
        technical_fact=tech_fact,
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
        fundamental_fact=FundamentalFact(stock_code="600519", summary="龙头"),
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
        sentiment_fact=SentimentFact(stock_code="600519", trade_date="2026-10-16", summary="净流入"),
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
        news_fact=NewsFact(stock_code="600519", as_of_date="2026-10-16", summary="偏多"),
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
        exit_price_low=None,
        exit_price_high=None,
        stop_loss_price=1635.0,
        recommended_position_pct=20.0,
        position_sizing_rationale="建仓配置20%",
        executive_summary="裁定 BUY 评级",
    )

    return bundle, debate_record, decision




@pytest.mark.asyncio
async def test_fin_arbiter_async_pipeline(mock_pipeline_data):
    bundle, debate_record, decision = mock_pipeline_data

    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=bundle)

    mock_arena = MagicMock()
    mock_arena.conduct_debate.return_value = debate_record

    mock_judge = MagicMock()
    mock_judge.judge.return_value = decision

    arbiter = FinArbiter(
        analyst_team=mock_team,
        debate_arena=mock_arena,
        judge=mock_judge,
    )

    result = await arbiter.arbitrate_async(stock_code="600519")

    assert isinstance(result, ArbitrationResult)
    assert result.stock_code == "600519"
    assert result.decision.rating == RatingAction.BUY
    assert "analysts" in result.stage_elapsed
    assert "debate" in result.stage_elapsed
    assert "judgement" in result.stage_elapsed

    mock_team.run_async.assert_awaited_once_with(stock_code="600519", technical_kwargs=None)


@pytest.mark.asyncio
async def test_arbitrate_stock_convenience_function(mock_pipeline_data):
    bundle, debate_record, decision = mock_pipeline_data

    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=bundle)
    mock_arena = MagicMock()
    mock_arena.conduct_debate.return_value = debate_record
    mock_judge = MagicMock()
    mock_judge.judge.return_value = decision

    # 测试通过 FinArbiter 实例化路径
    arbiter = FinArbiter(
        analyst_team=mock_team,
        debate_arena=mock_arena,
        judge=mock_judge,
    )
    result = await arbiter.arbitrate_async("600519", holding_context=StockHoldingContext(stock_code="600519", is_holding=True))
    assert result.holding_context.is_holding is True


@pytest.mark.asyncio
async def test_fin_arbiter_stream_pipeline(mock_pipeline_data):
    """测试 FinArbiter 流式综合评估推演生成器。"""
    bundle, debate_record, decision = mock_pipeline_data

    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=bundle)
    mock_arena = MagicMock()
    mock_arena.conduct_debate = MagicMock(return_value=debate_record)
    mock_judge = MagicMock()
    mock_judge.judge = MagicMock(return_value=decision)

    arbiter = FinArbiter(
        analyst_team=mock_team,
        debate_arena=mock_arena,
        judge=mock_judge,
    )

    events = []
    async for event in arbiter.stream_arbitrate(stock_code="600519"):
        events.append(event)

    assert len(events) == 6
    assert events[0].event == "stage_start"
    assert events[1].event == "analyst_ready"
    assert events[2].event == "debate_update"
    assert events[3].event == "debate_update"
    assert events[4].event == "judgement_ready"
    assert events[5].event == "complete"
    assert events[5].data["rating"] == "BUY"


@pytest.mark.asyncio
async def test_fin_arbiter_langgraph_resume_skips_completed_nodes(mock_pipeline_data):
    """验证 FinArbiter 基于 LangGraph thread_id 断点恢复时跳过已完成节点。"""
    bundle, debate_record, decision = mock_pipeline_data

    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=bundle)
    mock_arena = MagicMock()
    mock_arena.conduct_debate = MagicMock(return_value=debate_record)
    mock_judge = MagicMock()
    mock_judge.judge = MagicMock(side_effect=[RuntimeError("transient error"), decision])

    arbiter = FinArbiter(
        analyst_team=mock_team,
        debate_arena=mock_arena,
        judge=mock_judge,
    )

    with pytest.raises(RuntimeError, match="transient error"):
        await arbiter.arbitrate_async(stock_code="600519", thread_id="thread-resume-1")

    assert mock_team.run_async.await_count == 1
    assert mock_arena.conduct_debate.call_count == 1

    resumed_events = []
    async for ev in arbiter.stream_arbitrate(
        stock_code="600519",
        thread_id="thread-resume-1",
        resume=True,
    ):
        resumed_events.append(ev)

    assert mock_team.run_async.await_count == 1
    assert mock_arena.conduct_debate.call_count == 1
    assert mock_judge.judge.call_count == 2
    assert resumed_events[-1].event == "complete"
    assert resumed_events[-1].data["rating"] == "BUY"
    assert resumed_events[-1].data["target_profit_price"] == 1750.0


@pytest.mark.asyncio
async def test_fin_arbiter_propagates_cancellation_signal(mock_pipeline_data):
    """验证 ExecutionContext 取消信号在图节点间立即中断流程。"""
    bundle, _, _ = mock_pipeline_data
    ctx = ExecutionContext(task_id="arbiter-cancel")

    async def _run_and_cancel(**kwargs):
        ctx.mark_cancelled()
        return bundle

    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(side_effect=_run_and_cancel)
    mock_arena = MagicMock()
    mock_judge = MagicMock()

    arbiter = FinArbiter(
        analyst_team=mock_team,
        debate_arena=mock_arena,
        judge=mock_judge,
    )

    with execution_context_scope(ctx), pytest.raises(TaskCancelledError):
        await arbiter.arbitrate_async(stock_code="600519")

    mock_arena.conduct_debate.assert_not_called()
    mock_judge.judge.assert_not_called()


@pytest.mark.asyncio
async def test_fin_arbiter_passes_supplementary_facts_to_debate_and_judge(mock_pipeline_data):
    """验证 supplementary_facts 透传至多空辩论与终审裁决环节。"""
    bundle, debate_record, decision = mock_pipeline_data

    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=bundle)
    mock_arena = MagicMock()
    mock_arena.conduct_debate.return_value = debate_record
    mock_judge = MagicMock()
    mock_judge.judge.return_value = decision

    arbiter = FinArbiter(
        analyst_team=mock_team,
        debate_arena=mock_arena,
        judge=mock_judge,
    )
    sup = "2026-10-15 公司中标海外 5 亿元储能订单。"
    await arbiter.arbitrate_async(stock_code="600519", supplementary_facts=sup)

    assert mock_arena.conduct_debate.call_args.kwargs["supplementary_facts"] == sup
    assert mock_judge.judge.call_args.kwargs["supplementary_facts"] == sup

