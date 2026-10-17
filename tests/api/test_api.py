"""FastAPI 接口层测试套件。"""

import json
from unittest.mock import AsyncMock, MagicMock
import pytest
from fastapi.testclient import TestClient

from fin_arbiter.api.app import app
from fin_arbiter.api.routes.arbitrate import get_arbiter
from fin_arbiter.arbiter import FinArbiter
from fin_arbiter.core.schema import (
    AnalystReportsBundle,
    ArbitrationResult,
    DebateMemo,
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


@pytest.fixture
def sample_result() -> ArbitrationResult:
    """构建用于测试的样本综合评估结果对象。"""
    tech_fact = TechnicalFact(
        stock_code="002475",
        trade_date="2026-04-08",
        current_price=64.8,
        pct_change_1d=2.5,
        ma5=63.0,
        ma20=60.0,
        ma_trend="多头排列",
        rsi_14=62.0,
        macd_signal="金叉共振",
        summary="技术面处于均线多头上升通道",
    )
    tech_report = TechnicalInterpretation(
        stock_code="002475",
        trade_date="2026-04-08",
        trend_state="多头排列主升浪",
        volume_price_analysis="温和放量突破",
        bullish_signals=["MA5金叉", "MACD零轴上方发散"],
        bearish_signals=["短期乖离偏大"],
        key_supports=[60.0],
        key_resistances=[70.0],
        breakdown_level=58.5,
        summary="技术形态健康",
    )
    fund_fact = FundamentalFact(
        stock_code="002475",
        industry="消费电子",
        pe_ttm=25.0,
        pe_percentile_5y=30.0,
        summary="低估值高景气龙头",
    )
    fund_report = FundamentalInterpretation(
        stock_code="002475",
        report_period="2026Q3",
        valuation_assessment="历史估值低位",
        profitability_analysis="ROE稳步提升",
        growth_and_cash_flow="现金流充沛",
        solvency_and_debt="负债结构健康",
        fundamental_strengths=["行业龙头地位稳固"],
        fundamental_risks=["海外需求波动"],
        summary="基本面质地优秀",
    )
    sent_fact = SentimentFact(
        stock_code="002475",
        trade_date="2026-04-08",
        summary="资金面持续净流入",
    )
    sent_report = SentimentInterpretation(
        stock_code="002475",
        trade_date="2026-04-08",
        main_force_intent="主力建仓迹象明显",
        retail_divergence="散户筹码锁定良好",
        market_heat_cycle="情绪温和上升期",
        bullish_signals=["主力持续大单净买入"],
        bearish_signals=[],
        summary="资金面全力支持多头",
    )
    news_fact = NewsFact(
        stock_code="002475",
        as_of_date="2026-04-08",
        summary="行业催化利好频出",
    )
    news_report = NewsInterpretation(
        stock_code="002475",
        as_of_date="2026-04-08",
        macro_policy_impact="产业支持政策落地",
        company_announcement_impact="核心客户订单放量",
        catalysts_and_risks="催化剂持续兑现",
        bullish_signals=["新产品导入超预期"],
        bearish_signals=[],
        summary="消息面偏向正面",
    )

    bundle = AnalystReportsBundle(
        stock_code="002475",
        technical_fact=tech_fact,
        technical_report=tech_report,
        fundamental_fact=fund_fact,
        fundamental_report=fund_report,
        sentiment_fact=sent_fact,
        sentiment_report=sent_report,
        news_fact=news_fact,
        news_report=news_report,
        elapsed_times={"technical": 1.2, "fundamental": 1.5},
        total_elapsed=2.0,
    )

    memo = DebateMemo(
        stock_code="002475",
        bullish_arguments=["估值处于低位", "技术面突破"],
        bearish_arguments=["大盘弱势压制"],
        consensus_strengths=["龙头地位稳固"],
        consensus_risk_factors=["宏观波动"],
        key_disagreements=["估值重估弹性"],
        dominant_side="BULL_DOMINANT",
        invalidation_triggers=["跌破58.5元防守位"],
        debate_verdict="多方论据充分，多头占优",
    )
    debate_record = FullDebateRecord(
        stock_code="002475",
        rounds=[],
        memo=memo,
    )

    decision = FinalArbitrationDecision(
        stock_code="002475",
        current_price=64.8,
        is_vetoed=False,
        rating=RatingAction.BUY,
        holding_horizon="MEDIUM_TERM",
        confidence_score=85,
        entry_price_low=62.0,
        entry_price_high=65.0,
        target_profit_price=72.0,
        stop_loss_price=58.5,
        risk_reward_ratio=2.5,
        recommended_position_pct=20.0,
        position_sizing_rationale="分批建仓底仓20%",
        executive_summary="估值低位叠加主升浪动能，给予 BUY 评级",
    )

    holding_ctx = StockHoldingContext(stock_code="002475", is_holding=False)

    return ArbitrationResult(
        stock_code="002475",
        bundle=bundle,
        debate_record=debate_record,
        decision=decision,
        holding_context=holding_ctx,
        stage_elapsed={"analysts": 2.0, "debate": 3.0, "judgement": 1.5},
        total_elapsed=6.5,
    )


@pytest.fixture
def client(sample_result) -> TestClient:
    """提供带有 mock arbiter 的 FastAPI TestClient。"""
    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=sample_result.bundle)
    mock_arena = MagicMock()
    mock_arena.conduct_debate = MagicMock(return_value=sample_result.debate_record)
    mock_judge = MagicMock()
    mock_judge.judge = MagicMock(return_value=sample_result.decision)

    mock_arbiter = FinArbiter(
        analyst_team=mock_team,
        debate_arena=mock_arena,
        judge=mock_judge,
    )
    mock_arbiter.arbitrate_async = AsyncMock(return_value=sample_result)

    app.dependency_overrides[get_arbiter] = lambda: mock_arbiter
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health_check(client):
    """测试 /health 存活探针接口。"""
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["code"] == 200
    assert data["data"]["status"] == "UP"
    assert data["data"]["version"] == "0.1.0"


def test_arbitrate_sync_success(client):
    """测试 POST /api/v1/arbitrate 同步综合评估接口。"""
    payload = {
        "ticker": "002475",
        "as_of_date": "2026-04-08",
        "holding_context": {
            "stock_code": "002475",
            "is_holding": False,
        },
    }
    resp = client.post("/api/v1/arbitrate", json=payload)
    assert resp.status_code == 200
    res_json = resp.json()
    assert res_json["code"] == 200
    assert res_json["data"]["stock_code"] == "002475"
    assert res_json["data"]["decision"]["rating"] == "BUY"
    assert res_json["data"]["decision"]["confidence_score"] == 85


def test_arbitrate_sync_validation_error(client):
    """测试 POST /api/v1/arbitrate 参数校验失败。"""
    payload = {"ticker": "123"}  # 长度小于 6 位
    resp = client.post("/api/v1/arbitrate", json=payload)
    assert resp.status_code == 422


def test_arbitrate_stream_sse(client):
    """测试 POST /api/v1/arbitrate/stream SSE 流式打字机接口。"""
    payload = {"ticker": "002475"}
    resp = client.post("/api/v1/arbitrate/stream", json=payload)
    assert resp.status_code == 200
    assert "text/event-stream" in resp.headers["content-type"]

    events = []
    for line in resp.iter_lines():
        if line.startswith("data: "):
            payload_str = line[6:]
            event_obj = json.loads(payload_str)
            events.append(event_obj)

    assert len(events) >= 5
    event_types = [e["event"] for e in events]
    assert "stage_start" in event_types
    assert "analyst_ready" in event_types
    assert "debate_update" in event_types
    assert "judgement_ready" in event_types
    assert "complete" in event_types

    # 校验最终闭环事件载荷
    final_event = events[-1]
    assert final_event["event"] == "complete"
    assert final_event["data"]["rating"] == "BUY"
