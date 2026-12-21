"""投研档案服务、账户上下文与 /archives /dispatch 接口集成测试。"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from sqlalchemy.orm import Session

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import (
    ArchiveReceiptStatus,
    DispatchArtifacts,
    DispatchResponse,
)
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.api.routes.dispatch import get_dispatcher
from fin_arbiter.core.config import settings
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.records.accounts import create_account, record_entries
from fin_arbiter.records.archives import (
    extract_decision_dates,
    get_decision,
    get_research,
    list_decisions,
    list_researches,
    save_research_archive,
)
from fin_arbiter.records.context import (
    AccountBinding,
    bound_account_context,
    resolve_account_binding,
)
from fin_arbiter.records.schema import (
    AccountMode,
    AccountPositionsSnapshot,
    AccountValuationPosition,
    CreateAccountRequest,
    LedgerEntryCreateRequest,
    LedgerEntryKind,
    RecordEntriesRequest,
)
from fin_arbiter.research.analysts.schema import (
    AnalystReportsBundle,
    FundamentalFact,
    FundamentalInterpretation,
    NewsFact,
    NewsInterpretation,
    SentimentFact,
    SentimentInterpretation,
    TechnicalFact,
    TechnicalInterpretation,
)
from fin_arbiter.research.debate.schema import DebateMemo, DebateRound, FullDebateRecord
from fin_arbiter.research.judgement.schema import (
    ArbitrationResult,
    ExecutionCheckResult,
    ExecutionCheckStatus,
    FinalArbitrationDecision,
    RatingAction,
)
from fin_arbiter.research.workflow import FinArbiter
from tests.agent.conftest import BindableFakeChatModel


def _sample_report(
    stock_code: str = "600519",
    *,
    holding_context: StockHoldingContext | None = None,
    execution_check: ExecutionCheckResult | None = None,
) -> ArbitrationResult:
    bundle = AnalystReportsBundle(
        stock_code=stock_code,
        technical_fact=TechnicalFact(
            stock_code=stock_code,
            trade_date="2026-10-23",
            current_price=1680.0,
            pct_change_1d=1.2,
            ma5=1670.0,
            ma20=1650.0,
            ma_trend="多头排列",
            rsi_14=56.0,
            macd_signal="金叉",
            summary="技术面偏强",
        ),
        technical_report=TechnicalInterpretation(
            stock_code=stock_code,
            trade_date="2026-10-23",
            trend_state="多头排列",
            volume_price_analysis="放量上行",
            bullish_signals=["均线多头"],
            bearish_signals=[],
            summary="技术面偏强",
        ),
        fundamental_fact=FundamentalFact(
            stock_code=stock_code,
            report_period="2026Q3",
            pe_ttm=25.0,
            summary="质地优秀",
        ),
        fundamental_report=FundamentalInterpretation(
            stock_code=stock_code,
            report_period="2026Q3",
            valuation_assessment="合理",
            profitability_analysis="优秀",
            growth_and_cash_flow="稳健",
            solvency_and_debt="充裕",
            fundamental_strengths=["高壁垒"],
            fundamental_risks=[],
            summary="基本面稳健",
        ),
        sentiment_fact=SentimentFact(
            stock_code=stock_code,
            trade_date="2026-10-23",
            summary="净流入",
        ),
        sentiment_report=SentimentInterpretation(
            stock_code=stock_code,
            trade_date="2026-10-23",
            main_force_intent="净流入",
            retail_divergence="低",
            market_heat_cycle="温和",
            bullish_signals=["主力净买入"],
            bearish_signals=[],
            summary="情绪偏暖",
        ),
        news_fact=NewsFact(
            stock_code=stock_code,
            as_of_date="",
            summary="暂无重大舆情",
        ),
        news_report=NewsInterpretation(
            stock_code=stock_code,
            as_of_date="未知",
            macro_policy_impact="平稳",
            company_announcement_impact="正常",
            catalysts_and_risks="无重大异常",
            bullish_signals=[],
            bearish_signals=[],
            summary="平稳",
        ),
    )
    decision = FinalArbitrationDecision(
        stock_code=stock_code,
        current_price=1680.0,
        rating=RatingAction.BUY,
        recommended_position_pct=30.0,
        entry_price_low=1650.0,
        entry_price_high=1690.0,
        stop_loss_price=1600.0,
        target_profit_price=1850.0,
        executive_summary="建议分批买入",
    )
    return ArbitrationResult(
        stock_code=stock_code,
        bundle=bundle,
        debate_record=FullDebateRecord(
            stock_code=stock_code,
            rounds=[DebateRound(round_num=1, bull_statement="优势明显", bear_statement="估值需关注")],
            memo=DebateMemo(
                stock_code=stock_code,
                bullish_arguments=["护城河深"],
                bearish_arguments=["短线波动"],
                dominant_side="BULL_DOMINANT",
                debate_verdict="多方占优",
            ),
        ),
        decision=decision,
        holding_context=holding_context or StockHoldingContext(stock_code=stock_code, is_holding=False),
        execution_check=execution_check,
    )


def test_extract_decision_dates_preserves_missing_as_none():
    assert extract_decision_dates(None) == {
        "trade_date": None,
        "sentiment_date": None,
        "news_date": None,
        "report_period": None,
    }
    report = _sample_report("600519")
    assert extract_decision_dates(report.bundle) == {
        "trade_date": "2026-10-23",
        "sentiment_date": "2026-10-23",
        "news_date": None,
        "report_period": "2026Q3",
    }


def test_archive_service_crud_and_filters(db_session: Session):
    """验证研究/评估结果档案保存与按标的/评级/时间区间查询。"""
    t1 = datetime(2026, 10, 23, 10, 0, tzinfo=UTC)
    report = _sample_report("600519")
    resp = DispatchResponse(
        query="分析茅台",
        answer="建议买入",
        artifacts=DispatchArtifacts(arbitration_reports=[report]),
    )
    persisted = save_research_archive(
        session=db_session,
        query="分析茅台",
        request_payload={"query": "分析茅台", "archive": True},
        response=resp,
        started_at=t1 - timedelta(seconds=5),
        completed_at=t1,
    )
    assert persisted.archive.status == ArchiveReceiptStatus.SAVED
    assert persisted.archive.research_id is not None
    assert len(persisted.archive.decision_ids) == 1

    researches = list_researches(db_session, stock_code="600519")
    assert len(researches) == 1
    assert researches[0].id == persisted.archive.research_id

    detail = get_research(db_session, persisted.archive.research_id)
    assert detail is not None
    assert detail.model_info["quick_model"] == settings.quick_model
    assert len(detail.decisions) == 1

    decisions = list_decisions(db_session, stock_code="600519", rating="BUY")
    assert len(decisions) == 1
    dec_detail = get_decision(db_session, persisted.archive.decision_ids[0])
    assert dec_detail is not None
    assert dec_detail.stock_code == "600519"
    assert dec_detail.context_source == "HYPOTHETICAL"


@pytest.mark.asyncio
async def test_arbiter_integrates_account_binding_and_execution_check():
    """验证 FinArbiter 在绑定账户下自动注入真实持仓并执行单标约束校验。"""
    acc_id = uuid.uuid4()
    snapshot = AccountPositionsSnapshot(
        account_id=acc_id,
        account_name="模拟主账户",
        mode=AccountMode.SIMULATION,
        account_version=2,
        cash=Decimal(200000),
        positions=[
            AccountValuationPosition(
                stock_code="600519",
                quantity=100,
                average_cost=Decimal(1500),
                remaining_total_cost=Decimal(150000),
                current_price=Decimal(1680),
                market_value=Decimal(168000),
                unrealized_pnl=Decimal(18000),
                unrealized_pnl_pct=Decimal("12.00"),
                position_pct=Decimal("45.65"),
                quote_source="新浪财经",
                trade_date="2026-10-23",
                sellable_shares=100,
            )
        ],
        total_market_value=Decimal(168000),
        total_equity=Decimal(368000),
        valuation_complete=True,
    )
    binding = AccountBinding(
        account_id=acc_id,
        account_name="模拟主账户",
        account_mode="SIMULATION",
        version=2,
        cash=Decimal(200000),
        snapshot=snapshot,
    )
    sample = _sample_report("600519")
    arbiter = FinArbiter(model=BindableFakeChatModel(messages=iter([])))

    with (
        patch.object(arbiter.analyst_team, "run_async", return_value=sample.bundle),
        patch.object(arbiter.debate_arena, "conduct_debate", return_value=sample.debate_record),
        patch.object(arbiter.judge, "judge", return_value=sample.decision),
        bound_account_context(binding),
    ):
        result = await arbiter.arbitrate_async("600519")

    assert result.holding_context.source == "ACCOUNT"
    assert result.holding_context.is_holding is True
    assert result.holding_context.holding_shares == 100
    assert result.holding_context.sellable_shares == 100
    assert result.execution_check is not None
    assert result.execution_check.status == ExecutionCheckStatus.PASSED
    assert result.execution_check.account_version_at_check == 2


@pytest.mark.asyncio
async def test_dispatcher_account_tools_and_aggregate_check():
    """验证 get_account_positions、绑定账户覆盖手填持仓以及多标的合并现金阻断。"""
    acc_id = uuid.uuid4()
    snapshot = AccountPositionsSnapshot(
        account_id=acc_id,
        account_name="实盘主账户",
        mode=AccountMode.REAL,
        account_version=3,
        cash=Decimal(50000),
        positions=[
            AccountValuationPosition(
                stock_code="600519",
                quantity=100,
                average_cost=Decimal(1500),
                remaining_total_cost=Decimal(150000),
                current_price=Decimal(1600),
                market_value=Decimal(160000),
                unrealized_pnl=Decimal(10000),
                unrealized_pnl_pct=Decimal("6.67"),
                position_pct=Decimal("76.19"),
                quote_source="新浪财经",
                trade_date="2026-10-24",
                sellable_shares=100,
            )
        ],
        total_market_value=Decimal(160000),
        total_equity=Decimal(210000),
        valuation_complete=True,
    )
    binding = AccountBinding(
        account_id=acc_id,
        account_name="实盘主账户",
        account_mode="REAL",
        version=3,
        cash=Decimal(50000),
        snapshot=snapshot,
    )

    async def fake_arbitrate(*, stock_code: str, holding_context: StockHoldingContext, include_chart: bool):
        return _sample_report(
            stock_code,
            holding_context=holding_context,
            execution_check=ExecutionCheckResult(
                status=ExecutionCheckStatus.PASSED,
                reasons=["单标校验通过"],
                required_cash=Decimal(30000),
                available_cash=Decimal(50000),
                account_version_at_check=3,
            ),
        )

    from fin_arbiter.research.judgement.portfolio_manager import PortfolioAllocationPlan

    mock_engine = MagicMock()
    mock_engine.get_market_snapshot.side_effect = RuntimeError("offline")
    executor = DispatchToolExecutor(
        arbitrate_handler=fake_arbitrate,
        screener_engine=mock_engine,
    )
    mock_pm = MagicMock()
    mock_pm.allocate.return_value = PortfolioAllocationPlan(
        market_regime_view="NEUTRAL",
        target_total_position_pct=76.19,
        allocation_rationale="离线单测",
        orders=[],
    )
    with bound_account_context(binding):
        pos_summary, pos_snap = await executor.get_account_positions()
        assert "实盘主账户" in pos_summary
        assert pos_snap == snapshot

        model = BindableFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"id": "c1", "name": "arbitrate_stock", "args": {"stock_code": "000001"}, "type": "tool_call"},
                            {"id": "c2", "name": "arbitrate_stock", "args": {"stock_code": "000858"}, "type": "tool_call"},
                        ],
                    ),
                    AIMessage(content="完成多标的评估。"),
                ]
            )
        )
        dispatcher = DispatcherAgent(
            model=model,
            tool_executor=executor,
            portfolio_manager=mock_pm,
        )
        resp = await dispatcher.chat_async("帮我看看000001和000858能不能买")

    assert resp.artifacts.account_positions == snapshot
    assert "实盘主账户" in resp.answer
    assert len(resp.artifacts.arbitration_reports) == 2
    assert all(
        r.execution_check is not None and r.execution_check.status == ExecutionCheckStatus.BLOCKED
        for r in resp.artifacts.arbitration_reports
    )
    assert "多标的合并增配" in resp.answer


def test_dispatch_and_archives_api_end_to_end(
    portfolio_client: TestClient,
    sqlite_session_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 /dispatch/chat 和 /dispatch/stream 联动账户与归档后，通过 /archives API 查询结果。"""
    with sqlite_session_factory() as s, s.begin():
        acc = create_account(s, CreateAccountRequest(name="个人量化户", mode=AccountMode.SIMULATION))
        record_entries(
            s,
            acc.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.DEPOSIT,
                        amount=Decimal(200000),
                        occurred_at=datetime(2026, 10, 20, 9, 0, tzinfo=UTC),
                    )
                ]
            ),
        )
        acc_id = acc.id

    monkeypatch.setattr(settings, "portfolio_account_id", str(acc_id))
    monkeypatch.setattr(
        "fin_arbiter.records.archives.get_session_factory",
        lambda: sqlite_session_factory,
    )
    monkeypatch.setattr(
        "fin_arbiter.records.context.get_db_session",
        lambda: iter([sqlite_session_factory()]),
    )

    sample_600519 = _sample_report("600519")

    async def fake_arbitrate(*, stock_code: str, holding_context: StockHoldingContext, include_chart: bool):
        return sample_600519.model_copy(update={"holding_context": holding_context})

    model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c_pos", "name": "arbitrate_stock", "args": {"stock_code": "600519"}, "type": "tool_call"}
                    ],
                ),
                AIMessage(content="已完成茅台评估。"),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c_pos2", "name": "get_account_positions", "args": {}, "type": "tool_call"}
                    ],
                ),
                AIMessage(content="流式返回完成。"),
            ]
        )
    )
    from fin_arbiter.research.judgement.portfolio_manager import PortfolioAllocationPlan

    mock_engine = MagicMock()
    mock_engine.get_market_snapshot.side_effect = RuntimeError("offline")
    mock_pm = MagicMock()
    mock_pm.allocate.return_value = PortfolioAllocationPlan(
        market_regime_view="NEUTRAL",
        target_total_position_pct=20.0,
        allocation_rationale="离线单测",
        orders=[],
    )
    dispatcher = DispatcherAgent(
        model=model,
        tool_executor=DispatchToolExecutor(
            arbitrate_handler=fake_arbitrate,
            screener_engine=mock_engine,
        ),
        portfolio_manager=mock_pm,
    )
    portfolio_client.app.dependency_overrides[get_dispatcher] = lambda: dispatcher

    chat_resp = portfolio_client.post(
        "/api/v1/dispatch/chat",
        json={"query": "评估茅台并归档", "use_account": True, "archive": True},
    )
    assert chat_resp.status_code == 200
    body = chat_resp.json()["data"]
    assert body["archive"]["status"] == "SAVED"
    research_id = body["archive"]["research_id"]
    decision_id = body["archive"]["decision_ids"][0]

    # 查询 /archives/research 与 /archives/decisions 详情及关联成交
    res_list = portfolio_client.get("/api/v1/archives/research")
    assert res_list.status_code == 200
    assert len(res_list.json()["data"]) == 1
    assert res_list.json()["data"][0]["id"] == research_id

    res_detail = portfolio_client.get(f"/api/v1/archives/research/{research_id}")
    assert res_detail.status_code == 200
    assert res_detail.json()["data"]["id"] == research_id

    dec_list = portfolio_client.get("/api/v1/archives/decisions?stock_code=600519&rating=BUY")
    assert dec_list.status_code == 200
    assert len(dec_list.json()["data"]) == 1
    assert dec_list.json()["data"][0]["id"] == decision_id

    dec_detail = portfolio_client.get(f"/api/v1/archives/decisions/{decision_id}")
    assert dec_detail.status_code == 200
    assert dec_detail.json()["data"]["account_id"] == str(acc_id)

    trades_resp = portfolio_client.get(f"/api/v1/archives/decisions/{decision_id}/trades")
    assert trades_resp.status_code == 200
    assert trades_resp.json()["data"] == []

    # 流式 /dispatch/stream 归档验证
    stream_resp = portfolio_client.post(
        "/api/v1/dispatch/stream",
        json={"query": "再查一下账户", "use_account": True, "archive": True},
    )
    assert stream_resp.status_code == 200
    events = [
        json.loads(line[len("data: ") :])
        for line in stream_resp.text.strip().split("\n\n")
        if line.startswith("data: ")
    ]
    complete_ev = next(e for e in events if e["event"] == "complete")
    assert complete_ev["data"]["archive"]["status"] == "SAVED"

    # 错误与边界参数校验
    assert portfolio_client.get(f"/api/v1/archives/decisions/{uuid.uuid4()}/trades").status_code == 404
    assert portfolio_client.get("/api/v1/archives/decisions?stock_code=INVALID").status_code == 422
    assert (
        portfolio_client.get(
            "/api/v1/archives/research?completed_from=2026-10-25T00:00:00Z&completed_to=2026-10-20T00:00:00Z"
        ).status_code
        == 400
    )

    binding = resolve_account_binding(str(acc_id))
    assert binding.cash == Decimal("200000.00000000")
