"""投资组合估值、保守可卖量估算与执行约束校验测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from decimal import Decimal
from unittest.mock import MagicMock, patch

from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.records.advice import (
    build_account_valuation_snapshot,
    check_aggregate_cash_constraints,
    check_execution_constraints,
    default_price_provider,
    estimate_sellable_shares,
)
from fin_arbiter.records.ledger import AccountingEntry
from fin_arbiter.records.models import PortfolioAccount
from fin_arbiter.records.schema import AccountPositionsSnapshot, AccountValuationPosition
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


def _dummy_account(version: int = 1) -> PortfolioAccount:
    return PortfolioAccount(
        id=uuid.uuid4(),
        name="测试账户",
        mode="SIMULATION",
        version=version,
        created_at=datetime.now(UTC),
    )


def _dummy_bundle(stock_code: str) -> AnalystReportsBundle:
    return AnalystReportsBundle.model_construct(
        stock_code=stock_code,
        technical_fact=TechnicalFact.model_construct(
            stock_code=stock_code,
            trade_date="2026-10-24",
            current_price=10.0,
        ),
        technical_report=TechnicalInterpretation.model_construct(
            stock_code=stock_code,
            trade_date="2026-10-24",
            trend_state="多头",
            volume_price_analysis="放量",
            summary="良好",
        ),
        fundamental_fact=FundamentalFact.model_construct(
            stock_code=stock_code,
            report_period="2026Q3",
        ),
        fundamental_report=FundamentalInterpretation.model_construct(
            stock_code=stock_code,
            report_period="2026Q3",
            summary="良好",
        ),
        sentiment_fact=SentimentFact.model_construct(
            stock_code=stock_code,
            trade_date="2026-10-24",
        ),
        sentiment_report=SentimentInterpretation.model_construct(
            stock_code=stock_code,
            trade_date="2026-10-24",
            summary="积极",
        ),
        news_fact=NewsFact.model_construct(
            stock_code=stock_code,
            as_of_date="2026-10-24",
        ),
        news_report=NewsInterpretation.model_construct(
            stock_code=stock_code,
            as_of_date="2026-10-24",
            summary="平稳",
        ),
    )


def test_estimate_sellable_shares_shanghai_t_plus_1_and_reversal():
    """上海时区当日买入与期初新增不可卖，已冲正的当日买入不扣减可卖。"""
    buy_old_id = uuid.uuid4()
    buy_today_id = uuid.uuid4()
    buy_reversed_id = uuid.uuid4()
    rev_id = uuid.uuid4()

    as_of = datetime(2026, 10, 24, 6, 0, tzinfo=UTC)
    entries = [
        AccountingEntry(
            id=buy_old_id,
            sequence=1,
            kind="BUY",
            stock_code="600519",
            quantity=1000,
            price=Decimal(1500),
            occurred_at=datetime(2026, 10, 20, 9, 30, tzinfo=UTC),
        ),
        AccountingEntry(
            id=buy_today_id,
            sequence=2,
            kind="BUY",
            stock_code="600519",
            quantity=300,
            price=Decimal(1510),
            occurred_at=datetime(2026, 10, 24, 2, 0, tzinfo=UTC),
        ),
        AccountingEntry(
            id=buy_reversed_id,
            sequence=3,
            kind="BUY",
            stock_code="600519",
            quantity=200,
            price=Decimal(1520),
            occurred_at=datetime(2026, 10, 24, 3, 0, tzinfo=UTC),
        ),
        AccountingEntry(
            id=rev_id,
            sequence=4,
            kind="REVERSAL",
            reverses_entry_id=buy_reversed_id,
            occurred_at=datetime(2026, 10, 24, 3, 5, tzinfo=UTC),
        ),
        AccountingEntry(
            id=uuid.uuid4(),
            sequence=5,
            kind="BUY",
            stock_code="600519",
            quantity=500,
            price=Decimal(1530),
            occurred_at=datetime(2026, 10, 24, 7, 0, tzinfo=UTC),
        ),
    ]

    assert estimate_sellable_shares(entries, "600519", current_shares=1300, as_of=as_of) == 1000
    assert estimate_sellable_shares(entries, "600519", current_shares=0, as_of=as_of) == 0


def test_default_price_provider_parses_and_skips_invalid():
    """批量解析新浪行情，跳过缺失价格或非法日期。"""
    body = (
        'var hq_str_sh600519="贵州茅台,1600,1610,1650.50,1660,1600,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2026-10-24,15:00:00,00";\n'
        'var hq_str_sz000001="平安银行,12,12,0,12,12,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,2026-10-24,15:00:00,00";\n'
    ).encode("gb18030")
    mock_resp = MagicMock()
    mock_resp.content = body
    mock_session = MagicMock()
    mock_session.__enter__.return_value.get.return_value = mock_resp

    with patch("fin_arbiter.records.advice.requests.Session", return_value=mock_session):
        quotes = default_price_provider(["600519", "000001", "invalid"])

    assert "600519" in quotes
    assert quotes["600519"]["price"] == Decimal("1650.50000000")
    assert quotes["600519"]["trade_date"] == "2026-10-24"
    assert "000001" not in quotes


def test_account_valuation_complete_and_incomplete():
    """测试完整估值计算及行情缺失时降级为不完整。"""
    acc = _dummy_account(version=3)
    entries = [
        AccountingEntry(
            id=uuid.uuid4(),
            sequence=1,
            kind="DEPOSIT",
            amount=Decimal(300000),
            occurred_at=datetime(2026, 10, 20, 9, 0, tzinfo=UTC),
        ),
        AccountingEntry(
            id=uuid.uuid4(),
            sequence=2,
            kind="BUY",
            stock_code="600519",
            quantity=100,
            price=Decimal(1500),
            fees=Decimal(0),
            occurred_at=datetime(2026, 10, 20, 9, 30, tzinfo=UTC),
        ),
        AccountingEntry(
            id=uuid.uuid4(),
            sequence=3,
            kind="OPENING_POSITION",
            stock_code="000001",
            quantity=200,
            price=Decimal(0),
            occurred_at=datetime(2026, 10, 20, 9, 30, tzinfo=UTC),
        ),
    ]

    full_quotes = {
        "600519": {"price": Decimal(1800), "trade_date": "2026-10-24", "source": "新浪财经"},
        "000001": {"price": Decimal(10), "trade_date": "2026-10-24", "source": "新浪财经"},
    }
    snap = build_account_valuation_snapshot(acc, entries, price_provider=lambda _: full_quotes)
    assert snap.valuation_complete is True
    assert snap.cash == Decimal("150000.00000000")
    assert snap.total_market_value == Decimal("182000.00000000")
    assert snap.total_equity == Decimal("332000.00000000")
    p000001 = next(p for p in snap.positions if p.stock_code == "000001")
    assert p000001.unrealized_pnl_pct is None

    partial_snap = build_account_valuation_snapshot(
        acc,
        entries,
        price_provider=lambda _: {"600519": full_quotes["600519"]},
    )
    assert partial_snap.valuation_complete is False
    assert partial_snap.total_market_value is None
    assert partial_snap.total_equity is None


def test_execution_constraints_branches():
    """覆盖模拟阻止、资金不足、减配可卖不足与快照价锚定。"""
    hypo_ctx = StockHoldingContext(stock_code="600519", is_holding=False, source="HYPOTHETICAL")
    buy_dec = FinalArbitrationDecision(
        stock_code="600519",
        current_price=2000.0,
        rating=RatingAction.BUY,
        recommended_position_pct=60.0,
        entry_price_low=1950.0,
        entry_price_high=2000.0,
        stop_loss_price=1900.0,
        target_profit_price=2200.0,
        executive_summary="建议买入",
    )
    hypo_res = check_execution_constraints(buy_dec, hypo_ctx, snapshot=None)
    assert hypo_res.status == ExecutionCheckStatus.BLOCKED
    assert hypo_res.is_hypothetical is True

    snapshot = AccountPositionsSnapshot(
        account_id=uuid.uuid4(),
        account_name="模拟盘",
        mode="SIMULATION",
        account_version=5,
        cash=Decimal(100000),
        positions=[
            AccountValuationPosition(
                stock_code="600519",
                quantity=100,
                average_cost=Decimal(1000),
                remaining_total_cost=Decimal(100000),
                current_price=Decimal(1000),
                market_value=Decimal(100000),
                unrealized_pnl=Decimal(0),
                unrealized_pnl_pct=Decimal(0),
                position_pct=Decimal(50),
                sellable_shares=40,
            )
        ],
        total_market_value=Decimal(100000),
        total_equity=Decimal(200000),
        valuation_complete=True,
    )
    acc_ctx = StockHoldingContext(
        stock_code="600519",
        is_holding=True,
        holding_shares=100,
        source="ACCOUNT",
        account_id=str(snapshot.account_id),
        account_version=5,
    )

    res_buy_ok = check_execution_constraints(buy_dec, acc_ctx, snapshot)
    assert res_buy_ok.status == ExecutionCheckStatus.PASSED
    assert res_buy_ok.required_cash == Decimal("20000.00000000")
    assert res_buy_ok.account_version_at_check == 5

    reduce_dec = FinalArbitrationDecision(
        stock_code="600519",
        current_price=2000.0,
        rating=RatingAction.REDUCE,
        recommended_position_pct=25.0,
        exit_price_low=1900.0,
        exit_price_high=2050.0,
        executive_summary="建议减持",
    )
    res_reduce_blocked = check_execution_constraints(reduce_dec, acc_ctx, snapshot)
    assert res_reduce_blocked.status == ExecutionCheckStatus.BLOCKED
    assert res_reduce_blocked.required_reduction_shares == 50
    assert res_reduce_blocked.sellable_shares == 40


def test_execution_constraints_hold_passes_without_false_liquidation():
    """HOLD 评级在可卖股数为 0 或仓位为空时直接放行，不误判为清仓校验。"""
    snapshot = AccountPositionsSnapshot(
        account_id=uuid.uuid4(),
        account_name="模拟盘",
        mode="SIMULATION",
        account_version=6,
        cash=Decimal(50000),
        positions=[
            AccountValuationPosition(
                stock_code="600519",
                quantity=100,
                average_cost=Decimal(1400),
                remaining_total_cost=Decimal(140000),
                current_price=Decimal(1469),
                market_value=Decimal(146900),
                unrealized_pnl=Decimal(6900),
                unrealized_pnl_pct=Decimal("4.93"),
                position_pct=Decimal("74.61"),
                sellable_shares=0,
            )
        ],
        total_market_value=Decimal(146900),
        total_equity=Decimal(196900),
        valuation_complete=True,
    )
    acc_ctx = StockHoldingContext(
        stock_code="600519",
        is_holding=True,
        holding_shares=100,
        source="ACCOUNT",
        account_id=str(snapshot.account_id),
        account_version=6,
    )

    hold_null = FinalArbitrationDecision(
        stock_code="600519",
        current_price=1469.0,
        rating=RatingAction.HOLD,
        recommended_position_pct=None,
        stop_loss_price=1446.87,
        target_profit_price=1500.0,
        executive_summary="维持现有持仓",
    )
    res_null = check_execution_constraints(hold_null, acc_ctx, snapshot)
    assert res_null.status == ExecutionCheckStatus.PASSED
    assert "维持现有持仓" in res_null.reasons[0]

    hold_zero_legacy = hold_null.model_copy(update={"recommended_position_pct": 0.0})
    res_zero = check_execution_constraints(hold_zero_legacy, acc_ctx, snapshot)
    assert res_zero.status == ExecutionCheckStatus.PASSED


def test_aggregate_cash_constraints_blocks_combined_overspend():
    """多标的各自现金足够但合并增配超出可用资金时统一标为阻断。"""

    def _arb(code: str, req_cash: Decimal) -> ArbitrationResult:
        return ArbitrationResult(
            stock_code=code,
            bundle=_dummy_bundle(code),
            debate_record=FullDebateRecord(
                stock_code=code,
                rounds=[DebateRound(round_num=1, bull_statement="好", bear_statement="一般")],
                memo=DebateMemo(
                    stock_code=code,
                    bullish_arguments=["业绩稳健"],
                    bearish_arguments=["估值偏高"],
                    dominant_side="BULL_DOMINANT",
                    debate_verdict="偏多",
                ),
            ),
            decision=FinalArbitrationDecision(
                stock_code=code,
                current_price=10.0,
                rating=RatingAction.BUY,
                recommended_position_pct=40.0,
                entry_price_low=9.5,
                entry_price_high=10.0,
                stop_loss_price=9.0,
                target_profit_price=12.0,
                executive_summary="买入",
            ),
            holding_context=StockHoldingContext(stock_code=code, is_holding=False, source="ACCOUNT"),
            execution_check=ExecutionCheckResult(
                status=ExecutionCheckStatus.PASSED,
                reasons=["单标校验通过"],
                required_cash=req_cash,
                available_cash=Decimal(100000),
            ),
        )

    reports = [_arb("600519", Decimal(60000)), _arb("000001", Decimal(60000))]
    check_aggregate_cash_constraints(reports, available_cash=Decimal(100000))

    assert all(r.execution_check.status == ExecutionCheckStatus.BLOCKED for r in reports)
    assert "多标的合并增配" in reports[0].execution_check.reasons[0]
