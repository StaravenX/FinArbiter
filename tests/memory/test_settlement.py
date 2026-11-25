"""观察日历、建议侧/执行侧结算与防穿越时间戳测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.memory.schema import (
    ActualExecutionStatus,
    AdviceOutcome,
    AdviceSettlementStatus,
    MemoryStatus,
)
from fin_arbiter.memory.settlement import (
    SHANGHAI,
    calculate_available_at,
    compute_trading_calendar_timeline,
    determine_memory_status,
    evaluate_actual_execution,
    evaluate_advice_settlement,
)
from fin_arbiter.records.models import DecisionArchive


def _stamp(day: int, hour: int = 15, minute: int = 0) -> datetime:
    return datetime(2026, 4, day, hour, minute, tzinfo=SHANGHAI)


def _sample_decision(rating: str = "BUY") -> DecisionArchive:
    return DecisionArchive(
        id=uuid.uuid4(),
        research_id=uuid.uuid4(),
        ordinal=0,
        stock_code="600519",
        rating=rating,
        dates={"trade_date": "2026-04-17"},
        report_payload={
            "decision": {
                "rating": rating,
                "entry_price_low": 9,
                "entry_price_high": 11,
            }
        },
    )


def _sample_sim_run(decision_id: uuid.UUID, *, complete: bool = True, end_date: str = "2026-04-24") -> BacktestRun:
    return BacktestRun(
        id=uuid.uuid4(),
        mode="DECISION_SIMULATION",
        frozen_input={
            "request": {
                "decision_ids": [str(decision_id)],
                "start_date": "2026-04-20",
                "end_date": end_date,
                "data_bundle": {
                    "bars": [
                        {
                            "stock_code": "600519",
                            "trade_date": "2026-04-24",
                            "close_price": "11",
                            "close_available_at": _stamp(24, 15, 5).isoformat(),
                        }
                    ]
                },
            }
        },
        result_payload={
            "performance": {"is_complete": complete, "total_return": "0.10", "max_drawdown": "0.02", "total_fees": "5"},
            "daily_equity": [{"total_equity": "10000", "total_market_value": "3000"}],
            "orders": [],
        },
        created_at=_stamp(25),
    )


def test_trading_calendar_skips_weekends_and_statutory_holidays():
    # 开盘前 (09:00 CST) -> 当日 2026-04-20 即为观察首日
    s1, d1, due1 = compute_trading_calendar_timeline(datetime(2026, 4, 20, 9, 0, tzinfo=SHANGHAI), 5)
    assert s1 == date(2026, 4, 20)
    assert d1 == date(2026, 4, 24)
    assert due1 == datetime(2026, 4, 24, 15, 0, tzinfo=SHANGHAI).astimezone(UTC)

    # 五一假期前夕收盘后 -> 跳过 2026-05-01 ~ 05-05 休市
    s2, d2, _ = compute_trading_calendar_timeline(datetime(2026, 4, 30, 15, 30, tzinfo=SHANGHAI), 2)
    assert s2 == date(2026, 5, 6)
    assert d2 == date(2026, 5, 7)


def test_advice_settlement_coverage_and_watch_outcome():
    dec = _sample_decision("BUY")
    run = _sample_sim_run(dec.id)
    res, gaps, avail_at = evaluate_advice_settlement(dec, run, date(2026, 4, 20), date(2026, 4, 24))
    assert res.status == AdviceSettlementStatus.SETTLED
    assert res.outcome == AdviceOutcome.PROFIT
    assert res.simulated_return_pct == Decimal("10.00")
    assert gaps == []
    assert avail_at == _stamp(24, 15, 5).astimezone(UTC)

    # 回测区间未覆盖完整观察期 -> INSUFFICIENT_DATA
    short_run = _sample_sim_run(dec.id, end_date="2026-04-23")
    res_short, gaps_short, _ = evaluate_advice_settlement(
        dec, short_run, date(2026, 4, 20), date(2026, 4, 24)
    )
    assert res_short.status == AdviceSettlementStatus.INSUFFICIENT_DATA
    assert gaps_short

    # WATCH 评级标记 WATCH_OBSERVED
    watch_dec = _sample_decision("WATCH")
    watch_res, _, _ = evaluate_advice_settlement(
        watch_dec, _sample_sim_run(watch_dec.id), date(2026, 4, 20), date(2026, 4, 24)
    )
    assert watch_res.outcome == AdviceOutcome.WATCH_OBSERVED
    assert watch_res.position_exposure_pct == Decimal(0)


def test_actual_execution_reversal_and_mixed_attribution():
    dec = _sample_decision("BUY")
    start_d = date(2026, 4, 20)
    due_at = _stamp(24, 15)

    buy_id = uuid.uuid4()
    buy_trade = {
        "id": str(buy_id),
        "kind": "BUY",
        "quantity": 100,
        "price": "10",
        "fees": "0",
        "occurred_at": _stamp(20, 10).isoformat(),
    }
    sell_trade = {
        "id": str(uuid.uuid4()),
        "kind": "SELL",
        "quantity": 100,
        "price": "12",
        "fees": "5",
        "occurred_at": _stamp(21, 10).isoformat(),
    }
    rev = {
        "id": str(uuid.uuid4()),
        "kind": "REVERSAL",
        "reverses_entry_id": str(buy_id),
        "occurred_at": _stamp(23, 10).isoformat(),
    }

    # 已被冲正 -> NOT_EXECUTED
    act_rev, _ = evaluate_actual_execution([buy_trade, rev], None, dec, start_d, due_at, _stamp(25))
    assert act_rev.status == ActualExecutionStatus.NOT_EXECUTED

    # 有成交无回放 -> INSUFFICIENT_DATA
    act_no_replay, _ = evaluate_actual_execution([buy_trade], None, dec, start_d, due_at, _stamp(25))
    assert act_no_replay.status == ActualExecutionStatus.INSUFFICIENT_DATA

    # 回放中包含非该 decision_id 的混合持仓 -> 拒绝摊派盈亏
    mixed_replay = BacktestRun(
        id=uuid.uuid4(),
        mode="LEDGER_REPLAY",
        frozen_input={
            "sources": {
                "entries": [
                    {"stock_code": "600519", "decision_id": None},
                    {"stock_code": "600519", "decision_id": str(dec.id)},
                ]
            }
        },
        result_payload={"performance": {"total_pnl": "195"}},
        created_at=_stamp(25),
    )
    act_mixed, mixed_gaps = evaluate_actual_execution(
        [buy_trade, sell_trade], mixed_replay, dec, start_d, due_at, _stamp(25)
    )
    assert act_mixed.status == ActualExecutionStatus.INSUFFICIENT_DATA
    assert act_mixed.attributed_pnl is None
    assert any("歧义" in g for g in mixed_gaps)

    # 纯净关联成交可精确核算归因盈亏 (1200 - 1000 - 5 = 195.00)
    clean_replay = BacktestRun(
        id=uuid.uuid4(),
        mode="LEDGER_REPLAY",
        frozen_input={
            "sources": {"entries": [{"stock_code": "600519", "decision_id": str(dec.id)}]}
        },
        result_payload={"performance": {"total_pnl": "195"}},
        created_at=_stamp(25),
    )
    act_clean, _ = evaluate_actual_execution(
        [buy_trade, sell_trade], clean_replay, dec, start_d, due_at, _stamp(25)
    )
    assert act_clean.status == ActualExecutionStatus.SETTLED
    assert act_clean.attributed_pnl == Decimal("195.00")


def test_memory_status_and_pit_available_at():
    dec = _sample_decision("BUY")
    advice_ok, _, avail = evaluate_advice_settlement(
        dec, _sample_sim_run(dec.id), date(2026, 4, 20), date(2026, 4, 24)
    )
    due = _stamp(24, 15).astimezone(UTC)
    assert determine_memory_status(due, advice_ok, due - timedelta(minutes=1)) == MemoryStatus.PENDING
    assert determine_memory_status(due, advice_ok, due + timedelta(minutes=1)) == MemoryStatus.SETTLED

    assert calculate_available_at(due, avail, _stamp(24, 15, 1).astimezone(UTC)) == avail
