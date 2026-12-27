"""观察日历、建议侧/执行侧结算与防穿越时间戳测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.memory import classify_advice_outcome
from fin_arbiter.memory.schema import (
    ActualExecutionResult,
    ActualExecutionStatus,
    AdviceEvaluationResult,
    AdviceOutcome,
    AdviceSettlementStatus,
    MemoryStatus,
    SettlementTrigger,
)
from fin_arbiter.memory.settlement import (
    SHANGHAI,
    calculate_available_at,
    compute_trading_calendar_timeline,
    detect_early_settlement,
    determine_memory_status,
    evaluate_actual_execution,
    evaluate_advice_settlement,
    evaluate_reflection_gate,
    resolve_observation_days,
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


def test_trading_calendar_dynamic_fallback_for_out_of_range_years(monkeypatch):
    from fin_arbiter.memory.settlement import is_exchange_trading_day
    from fin_arbiter.research.data.akshare_fallback import akshare_fallback_client

    # 2028 年元旦补休由动态日历识别为非交易日，次日正常开市
    fake_days = frozenset({date(2028, 1, 4), date(2028, 1, 5)})
    monkeypatch.setattr(
        akshare_fallback_client,
        "fetch_sse_trading_calendar",
        lambda: (fake_days, date(2028, 1, 1), date(2028, 12, 31)),
    )
    assert is_exchange_trading_day(date(2028, 1, 3)) is False
    assert is_exchange_trading_day(date(2028, 1, 4)) is True

    # 离线获取失败时安全回退工作日规则
    monkeypatch.setattr(akshare_fallback_client, "fetch_sse_trading_calendar", lambda: None)
    assert is_exchange_trading_day(date(2028, 1, 3)) is True
    assert is_exchange_trading_day(date(2028, 1, 1)) is False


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


def test_resolve_observation_days_maps_holding_horizon():
    for horizon, expected in (("SHORT_TERM", 10), ("MEDIUM_TERM", 30), ("LONG_TERM", 60)):
        dec = _sample_decision("BUY")
        dec.report_payload["decision"]["holding_horizon"] = horizon
        assert resolve_observation_days(dec) == expected

    no_horizon_dec = _sample_decision("WATCH")
    assert resolve_observation_days(no_horizon_dec) == 30
    assert resolve_observation_days(no_horizon_dec, override_days=7) == 7


def test_watch_missed_opportunity_vs_watch_observed():
    start_d, due_d = date(2026, 4, 20), date(2026, 4, 24)
    watch_dec = _sample_decision("WATCH")
    watch_dec.report_payload["decision"]["current_price"] = 100.0
    watch_dec.report_payload["bundle"] = {"technical_fact": {"atr_14": 3.0, "current_price": 100.0}}

    rally_run = _sample_sim_run(watch_dec.id)
    rally_run.frozen_input["request"]["data_bundle"]["bars"] = [
        {
            "stock_code": "600519",
            "trade_date": "2026-04-24",
            "open_price": "101",
            "close_price": "116",
            "close_available_at": _stamp(24, 15, 5).isoformat(),
        }
    ]
    res_missed, _, _ = evaluate_advice_settlement(
        watch_dec, rally_run, start_d, due_d, benchmark_return_pct=Decimal("2.00")
    )
    assert res_missed.outcome == AdviceOutcome.MISSED_OPPORTUNITY
    assert res_missed.stock_return_pct == Decimal("16.00")
    assert res_missed.excess_return_pct == Decimal("14.00")
    assert res_missed.volatility_multiple == Decimal("5.33")
    need_ref, reasons = evaluate_reflection_gate(
        watch_dec, res_missed, ActualExecutionResult(status=ActualExecutionStatus.NOT_EXECUTED, has_linked_trades=False, narrative="")
    )
    assert need_ref is True
    assert reasons

    # 小幅上涨跑输大盘仍记为空仓观望达标
    mild_run = _sample_sim_run(watch_dec.id)
    mild_run.frozen_input["request"]["data_bundle"]["bars"][0]["close_price"] = "104"
    res_ok, _, _ = evaluate_advice_settlement(
        watch_dec, mild_run, start_d, due_d, benchmark_return_pct=Decimal("5.00")
    )
    assert res_ok.outcome == AdviceOutcome.WATCH_OBSERVED


def test_early_settlement_triggers_and_add_on_buy_coexistence():
    dec = _sample_decision("BUY")
    dec.report_payload["decision"].update({"stop_loss_price": 9.2, "target_profit_price": 12.5})
    start_d, due_d, due_at = date(2026, 4, 20), date(2026, 4, 24), _stamp(24, 15).astimezone(UTC)

    # 1. 实盘清仓优先触发提前结算
    trades = [
        {"id": "b1", "kind": "BUY", "quantity": 200, "price": "10", "occurred_at": _stamp(20, 10).isoformat()},
        {"id": "s1", "kind": "SELL", "quantity": 200, "price": "10.5", "occurred_at": _stamp(21, 14).isoformat()},
    ]
    trig_liq, end_liq, _ = detect_early_settlement(
        dec, start_d, due_d, due_at, linked_trades=trades, cutoff_time=_stamp(25)
    )
    assert trig_liq == SettlementTrigger.ACTUAL_LIQUIDATION
    assert end_liq == date(2026, 4, 21)

    # 2. 后续加仓 BUY 与部分 REDUCE 不触发提前结算；明确清仓/规避触发 STRATEGY_EXIT
    add_on = [{"rating": "BUY", "recommended_position_pct": 25, "completed_at": _stamp(21, 16)}]
    partial_reduce = [{"rating": "REDUCE", "recommended_position_pct": 10, "completed_at": _stamp(22, 16)}]
    assert detect_early_settlement(dec, start_d, due_d, due_at, subsequent_exit_decisions=add_on, cutoff_time=_stamp(25))[0] == SettlementTrigger.MATURITY
    assert detect_early_settlement(dec, start_d, due_d, due_at, subsequent_exit_decisions=partial_reduce, cutoff_time=_stamp(25))[0] == SettlementTrigger.MATURITY

    clear_exit = [{"rating": "REDUCE", "recommended_position_pct": 0, "completed_at": _stamp(22, 16)}]
    trig_exit, end_exit, _ = detect_early_settlement(
        dec, start_d, due_d, due_at, subsequent_exit_decisions=clear_exit, cutoff_time=_stamp(25)
    )
    assert trig_exit == SettlementTrigger.STRATEGY_EXIT
    assert end_exit == date(2026, 4, 22)

    # 3. 止损与止盈触发
    stop_bars = [
        {"stock_code": "600519", "trade_date": "2026-04-21", "low_price": "9.10", "high_price": "10.2", "close_price": "9.3", "close_available_at": _stamp(21, 15).isoformat()},
    ]
    trig_stop, end_stop, _ = detect_early_settlement(dec, start_d, due_d, due_at, obs_bars=stop_bars, cutoff_time=_stamp(25))
    assert trig_stop == SettlementTrigger.STOP_LOSS_HIT
    assert end_stop == date(2026, 4, 21)

    tp_bars = [
        {"stock_code": "600519", "trade_date": "2026-04-22", "low_price": "10.0", "high_price": "12.8", "close_price": "12.6", "close_available_at": _stamp(22, 15).isoformat()},
    ]
    trig_tp, end_tp, _ = detect_early_settlement(dec, start_d, due_d, due_at, obs_bars=tp_bars, cutoff_time=_stamp(25))
    assert trig_tp == SettlementTrigger.TARGET_PROFIT_HIT
    assert end_tp == date(2026, 4, 22)


def test_reflection_gate_atr_high_vol_vs_low_vol_and_execution_deviation():
    dec = _sample_decision("BUY")
    no_trade = ActualExecutionResult(status=ActualExecutionStatus.NOT_EXECUTED, has_linked_trades=False, narrative="")

    # 同样亏损 -3.5%：高波科技 (ATR 6%) 属常态波动不触发；低波红利 (ATR 1.2%) 超 2.5x ATR 触发
    tech_adv = AdviceEvaluationResult(
        status=AdviceSettlementStatus.SETTLED,
        outcome=AdviceOutcome.LOSS,
        simulated_return_pct=Decimal("-3.50"),
        atr_pct_baseline=Decimal("6.00"),
        volatility_multiple=Decimal("0.58"),
        narrative="mild loss",
    )
    need_tech, _ = evaluate_reflection_gate(dec, tech_adv, no_trade)
    assert need_tech is False

    div_adv = tech_adv.model_copy(update={"atr_pct_baseline": Decimal("1.20"), "volatility_multiple": Decimal("2.92")})
    need_div, div_reasons = evaluate_reflection_gate(dec, div_adv, no_trade)
    assert need_div is True
    assert any("ATR" in r for r in div_reasons)

    # 实际亏损达到 -5% 或盘中最大回撤达到 8% 触发深度复盘
    deep_loss_adv = tech_adv.model_copy(update={"simulated_return_pct": Decimal("-6.20"), "volatility_multiple": Decimal("1.03")})
    need_loss, loss_reasons = evaluate_reflection_gate(dec, deep_loss_adv, no_trade)
    assert need_loss is True
    assert any("显著亏损" in r for r in loss_reasons)

    deep_dd_adv = tech_adv.model_copy(
        update={
            "simulated_return_pct": Decimal("-2.00"),
            "max_drawdown_pct": Decimal("9.50"),
            "volatility_multiple": Decimal("0.33"),
        }
    )
    need_dd, dd_reasons = evaluate_reflection_gate(dec, deep_dd_adv, no_trade)
    assert need_dd is True
    assert any("最大回撤" in r for r in dd_reasons)

    # 普通按计划止盈（未达极端涨幅）不无条件触发复盘；减仓成功规避 >=5% 下跌对称触发
    tp_adv = AdviceEvaluationResult(
        status=AdviceSettlementStatus.SETTLED,
        outcome=AdviceOutcome.PROFIT,
        simulated_return_pct=Decimal("9.50"),
        atr_pct_baseline=Decimal("5.00"),
        volatility_multiple=Decimal("1.90"),
        settlement_trigger=SettlementTrigger.TARGET_PROFIT_HIT,
        narrative="tp hit",
    )
    assert evaluate_reflection_gate(dec, tp_adv, no_trade)[0] is False

    reduce_dec = _sample_decision("REDUCE")
    reduce_saved = AdviceEvaluationResult(
        status=AdviceSettlementStatus.SETTLED,
        outcome=AdviceOutcome.PROFIT,
        simulated_return_pct=Decimal("-6.00"),
        stock_return_pct=Decimal("-6.00"),
        narrative="avoided drop",
    )
    assert evaluate_reflection_gate(reduce_dec, reduce_saved, no_trade)[0] is True

    # 标的跌幅超 5% 且模拟组合收益受现金稀释落在死区内时，REDUCE 仍判 PROFIT 并触发反思门控
    diluted_outcome, _ = classify_advice_outcome(
        "REDUCE",
        Decimal("-0.15"),
        Decimal("0.20"),
        None,
        stock_return_pct=Decimal("-6.50"),
    )
    assert diluted_outcome == AdviceOutcome.PROFIT
    reduce_diluted = AdviceEvaluationResult(
        status=AdviceSettlementStatus.SETTLED,
        outcome=diluted_outcome,
        simulated_return_pct=Decimal("-0.15"),
        stock_return_pct=Decimal("-6.50"),
        narrative="diluted reduce",
    )
    assert evaluate_reflection_gate(reduce_dec, reduce_diluted, no_trade)[0] is True

    # STRONG_BUY 反向亏损与高滑点均触发门控
    sb_dec = _sample_decision("STRONG_BUY")
    mild_loss = AdviceEvaluationResult(
        status=AdviceSettlementStatus.SETTLED,
        outcome=AdviceOutcome.LOSS,
        simulated_return_pct=Decimal("-2.00"),
        narrative="small loss",
    )
    assert evaluate_reflection_gate(sb_dec, mild_loss, no_trade)[0] is True

    win_adv = AdviceEvaluationResult(
        status=AdviceSettlementStatus.SETTLED,
        outcome=AdviceOutcome.PROFIT,
        simulated_return_pct=Decimal("4.00"),
        narrative="win",
    )
    high_slip = ActualExecutionResult(
        status=ActualExecutionStatus.SETTLED,
        has_linked_trades=True,
        slippage_pct=Decimal("3.50"),
        narrative="slippage",
    )
    need_slip, slip_reasons = evaluate_reflection_gate(dec, win_adv, high_slip)
    assert need_slip is True
    assert any("滑点" in r for r in slip_reasons)


def test_classify_advice_outcome_public_export():
    outcome, narrative = classify_advice_outcome("BUY", Decimal("5.00"), Decimal("1.00"), None)
    assert outcome == AdviceOutcome.PROFIT
    assert "5.00%" in narrative

    reduce_drop, _ = classify_advice_outcome("REDUCE", Decimal("-8.50"), Decimal("-10.00"), None)
    assert reduce_drop == AdviceOutcome.PROFIT

    reduce_rally, _ = classify_advice_outcome("REDUCE", Decimal("12.00"), Decimal("-1.00"), None)
    assert reduce_rally == AdviceOutcome.LOSS

    # 0.5% 窄幅死区判定为 BREAK_EVEN
    assert classify_advice_outcome("BUY", Decimal("0.20"), Decimal("-0.50"), None)[0] == AdviceOutcome.BREAK_EVEN
    assert classify_advice_outcome("HOLD", Decimal("-0.49"), Decimal("-1.00"), None)[0] == AdviceOutcome.BREAK_EVEN
    assert classify_advice_outcome("REDUCE", Decimal("0.20"), Decimal("-0.50"), None)[0] == AdviceOutcome.BREAK_EVEN
    assert classify_advice_outcome("REDUCE", Decimal("-0.50"), Decimal("-1.00"), None)[0] == AdviceOutcome.PROFIT
    assert classify_advice_outcome("BUY", Decimal("0.50"), Decimal("-0.50"), None)[0] == AdviceOutcome.PROFIT
