"""离线回测引擎、A 股交易规则、企业行动与防前视偏差测试。"""

from __future__ import annotations

import copy
import uuid
from datetime import UTC, date
from decimal import Decimal

import pytest
from pydantic import ValidationError

from fin_arbiter.backtest.data import IndexedDataBundle, PITViolationError, resolve_signal_time
from fin_arbiter.backtest.engine import run_backtest
from fin_arbiter.backtest.schema import BacktestDataBundle, BacktestMode
from tests.backtest.conftest import bundle_dict, stamp


def _decision(rating="BUY", pct=30, at=None, code="600519", **kw):
    value = {
        "id": uuid.uuid5(uuid.NAMESPACE_DNS, str((rating, pct, at, code))),
        "stock_code": code,
        "rating": rating,
        "signal_available_at": at or stamp(19, 18),
        "report_payload": {
            "decision": {
                "rating": rating,
                "recommended_position_pct": pct,
                "entry_price_low": 1,
                "entry_price_high": 100,
                "exit_price_low": 1,
                "exit_price_high": 100,
            }
        },
    }
    value.update(kw)
    return value


def _simulate(bundle=None, decisions=None, cash="10000", positions=None, start=20, end=24):
    parsed = BacktestDataBundle.model_validate(bundle or bundle_dict())
    return run_backtest(
        IndexedDataBundle(parsed),
        BacktestMode.DECISION_SIMULATION,
        initial_cash=Decimal(cash),
        initial_positions=positions or [],
        decisions=decisions if decisions is not None else [_decision()],
        start_date=date(2026, 4, start),
        end_date=date(2026, 4, end),
    )


def _entry(seq, kind, day=20, hour=10, **kw):
    return {
        "id": uuid.UUID(int=seq),
        "sequence": seq,
        "kind": kind,
        "fees": Decimal(0),
        "occurred_at": stamp(day, hour),
        **kw,
    }


def _ledger(entries, bundle=None, start=20):
    return run_backtest(
        IndexedDataBundle(BacktestDataBundle.model_validate(bundle or bundle_dict())),
        BacktestMode.LEDGER_REPLAY,
        raw_entries=entries,
        start_date=date(2026, 4, start),
        end_date=date(2026, 4, 24),
    )


def _position(qty=1000, code="600519"):
    return {"stock_code": code, "quantity": qty, "cost_price": Decimal(10)}


def _action(**kw):
    data = {
        "action_id": "dividend-1",
        "stock_code": "600519",
        "action_type": "CASH_DIVIDEND",
        "announcement_at": stamp(17, 8),
        "record_date": date(2026, 4, 20),
        "ex_date": date(2026, 4, 21),
        "payable_date": date(2026, 4, 23),
        "cash_dividend_per_share": "1",
        "stock_split_ratio": "0",
        "source_version": "synthetic-action-v1",
    }
    data.update(kw)
    return data


def _with_dividend():
    bundle = bundle_dict()
    bundle["corporate_actions"] = [_action()]
    for bar in bundle["bars"]:
        if bar["stock_code"] == "600519" and bar["trade_date"] >= date(2026, 4, 21):
            bar.update(
                open_price=Decimal(9),
                close_price=Decimal(9),
                limit_down_price=Decimal("8.1"),
                limit_up_price=Decimal("9.9"),
            )
    return bundle


def test_target_position_pct_and_incremental_execution():
    result = _simulate()
    assert result.orders[0].target_amount == Decimal(3000)
    assert result.orders[0].executed_quantity == 300
    assert result.orders[0].executed_at == stamp(20, 9, 30)

    same = _simulate(cash="7000", positions=[_position(300)])
    assert same.orders[0].rejection_reason == "NO_ADJUSTMENT"

    reduction = _simulate(decisions=[_decision("REDUCE", 10)], cash="0", positions=[_position()])
    assert reduction.orders[0].executed_quantity == 900
    assert reduction.daily_equity[0].positions[0].quantity == 100


def test_multi_symbol_cash_competition_and_later_signal_supersedes():
    signals = [_decision(pct=100), _decision(pct=100, code="000001")]
    a = _simulate(decisions=signals, cash="5000")
    b = _simulate(decisions=list(reversed(signals)), cash="5000")
    assert a.orders == b.orders
    assert a.orders[0].stock_code == "000001"
    assert a.daily_equity[0].cash == 0

    superseded = _simulate(decisions=[_decision(at=stamp(18, 12)), _decision(at=stamp(19, 12))])
    assert superseded.orders[0].rejection_reason == "SUPERSEDED_BY_LATER_SIGNAL"
    assert superseded.orders[1].executed_quantity == 300


@pytest.mark.parametrize("rating", ["WATCH", "HOLD"])
def test_no_action_does_not_liquidate(rating):
    result = _simulate(decisions=[_decision(rating, 0)], cash="0", positions=[_position()])
    assert not result.orders
    assert result.daily_equity[-1].positions[0].quantity == 1000


def test_high_risk_avoid_and_blocked_source_handling():
    result = _simulate(decisions=[_decision("HIGH_RISK_AVOID", 0)], cash="0", positions=[_position()])
    assert result.orders[0].executed_quantity == 1000

    bad = _simulate(decisions=[_decision(report_payload={"target_position": ".3"})])
    assert bad.orders[0].rejection_reason == "INVALID_ARCHIVED_DECISION"

    blocked_dec = _decision()
    blocked_dec["report_payload"]["execution_check"] = {"status": "BLOCKED"}
    assert _simulate(decisions=[blocked_dec]).orders[0].rejection_reason == "SOURCE_EXECUTION_BLOCKED"


def test_intraday_signal_cannot_see_same_day_close():
    bundle = bundle_dict()
    signals = [_decision(at=stamp(20, 10), code="000001")]
    a = _simulate(bundle, signals, cash="10000", positions=[_position()])
    changed = copy.deepcopy(bundle)
    for bar in changed["bars"]:
        if bar["trade_date"] == date(2026, 4, 20):
            bar.update(close_price=Decimal(100), high_price=Decimal(1000), low_price=Decimal(1), volume=0)
    b = _simulate(changed, signals, cash="10000", positions=[_position()])
    assert a.orders == b.orders
    assert a.orders[0].order_date == date(2026, 4, 21)
    assert a.orders[0].target_amount == Decimal(6000)


def test_weekend_and_utc_signal_maps_to_next_trading_day():
    result = _simulate(decisions=[_decision(at=stamp(17, 23))])
    assert result.orders[0].order_date == date(2026, 4, 20)
    same_instant = _decision(at=stamp(17, 23).astimezone(UTC))
    assert _simulate(decisions=[same_instant]).orders[0].order_date == date(2026, 4, 20)


@pytest.mark.parametrize(
    "mutation,reason",
    [
        ({"is_suspended": True}, "SUSPENDED"),
        ({"open_price": Decimal(11)}, "LIMIT_UP_RESTRICTED"),
        ({"open_available_at": stamp(20, 10)}, "MARKET_DATA_MISSING"),
    ],
)
def test_open_eligibility(mutation, reason):
    bundle = bundle_dict()
    for bar in bundle["bars"]:
        if bar["stock_code"] == "600519" and bar["trade_date"] == date(2026, 4, 20):
            bar.update(mutation)
    assert _simulate(bundle).orders[0].rejection_reason == reason


def test_future_published_rule_and_slippage_bounds():
    bundle = bundle_dict()
    bundle["rules"][0]["published_at"] = stamp(21)
    assert _simulate(bundle).orders[0].rejection_reason == "RULE_NOT_FOUND"

    bundle = bundle_dict()
    bundle["fee_schedule"]["buy_slippage_bps"] = "2000"
    assert _simulate(bundle).orders[0].rejection_reason == "SLIPPAGE_OUT_OF_BOUNDS"


def test_price_range_and_fee_conservation():
    signal = _decision()
    signal["report_payload"]["decision"]["entry_price_low"] = 11
    assert _simulate(decisions=[signal]).orders[0].rejection_reason == "PRICE_OUT_OF_RANGE"

    bundle = bundle_dict()
    bundle["fee_schedule"].update(
        commission_rate=".001", min_commission="5", transfer_fee_rate=".0001"
    )
    insufficient = _simulate(bundle, [_decision(pct=100)], cash="1000")
    assert insufficient.orders[0].rejection_reason == "INSUFFICIENT_FUNDS"

    filled = _simulate(bundle, [_decision(pct=100)], cash="2000")
    order = filled.orders[0]
    assert order.executed_quantity == 100
    assert order.executed_fees == Decimal("5.10")
    assert filled.daily_equity[0].cash == Decimal("994.90")
    assert filled.daily_equity[0].nav == Decimal("0.99745000")
    assert filled.performance.total_pnl == Decimal("-5.10")


def test_odd_lots_on_full_exit_and_t_plus_sessions():
    partial = _simulate(decisions=[_decision("REDUCE", 30)], cash="0", positions=[_position(150)])
    assert partial.orders[0].executed_quantity == 100

    full = _simulate(decisions=[_decision("HIGH_RISK_AVOID", 0)], cash="0", positions=[_position(150)])
    assert full.orders[0].executed_quantity == 150

    bundle = bundle_dict()
    bundle["rules"][0]["t_plus"] = 2
    buys = _decision(at=stamp(16, 18), pct=100)
    sell = _decision("HIGH_RISK_AVOID", 0, at=stamp(17, 18))
    res = _simulate(bundle, [buys, sell], start=17)
    assert res.orders[0].order_date == date(2026, 4, 17)
    assert res.orders[1].rejection_reason == "T_PLUS_RESTRICTED"


def test_selling_cannot_make_cash_negative():
    bundle = bundle_dict()
    bundle["fee_schedule"]["min_commission"] = "5000"
    result = _simulate(bundle, [_decision("HIGH_RISK_AVOID", 0)], cash="0", positions=[_position(100)])
    assert result.orders[0].rejection_reason == "INSUFFICIENT_FUNDS"
    assert result.daily_equity[0].cash == 0


def test_ledger_replay_warmup_reversal_and_diagnostics():
    entries = [
        _entry(1, "DEPOSIT", day=18, amount=Decimal(10000)),
        _entry(2, "BUY", stock_code="600519", quantity=100, price=Decimal(10)),
        # 违反步长 50 股仍保留实际成交并产生诊断告警
        _entry(3, "BUY", day=21, stock_code="600519", quantity=50, price=Decimal(10)),
        _entry(4, "REVERSAL", day=22, reverses_entry_id=uuid.UUID(int=3)),
    ]
    warmed = _ledger(entries, start=21)
    assert warmed.daily_equity[0].cash == 9000
    assert warmed.daily_equity[0].positions[0].quantity == 100
    assert warmed.performance.total_trades == 0
    assert _ledger(entries).performance.total_trades == 1

    # 未冲正的违规买入触发 STEP_SIZE_VIOLATION
    unreversed = entries[:3]
    diag = _ledger(unreversed)
    assert any(d.violation_type == "STEP_SIZE_VIOLATION" for d in diag.diagnostics)


def test_dividend_entitlement_survives_sale_before_payment():
    result = _simulate(
        _with_dividend(),
        [_decision("HIGH_RISK_AVOID", 0, at=stamp(20, 16))],
        cash="0",
        positions=[_position(100)],
    )
    assert result.daily_equity[1].cash == 900
    assert result.daily_equity[1].receivable_cash == 100
    assert result.daily_equity[3].cash == 1000
    assert result.performance.total_return == 0
    assert result.performance.total_pnl == 0


def test_split_pending_shares_and_listing_date():
    bundle = bundle_dict()
    bundle["corporate_actions"] = [
        _action(
            action_type="STOCK_SPLIT",
            cash_dividend_per_share="0",
            stock_split_ratio="1",
            listing_date=date(2026, 4, 23),
        )
    ]
    for bar in bundle["bars"]:
        if bar["stock_code"] == "600519" and bar["trade_date"] >= date(2026, 4, 21):
            bar.update(
                open_price=Decimal(5),
                close_price=Decimal(5),
                limit_down_price=Decimal("4.5"),
                limit_up_price=Decimal("5.5"),
            )
    result = _simulate(bundle, [], cash="0", positions=[_position(100)])
    p = result.daily_equity[1].positions[0]
    assert (p.quantity, p.pending_quantity, p.sellable_quantity) == (100, 100, 100)
    assert p.total_cost == 1000
    assert result.daily_equity[1].total_equity == 1000

    p_listed = result.daily_equity[3].positions[0]
    assert (p_listed.quantity, p_listed.pending_quantity, p_listed.sellable_quantity) == (200, 0, 200)
    assert p_listed.total_cost == 1000
    assert result.performance.total_return == 0


def test_real_dividend_and_matched_deposit_no_double_credit():
    bundle = _with_dividend()
    bundle["corporate_actions"][0]["matched_ledger_entry_id"] = str(uuid.UUID(int=3))
    rows = [
        _entry(1, "DEPOSIT", amount=Decimal(1000)),
        _entry(2, "BUY", stock_code="600519", quantity=100, price=Decimal(10)),
        _entry(3, "DEPOSIT", day=23, amount=Decimal(100)),
    ]
    result = _ledger(rows, bundle)
    assert result.daily_equity[-1].cash == 100
    assert result.performance.total_return == 0
    assert result.performance.total_dividend_income == 100
    assert result.daily_equity[3].external_cashflow == 0


@pytest.mark.parametrize("reason", ["missing", "unsupported", "fractional"])
def test_data_gaps_prevent_publishing_complete_return(reason):
    bundle = bundle_dict()
    if reason == "missing":
        bundle["bars"] = [
            b
            for b in bundle["bars"]
            if not (b["stock_code"] == "600519" and b["trade_date"] == date(2026, 4, 21))
        ]
    elif reason == "unsupported":
        bundle["corporate_actions"] = [_action(action_type="UNSUPPORTED_RIGHTS_ISSUE")]
    else:
        bundle["corporate_actions"] = [
            _action(stock_split_ratio=".001", listing_date=date(2026, 4, 23))
        ]
    result = _simulate(bundle, [], cash="0", positions=[_position(100)])
    assert not result.performance.is_complete
    assert result.performance.total_return is None
    assert result.performance.max_drawdown is None


def test_outside_horizon_signal_expired_and_pit_check():
    result = _simulate(decisions=[_decision(at=stamp(24, 16))])
    assert result.orders[0].status.value == "EXPIRED"

    assert resolve_signal_time({"dates": {"trade_date": "2026-04-19"}}, {"completed_at": stamp(19, 16)}) == stamp(
        19, 16
    ).astimezone(UTC)
    with pytest.raises(PITViolationError, match="晚于研究完成日期"):
        resolve_signal_time({"dates": {"trade_date": "2026-04-20"}}, {"completed_at": stamp(19, 16)})


@pytest.mark.parametrize("bad", ["duplicate", "naive", "negative", "adjusted", "fee_missing"])
def test_data_contract_rejects_invalid_inputs(bad):
    bundle = bundle_dict()
    if bad == "duplicate":
        bundle["calendar"].append(bundle["calendar"][0])
    elif bad == "naive":
        bundle["rules"][0]["published_at"] = stamp(17).replace(tzinfo=None)
    elif bad == "negative":
        bundle["bars"][0]["open_price"] = "-1"
    elif bad == "adjusted":
        bundle["price_basis"] = "QFQ"
    else:
        bundle["fee_schedule"].pop("commission_rate")
    with pytest.raises((ValueError, ValidationError)):
        IndexedDataBundle(BacktestDataBundle.model_validate(bundle))
