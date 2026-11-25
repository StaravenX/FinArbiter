"""观察期交易日历推算、建议侧模拟结算与实际成交归因逻辑。"""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Any

from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.memory.schema import (
    ActualExecutionResult,
    ActualExecutionStatus,
    AdviceEvaluationResult,
    AdviceOutcome,
    AdviceSettlementStatus,
    MemoryStatus,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive

SHANGHAI = timezone(timedelta(hours=8))
_MARKET_OPEN_CST = time(9, 30, 0)
_MARKET_CLOSE_CST = time(15, 0, 0)

# A 股 2024-2027 年周一至周五法定休市日
SSE_STATUTORY_HOLIDAYS: set[date] = {
    date(2024, 1, 1), date(2024, 2, 9), date(2024, 2, 12), date(2024, 2, 13),
    date(2024, 2, 14), date(2024, 2, 15), date(2024, 2, 16), date(2024, 4, 4),
    date(2024, 4, 5), date(2024, 5, 1), date(2024, 5, 2), date(2024, 5, 3),
    date(2024, 6, 10), date(2024, 9, 16), date(2024, 9, 17), date(2024, 10, 1),
    date(2024, 10, 2), date(2024, 10, 3), date(2024, 10, 4), date(2024, 10, 7),
    date(2025, 1, 1), date(2025, 1, 28), date(2025, 1, 29), date(2025, 1, 30),
    date(2025, 1, 31), date(2025, 2, 3), date(2025, 2, 4), date(2025, 4, 4),
    date(2025, 5, 1), date(2025, 5, 2), date(2025, 5, 5), date(2025, 5, 30),
    date(2025, 6, 2), date(2025, 10, 1), date(2025, 10, 2), date(2025, 10, 3),
    date(2025, 10, 6), date(2025, 10, 7), date(2025, 10, 8),
    date(2026, 1, 1), date(2026, 1, 2), date(2026, 2, 16), date(2026, 2, 17),
    date(2026, 2, 18), date(2026, 2, 19), date(2026, 2, 20), date(2026, 4, 6),
    date(2026, 5, 1), date(2026, 5, 4), date(2026, 5, 5), date(2026, 6, 19),
    date(2026, 9, 25), date(2026, 10, 1), date(2026, 10, 2), date(2026, 10, 5),
    date(2026, 10, 6), date(2026, 10, 7),
    date(2027, 1, 1), date(2027, 2, 5), date(2027, 2, 8), date(2027, 2, 9),
    date(2027, 2, 10), date(2027, 2, 11), date(2027, 2, 12), date(2027, 4, 5),
    date(2027, 5, 3), date(2027, 6, 9), date(2027, 9, 15), date(2027, 10, 1),
    date(2027, 10, 4), date(2027, 10, 5), date(2027, 10, 6), date(2027, 10, 7),
}


def is_exchange_trading_day(d: date) -> bool:
    """判断指定公历日期是否为上交所交易日。"""
    return d.weekday() < 5 and d not in SSE_STATUTORY_HOLIDAYS


def get_next_exchange_trading_day(cur_date: date) -> date:
    """获取严格晚于指定日期的下一个上交所交易日。"""
    cand = cur_date + timedelta(days=1)
    while not is_exchange_trading_day(cand):
        cand += timedelta(days=1)
    return cand


def compute_trading_calendar_timeline(
    reference_time: datetime,
    observation_days: int,
) -> tuple[date, date, datetime]:
    """基于研究完成时刻与上交所日历计算观察首日、截止日与到期时刻。"""
    ref_cst = (ensure_utc(reference_time) or reference_time).astimezone(SHANGHAI)
    ref_date = ref_cst.date()
    if is_exchange_trading_day(ref_date) and ref_cst.time() < _MARKET_OPEN_CST:
        first_day = ref_date
    else:
        first_day = get_next_exchange_trading_day(ref_date)

    trading_days = [first_day]
    while len(trading_days) < observation_days:
        trading_days.append(get_next_exchange_trading_day(trading_days[-1]))

    start_date, due_date = trading_days[0], trading_days[-1]
    due_at = datetime.combine(due_date, _MARKET_CLOSE_CST, tzinfo=SHANGHAI).astimezone(UTC)
    return start_date, due_date, due_at


def _classify_advice_outcome(
    rating: str,
    sim_return_pct: Decimal | None,
    max_dd_pct: Decimal | None,
    unfilled_reason: str | None,
) -> tuple[AdviceOutcome, str]:
    if rating in ("WATCH", "HIGH_RISK_AVOID"):
        return (
            AdviceOutcome.WATCH_OBSERVED,
            f"裁决评级为 {rating}，在观察期内保持零仓位防守，记为空仓观望达标（WATCH_OBSERVED）。",
        )
    if rating in ("BUY", "STRONG_BUY"):
        if unfilled_reason:
            return AdviceOutcome.UNEXECUTED, f"裁决评级为 {rating}，建议挂单未成交: {unfilled_reason}。"
        if sim_return_pct is None:
            return AdviceOutcome.UNEXECUTED, f"裁决评级为 {rating}，缺乏有效模拟收益数据。"
        if sim_return_pct > 0:
            return (
                AdviceOutcome.PROFIT,
                f"裁决评级为 {rating}，模拟观察期实现盈利 {sim_return_pct:.2f}%，最大回撤 {max_dd_pct or 0:.2f}%。",
            )
        if sim_return_pct < 0:
            return (
                AdviceOutcome.LOSS,
                f"裁决评级为 {rating}，模拟观察期出现亏损 {sim_return_pct:.2f}%，最大回撤 {max_dd_pct or 0:.2f}%。",
            )
        return AdviceOutcome.BREAK_EVEN, f"裁决评级为 {rating}，模拟观察期收益持平。"
    if rating in ("HOLD", "REDUCE"):
        if sim_return_pct is None:
            return AdviceOutcome.UNEXECUTED, f"裁决评级为 {rating}，未产生模拟收益数据。"
        if sim_return_pct > 0:
            return AdviceOutcome.PROFIT, f"裁决评级为 {rating}，观察期基准跟踪收益 {sim_return_pct:.2f}%。"
        if sim_return_pct < 0:
            return AdviceOutcome.LOSS, f"裁决评级为 {rating}，观察期基准跟踪收益 {sim_return_pct:.2f}%。"
        return AdviceOutcome.BREAK_EVEN, f"裁决评级为 {rating}，观察期基准跟踪收益持平。"
    return AdviceOutcome.UNEXECUTED, f"未知评级 {rating}。"


def evaluate_advice_settlement(
    decision: DecisionArchive,
    backtest_run: BacktestRun | None,
    start_date: date,
    due_date: date,
) -> tuple[AdviceEvaluationResult, list[str], datetime | None]:
    """基于单裁决模拟回测快照核验建议侧收益与风险指标。"""
    if backtest_run is None:
        return (
            AdviceEvaluationResult(
                status=AdviceSettlementStatus.INSUFFICIENT_DATA,
                outcome=AdviceOutcome.INSUFFICIENT_DATA,
                unfilled_reason="缺少单裁决模拟回测结果",
                narrative="缺少关联单裁决模拟回测证据，建议侧保留 INSUFFICIENT_DATA。",
            ),
            ["未关联到单裁决模拟回测记录(DECISION_SIMULATION)"],
            None,
        )

    data_gaps: list[str] = []
    if backtest_run.mode != "DECISION_SIMULATION":
        data_gaps.append(f"回测模式为 {backtest_run.mode}，非 DECISION_SIMULATION")

    frozen_req = (backtest_run.frozen_input or {}).get("request") or {}
    decision_ids_in_run = frozen_req.get("decision_ids") or []
    if len(decision_ids_in_run) != 1 or str(decision_ids_in_run[0]) != str(decision.id):
        data_gaps.append("回测运行必须恰好关联当前单一裁决 ID")

    run_start_str = frozen_req.get("start_date")
    run_end_str = frozen_req.get("end_date")
    if run_start_str and run_end_str:
        run_start = date.fromisoformat(str(run_start_str))
        run_end = date.fromisoformat(str(run_end_str))
        if run_start > start_date or run_end < due_date:
            data_gaps.append(
                f"回测区间 [{run_start}, {run_end}] 未完整覆盖观察期 [{start_date}, {due_date}]"
            )

    latest_data_at: datetime | None = None
    bars = (frozen_req.get("data_bundle") or {}).get("bars") or []
    for b in bars:
        if b.get("stock_code") != decision.stock_code:
            continue
        t_day_raw = b.get("trade_date")
        if not t_day_raw:
            continue
        t_day = date.fromisoformat(str(t_day_raw)[:10])
        if not start_date <= t_day <= due_date:
            continue
        close_avail = b.get("close_available_at")
        if close_avail:
            dt_avail = ensure_utc(datetime.fromisoformat(str(close_avail)))
            if dt_avail is not None and (latest_data_at is None or dt_avail > latest_data_at):
                latest_data_at = dt_avail
        elif b.get("close_price") is not None:
            data_gaps.append(f"交易日 {t_day} 收盘行情缺失可用时间")

    result_payload = backtest_run.result_payload or {}
    perf = result_payload.get("performance") or {}
    if not perf.get("is_complete", False):
        data_gaps.append("回测执行未标记为完全完成")
    if perf.get("data_gaps"):
        data_gaps.extend(perf["data_gaps"])

    if data_gaps:
        return (
            AdviceEvaluationResult(
                status=AdviceSettlementStatus.INSUFFICIENT_DATA,
                outcome=AdviceOutcome.INSUFFICIENT_DATA,
                unfilled_reason="证据不足",
                narrative=f"建议侧回测证据存在缺口: {'; '.join(data_gaps)}。",
            ),
            data_gaps,
            latest_data_at,
        )

    total_return = perf.get("total_return")
    max_dd = perf.get("max_drawdown")
    sim_return_pct = (
        round(Decimal(str(total_return)) * Decimal(100), 2) if total_return is not None else None
    )
    max_dd_pct = round(Decimal(str(max_dd)) * Decimal(100), 2) if max_dd is not None else None
    sim_fees = Decimal(str(perf.get("total_fees") or 0))

    exposures: list[Decimal] = []
    for pt in result_payload.get("daily_equity") or []:
        eq = pt.get("total_equity")
        mv = pt.get("total_market_value") or 0
        if eq and Decimal(str(eq)) > 0:
            exposures.append((Decimal(str(mv)) / Decimal(str(eq))) * Decimal(100))
    exposure_pct = round(sum(exposures) / Decimal(len(exposures)), 2) if exposures else Decimal(0)

    unfilled_reason = next(
        (
            od.get("rejection_reason") or "未成交"
            for od in (result_payload.get("orders") or [])
            if od.get("status") in ("REJECTED", "EXPIRED")
        ),
        None,
    )
    rating = str(decision.rating).upper()
    if rating in ("WATCH", "HIGH_RISK_AVOID"):
        exposure_pct = Decimal(0)

    outcome, narrative = _classify_advice_outcome(rating, sim_return_pct, max_dd_pct, unfilled_reason)
    return (
        AdviceEvaluationResult(
            status=AdviceSettlementStatus.SETTLED,
            outcome=outcome,
            simulated_return_pct=sim_return_pct,
            max_drawdown_pct=max_dd_pct,
            simulated_fees=sim_fees,
            position_exposure_pct=exposure_pct,
            unfilled_reason=unfilled_reason,
            narrative=narrative,
        ),
        [],
        latest_data_at,
    )


def _filter_active_period_trades(
    linked_trades: list[dict[str, Any]],
    start_date: date,
    due_at: datetime,
    cutoff: datetime,
) -> list[dict[str, Any]]:
    reversed_ids: set[str] = set()
    candidates: list[dict[str, Any]] = []
    due_utc = ensure_utc(due_at) or due_at
    cutoff_utc = ensure_utc(cutoff) or cutoff

    for t in linked_trades:
        occ_raw = t.get("occurred_at")
        occ_dt = datetime.fromisoformat(occ_raw) if isinstance(occ_raw, str) else occ_raw
        occ_utc = ensure_utc(occ_dt)
        if occ_utc is not None and occ_utc > cutoff_utc:
            continue
        if t.get("kind") == "REVERSAL":
            if t.get("reverses_entry_id"):
                reversed_ids.add(str(t["reverses_entry_id"]))
            continue
        if occ_utc is not None and (occ_utc.astimezone(SHANGHAI).date() < start_date or occ_utc > due_utc):
            continue
        candidates.append(t)

    return [t for t in candidates if str(t.get("id")) not in reversed_ids]


def evaluate_actual_execution(
    linked_trades: list[dict[str, Any]],
    replay_run: BacktestRun | None,
    decision: DecisionArchive,
    start_date: date,
    due_at: datetime,
    cutoff_time: datetime,
) -> tuple[ActualExecutionResult, list[str]]:
    """核算观察期内与裁决关联的实际成交及独立归因盈亏。"""
    valid_trades = _filter_active_period_trades(linked_trades, start_date, due_at, cutoff_time)
    if not valid_trades:
        return (
            ActualExecutionResult(
                status=ActualExecutionStatus.NOT_EXECUTED,
                has_linked_trades=False,
                unexecuted_reason="观察期内无有效实际成交分录",
                narrative="观察期内无关联实际成交，标记为 NOT_EXECUTED。",
            ),
            [],
        )

    total_qty = sum(int(t.get("quantity") or 0) for t in valid_trades)
    total_fees = sum((Decimal(str(t.get("fees") or 0)) for t in valid_trades), start=Decimal(0))
    total_amount = sum(
        (Decimal(str(t.get("price") or 0)) * int(t.get("quantity") or 0) for t in valid_trades),
        start=Decimal(0),
    )
    avg_price = round(total_amount / Decimal(total_qty), 4) if total_qty > 0 and total_amount > 0 else None

    if replay_run is None or replay_run.mode != "LEDGER_REPLAY":
        msg = (
            "存在关联成交，但缺少对应账户的 LEDGER_REPLAY 回放证据"
            if replay_run is None
            else f"回放运行模式为 {replay_run.mode}，非 LEDGER_REPLAY"
        )
        return (
            ActualExecutionResult(
                status=ActualExecutionStatus.INSUFFICIENT_DATA,
                has_linked_trades=True,
                executed_quantity=total_qty,
                avg_execution_price=avg_price,
                total_fees=total_fees,
                narrative=f"{msg}，实际归因保留 INSUFFICIENT_DATA。",
            ),
            [msg],
        )

    replay_payload = replay_run.result_payload or {}
    account_total_pnl = (
        Decimal(str(replay_payload["performance"]["total_pnl"]))
        if (replay_payload.get("performance") or {}).get("total_pnl") is not None
        else None
    )

    entries = (replay_run.frozen_input or {}).get("sources", {}).get("entries") or []
    has_mixed_attribution = any(
        e.get("stock_code") == decision.stock_code and str(e.get("decision_id")) != str(decision.id)
        for e in entries
    )
    if has_mixed_attribution:
        gap = "账户在观察期内存在该标的的存量或其他来源分录，持仓归属存在歧义"
        return (
            ActualExecutionResult(
                status=ActualExecutionStatus.INSUFFICIENT_DATA,
                has_linked_trades=True,
                executed_quantity=total_qty,
                avg_execution_price=avg_price,
                total_fees=total_fees,
                account_total_pnl=account_total_pnl,
                narrative="存在混杂持仓或成本歧义，禁止将账户总盈亏分摊至单次裁决。",
            ),
            [gap],
        )

    buy_amt = sum(
        (
            Decimal(str(t.get("price") or 0)) * int(t.get("quantity") or 0)
            for t in valid_trades
            if t.get("kind") == "BUY"
        ),
        start=Decimal(0),
    )
    sell_amt = sum(
        (
            Decimal(str(t.get("price") or 0)) * int(t.get("quantity") or 0)
            for t in valid_trades
            if t.get("kind") == "SELL"
        ),
        start=Decimal(0),
    )
    net_qty = sum(int(t.get("quantity") or 0) for t in valid_trades if t.get("kind") == "BUY") - sum(
        int(t.get("quantity") or 0) for t in valid_trades if t.get("kind") == "SELL"
    )

    attributed_pnl: Decimal | None = None
    if net_qty == 0:
        attributed_pnl = round(sell_amt - buy_amt - total_fees, 2)
    else:
        end_close = next(
            (
                Decimal(str(pos["close_price"]))
                for pt in reversed(replay_payload.get("daily_equity") or [])
                for pos in (pt.get("positions") or [])
                if pos.get("stock_code") == decision.stock_code and pos.get("close_price") is not None
            ),
            None,
        )
        if end_close is not None:
            attributed_pnl = round(sell_amt + Decimal(net_qty) * end_close - buy_amt - total_fees, 2)

    slippage_pct: Decimal | None = None
    dec_info = (decision.report_payload or {}).get("decision") or {}
    low, high = dec_info.get("entry_price_low"), dec_info.get("entry_price_high")
    if avg_price is not None and low is not None and high is not None:
        benchmark = (Decimal(str(low)) + Decimal(str(high))) / Decimal(2)
        if benchmark > 0:
            slippage_pct = round(((avg_price - benchmark) / benchmark) * Decimal(100), 2)

    return (
        ActualExecutionResult(
            status=ActualExecutionStatus.SETTLED,
            has_linked_trades=True,
            executed_quantity=total_qty,
            avg_execution_price=avg_price,
            total_fees=total_fees,
            slippage_pct=slippage_pct,
            attributed_pnl=attributed_pnl,
            account_total_pnl=account_total_pnl,
            narrative=(
                f"实际成交 {total_qty} 股，可归因盈亏 "
                f"{attributed_pnl if attributed_pnl is not None else '不可测'} 元，"
                f"整账户盈亏 {account_total_pnl if account_total_pnl is not None else '未知'} 元。"
            ),
        ),
        [],
    )


def determine_memory_status(
    due_at: datetime,
    advice_result: AdviceEvaluationResult,
    current_time: datetime,
) -> MemoryStatus:
    """根据观察到期时间与建议侧证据完整性判定当前记忆状态。"""
    due_utc = ensure_utc(due_at) or due_at
    now_utc = ensure_utc(current_time) or current_time
    if now_utc < due_utc:
        return MemoryStatus.PENDING
    if advice_result.status != AdviceSettlementStatus.SETTLED:
        return MemoryStatus.INSUFFICIENT_DATA
    return MemoryStatus.SETTLED


def calculate_available_at(
    due_at: datetime,
    data_available_at: datetime | None,
    settled_at: datetime,
) -> datetime:
    """计算防止未来数据泄露的最早可见时间戳。"""
    candidates = [ensure_utc(due_at) or due_at, ensure_utc(settled_at) or settled_at]
    if data_available_at is not None:
        candidates.append(ensure_utc(data_available_at) or data_available_at)
    return max(candidates)
