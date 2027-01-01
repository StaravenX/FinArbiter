# """观察期交易日历推算、建议侧模拟结算与实际成交归因逻辑。"""

from __future__ import annotations

import logging
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from typing import Any

from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.core.config import settings
from fin_arbiter.memory.schema import (
    ActualExecutionResult,
    ActualExecutionStatus,
    AdviceEvaluationResult,
    AdviceOutcome,
    AdviceSettlementStatus,
    MemoryStatus,
    SettlementTrigger,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive

logger = logging.getLogger(__name__)
SHANGHAI = timezone(timedelta(hours=8))
_MARKET_OPEN_CST = time(9, 30, 0)
_MARKET_CLOSE_CST = time(15, 0, 0)
_BENCHMARK_CODES = {"000300", "sh000300"}

HORIZON_OBSERVATION_DAYS: dict[str, int] = {
    "SHORT_TERM": 10,
    "MEDIUM_TERM": 30,
    "LONG_TERM": 60,
}


def resolve_observation_days(decision: DecisionArchive, override_days: int | None = None) -> int:
    """按裁决持有周期映射观察交易日天数（读取运行时配置，支持显式覆盖）。"""
    if override_days is not None:
        return override_days
    dec = (decision.report_payload or {}).get("decision") or {}
    horizon = str(dec.get("holding_horizon") or "").upper()
    dynamic_days = {
        "SHORT_TERM": settings.memory_obs_days_short,
        "MEDIUM_TERM": settings.memory_obs_days_medium,
        "LONG_TERM": settings.memory_obs_days_long,
    }
    return dynamic_days.get(horizon, settings.memory_obs_days_medium)


def _to_decimal(val: Any) -> Decimal | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        dec = Decimal(str(val))
    except Exception:
        return None
    return dec if dec.is_finite() else None


def _extract_decision_anchors(decision: DecisionArchive) -> dict[str, Any]:
    payload = decision.report_payload or {}
    dec = payload.get("decision") or {}
    tech = ((payload.get("bundle") or {}).get("technical_fact")) or {}

    current_price = _to_decimal(dec.get("current_price")) or _to_decimal(tech.get("current_price"))
    atr_14 = _to_decimal(tech.get("atr_14"))
    atr_pct: Decimal | None = None
    if atr_14 is not None and current_price is not None and current_price > 0:
        atr_pct = round((atr_14 / current_price) * Decimal(100), 2)
    elif tech.get("atr_14_pct") is not None:
        raw_pct = _to_decimal(tech.get("atr_14_pct"))
        if raw_pct is not None and raw_pct > 0:
            atr_pct = round(raw_pct, 2)

    conf_raw = dec.get("confidence_score")
    conf_score = int(conf_raw) if conf_raw is not None else None
    return {
        "current_price": current_price,
        "stop_loss_price": _to_decimal(dec.get("stop_loss_price")),
        "target_profit_price": _to_decimal(dec.get("target_profit_price")),
        "confidence_score": conf_score,
        "recommended_position_pct": _to_decimal(dec.get("recommended_position_pct")),
        "atr_pct_baseline": atr_pct,
    }


def _extract_series_return_pct(
    bars: list[dict[str, Any]],
    codes: set[str],
    start_date: date,
    end_date: date,
    reference_price: Decimal | None = None,
    *,
    fallback_first_close: bool = False,
) -> Decimal | None:
    matched: list[tuple[date, dict[str, Any]]] = []
    for b in bars:
        if str(b.get("stock_code") or "") not in codes or b.get("close_price") is None:
            continue
        t_raw = b.get("trade_date")
        if not t_raw:
            continue
        t_day = date.fromisoformat(str(t_raw)[:10])
        if start_date <= t_day <= end_date:
            matched.append((t_day, b))
    if not matched:
        return None
    matched.sort(key=lambda pair: pair[0])
    end_close = _to_decimal(matched[-1][1].get("close_price"))
    if end_close is None:
        return None

    first_open = _to_decimal(matched[0][1].get("open_price"))
    first_close = _to_decimal(matched[0][1].get("close_price"))
    if reference_price is not None and reference_price > 0:
        start_ref: Decimal | None = reference_price
    elif first_open is not None and first_open > 0:
        start_ref = first_open
    elif fallback_first_close and first_close is not None and first_close > 0:
        start_ref = first_close
    else:
        start_ref = None
    if start_ref is None or start_ref <= 0:
        return None
    return round(((end_close - start_ref) / start_ref) * Decimal(100), 2)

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


_BUILTIN_HOLIDAY_YEARS = range(2024, 2028)


def is_exchange_trading_day(d: date) -> bool:
    """判断指定公历日期是否为上交所交易日（内置表优先，跨年动态拉取交易所日历兜底）。"""
    if d.weekday() >= 5:
        return False
    if d.year in _BUILTIN_HOLIDAY_YEARS:
        return d not in SSE_STATUTORY_HOLIDAYS
    try:
        from fin_arbiter.research.data.akshare_fallback import akshare_fallback_client

        cal = akshare_fallback_client.fetch_sse_trading_calendar()
        if cal is not None:
            trading_days, min_day, max_day = cal
            if min_day <= d <= max_day:
                return d in trading_days
    except Exception as exc:
        logger.debug("动态交易日历加载回退工作日规则: %s", exc)
    return True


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


def classify_advice_outcome(
    rating: str,
    sim_return_pct: Decimal | None,
    max_dd_pct: Decimal | None,
    unfilled_reason: str | None,
    *,
    stock_return_pct: Decimal | None = None,
    excess_return_pct: Decimal | None = None,
    volatility_multiple: Decimal | None = None,
) -> tuple[AdviceOutcome, str]:
    if rating in ("WATCH", "HIGH_RISK_AVOID"):
        is_big_rally = stock_return_pct is not None and stock_return_pct >= Decimal("10.0")
        beats_bench = excess_return_pct is None or excess_return_pct >= Decimal("5.0")
        beats_vol = volatility_multiple is None or volatility_multiple >= Decimal("2.5")
        if is_big_rally and beats_bench and beats_vol:
            excess_note = f"，相对大盘超额 {excess_return_pct:.2f}%" if excess_return_pct is not None else ""
            vol_note = f"（达 {volatility_multiple:.2f}x ATR）" if volatility_multiple is not None else ""
            return (
                AdviceOutcome.MISSED_OPPORTUNITY,
                f"裁决评级为 {rating}，但观察期内标的上涨 {stock_return_pct:.2f}%{excess_note}{vol_note}，判定为踏空错失（MISSED_OPPORTUNITY）。",
            )
        ret_note = f"期间标的涨跌幅 {stock_return_pct:.2f}%，" if stock_return_pct is not None else ""
        return (
            AdviceOutcome.WATCH_OBSERVED,
            f"裁决评级为 {rating}，{ret_note}在观察期内保持零仓位防守，记为空仓观望达标（WATCH_OBSERVED）。",
        )
    deadband = Decimal("0.5")
    if rating in ("BUY", "STRONG_BUY"):
        if unfilled_reason:
            return AdviceOutcome.UNEXECUTED, f"裁决评级为 {rating}，建议挂单未成交: {unfilled_reason}。"
        if sim_return_pct is None:
            return AdviceOutcome.UNEXECUTED, f"裁决评级为 {rating}，缺乏有效模拟收益数据。"
        if sim_return_pct >= deadband:
            return (
                AdviceOutcome.PROFIT,
                f"裁决评级为 {rating}，模拟观察期实现盈利 {sim_return_pct:.2f}%，最大回撤 {max_dd_pct or 0:.2f}%。",
            )
        if sim_return_pct <= -deadband:
            return (
                AdviceOutcome.LOSS,
                f"裁决评级为 {rating}，模拟观察期出现亏损 {sim_return_pct:.2f}%，最大回撤 {max_dd_pct or 0:.2f}%。",
            )
        return AdviceOutcome.BREAK_EVEN, f"裁决评级为 {rating}，模拟观察期收益 {sim_return_pct:+.2f}% 处于窄幅持平区间。"
    if rating == "HOLD":
        if sim_return_pct is None:
            return AdviceOutcome.UNEXECUTED, f"裁决评级为 {rating}，未产生模拟收益数据。"
        if sim_return_pct >= deadband:
            return AdviceOutcome.PROFIT, f"裁决评级为 {rating}，观察期基准跟踪收益 {sim_return_pct:.2f}%。"
        if sim_return_pct <= -deadband:
            return AdviceOutcome.LOSS, f"裁决评级为 {rating}，观察期基准跟踪收益 {sim_return_pct:.2f}%。"
        return AdviceOutcome.BREAK_EVEN, f"裁决评级为 {rating}，观察期基准跟踪收益 {sim_return_pct:+.2f}% 处于窄幅持平区间。"
    if rating == "REDUCE":
        reduce_ret = stock_return_pct if stock_return_pct is not None else sim_return_pct
        if reduce_ret is None:
            return AdviceOutcome.UNEXECUTED, f"裁决评级为 {rating}，未产生模拟收益数据。"
        if reduce_ret <= -deadband:
            return (
                AdviceOutcome.PROFIT,
                f"裁决评级为 {rating}，观察期标的回落 {reduce_ret:.2f}%，减仓规避回撤有效。",
            )
        if reduce_ret >= deadband:
            return (
                AdviceOutcome.LOSS,
                f"裁决评级为 {rating}，观察期标的上行 {reduce_ret:.2f}%，提前减仓产生机会成本。",
            )
        return AdviceOutcome.BREAK_EVEN, f"裁决评级为 {rating}，观察期标的涨跌 {reduce_ret:+.2f}% 处于窄幅持平区间。"
    return AdviceOutcome.UNEXECUTED, f"未知评级 {rating}。"


def detect_early_settlement(
    decision: DecisionArchive,
    start_date: date,
    due_date: date,
    due_at: datetime,
    *,
    obs_bars: list[dict[str, Any]] | None = None,
    linked_trades: list[dict[str, Any]] | None = None,
    subsequent_exit_decisions: list[dict[str, Any]] | None = None,
    cutoff_time: datetime | None = None,
    unfilled_reason: str | None = None,
) -> tuple[SettlementTrigger, date, datetime]:
    """检测是否满足实盘清仓、策略明确退出或止损止盈触发的提前结算条件。"""
    cutoff = ensure_utc(cutoff_time) or datetime.now(UTC)
    due_utc = ensure_utc(due_at) or due_at

    # 1. 实盘清仓归零提前收口
    valid_trades = _filter_active_period_trades(linked_trades or [], start_date, due_utc, cutoff)
    valid_trades.sort(key=lambda t: str(t.get("occurred_at") or ""))
    has_buy, net_qty = False, 0
    for tr in valid_trades:
        kind = tr.get("kind")
        qty = int(tr.get("quantity") or 0)
        if kind == "BUY" and qty > 0:
            has_buy = True
            net_qty += qty
        elif kind == "SELL" and qty > 0:
            net_qty -= qty
            if has_buy and net_qty <= 0:
                occ_raw = tr.get("occurred_at")
                occ_dt = datetime.fromisoformat(occ_raw) if isinstance(occ_raw, str) else occ_raw
                occ_utc = ensure_utc(occ_dt) or cutoff
                liq_date = max(start_date, occ_utc.astimezone(SHANGHAI).date())
                return SettlementTrigger.ACTUAL_LIQUIDATION, liq_date, occ_utc

    rating = str(decision.rating).upper()
    is_long_side = rating in ("BUY", "STRONG_BUY", "HOLD")

    # 2. 同标的后续明确退出裁决提前收口
    if is_long_side and subsequent_exit_decisions:
        exits: list[tuple[datetime, dict[str, Any]]] = []
        for item in subsequent_exit_decisions:
            exit_rating = str(item.get("rating") or "").upper()
            rec_pct = _to_decimal(item.get("recommended_position_pct"))
            is_clear_exit = exit_rating == "HIGH_RISK_AVOID" or (
                exit_rating == "REDUCE" and rec_pct is not None and rec_pct == 0
            )
            if not is_clear_exit:
                continue
            comp_raw = item.get("completed_at")
            comp_dt = datetime.fromisoformat(comp_raw) if isinstance(comp_raw, str) else comp_raw
            comp_utc = ensure_utc(comp_dt)
            if comp_utc is not None and comp_utc <= cutoff:
                exits.append((comp_utc, item))
        if exits:
            exits.sort(key=lambda pair: pair[0])
            exit_dt = exits[0][0]
            exit_date = min(due_date, max(start_date, exit_dt.astimezone(SHANGHAI).date()))
            return SettlementTrigger.STRATEGY_EXIT, exit_date, exit_dt

    # 3. 观察期内行情触及止损或止盈目标位
    if is_long_side and unfilled_reason is None and obs_bars:
        anchors = _extract_decision_anchors(decision)
        stop_px = anchors["stop_loss_price"]
        target_px = anchors["target_profit_price"]
        if stop_px is not None or target_px is not None:
            dated_bars: list[tuple[date, datetime, dict[str, Any]]] = []
            for b in obs_bars:
                if b.get("stock_code") != decision.stock_code:
                    continue
                t_raw = b.get("trade_date")
                if not t_raw:
                    continue
                t_day = date.fromisoformat(str(t_raw)[:10])
                if not start_date <= t_day <= due_date:
                    continue
                avail_raw = b.get("close_available_at")
                if avail_raw:
                    avail_dt = ensure_utc(datetime.fromisoformat(str(avail_raw)))
                else:
                    avail_dt = datetime.combine(t_day, _MARKET_CLOSE_CST, tzinfo=SHANGHAI).astimezone(UTC)
                if avail_dt is None or avail_dt > cutoff:
                    continue
                dated_bars.append((t_day, avail_dt, b))

            dated_bars.sort(key=lambda row: row[0])
            for t_day, avail_dt, b in dated_bars:
                low_px = _to_decimal(b.get("low_price"))
                high_px = _to_decimal(b.get("high_price"))
                close_px = _to_decimal(b.get("close_price"))
                if stop_px is not None and (
                    (low_px is not None and low_px <= stop_px)
                    or (close_px is not None and close_px <= stop_px)
                ):
                    return SettlementTrigger.STOP_LOSS_HIT, t_day, avail_dt
                if target_px is not None and (
                    (high_px is not None and high_px >= target_px)
                    or (close_px is not None and close_px >= target_px)
                ):
                    return SettlementTrigger.TARGET_PROFIT_HIT, t_day, avail_dt

    return SettlementTrigger.MATURITY, due_date, due_utc


def evaluate_advice_settlement(
    decision: DecisionArchive,
    backtest_run: BacktestRun | None,
    start_date: date,
    due_date: date,
    *,
    effective_end_date: date | None = None,
    benchmark_return_pct: Decimal | None = None,
    settlement_trigger: SettlementTrigger = SettlementTrigger.MATURITY,
) -> tuple[AdviceEvaluationResult, list[str], datetime | None]:
    """基于单裁决模拟回测快照核验建议侧收益、相对基准表现与风险指标。"""
    target_end = effective_end_date or due_date
    if backtest_run is None:
        return (
            AdviceEvaluationResult(
                status=AdviceSettlementStatus.INSUFFICIENT_DATA,
                outcome=AdviceOutcome.INSUFFICIENT_DATA,
                unfilled_reason="缺少单裁决模拟回测结果",
                settlement_trigger=settlement_trigger,
                effective_end_date=target_end,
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
        if run_start > start_date or run_end < target_end:
            data_gaps.append(
                f"回测区间 [{run_start}, {run_end}] 未完整覆盖观察期 [{start_date}, {target_end}]"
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
        if not start_date <= t_day <= target_end:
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
                settlement_trigger=settlement_trigger,
                effective_end_date=target_end,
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

    anchors = _extract_decision_anchors(decision)
    stock_return_pct = _extract_series_return_pct(
        bars, {decision.stock_code}, start_date, target_end, anchors["current_price"]
    )
    resolved_bench = (
        round(benchmark_return_pct, 2)
        if benchmark_return_pct is not None
        else _extract_series_return_pct(
            bars, _BENCHMARK_CODES, start_date, target_end, fallback_first_close=True
        )
    )
    excess_return_pct = (
        round(stock_return_pct - resolved_bench, 2)
        if stock_return_pct is not None and resolved_bench is not None
        else None
    )
    atr_pct_baseline: Decimal | None = anchors["atr_pct_baseline"]
    core_move = stock_return_pct if rating in ("WATCH", "HIGH_RISK_AVOID") else sim_return_pct
    if core_move is None:
        core_move = stock_return_pct
    volatility_multiple = (
        round(abs(core_move) / atr_pct_baseline, 2)
        if core_move is not None and atr_pct_baseline is not None and atr_pct_baseline > 0
        else None
    )

    outcome, narrative = classify_advice_outcome(
        rating,
        sim_return_pct,
        max_dd_pct,
        unfilled_reason,
        stock_return_pct=stock_return_pct,
        excess_return_pct=excess_return_pct,
        volatility_multiple=volatility_multiple,
    )
    if resolved_bench is not None and rating not in ("WATCH", "HIGH_RISK_AVOID"):
        narrative = f"{narrative} 同期沪深300涨跌 {resolved_bench:.2f}%。"

    return (
        AdviceEvaluationResult(
            status=AdviceSettlementStatus.SETTLED,
            outcome=outcome,
            simulated_return_pct=sim_return_pct,
            max_drawdown_pct=max_dd_pct,
            simulated_fees=sim_fees,
            position_exposure_pct=exposure_pct,
            unfilled_reason=unfilled_reason,
            stock_return_pct=stock_return_pct,
            benchmark_return_pct=resolved_bench,
            excess_return_pct=excess_return_pct,
            atr_pct_baseline=atr_pct_baseline,
            volatility_multiple=volatility_multiple,
            settlement_trigger=settlement_trigger,
            effective_end_date=target_end,
            narrative=narrative,
        ),
        [],
        latest_data_at,
    )


def evaluate_reflection_gate(
    decision: DecisionArchive,
    advice_result: AdviceEvaluationResult,
    actual_result: ActualExecutionResult,
) -> tuple[bool, list[str]]:
    """高信息量样本门控：筛出需进入 LLM 深度归因的典型或异常样本，其余落 FACT_ONLY。"""
    if advice_result.status != AdviceSettlementStatus.SETTLED:
        return False, []

    reasons: list[str] = []
    if advice_result.settlement_trigger in (
        SettlementTrigger.STOP_LOSS_HIT,
        SettlementTrigger.STRATEGY_EXIT,
    ):
        reasons.append(f"触发终局条件({advice_result.settlement_trigger.value})")

    if advice_result.outcome == AdviceOutcome.MISSED_OPPORTUNITY:
        reasons.append("观望期间标的显著上涨且跑赢大盘，触发踏空复盘")

    rating = str(decision.rating).upper()
    if rating in ("BUY", "STRONG_BUY", "HOLD") and advice_result.outcome == AdviceOutcome.LOSS:
        sim_ret = advice_result.simulated_return_pct
        max_dd = advice_result.max_drawdown_pct
        if sim_ret is not None and sim_ret <= Decimal("-5.0"):
            reasons.append(f"看多/持有出现显著亏损 ({sim_ret:.2f}%)")
        elif max_dd is not None and abs(max_dd) >= Decimal("8.0"):
            reasons.append(f"看多/持有盘中最大回撤显著 ({abs(max_dd):.2f}%)")

    if (
        rating == "REDUCE"
        and advice_result.outcome == AdviceOutcome.PROFIT
        and advice_result.stock_return_pct is not None
        and advice_result.stock_return_pct <= Decimal("-5.0")
    ):
        reasons.append(f"主动减仓成功规避显著回撤 ({advice_result.stock_return_pct:.2f}%)")

    core_ret = (
        advice_result.stock_return_pct
        if rating in ("WATCH", "HIGH_RISK_AVOID")
        else advice_result.simulated_return_pct
    )
    if core_ret is None:
        core_ret = advice_result.stock_return_pct

    if core_ret is not None:
        abs_ret = abs(core_ret)
        atr_base = advice_result.atr_pct_baseline
        vol_mult = advice_result.volatility_multiple
        if abs_ret >= Decimal("15.0"):
            reasons.append(f"区间收益幅度显著 ({core_ret:.2f}%)")
        elif atr_base is not None and atr_base > 0 and vol_mult is not None:
            if vol_mult >= Decimal("2.5") and abs_ret >= Decimal("3.0"):
                reasons.append(f"超常态波动 {vol_mult:.2f}x ATR ({core_ret:.2f}%)")
        elif abs_ret >= Decimal("10.0"):
            reasons.append(f"区间涨跌幅显著 ({core_ret:.2f}%)")

    anchors = _extract_decision_anchors(decision)
    conf_score = anchors["confidence_score"]
    if (
        (rating == "STRONG_BUY" or (rating == "BUY" and conf_score is not None and conf_score >= 80))
        and advice_result.simulated_return_pct is not None
        and advice_result.simulated_return_pct < 0
    ):
        reasons.append(f"高置信看多后出现亏损 ({advice_result.simulated_return_pct:.2f}%)")

    if actual_result.slippage_pct is not None and abs(actual_result.slippage_pct) >= Decimal("3.0"):
        reasons.append(f"实盘执行滑点偏离显著 ({actual_result.slippage_pct:.2f}%)")
    elif (
        actual_result.has_linked_trades
        and actual_result.attributed_pnl is not None
        and advice_result.simulated_return_pct is not None
        and advice_result.simulated_return_pct > Decimal("3.0")
        and actual_result.attributed_pnl < 0
    ):
        reasons.append("建议模拟盈利但实盘归因亏损，存在显著执行偏差")

    return bool(reasons), reasons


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
