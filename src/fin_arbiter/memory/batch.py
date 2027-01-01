"""观察记忆盘后批量自动结算、同批深度复盘去重与回测证据自动组装。"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, date, datetime, time, timedelta
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from fin_arbiter.backtest.data import serialize_canonical
from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.backtest.schema import (
    BacktestDataBundle,
    BacktestMode,
    CreateBacktestRunRequest,
    FeeSchedule,
    InitialPositionInput,
    MarketDailyBar,
    StockTradingRule,
    TradingCalendarDay,
)
from fin_arbiter.backtest.service import create_backtest_run
from fin_arbiter.memory.generation import build_fact_reflection_summary
from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.playbook import distill_playbook
from fin_arbiter.memory.schema import (
    AgentMemoryResponse,
    BatchSettleRequest,
    BatchSettleResponse,
    MemoryStatus,
    PlaybookDistillRequest,
    ReflectionGenerateRequest,
    SettlementCreateRequest,
    SettlementTrigger,
)
from fin_arbiter.memory.service import (
    _load_linked_trades,
    _load_subsequent_exit_decisions,
    _to_response,
    evaluate_playbook_circuit_breakers,
    generate_memory_reflection,
    settle_memory,
)
from fin_arbiter.memory.settlement import (
    SHANGHAI,
    detect_early_settlement,
    is_exchange_trading_day,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive, ResearchArchive
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    fetch_index_daily_kline,
    normalize_stock_code,
)

logger = logging.getLogger(__name__)


def _find_existing_simulation_run(
    session: Session,
    decision_id: uuid.UUID,
    start_date: date,
    end_date: date,
) -> BacktestRun | None:
    runs = (
        session.execute(
            select(BacktestRun)
            .where(BacktestRun.mode == BacktestMode.DECISION_SIMULATION.value)
            .order_by(BacktestRun.created_at.desc())
            .limit(100)
        )
        .scalars()
        .all()
    )
    target_id = str(decision_id)
    for run in runs:
        req = (run.frozen_input or {}).get("request") or {}
        if req.get("decision_ids") != [target_id]:
            continue
        r_start, r_end = req.get("start_date"), req.get("end_date")
        if not r_start or not r_end:
            continue
        if date.fromisoformat(str(r_start)) <= start_date and date.fromisoformat(str(r_end)) >= end_date:
            return run
    return None


def _kline_df_to_bars(
    kline_df: pd.DataFrame | None,
    stock_code: str,
    start_date: date,
    end_date: date,
) -> list[dict[str, Any]]:
    if kline_df is None or kline_df.empty:
        return []
    bars: list[dict[str, Any]] = []
    for _, row in kline_df.iterrows():
        td_str = str(row["date"])[:10]
        td = date.fromisoformat(td_str)
        if not start_date <= td <= end_date:
            continue
        close_utc = datetime.combine(td, time(15, 0), tzinfo=SHANGHAI).astimezone(UTC)
        bars.append(
            {
                "stock_code": stock_code,
                "trade_date": td_str,
                "open_price": row["open"],
                "high_price": row["high"],
                "low_price": row["low"],
                "close_price": row["close"],
                "close_available_at": close_utc.isoformat(),
            }
        )
    return bars


def _compute_benchmark_return_pct(
    index_df: pd.DataFrame | None,
    start_date: date,
    end_date: date,
) -> Decimal | None:
    if index_df is None or index_df.empty:
        return None
    df = index_df.copy()
    df["_d"] = df["date"].astype(str).str[:10]
    sub = df[(df["_d"] >= start_date.isoformat()) & (df["_d"] <= end_date.isoformat())].sort_values("_d")
    if sub.empty:
        return None
    first = sub.iloc[0]
    last = sub.iloc[-1]
    start_px = Decimal(str(first["open"])) if Decimal(str(first["open"])) > 0 else Decimal(str(first["close"]))
    end_px = Decimal(str(last["close"]))
    if start_px <= 0:
        return None
    return round(((end_px - start_px) / start_px) * Decimal(100), 2)


def _build_auto_backtest_run(
    session: Session,
    decision: DecisionArchive,
    orig_completed_at: datetime | None,
    start_date: date,
    end_date: date,
    kline_df: pd.DataFrame | None,
) -> BacktestRun | None:
    if kline_df is None or kline_df.empty:
        return None
    comp_day = (
        (ensure_utc(orig_completed_at) or orig_completed_at).astimezone(SHANGHAI).date()
        if orig_completed_at is not None
        else start_date
    )
    cal_start = min(start_date, comp_day)

    calendar: list[TradingCalendarDay] = []
    trading_day_map: dict[date, tuple[datetime, datetime]] = {}
    cur = cal_start
    while cur <= end_date:
        if is_exchange_trading_day(cur):
            open_utc = datetime.combine(cur, time(9, 30), tzinfo=SHANGHAI).astimezone(UTC)
            close_utc = datetime.combine(cur, time(15, 0), tzinfo=SHANGHAI).astimezone(UTC)
            trading_day_map[cur] = (open_utc, close_utc)
            calendar.append(
                TradingCalendarDay(
                    trade_date=cur,
                    is_trading_day=True,
                    open_time=open_utc,
                    close_time=close_utc,
                )
            )
        else:
            calendar.append(TradingCalendarDay(trade_date=cur, is_trading_day=False))
        cur += timedelta(days=1)

    bars: list[MarketDailyBar] = []
    seen_dates: set[date] = set()
    for _, row in kline_df.iterrows():
        td = date.fromisoformat(str(row["date"])[:10])
        if td in seen_dates or td not in trading_day_map:
            continue
        seen_dates.add(td)
        open_utc, close_utc = trading_day_map[td]
        o_px = Decimal(str(row["open"])).quantize(Decimal("0.01"))
        h_px = Decimal(str(row["high"])).quantize(Decimal("0.01"))
        l_px = Decimal(str(row["low"])).quantize(Decimal("0.01"))
        c_px = Decimal(str(row["close"])).quantize(Decimal("0.01"))
        if min(o_px, h_px, l_px, c_px) <= 0:
            continue
        vol = int(float(row["volume"])) if row.get("volume") is not None else 0
        bars.append(
            MarketDailyBar(
                trade_date=td,
                stock_code=decision.stock_code,
                open_price=o_px,
                high_price=max(h_px, o_px, c_px),
                low_price=min(l_px, o_px, c_px),
                close_price=c_px,
                volume=max(vol, 0),
                is_suspended=False,
                has_price_limit=False,
                open_available_at=open_utc,
                close_available_at=close_utc,
                status_available_at=open_utc,
            )
        )

    if not any(start_date <= b.trade_date <= end_date for b in bars):
        return None

    rule_pub = datetime.combine(cal_start, time(9, 0), tzinfo=SHANGHAI).astimezone(UTC)
    rule = StockTradingRule(
        stock_code=decision.stock_code,
        min_buy_quantity=100,
        step_size=100,
        sell_step_size=100,
        price_tick=Decimal("0.01"),
        t_plus=1,
        allow_odd_lot_sell=True,
        published_at=rule_pub,
        effective_from=cal_start,
    )
    fees = FeeSchedule(
        commission_rate=Decimal("0.00025"),
        min_commission=Decimal(5),
        transfer_fee_rate=Decimal("0.00001"),
        stamp_tax_rate=Decimal("0.0005"),
        buy_slippage_bps=Decimal(0),
        sell_slippage_bps=Decimal(0),
        buy_slippage_ticks=0,
        sell_slippage_ticks=0,
    )
    init_positions: list[InitialPositionInput] = []
    if str(decision.rating).upper() in ("HOLD", "REDUCE"):
        dec_px = ((decision.report_payload or {}).get("decision") or {}).get("current_price")
        cost_px = (
            Decimal(str(dec_px)).quantize(Decimal("0.01"))
            if dec_px is not None and Decimal(str(dec_px)) > 0
            else bars[0].close_price
        )
        if cost_px is not None and cost_px > 0:
            init_positions.append(
                InitialPositionInput(stock_code=decision.stock_code, quantity=1000, cost_price=cost_px)
            )

    bundle = BacktestDataBundle(
        bundle_version="auto-memory-settle-v1",
        price_basis="UNADJUSTED",
        calendar=calendar,
        bars=bars,
        rules=[rule],
        fee_schedule=fees,
    )
    req = CreateBacktestRunRequest(
        mode=BacktestMode.DECISION_SIMULATION,
        decision_ids=[decision.id],
        initial_positions=init_positions,
        start_date=start_date,
        end_date=end_date,
        data_bundle=bundle,
    )
    return create_backtest_run(session, req)


def _deduplicate_batch_deep_reflections(
    session: Session,
    settled_rows: list[tuple[AgentMemory, AgentMemoryResponse]],
) -> list[uuid.UUID]:
    """同批次同标的同方向同收口日触发多次结算时，仅保留最新裁决记忆进入深度复盘。"""
    groups: dict[tuple[str, str, date | None], list[tuple[AgentMemory, AgentMemoryResponse]]] = {}
    for mem, resp in settled_rows:
        adv = resp.advice_result
        if adv is None or not adv.needs_deep_reflection:
            continue
        direction = "LONG" if str(mem.rating).upper() in ("BUY", "STRONG_BUY", "HOLD") else "EXIT_OR_WATCH"
        groups.setdefault((mem.stock_code, direction, adv.effective_end_date), []).append((mem, resp))

    kept_ids: list[uuid.UUID] = []
    for bucket in groups.values():
        bucket.sort(key=lambda pair: (ensure_utc(pair[0].created_at) or pair[0].created_at, pair[0].id), reverse=True)
        kept_ids.append(bucket[0][0].id)
        for mem, resp in bucket[1:]:
            adv = resp.advice_result
            act = resp.actual_result
            if adv is None or act is None:
                continue
            reasons = [*adv.reflection_gate_reasons, "同标的同批并发结算，已由最新裁决记忆覆盖深度复盘"]
            updated_adv = adv.model_copy(
                update={"needs_deep_reflection": False, "reflection_gate_reasons": reasons}
            )
            mem.advice_result = serialize_canonical(updated_adv.model_dump(mode="json"))
            mem.summary, _ = build_fact_reflection_summary(
                stock_code=mem.stock_code,
                industry=mem.industry,
                strategy=mem.strategy,
                rating=mem.rating,
                observation_days=mem.observation_days,
                advice_result=updated_adv,
                actual_result=act,
            )
    session.flush()
    return kept_ids


def settle_due_memories(
    session: Session,
    request: BatchSettleRequest,
    *,
    kline_fetcher: Any = None,
    benchmark_fetcher: Any = None,
    reflection_model: Any = None,
    evidence_collector: Any = None,
    distill_model: Any = None,
) -> BatchSettleResponse:
    """扫描到期或满足提前结算条件的 PENDING 记忆并执行批量结算。"""
    as_of = ensure_utc(request.as_of) or datetime.now(UTC)
    as_of_shanghai = as_of.astimezone(SHANGHAI).date()
    norm_code = normalize_stock_code(request.stock_code) if request.stock_code else None

    stmt = select(AgentMemory).where(AgentMemory.status == MemoryStatus.PENDING.value)
    if request.memory_id is not None:
        stmt = stmt.where(AgentMemory.id == request.memory_id)
    if norm_code:
        stmt = stmt.where(AgentMemory.stock_code == norm_code)
    pending_rows = list(
        session.execute(stmt.order_by(AgentMemory.created_at.asc(), AgentMemory.id.asc()).limit(request.limit))
        .scalars()
        .all()
    )
    if not pending_rows:
        return BatchSettleResponse(
            as_of=as_of,
            scanned_count=0,
            settled_count=0,
            insufficient_data_count=0,
            skipped_not_due=0,
        )

    fetch_stock = kline_fetcher or (lambda code, days: fetch_daily_kline(code, days=days, adjust=""))
    fetch_index = benchmark_fetcher or (lambda days: fetch_index_daily_kline("sh000300", days=days))
    kline_cache: dict[str, pd.DataFrame] = {}
    index_cache: pd.DataFrame | None = None
    index_loaded = False

    def _get_stock_df(code: str, span_days: int) -> pd.DataFrame:
        if code not in kline_cache:
            try:
                kline_cache[code] = fetch_stock(code, span_days)
            except Exception as exc:
                logger.warning("批量结算获取标的 %s 日线失败: %s", code, exc)
                kline_cache[code] = pd.DataFrame()
        return kline_cache[code]

    def _get_index_df(span_days: int) -> pd.DataFrame:
        nonlocal index_cache, index_loaded
        if not index_loaded:
            index_loaded = True
            try:
                index_cache = fetch_index(span_days)
            except Exception as exc:
                logger.warning("批量结算获取沪深300日线失败: %s", exc)
                index_cache = pd.DataFrame()
        return index_cache if index_cache is not None else pd.DataFrame()

    settled_items: list[AgentMemoryResponse] = []
    settled_pairs: list[tuple[AgentMemory, AgentMemoryResponse]] = []
    settled_count = 0
    insufficient_count = 0
    skipped_not_due = 0

    for mem in pending_rows:
        dec_row = session.execute(
            select(DecisionArchive, ResearchArchive.completed_at)
            .outerjoin(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
            .where(DecisionArchive.id == mem.decision_id)
        ).first()
        if dec_row is None:
            insufficient_count += 1
            continue
        decision, orig_completed_at = dec_row

        due_utc = ensure_utc(mem.due_at) or mem.due_at
        is_mature = as_of >= due_utc
        span_days = max((as_of_shanghai - mem.start_date).days + 30, mem.observation_days + 30)

        linked_trades = _load_linked_trades(session, decision.id, cutoff=as_of)
        subsequent_exits = _load_subsequent_exit_decisions(session, decision, orig_completed_at, as_of)

        stock_df: pd.DataFrame | None = None
        obs_bars: list[dict[str, Any]] = []
        rating_upper = str(decision.rating).upper()
        if is_mature or (mem.start_date <= as_of_shanghai and rating_upper in ("BUY", "STRONG_BUY", "HOLD")):
            stock_df = _get_stock_df(mem.stock_code, span_days)
            obs_bars = _kline_df_to_bars(stock_df, mem.stock_code, mem.start_date, min(mem.due_date, as_of_shanghai))

        trigger, effective_end_date, _ = detect_early_settlement(
            decision=decision,
            start_date=mem.start_date,
            due_date=mem.due_date,
            due_at=mem.due_at,
            obs_bars=obs_bars,
            linked_trades=linked_trades,
            subsequent_exit_decisions=subsequent_exits,
            cutoff_time=as_of,
        )
        if not is_mature and trigger == SettlementTrigger.MATURITY:
            skipped_not_due += 1
            continue

        sim_run = _find_existing_simulation_run(session, decision.id, mem.start_date, effective_end_date)
        if sim_run is None:
            if stock_df is None:
                stock_df = _get_stock_df(mem.stock_code, span_days)
            sim_run = _build_auto_backtest_run(
                session, decision, orig_completed_at, mem.start_date, effective_end_date, stock_df
            )

        index_df = _get_index_df(span_days)
        bench_ret = _compute_benchmark_return_pct(index_df, mem.start_date, effective_end_date)
        res = settle_memory(
            session,
            mem.id,
            SettlementCreateRequest(
                backtest_run_id=sim_run.id if sim_run is not None else None,
                as_of=as_of,
                benchmark_return_pct=bench_ret,
            ),
            defer_circuit_breaker=True,
        )
        if res.status == MemoryStatus.SETTLED:
            settled_count += 1
            settled_pairs.append((mem, res))
        elif res.status == MemoryStatus.INSUFFICIENT_DATA:
            insufficient_count += 1
        settled_items.append(res)

    if settled_count > 0:
        evaluate_playbook_circuit_breakers(session, now=as_of)
        session.flush()

    kept_ids = _deduplicate_batch_deep_reflections(session, settled_pairs)
    reflected_ids: list[uuid.UUID] = []
    reflection_errors: dict[str, str] = {}
    if request.auto_reflect and kept_ids:
        for mem_id in kept_ids:
            try:
                generate_memory_reflection(
                    session,
                    mem_id,
                    ReflectionGenerateRequest(
                        model_name=request.reflection_model_name,
                        enable_web_search=request.enable_web_search,
                        auto_distill=False,
                    ),
                    model=reflection_model,
                    now=as_of,
                    evidence_collector=evidence_collector,
                )
                reflected_ids.append(mem_id)
            except Exception as exc:
                logger.warning("批量自动生成深度复盘失败 (%s): %s", mem_id, exc)
                reflection_errors[str(mem_id)] = str(exc)

    distilled_rule_ids: list[str] = []
    should_distill = (
        request.auto_distill
        if request.auto_distill is not None
        else (request.auto_reflect and bool(reflected_ids))
    )
    if should_distill:
        try:
            distill_res = distill_playbook(
                session,
                PlaybookDistillRequest(
                    auto_approve=request.auto_approve_playbook,
                    as_of=as_of,
                    model_name=request.reflection_model_name,
                ),
                model=distill_model,
            )
            if distill_res.triggered:
                distilled_rule_ids = [
                    *(r.rule_id for r in distill_res.activated_rules),
                    *(r.rule_id for r in distill_res.draft_rules),
                ]
        except Exception as exc:
            logger.warning("批量结算后自动蒸馏 Playbook 失败: %s", exc)

    by_id = {mem.id: _to_response(mem) for mem, _ in settled_pairs}
    final_items = [by_id.get(item.id, item) for item in settled_items]
    return BatchSettleResponse(
        as_of=as_of,
        scanned_count=len(pending_rows),
        settled_count=settled_count,
        insufficient_data_count=insufficient_count,
        skipped_not_due=skipped_not_due,
        deep_reflection_candidate_ids=kept_ids,
        reflected_memory_ids=reflected_ids,
        reflection_errors=reflection_errors,
        distilled_playbook_rule_ids=list(dict.fromkeys(distilled_rule_ids)),
        items=final_items,
    )
