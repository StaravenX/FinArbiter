"""FinArbiter 实时模拟实盘周频全量运行器（方案 B：全量 5 臂 + 自进化闭环）。

执行流程：
1. 为各策略臂初始化或复用独立 PostgreSQL SIMULATION 账本账户并绑定只读快照；
2. full_memory_on 在新周盘前先执行批量到期结算、LLM 深度反思与 Playbook 蒸馏；
3. 实时全市场状态感知 + 动态量化选股（AdaptiveScreenerPipeline）；
4. 共享实时客观四维 Fact，分别运行 full_memory_on、full_memory_off、baseline_a_single_llm、quant_only；
5. 投研档案落库 PostgreSQL 并幂等创建 AgentMemory 观察计划，全量结果、耗时与 Token 遥测落盘留档。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta, timezone
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from typing import Any

# 确保仓库根目录在 import 路径中
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from fin_arbiter.agent.schema import DispatchArtifacts, DispatchResponse
from fin_arbiter.core.config import settings
from fin_arbiter.core.database import get_session_factory
from fin_arbiter.core.execution import (
    ExecutionContext,
    execution_context_scope,
    execution_stage_scope,
)
from fin_arbiter.core.llm import generate_structured_output, get_chat_model
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.core.token_budget import StageTokenStats, TokenUsageSummary
from fin_arbiter.memory.batch import settle_due_memories
from fin_arbiter.memory.playbook import render_active_playbook_prompt
from fin_arbiter.memory.schema import BatchSettleRequest
from fin_arbiter.memory.service import (
    MemoryContext,
    ensure_observations_for_decisions,
    memory_context_scope,
)
from fin_arbiter.records.accounts import create_account, list_accounts, record_entries
from fin_arbiter.records.archives import save_research_archive
from fin_arbiter.records.context import (
    AccountBinding,
    bound_account_context,
    build_stock_holding_context,
    resolve_account_binding,
)
from fin_arbiter.records.schema import (
    AccountMode,
    CreateAccountRequest,
    LedgerEntryCreateRequest,
    LedgerEntryKind,
    RecordEntriesRequest,
)
from fin_arbiter.research.judgement.judge import JUDGEMENT_JUDGE_SYSTEM
from fin_arbiter.research.judgement.portfolio_manager import (
    PortfolioAllocationPlan,
    PortfolioManagerAgent,
    StockVerdictInput,
    apply_volatility_stop_loss_floor,
    build_limit_buy_orders,
)
from fin_arbiter.research.judgement.schema import ArbitrationResult, FinalArbitrationDecision
from fin_arbiter.research.screener.pipeline import AdaptiveScreenerPipeline
from fin_arbiter.research.screener.schema import ScreeningResult
from fin_arbiter.research.workflow import FinArbiter

SHANGHAI_TZ = timezone(timedelta(hours=8))
DEFAULT_ARMS = "csi300,quant_only,baseline_a_single_llm,full_memory_off,full_memory_on"
ARM_ACCOUNT_NAMES: dict[str, str] = {
    "full_memory_on": "FinArbiter 实时模拟盘 2026Q4",
    "full_memory_off": "FinArbiter 模拟盘·无记忆对照 2026Q4",
    "baseline_a_single_llm": "FinArbiter 模拟盘·单Agent对照 2026Q4",
    "quant_only": "FinArbiter 模拟盘·纯量化对照 2026Q4",
}
DEFAULT_SCREENER_QUERY = (
    "结合当前全市场状态简报，为周频调仓在全市场 A 股中筛选流动性充足、具备盈利质量、"
    "估值合理性或中期趋势动量依据的候选标的，排除 ST 股，控制单行业集中度，"
    "并结合市场环境自主确定合理的候选数量区间。"
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_live_week")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _accumulate_opt(current: int | None, delta: int | None) -> int | None:
    if delta is None:
        return current
    return (current or 0) + delta


def _merge_token_summaries(summaries: list[TokenUsageSummary]) -> TokenUsageSummary:
    """按阶段与总计合并多个 ExecutionContext 导出的 TokenUsageSummary。"""
    by_stage: dict[str, StageTokenStats] = {}
    folded_groups = 0
    compaction_count = 0
    saved_input_tokens = 0

    for summary in summaries:
        folded_groups += summary.folded_tool_groups
        compaction_count += summary.compaction_count
        saved_input_tokens += summary.saved_input_tokens
        for stage_key, stats in summary.by_stage.items():
            agg = by_stage.setdefault(stage_key, StageTokenStats())
            agg.calls += stats.calls
            agg.retries += stats.retries
            agg.input_tokens = _accumulate_opt(agg.input_tokens, stats.input_tokens)
            agg.output_tokens = _accumulate_opt(agg.output_tokens, stats.output_tokens)
            agg.cached_tokens = _accumulate_opt(agg.cached_tokens, stats.cached_tokens)
            agg.estimated_input_tokens += stats.estimated_input_tokens
            agg.estimated_output_tokens += stats.estimated_output_tokens
            agg.effective_input_tokens += stats.effective_input_tokens
            agg.effective_output_tokens += stats.effective_output_tokens
            agg.unknown_usage_calls += stats.unknown_usage_calls

    total_calls = sum(s.calls for s in by_stage.values())
    total_retries = sum(s.retries for s in by_stage.values())
    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_tokens: int | None = None
    for s in by_stage.values():
        input_tokens = _accumulate_opt(input_tokens, s.input_tokens)
        output_tokens = _accumulate_opt(output_tokens, s.output_tokens)
        cached_tokens = _accumulate_opt(cached_tokens, s.cached_tokens)

    total_tokens = (
        input_tokens + output_tokens
        if input_tokens is not None and output_tokens is not None
        else None
    )
    return TokenUsageSummary(
        total_calls=total_calls,
        total_retries=total_retries,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        cached_tokens=cached_tokens,
        estimated_input_tokens=sum(s.estimated_input_tokens for s in by_stage.values()),
        estimated_output_tokens=sum(s.estimated_output_tokens for s in by_stage.values()),
        unknown_usage_calls=sum(s.unknown_usage_calls for s in by_stage.values()),
        effective_input_tokens=sum(s.effective_input_tokens for s in by_stage.values()),
        effective_output_tokens=sum(s.effective_output_tokens for s in by_stage.values()),
        folded_tool_groups=folded_groups,
        compaction_count=compaction_count,
        saved_input_tokens=saved_input_tokens,
        by_stage=by_stage,
    )


def _round_lot_shares(amount: float, price: float) -> int:
    if amount <= 0 or price <= 0:
        return 0
    raw = int(Decimal(str(amount)) / Decimal(str(price)).quantize(Decimal("0.01"), rounding=ROUND_DOWN))
    return (raw // 100) * 100


def _ensure_simulation_account(account_name: str, initial_cash: Decimal) -> tuple[uuid.UUID, bool]:
    """查找同名 SIMULATION 账户，不存在时原子创建并写入初始入金。"""
    factory = get_session_factory()
    with factory() as session, session.begin():
        for acc in list_accounts(session):
            if acc.name == account_name and str(acc.mode) == str(AccountMode.SIMULATION):
                return acc.id, False

        account = create_account(
            session,
            CreateAccountRequest(name=account_name, mode=AccountMode.SIMULATION),
        )
        record_entries(
            session,
            account.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.DEPOSIT,
                        amount=initial_cash,
                        note="实时模拟实盘初始资金",
                    )
                ]
            ),
        )
        return account.id, True


def _build_account_summary(binding: AccountBinding) -> dict[str, Any]:
    snap = binding.snapshot
    total_equity = float(snap.total_equity) if snap.total_equity is not None else float(snap.cash)
    cash = float(snap.cash)
    total_mv = float(snap.total_market_value) if snap.total_market_value is not None else 0.0
    total_pos_pct = round((total_mv / total_equity) * 100.0, 2) if total_equity > 0 else 0.0
    cash_pct = round((cash / total_equity) * 100.0, 2) if total_equity > 0 else 100.0
    return {
        "account_id": str(binding.account_id),
        "account_name": binding.account_name,
        "account_mode": binding.account_mode,
        "account_version": binding.version,
        "total_equity": round(total_equity, 2),
        "available_cash": round(cash, 2),
        "total_market_value": round(total_mv, 2),
        "total_position_pct": total_pos_pct,
        "cash_pct": cash_pct,
        "holdings_count": len(snap.positions),
        "holdings": [
            {
                "stock_code": pos.stock_code,
                "quantity": pos.quantity,
                "sellable_shares": pos.sellable_shares,
                "average_cost": round(float(pos.average_cost), 4),
                "current_price": round(float(pos.current_price), 4) if pos.current_price is not None else None,
                "position_pct": round(float(pos.position_pct), 2) if pos.position_pct is not None else None,
                "unrealized_pnl_pct": (
                    round(float(pos.unrealized_pnl_pct), 2) if pos.unrealized_pnl_pct is not None else None
                ),
            }
            for pos in snap.positions
        ],
    }


def _accounts_match_state(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if abs(float(a["total_equity"]) - float(b["total_equity"])) > 1.0:
        return False
    if abs(float(a["available_cash"]) - float(b["available_cash"])) > 1.0:
        return False
    pos_a = {h["stock_code"]: int(h["quantity"]) for h in a.get("holdings") or []}
    pos_b = {h["stock_code"]: int(h["quantity"]) for h in b.get("holdings") or []}
    return pos_a == pos_b


def _build_verdict_inputs(
    results: list[ArbitrationResult],
    name_map: dict[str, str],
) -> list[StockVerdictInput]:
    verdicts: list[StockVerdictInput] = []
    for res in results:
        dec = res.decision
        tech = res.bundle.technical_fact
        holding = res.holding_context
        cur_price = float(dec.current_price or (tech.current_price if tech is not None else 0.0))
        atr_pct = float(tech.atr_14_pct) if (tech is not None and tech.atr_14_pct is not None) else None
        verdicts.append(
            StockVerdictInput(
                stock_code=res.stock_code,
                current_price=cur_price,
                rating=dec.rating.value if hasattr(dec.rating, "value") else str(dec.rating),
                confidence_score=int(dec.confidence_score),
                is_holding=bool(holding.is_holding),
                current_position_pct=float(holding.current_position_pct or 0.0),
                unrealized_pnl_pct=(
                    float(holding.unrealized_pnl_pct) if holding.unrealized_pnl_pct is not None else None
                ),
                atr_14_pct=atr_pct,
                stop_loss_price=dec.stop_loss_price,
                target_profit_price=dec.target_profit_price,
                entry_price_low=dec.entry_price_low,
                entry_price_high=dec.entry_price_high,
                executive_summary=f"{name_map.get(res.stock_code, '')} {dec.executive_summary}".strip(),
                risk_warnings=list(dec.review_conditions[:3]),
            )
        )
    return verdicts


def _build_verdict_inputs_from_decisions(
    decisions: dict[str, tuple[FinalArbitrationDecision, float, float | None, StockHoldingContext]],
    name_map: dict[str, str],
) -> list[StockVerdictInput]:
    verdicts: list[StockVerdictInput] = []
    for code, (dec, cur_price, atr_pct, holding) in decisions.items():
        verdicts.append(
            StockVerdictInput(
                stock_code=code,
                current_price=cur_price,
                rating=dec.rating.value if hasattr(dec.rating, "value") else str(dec.rating),
                confidence_score=int(dec.confidence_score),
                is_holding=bool(holding.is_holding),
                current_position_pct=float(holding.current_position_pct or 0.0),
                unrealized_pnl_pct=(
                    float(holding.unrealized_pnl_pct) if holding.unrealized_pnl_pct is not None else None
                ),
                atr_14_pct=atr_pct,
                stop_loss_price=dec.stop_loss_price,
                target_profit_price=dec.target_profit_price,
                entry_price_low=dec.entry_price_low,
                entry_price_high=dec.entry_price_high,
                executive_summary=f"{name_map.get(code, '')} {dec.executive_summary}".strip(),
                risk_warnings=list(dec.review_conditions[:3]),
            )
        )
    return verdicts


def _build_execution_orders(
    plan: PortfolioAllocationPlan,
    decisions_map: dict[str, tuple[FinalArbitrationDecision, float, float | None]],
    binding: AccountBinding,
) -> list[dict[str, Any]]:
    snap = binding.snapshot
    total_equity = float(snap.total_equity) if snap.total_equity is not None else float(snap.cash)
    pos_map = {p.stock_code: p for p in snap.positions}
    orders_out: list[dict[str, Any]] = []

    for alloc in sorted(plan.orders, key=lambda o: o.priority):
        item = decisions_map.get(alloc.stock_code)
        if item is None:
            continue
        dec, signal_price, atr_pct = item
        holding = pos_map.get(alloc.stock_code)
        cur_pct = float(holding.position_pct or 0.0) if holding is not None else 0.0
        cur_shares = int(holding.quantity) if holding is not None else 0

        if alloc.action == "BUY" and alloc.target_position_pct > cur_pct:
            tranches = build_limit_buy_orders(
                stock_code=alloc.stock_code,
                signal_price=signal_price,
                target_position_pct=alloc.target_position_pct,
                entry_price_high=dec.entry_price_high,
                entry_price_low=dec.entry_price_low,
                stop_loss_price=dec.stop_loss_price,
                target_profit_price=dec.target_profit_price,
                atr_14_pct=atr_pct,
                reason=f"PM_BUY({dec.rating.value})",
            )
            prev_pct = cur_pct
            for idx, tr in enumerate(tranches, start=1):
                cum_pct = float(tr["target_position_pct"])
                inc_pct = max(0.0, cum_pct - prev_pct)
                prev_pct = max(prev_pct, cum_pct)
                ref_px = float(tr["entry_price_high"] or signal_price)
                inc_amount = round(total_equity * inc_pct / 100.0, 2)
                sug_shares = _round_lot_shares(inc_amount, ref_px)
                orders_out.append(
                    {
                        **tr,
                        "tranche": idx,
                        "priority": alloc.priority,
                        "signal_price": round(signal_price, 4),
                        "cumulative_target_pct": round(cum_pct, 2),
                        "incremental_target_pct": round(inc_pct, 2),
                        "estimated_amount": inc_amount,
                        "suggested_shares": sug_shares,
                        "order_validity": "OPEN_ONLY" if tr.get("open_only") else "WEEKLY_GTC_LIMIT",
                        "rationale": alloc.rationale,
                    }
                )
        elif alloc.action in {"SELL", "REDUCE"} and holding is not None:
            liquidate = alloc.action == "SELL" or alloc.target_position_pct <= 0.0
            delta_pct = cur_pct if liquidate else max(0.0, cur_pct - alloc.target_position_pct)
            est_amt = round(total_equity * delta_pct / 100.0, 2)
            sell_shares = cur_shares if liquidate else min(cur_shares, _round_lot_shares(est_amt, signal_price))
            orders_out.append(
                {
                    "side": "SELL",
                    "stock_code": alloc.stock_code,
                    "priority": alloc.priority,
                    "signal_price": round(signal_price, 4),
                    "liquidate": liquidate,
                    "target_position_pct": round(alloc.target_position_pct, 2),
                    "suggested_shares": sell_shares,
                    "estimated_amount": est_amt,
                    "exit_price_low": dec.exit_price_low,
                    "exit_price_high": dec.exit_price_high,
                    "order_validity": "WEEKLY_OPEN",
                    "reason": f"PM_{alloc.action}",
                    "rationale": alloc.rationale,
                }
            )
        elif alloc.action == "HOLD" and holding is not None:
            safe_sl = apply_volatility_stop_loss_floor(
                signal_price,
                dec.stop_loss_price,
                atr_14_pct=atr_pct,
            )
            orders_out.append(
                {
                    "side": "HOLD",
                    "stock_code": alloc.stock_code,
                    "priority": alloc.priority,
                    "signal_price": round(signal_price, 4),
                    "target_position_pct": round(alloc.target_position_pct, 2),
                    "current_shares": cur_shares,
                    "stop_loss_price": safe_sl,
                    "target_profit_price": dec.target_profit_price,
                    "rationale": alloc.rationale,
                }
            )
    return orders_out


def _run_memory_evolution(week_label: str, as_of_utc: datetime, output_dir: Path) -> tuple[dict[str, Any], TokenUsageSummary]:
    """在盘前新周决策前执行批量到期结算、LLM 深度复盘与 Playbook 蒸馏。"""
    t0 = time.perf_counter()
    evo_ctx = ExecutionContext(task_id=f"live-{week_label}-memory-evo", enforce_budget=False)
    with (
        execution_context_scope(evo_ctx),
        execution_stage_scope("memory_evolution"),
        get_session_factory()() as session,
        session.begin(),
    ):
        resp = settle_due_memories(
                session,
                BatchSettleRequest(
                    as_of=as_of_utc,
                    auto_reflect=True,
                    auto_distill=True,
                    auto_approve_playbook=True,
                ),
            )
    elapsed = round(time.perf_counter() - t0, 2)
    tok = evo_ctx.export_token_usage()
    payload = {
        "elapsed_seconds": elapsed,
        "token_usage": tok.model_dump(mode="json"),
        "result": resp.model_dump(mode="json"),
    }
    _write_json(output_dir / "memory_evolution.json", payload)
    logger.info(
        "自进化结算完成: 扫描=%d, 结算=%d, 反思=%d, 蒸馏规则=%d, 耗时=%.2fs",
        resp.scanned_count,
        resp.settled_count,
        len(resp.reflected_memory_ids),
        len(resp.distilled_playbook_rule_ids),
        elapsed,
    )
    return payload, tok


def _run_single_stock(
    arbiter: FinArbiter,
    code: str,
    binding: AccountBinding,
    memory_ctx: MemoryContext | None,
    week_label: str,
    stock_path: Path,
    force: bool,
    tag: str = "on",
    market_regime: dict[str, Any] | None = None,
) -> tuple[ArbitrationResult | None, TokenUsageSummary, dict[str, Any]]:
    """执行单只标的实时深度投研并落盘，支持失败重试与断点复用。"""
    if stock_path.exists() and not force:
        logger.info("检测到已有单股留档，复用: %s", stock_path)
        saved = json.loads(stock_path.read_text(encoding="utf-8"))
        res = ArbitrationResult.model_validate(saved["result"])
        tok = TokenUsageSummary.model_validate(saved["token_usage"])
        return res, tok, saved["meta"]

    last_err: Exception | None = None
    for attempt in range(2):
        t0 = time.perf_counter()
        stock_ctx = ExecutionContext(
            task_id=f"live-{week_label}-{tag}-{code}-try{attempt + 1}",
            enforce_budget=False,
        )
        try:
            with (
                bound_account_context(binding),
                memory_context_scope(memory_ctx),
                execution_context_scope(stock_ctx),
            ):
                res = asyncio.run(
                    arbiter.arbitrate_async(
                        stock_code=code,
                        as_of_date=None,
                        market_regime=market_regime,
                    )
                )
            elapsed = round(time.perf_counter() - t0, 2)
            tok = stock_ctx.export_token_usage()
            meta = {
                "stock_code": code,
                "status": "SUCCESS",
                "attempts": attempt + 1,
                "elapsed_seconds": elapsed,
                "stage_elapsed": dict(res.stage_elapsed),
                "analyst_elapsed": dict(res.bundle.elapsed_times),
                "rating": res.decision.rating.value,
                "confidence_score": res.decision.confidence_score,
                "dominant_side": res.debate_record.memo.dominant_side,
                "memory_status": (res.memory_provenance or {}).get("status"),
                "hit_memory_count": len((res.memory_provenance or {}).get("hit_memory_ids") or []),
                "playbook_rule_count": len((res.memory_provenance or {}).get("playbook_rule_ids") or []),
                "error": None,
            }
            _write_json(
                stock_path,
                {
                    "meta": meta,
                    "token_usage": tok.model_dump(mode="json"),
                    "result": res.model_dump(mode="json"),
                },
            )
            logger.info(
                "[%s] 标的 %s 完成: %s (置信度 %d, %.1fs, %d tokens, memory=%s)",
                tag,
                code,
                res.decision.rating.value,
                res.decision.confidence_score,
                elapsed,
                tok.total_tokens or (tok.effective_input_tokens + tok.effective_output_tokens),
                meta["memory_status"],
            )
            return res, tok, meta
        except Exception as exc:
            last_err = exc
            logger.warning("[%s] 标的 %s 第 %d 次执行失败: %s", tag, code, attempt + 1, exc)

    err_meta = {
        "stock_code": code,
        "status": "FAILED",
        "attempts": 2,
        "elapsed_seconds": 0.0,
        "stage_elapsed": {},
        "analyst_elapsed": {},
        "rating": None,
        "confidence_score": None,
        "dominant_side": None,
        "error": f"{type(last_err).__name__}: {last_err}",
    }
    _write_json(stock_path, {"meta": err_meta, "token_usage": TokenUsageSummary().model_dump(mode="json")})
    return None, TokenUsageSummary(), err_meta


def _run_quant_only_arm(
    *,
    screener_result: ScreeningResult,
    results_map: dict[str, ArbitrationResult],
    binding: AccountBinding,
    max_holdings: int,
    max_total_position_pct: float,
    output_path: Path,
) -> dict[str, Any]:
    """0 Token 纯量化对照臂：按当周选股结果前 max_holdings 只等权配仓。"""
    account_summary = _build_account_summary(binding)
    snap = binding.snapshot
    total_equity = float(snap.total_equity) if snap.total_equity is not None else float(snap.cash)
    pos_map = {p.stock_code: p for p in snap.positions}

    target_pool = screener_result.candidates[: max(1, max_holdings)]
    target_codes = {c.stock_code for c in target_pool}
    equal_pct = round(min(max_total_position_pct, 95.0) / len(target_pool), 2) if target_pool else 0.0

    orders_out: list[dict[str, Any]] = []
    # 退出不在本期目标池中的已有持仓
    for pos in snap.positions:
        if pos.stock_code not in target_codes:
            ref_px = float(pos.current_price or pos.average_cost)
            orders_out.append(
                {
                    "side": "SELL",
                    "stock_code": pos.stock_code,
                    "priority": 1,
                    "signal_price": round(ref_px, 4),
                    "liquidate": True,
                    "target_position_pct": 0.0,
                    "suggested_shares": int(pos.quantity),
                    "estimated_amount": round(ref_px * int(pos.quantity), 2),
                    "order_validity": "WEEKLY_OPEN",
                    "reason": "QUANT_ROTATE_OUT",
                    "rationale": "不在本期量化选股池内，轮换卖出",
                }
            )

    for idx, cand in enumerate(target_pool, start=1):
        code = cand.stock_code
        res = results_map.get(code)
        tech = res.bundle.technical_fact if res is not None else None
        signal_price = float(cand.current_price or (tech.current_price if tech is not None else 0.0))
        atr_pct = float(tech.atr_14_pct) if (tech is not None and tech.atr_14_pct is not None) else None
        safe_sl = apply_volatility_stop_loss_floor(signal_price, None, atr_14_pct=atr_pct)
        holding = pos_map.get(code)
        cur_pct = float(holding.position_pct or 0.0) if holding is not None else 0.0
        if equal_pct > cur_pct and signal_price > 0:
            inc_pct = round(equal_pct - cur_pct, 2)
            inc_amt = round(total_equity * inc_pct / 100.0, 2)
            buy_cap = round(signal_price * 1.095, 2)
            orders_out.append(
                {
                    "side": "BUY",
                    "stock_code": code,
                    "tranche": 1,
                    "priority": idx,
                    "signal_price": round(signal_price, 4),
                    "cumulative_target_pct": equal_pct,
                    "incremental_target_pct": inc_pct,
                    "entry_price_low": None,
                    "entry_price_high": buy_cap,
                    "open_only": True,
                    "stop_loss_price": safe_sl,
                    "target_profit_price": round(signal_price * 1.15, 2),
                    "estimated_amount": inc_amt,
                    "suggested_shares": _round_lot_shares(inc_amt, signal_price),
                    "order_validity": "OPEN_ONLY",
                    "reason": "QUANT_EQUAL_WEIGHT",
                    "rationale": f"量化等权目标 {equal_pct:.1f}%",
                }
            )
        elif holding is not None:
            orders_out.append(
                {
                    "side": "HOLD",
                    "stock_code": code,
                    "priority": idx,
                    "signal_price": round(signal_price, 4),
                    "target_position_pct": round(cur_pct, 2),
                    "current_shares": int(holding.quantity),
                    "stop_loss_price": safe_sl,
                    "target_profit_price": round(signal_price * 1.15, 2),
                    "rationale": "维持量化等权持仓",
                }
            )

    payload = {
        "arm": "quant_only",
        "elapsed_seconds": 0.0,
        "token_usage": TokenUsageSummary().model_dump(mode="json"),
        "account_summary": account_summary,
        "target_total_position_pct": round(equal_pct * len(target_pool), 2),
        "market_regime_view": "QUANT_STATIC_95",
        "decisions": [
            {"stock_code": c.stock_code, "rating": "QUANT_BUY", "confidence_score": None}
            for c in target_pool
        ],
        "execution_orders": orders_out,
        "decision_id_map": {},
    }
    _write_json(output_path, payload)
    return payload


def _run_baseline_a_arm(
    *,
    week_label: str,
    stock_results: list[ArbitrationResult],
    market_regime: dict[str, Any],
    name_map: dict[str, str],
    binding: AccountBinding,
    max_holdings: int,
    max_single_position_pct: float,
    max_total_position_pct: float,
    output_path: Path,
    force: bool,
) -> tuple[dict[str, Any], TokenUsageSummary]:
    """Baseline A 单 Agent 对照：共享客观四维 Fact 直出决议 + 组合管理师配权。"""
    if output_path.exists() and not force:
        saved = json.loads(output_path.read_text(encoding="utf-8"))
        tok = TokenUsageSummary.model_validate(saved["token_usage"])
        logger.info("复用已有 baseline_a_single_llm 留档: %s", output_path)
        return saved, tok

    t0 = time.perf_counter()
    ctx = ExecutionContext(task_id=f"live-{week_label}-baseline-a", enforce_budget=False)
    account_summary = _build_account_summary(binding)
    decisions_full: dict[str, tuple[FinalArbitrationDecision, float, float | None, StockHoldingContext]] = {}
    decisions_short: dict[str, tuple[FinalArbitrationDecision, float, float | None]] = {}

    model = get_chat_model(model_name=settings.deep_model, temperature=0.1)
    with execution_context_scope(ctx):
        for res in stock_results:
            code = res.stock_code
            tech = res.bundle.technical_fact
            cur_px = float(tech.current_price if tech is not None else res.decision.current_price)
            atr_pct = float(tech.atr_14_pct) if (tech is not None and tech.atr_14_pct is not None) else None
            hold_ctx = build_stock_holding_context(code, binding=binding)
            facts_payload = {
                "technical": tech.model_dump(mode="json") if tech is not None else None,
                "fundamental": res.bundle.fundamental_fact.model_dump(mode="json")
                if res.bundle.fundamental_fact is not None
                else None,
                "sentiment": res.bundle.sentiment_fact.model_dump(mode="json")
                if res.bundle.sentiment_fact is not None
                else None,
                "news": res.bundle.news_fact.model_dump(mode="json")
                if res.bundle.news_fact is not None
                else None,
            }
            user_prompt = (
                f"【标的代码】: {code}\n"
                f"【当前基准价格】: {cur_px} 元\n"
                f"【当前持仓上下文】:\n{hold_ctx.model_dump_json(indent=2)}\n\n"
                f"【四维客观数据】:\n{json.dumps(facts_payload, ensure_ascii=False, indent=2)}\n\n"
                "请直接基于上述客观事实与持仓上下文，输出符合 Schema 契约的结构化投资决议。"
                "若空仓仅选 BUY/STRONG_BUY/WATCH/HIGH_RISK_AVOID，若持仓可选 HOLD/REDUCE/BUY/STRONG_BUY/HIGH_RISK_AVOID。"
            )
            val_ctx: dict[str, Any] = {
                "stock_code": code,
                "current_price": cur_px,
                "is_holding": hold_ctx.is_holding,
                "current_position_pct": hold_ctx.current_position_pct,
            }
            if atr_pct is not None and atr_pct > 0:
                val_ctx["atr_14_pct"] = atr_pct
            with execution_stage_scope("baseline_a_single_llm"):
                dec = generate_structured_output(
                    system_prompt=JUDGEMENT_JUDGE_SYSTEM,
                    user_prompt=user_prompt,
                    response_model=FinalArbitrationDecision,
                    model=model,
                    validation_context=val_ctx,
                )
            decisions_full[code] = (dec, cur_px, atr_pct, hold_ctx)
            decisions_short[code] = (dec, cur_px, atr_pct)

        verdict_inputs = _build_verdict_inputs_from_decisions(decisions_full, name_map)
        with execution_stage_scope("baseline_a_pm"):
            pm_plan = PortfolioManagerAgent().allocate(
                market_regime=market_regime,
                account_summary=account_summary,
                verdicts=verdict_inputs,
                max_holdings=max_holdings,
                max_single_position_pct=max_single_position_pct,
                max_total_position_pct=max_total_position_pct,
            )

    elapsed = round(time.perf_counter() - t0, 2)
    tok = ctx.export_token_usage()
    execution_orders = _build_execution_orders(pm_plan, decisions_short, binding)
    payload = {
        "arm": "baseline_a_single_llm",
        "elapsed_seconds": elapsed,
        "token_usage": tok.model_dump(mode="json"),
        "account_summary": account_summary,
        "market_regime_view": pm_plan.market_regime_view,
        "target_total_position_pct": pm_plan.target_total_position_pct,
        "plan": pm_plan.model_dump(mode="json"),
        "decisions": [
            {
                "stock_code": code,
                "rating": dec.rating.value,
                "confidence_score": dec.confidence_score,
                "decision": dec.model_dump(mode="json"),
            }
            for code, (dec, _, _, _) in decisions_full.items()
        ],
        "execution_orders": execution_orders,
        "decision_id_map": {},
    }
    _write_json(output_path, payload)
    logger.info(
        "baseline_a_single_llm 完成: regime=%s, target_total=%.1f%%, 耗时=%.2fs, %d tokens",
        pm_plan.market_regime_view,
        pm_plan.target_total_position_pct,
        elapsed,
        tok.total_tokens or (tok.effective_input_tokens + tok.effective_output_tokens),
    )
    return payload, tok


def _format_weekly_report(
    *,
    week_label: str,
    started_at_cst: datetime,
    completed_at_cst: datetime,
    account_summary: dict[str, Any],
    archive_info: dict[str, Any],
    observation_ids: list[str],
    evo_payload: dict[str, Any] | None,
    screener_result: ScreeningResult,
    screener_elapsed: float,
    stock_results: list[ArbitrationResult],
    stock_metas: dict[str, dict[str, Any]],
    stock_tokens: dict[str, TokenUsageSummary],
    pm_plan: PortfolioAllocationPlan | None,
    pm_elapsed: float,
    execution_orders: list[dict[str, Any]],
    arm_payloads: dict[str, dict[str, Any]],
    total_elapsed: float,
    total_tokens: TokenUsageSummary,
    name_map: dict[str, str],
) -> str:
    lines: list[str] = [
        f"# FinArbiter 实时模拟实盘周报（方案 B 全量 5 臂）— {week_label}",
        "",
        "## 一、账户与自进化闭环状态",
        f"- 运行时段（北京时间）：`{started_at_cst.strftime('%Y-%m-%d %H:%M:%S')}` → `{completed_at_cst.strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- 主账户（`full_memory_on`）：{account_summary['account_name']}（ID `{account_summary['account_id']}`，总权益 `¥{account_summary['total_equity']:,.2f}`，现金 `{account_summary['cash_pct']:.2f}%`，持仓 {account_summary['holdings_count']} 只）",
        f"- 模型配置：quick=`{settings.quick_model}` / deep=`{settings.deep_model}`",
        f"- PostgreSQL 投研档案：`research_id={archive_info.get('research_id')}`（`decision_ids` 共 {len(archive_info.get('decision_ids') or [])} 条，状态：`{archive_info.get('status')}`）",
        f"- 本周新增/确认观察计划（`AgentMemory`）：`{len(observation_ids)}` 条"
        + (f"（ID：{', '.join(observation_ids)}）" if observation_ids else ""),
    ]
    if evo_payload:
        ev = evo_payload.get("result") or {}
        lines.append(
            f"- 盘前自进化结算：扫描 `{ev.get('scanned_count', 0)}` 条，结算 `{ev.get('settled_count', 0)}` 条，"
            f"深度反思 `{len(ev.get('reflected_memory_ids') or [])}` 条，"
            f"蒸馏规则 `{len(ev.get('distilled_playbook_rule_ids') or [])}` 条（耗时 `{evo_payload.get('elapsed_seconds', 0):.2f}s`）"
        )
    else:
        lines.append("- 盘前自进化结算：复用首周快照模式，跳过盘前结算（第 2 周起自动执行）。")

    lines.extend(
        [
            "",
            "## 二、实时市场状态与动态选股",
            f"- 选股策略：`{screener_result.strategy.strategy_name}` | 市场判断：`{screener_result.strategy.market_sentiment}` | 排序键：`{screener_result.strategy.sort_by}` | 耗时：`{screener_elapsed:.2f}s`",
        ]
    )
    if screener_result.strategy.factor_weights:
        lines.append(
            "- 动态因子权重：" + ", ".join(f"{k}={v}" for k, v in screener_result.strategy.factor_weights.items())
        )
    if mb := screener_result.market_breadth:
        lines.append(
            f"- 市场广度：总计 {mb.get('total_count', 0)} 只，当日下跌占比 {mb.get('decline_ratio', 0.0) * 100:.1f}%"
            + (f"，5日上涨占比 {mb['adv_5d_ratio'] * 100:.1f}%" if mb.get("adv_5d_ratio") is not None else "")
            + (f"，20日上涨占比 {mb['adv_20d_ratio'] * 100:.1f}%" if mb.get("adv_20d_ratio") is not None else "")
            + (f"，20日中位涨跌 {mb['median_pct_20d']:+.2f}%" if mb.get("median_pct_20d") is not None else "")
        )
    lines.extend(
        [
            "",
            "| 代码 | 名称 | 现价 | 当日涨跌 | PE(TTM) | 总市值(亿) | 换手率 |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for c in screener_result.candidates:
        pe_s = f"{c.pe_ttm:.2f}" if c.pe_ttm is not None else "-"
        mv_s = f"{c.market_cap_bn:.1f}" if c.market_cap_bn is not None else "-"
        to_s = f"{c.turnover_rate:.2f}%" if c.turnover_rate is not None else "-"
        lines.append(
            f"| {c.stock_code} | {c.stock_name} | {c.current_price:.2f} | {c.pct_change_1d:+.2f}% | {pe_s} | {mv_s} | {to_s} |"
        )

    lines.extend(
        [
            "",
            "## 三、多臂盘前配置与委托总览",
            "",
            "| 策略臂 | 市场判定 | 目标总仓位 | 标的评级 | 委托笔数 | 复用/备注 |",
            "| :--- | :--- | ---: | :--- | ---: | :--- |",
        ]
    )
    for arm_name in ("quant_only", "baseline_a_single_llm", "full_memory_off", "full_memory_on"):
        ap = arm_payloads.get(arm_name)
        if not ap:
            continue
        decs_str = ", ".join(f"{d['stock_code']}:{d['rating']}" for d in ap.get("decisions") or []) or "—"
        note = ap.get("reused_from") or "独立运行"
        lines.append(
            f"| `{arm_name}` | `{ap.get('market_regime_view', '-')}` | {ap.get('target_total_position_pct', 0):.1f}% "
            f"| {decs_str} | {len(ap.get('execution_orders') or [])} | {note} |"
        )

    lines.extend(
        [
            "",
            "## 四、`full_memory_on` 个股深度投研与本周可执行委托计划",
            "",
            "| 代码 | 名称 | 现价 | 评级 | 置信度 | 多空倾向 | 建仓区间 | 保护后止损 | 参考目标价 | 耗时 | Token(输入/输出) |",
            "| :--- | :--- | ---: | :--- | ---: | :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
    )
    for res in stock_results:
        dec = res.decision
        tech = res.bundle.technical_fact
        atr_pct = float(tech.atr_14_pct) if (tech is not None and tech.atr_14_pct is not None) else None
        safe_sl = apply_volatility_stop_loss_floor(
            dec.entry_price_high or dec.current_price,
            dec.stop_loss_price,
            atr_14_pct=atr_pct,
        )
        band = (
            f"{dec.entry_price_low:.2f}–{dec.entry_price_high:.2f}"
            if dec.entry_price_low is not None and dec.entry_price_high is not None
            else "-"
        )
        sl_s = f"{safe_sl:.2f}" if safe_sl is not None else "-"
        tp_s = f"{dec.target_profit_price:.2f}" if dec.target_profit_price is not None else "-"
        m = stock_metas.get(res.stock_code, {})
        tok = stock_tokens.get(res.stock_code, TokenUsageSummary())
        lines.append(
            f"| {res.stock_code} | {name_map.get(res.stock_code, '-')} | {dec.current_price:.2f} "
            f"| {dec.rating.value} | {dec.confidence_score} | {res.debate_record.memo.dominant_side} "
            f"| {band} | {sl_s} | {tp_s} | {m.get('elapsed_seconds', 0.0):.1f}s "
            f"| {tok.effective_input_tokens:,}/{tok.effective_output_tokens:,} |"
        )

    if pm_plan is not None:
        lines.extend(
            [
                "",
                f"- 组合管理师：`{pm_plan.market_regime_view}` | 目标总仓位：`{pm_plan.target_total_position_pct:.1f}%` | 耗时：`{pm_elapsed:.2f}s`",
                "",
                "| 优先级 | 动作 | 代码 | 名称 | 有效期 | 目标总占比 | 增量占比 | 限价/保护上限 | 止损价 | 参考目标价 | 建议股数 | 预估金额 |",
                "| ---: | :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for o in execution_orders:
            side = o["side"]
            code = o["stock_code"]
            if side == "BUY":
                cap = o.get("entry_price_high")
                cap_s = f"{cap:.2f}" if cap is not None else "-"
                sl_s = f"{o['stop_loss_price']:.2f}" if o.get("stop_loss_price") is not None else "-"
                tp_s = f"{o['target_profit_price']:.2f}" if o.get("target_profit_price") is not None else "-"
                lines.append(
                    f"| {o['priority']} | BUY(第{o['tranche']}档) | {code} | {name_map.get(code, '-')} "
                    f"| {o['order_validity']} | {o['cumulative_target_pct']:.1f}% | {o['incremental_target_pct']:.1f}% "
                    f"| {cap_s} | {sl_s} | {tp_s} | {o['suggested_shares']:,} | ¥{o['estimated_amount']:,.2f} |"
                )
            elif side == "SELL":
                lines.append(
                    f"| {o['priority']} | {o['reason']} | {code} | {name_map.get(code, '-')} "
                    f"| {o['order_validity']} | {o['target_position_pct']:.1f}% | - | - | - | - "
                    f"| {o['suggested_shares']:,} | ¥{o['estimated_amount']:,.2f} |"
                )
            else:
                sl_s = f"{o['stop_loss_price']:.2f}" if o.get("stop_loss_price") is not None else "-"
                tp_s = f"{o['target_profit_price']:.2f}" if o.get("target_profit_price") is not None else "-"
                lines.append(
                    f"| {o['priority']} | HOLD | {code} | {name_map.get(code, '-')} "
                    f"| - | {o['target_position_pct']:.1f}% | 0.0% | - | {sl_s} | {tp_s} "
                    f"| {o['current_shares']:,} | - |"
                )

    lines.extend(
        [
            "",
            "## 五、全链路 Token 消耗与耗时统计",
            f"- 端到端总耗时：`{total_elapsed:.2f}s`",
            f"- 模型调用总次数：`{total_tokens.total_calls}`（重试 `{total_tokens.total_retries}` 次）",
            f"- 总 Token：`{total_tokens.total_tokens:,}`（输入 `{total_tokens.input_tokens or 0:,}` / 输出 `{total_tokens.output_tokens or 0:,}` / 缓存命中 `{total_tokens.cached_tokens or 0:,}`）"
            if total_tokens.total_tokens is not None
            else f"- 估算总 Token：`{total_tokens.effective_input_tokens + total_tokens.effective_output_tokens:,}`",
            "",
            "| 阶段 | 调用次数 | 重试 | 输入 Token | 输出 Token | 缓存命中 Token |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for stage_key, st in sorted(total_tokens.by_stage.items()):
        lines.append(
            f"| {stage_key} | {st.calls} | {st.retries} "
            f"| {st.effective_input_tokens:,} | {st.effective_output_tokens:,} | {st.cached_tokens or 0:,} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="FinArbiter 实时模拟实盘周频全量运行器（方案 B）")
    parser.add_argument("--account-name", default=ARM_ACCOUNT_NAMES["full_memory_on"])
    parser.add_argument("--initial-cash", type=float, default=1_000_000.0)
    parser.add_argument("--week-label", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--arms", default=DEFAULT_ARMS)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--max-holdings", type=int, default=5)
    parser.add_argument("--max-single-position-pct", type=float, default=30.0)
    parser.add_argument("--max-total-position-pct", type=float, default=95.0)
    parser.add_argument("--reuse-snapshot", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    started_utc = datetime.now(UTC)
    started_cst = started_utc.astimezone(SHANGHAI_TZ)
    week_label = args.week_label or f"week_{started_cst.strftime('%Y-%m-%d')}"
    output_dir = Path(args.output_dir) if args.output_dir else (_REPO_ROOT / "eval_runs" / "live_paper_2026Q4" / week_label)
    stocks_dir = output_dir / "stocks"
    stocks_off_dir = output_dir / "stocks_off"
    arms_dir = output_dir / "arms"
    output_dir.mkdir(parents=True, exist_ok=True)
    stocks_dir.mkdir(parents=True, exist_ok=True)
    arms_dir.mkdir(parents=True, exist_ok=True)

    existing_meta: dict[str, Any] | None = None
    if args.reuse_snapshot and (output_dir / "run_meta.json").exists():
        existing_meta = json.loads((output_dir / "run_meta.json").read_text(encoding="utf-8"))
        if existing_meta.get("started_at_utc"):
            started_utc = datetime.fromisoformat(str(existing_meta["started_at_utc"]))
            started_cst = started_utc.astimezone(SHANGHAI_TZ)

    run_t0 = time.perf_counter()
    logger.info("启动方案 B 实时模拟实盘运行: week=%s, arms=%s, reuse=%s", week_label, selected_arms, args.reuse_snapshot)

    # 1. 初始化/复用各策略臂独立 SIMULATION 账户
    arm_names = dict(ARM_ACCOUNT_NAMES)
    arm_names["full_memory_on"] = args.account_name
    bindings: dict[str, AccountBinding] = {}
    account_summaries: dict[str, dict[str, Any]] = {}
    for arm in selected_arms:
        if arm == "csi300":
            continue
        acc_id, created_new = _ensure_simulation_account(arm_names[arm], Decimal(str(args.initial_cash)))
        bindings[arm] = resolve_account_binding(account_id=str(acc_id))
        account_summaries[arm] = _build_account_summary(bindings[arm])
        logger.info("账本就绪 [%s]: name=%s id=%s (新建=%s)", arm, arm_names[arm], acc_id, created_new)

    binding_on = bindings.get("full_memory_on")
    if binding_on is None:
        raise ValueError("方案 B 运行需包含 full_memory_on 臂")
    account_summary_on = account_summaries["full_memory_on"]
    all_token_summaries: list[TokenUsageSummary] = []

    # 2. 阶段 0：盘前自进化（结算到期观察记忆 + LLM 深度反思 + Playbook 蒸馏）
    evo_payload: dict[str, Any] | None = None
    if not args.reuse_snapshot:
        evo_payload, evo_tokens = _run_memory_evolution(week_label, started_utc, output_dir)
        all_token_summaries.append(evo_tokens)

    # 3. 阶段 1：实时全市场状态感知 + 动态选股（或复用锁定快照）
    screener_path = output_dir / "market_regime_and_screener.json"
    screener_query = DEFAULT_SCREENER_QUERY
    if args.reuse_snapshot and screener_path.exists():
        saved_scr = json.loads(screener_path.read_text(encoding="utf-8"))
        screener_result = ScreeningResult.model_validate(saved_scr["result"])
        screener_elapsed = float(saved_scr.get("elapsed_seconds", 0.0))
        screener_tokens = TokenUsageSummary.model_validate(saved_scr["token_usage"])
        logger.info("复用锁定盘前选股快照: 命中 %d 只", len(screener_result.candidates))
    else:
        screener_ctx = ExecutionContext(task_id=f"live-{week_label}-screener", enforce_budget=False)
        t_screen = time.perf_counter()
        with execution_context_scope(screener_ctx), execution_stage_scope("screener_planner"):
            screener_result = AdaptiveScreenerPipeline().run(
                user_query=screener_query,
                custom_df=None,
                max_iterations=2,
                allow_relaxation=True,
            )
        screener_elapsed = round(time.perf_counter() - t_screen, 2)
        screener_tokens = screener_ctx.export_token_usage()
        _write_json(
            screener_path,
            {
                "elapsed_seconds": screener_elapsed,
                "token_usage": screener_tokens.model_dump(mode="json"),
                "result": screener_result.model_dump(mode="json"),
            },
        )
    all_token_summaries.append(screener_tokens)

    name_map: dict[str, str] = {c.stock_code: c.stock_name for c in screener_result.candidates}
    target_codes: list[str] = []
    for pos in binding_on.snapshot.positions:
        if pos.stock_code not in target_codes:
            target_codes.append(pos.stock_code)
    cand_slice = (
        screener_result.candidates[: args.max_candidates]
        if args.max_candidates is not None and args.max_candidates > 0
        else screener_result.candidates
    )
    for cand in cand_slice:
        if cand.stock_code not in target_codes:
            target_codes.append(cand.stock_code)
    if not target_codes:
        raise RuntimeError("实时选股未命中任何候选标的，且账户无现有持仓，中止本次运行")

    # 4. 阶段 2：full_memory_on 全量实时深度投研（挂载 MemoryContext）
    market_regime = screener_result.market_breadth or {}
    locked_regime_view = (
        str((market_regime.get("regime_composite") or {}).get("regime_label") or "").strip().upper() or None
    )
    arbiter = FinArbiter()
    memory_ctx_on = MemoryContext(as_of=started_utc, use_memory=True)
    stock_results: list[ArbitrationResult] = []
    stock_metas: dict[str, dict[str, Any]] = {}
    stock_tokens: dict[str, TokenUsageSummary] = {}

    for idx, code in enumerate(target_codes, start=1):
        logger.info("[%d/%d] 处理标的 %s (full_memory_on)...", idx, len(target_codes), code)
        res, tok, meta = _run_single_stock(
            arbiter=arbiter,
            code=code,
            binding=binding_on,
            memory_ctx=memory_ctx_on,
            week_label=week_label,
            stock_path=stocks_dir / f"{code}.json",
            force=(args.force and not args.reuse_snapshot),
            tag="on",
            market_regime=market_regime,
        )
        stock_metas[code] = meta
        stock_tokens[code] = tok
        all_token_summaries.append(tok)
        if res is not None:
            stock_results.append(res)
            if code not in name_map:
                name_map[code] = getattr(res.bundle.fundamental_fact, "stock_name", "") or code

    if not stock_results:
        raise RuntimeError("所有目标标的实时深度投研均失败，中止本次运行")

    # 5. 阶段 3：full_memory_on 组合管理师配置与两档委托计划
    results_map = {r.stock_code: r for r in stock_results}
    decisions_short_on = {
        r.stock_code: (
            r.decision,
            float(r.decision.current_price or (r.bundle.technical_fact.current_price if r.bundle.technical_fact else 0.0)),
            float(r.bundle.technical_fact.atr_14_pct)
            if (r.bundle.technical_fact and r.bundle.technical_fact.atr_14_pct is not None)
            else None,
        )
        for r in stock_results
    }
    market_regime = screener_result.market_breadth or {}
    pm_path = output_dir / "portfolio_plan.json"
    if args.reuse_snapshot and pm_path.exists():
        saved_pm = json.loads(pm_path.read_text(encoding="utf-8"))
        pm_plan = PortfolioAllocationPlan.model_validate(saved_pm["plan"])
        pm_elapsed = float(saved_pm.get("elapsed_seconds", 0.0))
        pm_tokens = TokenUsageSummary.model_validate(saved_pm["token_usage"])
        execution_orders_on = list(saved_pm.get("execution_orders") or [])
        logger.info("复用已有 portfolio_plan.json")
    else:
        with get_session_factory()() as _pb_session:
            pm_playbook_text, _ = render_active_playbook_prompt(
                _pb_session,
                as_of=started_utc,
                current_regime=locked_regime_view,
            )
        verdict_inputs = _build_verdict_inputs(stock_results, name_map)
        pm_ctx = ExecutionContext(task_id=f"live-{week_label}-pm", enforce_budget=False)
        t_pm = time.perf_counter()
        with execution_context_scope(pm_ctx), execution_stage_scope("portfolio_manager"):
            pm_plan = PortfolioManagerAgent().allocate(
                market_regime=market_regime,
                account_summary=account_summary_on,
                verdicts=verdict_inputs,
                max_holdings=args.max_holdings,
                max_single_position_pct=args.max_single_position_pct,
                max_total_position_pct=args.max_total_position_pct,
                locked_regime_view=locked_regime_view,
                playbook_text=pm_playbook_text,
            )
        pm_elapsed = round(time.perf_counter() - t_pm, 2)
        pm_tokens = pm_ctx.export_token_usage()
        execution_orders_on = _build_execution_orders(pm_plan, decisions_short_on, binding_on)
        _write_json(
            pm_path,
            {
                "elapsed_seconds": pm_elapsed,
                "token_usage": pm_tokens.model_dump(mode="json"),
                "market_regime": market_regime,
                "account_summary": account_summary_on,
                "verdicts": [v.model_dump(mode="json") for v in verdict_inputs],
                "plan": pm_plan.model_dump(mode="json"),
                "execution_orders": execution_orders_on,
            },
        )
    all_token_summaries.append(pm_tokens)

    # 6. 阶段 4：投研档案落库 PostgreSQL 并幂等创建 AgentMemory 观察计划
    total_tokens_on = _merge_token_summaries([screener_tokens, *stock_tokens.values(), pm_tokens])
    completed_utc = datetime.now(UTC)
    if existing_meta and (existing_meta.get("archive") or {}).get("status") == "SAVED" and (existing_meta.get("archive") or {}).get("decision_ids"):
        archive_info = dict(existing_meta["archive"])
        dec_uuids = [uuid.UUID(str(d)) for d in archive_info["decision_ids"]]
        logger.info("复用已有 PostgreSQL 投研档案: research_id=%s", archive_info.get("research_id"))
    else:
        dispatch_resp = DispatchResponse(
            query=f"[实时模拟实盘 {week_label}] {screener_query}",
            answer=pm_plan.allocation_rationale,
            artifacts=DispatchArtifacts(
                screening_candidates=list(screener_result.candidates),
                screening_summaries=[screener_result.summary],
                analyst_bundles=[r.bundle for r in stock_results],
                arbitration_reports=list(stock_results),
                account_positions=binding_on.snapshot,
            ),
            total_elapsed=round(time.perf_counter() - run_t0, 2),
            token_usage=total_tokens_on,
        )
        with get_session_factory()() as session, session.begin():
            persisted = save_research_archive(
                session=session,
                query=dispatch_resp.query,
                request_payload={
                    "source": "run_live_week",
                    "week_label": week_label,
                    "account_id": str(binding_on.account_id),
                    "screener_query": screener_query,
                },
                response=dispatch_resp,
                started_at=started_utc,
                completed_at=completed_utc,
                model_info={
                    "quick_model": settings.quick_model,
                    "deep_model": settings.deep_model,
                    "use_memory": True,
                    "memory_as_of": started_utc.isoformat(),
                    "token_usage": total_tokens_on.model_dump(mode="json"),
                    "pm_plan": pm_plan.model_dump(mode="json"),
                },
            )
        archive_info = persisted.archive.model_dump(mode="json")
        dec_uuids = [uuid.UUID(str(d)) for d in (archive_info.get("decision_ids") or [])]
        logger.info("PostgreSQL 投研档案落库成功: research_id=%s", archive_info.get("research_id"))

    with get_session_factory()() as session, session.begin():
        obs_records = ensure_observations_for_decisions(session, dec_uuids)
    observation_ids = [str(m.id) for m in obs_records]
    decision_id_map_on = {
        r.stock_code: str(dec_uuids[i])
        for i, r in enumerate(stock_results)
        if i < len(dec_uuids)
    }

    arm_payloads: dict[str, dict[str, Any]] = {}
    arm_tokens_map: dict[str, TokenUsageSummary] = {"full_memory_on": total_tokens_on}
    payload_on = {
        "arm": "full_memory_on",
        "elapsed_seconds": round(screener_elapsed + sum(m.get("elapsed_seconds", 0.0) for m in stock_metas.values()) + pm_elapsed, 2),
        "token_usage": total_tokens_on.model_dump(mode="json"),
        "account_summary": account_summary_on,
        "market_regime_view": pm_plan.market_regime_view,
        "target_total_position_pct": pm_plan.target_total_position_pct,
        "plan": pm_plan.model_dump(mode="json"),
        "decisions": [
            {"stock_code": r.stock_code, "rating": r.decision.rating.value, "confidence_score": r.decision.confidence_score}
            for r in stock_results
        ],
        "execution_orders": execution_orders_on,
        "decision_id_map": decision_id_map_on,
    }
    _write_json(arms_dir / "full_memory_on.json", payload_on)
    arm_payloads["full_memory_on"] = payload_on

    # 7. 其余对照臂：full_memory_off、baseline_a_single_llm、quant_only
    if "full_memory_off" in selected_arms:
        binding_off = bindings["full_memory_off"]
        acc_off = account_summaries["full_memory_off"]
        zero_memory_hit = all(
            not ((r.memory_provenance or {}).get("hit_memory_ids") or [])
            and not ((r.memory_provenance or {}).get("playbook_rule_ids") or [])
            for r in stock_results
        )
        if zero_memory_hit and _accounts_match_state(acc_off, account_summary_on):
            payload_off = {
                **payload_on,
                "arm": "full_memory_off",
                "reused_from": "full_memory_on_cold_start",
                "elapsed_seconds": 0.0,
                "token_usage": TokenUsageSummary().model_dump(mode="json"),
                "account_summary": acc_off,
                "decision_id_map": {},
            }
            _write_json(arms_dir / "full_memory_off.json", payload_off)
            arm_payloads["full_memory_off"] = payload_off
            arm_tokens_map["full_memory_off"] = TokenUsageSummary()
            logger.info("full_memory_off 冷启动无记忆命中且账户一致，0 成本复用 full_memory_on 决策")
        else:
            stocks_off_dir.mkdir(parents=True, exist_ok=True)
            off_results: list[ArbitrationResult] = []
            off_toks: list[TokenUsageSummary] = []
            off_elapsed = 0.0
            off_codes = list(target_codes)
            for pos in binding_off.snapshot.positions:
                if pos.stock_code not in off_codes:
                    off_codes.append(pos.stock_code)
            for code in off_codes:
                res_off, tok_off, meta_off = _run_single_stock(
                    arbiter=arbiter,
                    code=code,
                    binding=binding_off,
                    memory_ctx=None,
                    week_label=week_label,
                    stock_path=stocks_off_dir / f"{code}.json",
                    force=args.force,
                    tag="off",
                )
                off_toks.append(tok_off)
                off_elapsed += float(meta_off.get("elapsed_seconds", 0.0))
                if res_off is not None:
                    off_results.append(res_off)
                    if code not in name_map:
                        name_map[code] = getattr(res_off.bundle.fundamental_fact, "stock_name", "") or code
            if off_results:
                pm_ctx_off = ExecutionContext(task_id=f"live-{week_label}-pm-off", enforce_budget=False)
                t_pm_off = time.perf_counter()
                with execution_context_scope(pm_ctx_off), execution_stage_scope("portfolio_manager_off"):
                    pm_off = PortfolioManagerAgent().allocate(
                        market_regime=market_regime,
                        account_summary=acc_off,
                        verdicts=_build_verdict_inputs(off_results, name_map),
                        max_holdings=args.max_holdings,
                        max_single_position_pct=args.max_single_position_pct,
                        max_total_position_pct=args.max_total_position_pct,
                    )
                off_elapsed += round(time.perf_counter() - t_pm_off, 2)
                pm_tok_off = pm_ctx_off.export_token_usage()
                off_toks.append(pm_tok_off)
                decisions_short_off = {
                    r.stock_code: (
                        r.decision,
                        float(r.decision.current_price or (r.bundle.technical_fact.current_price if r.bundle.technical_fact else 0.0)),
                        float(r.bundle.technical_fact.atr_14_pct)
                        if (r.bundle.technical_fact and r.bundle.technical_fact.atr_14_pct is not None)
                        else None,
                    )
                    for r in off_results
                }
                merged_off_tok = _merge_token_summaries(off_toks)
                all_token_summaries.append(merged_off_tok)
                arm_tokens_map["full_memory_off"] = merged_off_tok
                payload_off = {
                    "arm": "full_memory_off",
                    "elapsed_seconds": round(off_elapsed, 2),
                    "token_usage": merged_off_tok.model_dump(mode="json"),
                    "account_summary": acc_off,
                    "market_regime_view": pm_off.market_regime_view,
                    "target_total_position_pct": pm_off.target_total_position_pct,
                    "plan": pm_off.model_dump(mode="json"),
                    "decisions": [
                        {"stock_code": r.stock_code, "rating": r.decision.rating.value, "confidence_score": r.decision.confidence_score}
                        for r in off_results
                    ],
                    "execution_orders": _build_execution_orders(pm_off, decisions_short_off, binding_off),
                    "decision_id_map": {},
                }
                _write_json(arms_dir / "full_memory_off.json", payload_off)
                arm_payloads["full_memory_off"] = payload_off

    if "baseline_a_single_llm" in selected_arms:
        payload_a, tok_a = _run_baseline_a_arm(
            week_label=week_label,
            stock_results=stock_results,
            market_regime=market_regime,
            name_map=name_map,
            binding=bindings["baseline_a_single_llm"],
            max_holdings=args.max_holdings,
            max_single_position_pct=args.max_single_position_pct,
            max_total_position_pct=args.max_total_position_pct,
            output_path=arms_dir / "baseline_a_single_llm.json",
            force=args.force,
        )
        arm_payloads["baseline_a_single_llm"] = payload_a
        arm_tokens_map["baseline_a_single_llm"] = tok_a
        all_token_summaries.append(tok_a)

    if "quant_only" in selected_arms:
        payload_q = _run_quant_only_arm(
            screener_result=screener_result,
            results_map=results_map,
            binding=bindings["quant_only"],
            max_holdings=args.max_holdings,
            max_total_position_pct=args.max_total_position_pct,
            output_path=arms_dir / "quant_only.json",
        )
        arm_payloads["quant_only"] = payload_q
        arm_tokens_map["quant_only"] = TokenUsageSummary()

    # 8. 汇总遥测、元数据与周报
    total_elapsed = round(time.perf_counter() - run_t0, 2)
    total_tokens = _merge_token_summaries(all_token_summaries)
    completed_utc = datetime.now(UTC)
    completed_cst = completed_utc.astimezone(SHANGHAI_TZ)

    telemetry = {
        "week_label": week_label,
        "models": {
            "quick_model": settings.quick_model,
            "deep_model": settings.deep_model,
        },
        "elapsed_seconds": {
            "total": total_elapsed,
            "screener": screener_elapsed,
            "stocks_total": round(sum(m.get("elapsed_seconds", 0.0) for m in stock_metas.values()), 2),
            "portfolio_manager": pm_elapsed,
            "by_arm": {k: v.get("elapsed_seconds", 0.0) for k, v in arm_payloads.items()},
            "by_stock": {
                code: {
                    "total": m.get("elapsed_seconds", 0.0),
                    "stages": m.get("stage_elapsed", {}),
                    "analysts": m.get("analyst_elapsed", {}),
                }
                for code, m in stock_metas.items()
            },
        },
        "token_usage": {
            "total": total_tokens.model_dump(mode="json"),
            "screener": screener_tokens.model_dump(mode="json"),
            "portfolio_manager": pm_tokens.model_dump(mode="json"),
            "by_arm": {k: v.model_dump(mode="json") for k, v in arm_tokens_map.items()},
            "by_stock": {code: tok.model_dump(mode="json") for code, tok in stock_tokens.items()},
        },
    }
    _write_json(output_dir / "telemetry.json", telemetry)

    failed_codes = [c for c, m in stock_metas.items() if m["status"] != "SUCCESS"]
    run_meta = {
        "week_label": week_label,
        "status": "PARTIAL_FAILED" if failed_codes else "SUCCESS",
        "arms": selected_arms,
        "reuse_snapshot": args.reuse_snapshot,
        "started_at_utc": started_utc.isoformat(),
        "started_at_cst": started_cst.isoformat(),
        "completed_at_utc": completed_utc.isoformat(),
        "completed_at_cst": completed_cst.isoformat(),
        "total_elapsed_seconds": total_elapsed,
        "account": account_summary_on,
        "accounts_by_arm": account_summaries,
        "archive": archive_info,
        "observation_ids": observation_ids,
        "target_codes": target_codes,
        "succeeded_codes": [r.stock_code for r in stock_results],
        "failed_codes": failed_codes,
        "stock_summaries": stock_metas,
    }
    _write_json(output_dir / "run_meta.json", run_meta)

    report_md = _format_weekly_report(
        week_label=week_label,
        started_at_cst=started_cst,
        completed_at_cst=completed_cst,
        account_summary=account_summary_on,
        archive_info=archive_info,
        observation_ids=observation_ids,
        evo_payload=evo_payload,
        screener_result=screener_result,
        screener_elapsed=screener_elapsed,
        stock_results=stock_results,
        stock_metas=stock_metas,
        stock_tokens=stock_tokens,
        pm_plan=pm_plan,
        pm_elapsed=pm_elapsed,
        execution_orders=execution_orders_on,
        arm_payloads=arm_payloads,
        total_elapsed=total_elapsed,
        total_tokens=total_tokens,
        name_map=name_map,
    )
    (output_dir / "weekly_report.md").write_text(report_md, encoding="utf-8")
    logger.info("方案 B 实时模拟实盘周报与全量留档完成: %s", output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
