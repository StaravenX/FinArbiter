"""单表观察结算、深度复盘编排、点时检索与作用域注入服务。"""

from __future__ import annotations

import logging
import re
import uuid
from collections.abc import Callable, Generator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from sqlalchemy import select
from sqlalchemy.orm import Session

from fin_arbiter.backtest.data import serialize_canonical
from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.core.database import get_db_session
from fin_arbiter.memory.evidence import collect_subsequent_evidence
from fin_arbiter.memory.generation import (
    EvidenceValidationError,
    ReflectionGenerationError,
    build_evidence_catalog,
    build_fact_reflection_summary,
    generate_structured_reflection,
)
from fin_arbiter.memory.models import AgentMemory, AgentPlaybookRule
from fin_arbiter.memory.retrieval import (
    EmbedderFn,
    _search_memories_hybrid,
    refresh_memory_embedding,
)
from fin_arbiter.memory.schema import (
    ActualExecutionResult,
    AdviceEvaluationResult,
    AdviceOutcome,
    AgentMemoryResponse,
    BatchSettleRequest,
    JudgeMemoryEvidence,
    MemoryCreateRequest,
    MemoryProvenanceRecord,
    MemorySearchItem,
    MemorySearchQuery,
    MemorySearchResponse,
    MemoryStatus,
    MemoryUpdateRequest,
    PlaybookStatus,
    ReflectionGenerateRequest,
    ReflectionType,
    SettlementCreateRequest,
    SettlementTrigger,
    StructuredReflectionAnalysis,
    SubsequentEvidencePack,
)
from fin_arbiter.memory.settlement import (
    calculate_available_at,
    compute_trading_calendar_timeline,
    detect_early_settlement,
    determine_memory_status,
    evaluate_actual_execution,
    evaluate_advice_settlement,
    evaluate_reflection_gate,
    resolve_observation_days,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive, LedgerEntry, ResearchArchive

logger = logging.getLogger(__name__)


class MemoryServiceError(Exception):
    """反思记忆服务基础异常。"""


class MemoryNotFoundError(MemoryServiceError):
    """观察记录、关联裁决或回测记录不存在。"""


class InvalidMemoryOperationError(MemoryServiceError):
    """观察结算或复盘操作条件不合法。"""


def _to_response(m: AgentMemory) -> AgentMemoryResponse:
    advice = AdviceEvaluationResult.model_validate(m.advice_result) if m.advice_result else None
    actual = ActualExecutionResult.model_validate(m.actual_result) if m.actual_result else None
    structured = (
        StructuredReflectionAnalysis.model_validate(m.structured_analysis)
        if m.structured_analysis
        else None
    )
    return AgentMemoryResponse(
        id=m.id,
        decision_id=m.decision_id,
        observation_days=m.observation_days,
        industry=m.industry,
        strategy=m.strategy,
        start_date=m.start_date,
        due_date=m.due_date,
        due_at=m.due_at,
        status=MemoryStatus(m.status),
        backtest_run_id=m.backtest_run_id,
        replay_run_id=m.replay_run_id,
        settled_at=m.settled_at,
        available_at=m.available_at,
        advice_result=advice,
        actual_result=actual,
        data_gaps=list(m.data_gaps or []),
        reflection_type=ReflectionType(m.reflection_type) if m.reflection_type else None,
        stock_code=m.stock_code,
        rating=m.rating,
        summary=m.summary,
        structured_analysis=structured,
        evidence_limitations=list(m.evidence_limitations or []),
        model_name=m.model_name,
        created_at=m.created_at,
        updated_at=m.updated_at,
    )


_HORIZON_STRATEGY_LABELS: dict[str, str] = {
    "SHORT_TERM": "短线交易",
    "MEDIUM_TERM": "波段中期",
    "LONG_TERM": "中长线配置",
}


def _resolve_strategy_label(decision: DecisionArchive, explicit: str | None) -> str:
    """解析记忆策略标签：优先采用显式传入值，否则按裁决持仓周期映射。"""
    cleaned = (explicit or "").strip()
    if cleaned and cleaned.upper() != "UNKNOWN":
        return cleaned[:64]
    raw_horizon = str(((decision.report_payload or {}).get("decision") or {}).get("holding_horizon") or "").strip()
    if raw_horizon:
        return _HORIZON_STRATEGY_LABELS.get(raw_horizon.upper(), raw_horizon)[:64]
    return "UNKNOWN"


def create_memory_observation(
    session: Session,
    request: MemoryCreateRequest,
) -> AgentMemoryResponse:
    """为指定评估结果档案创建观察计划记录。"""
    row = session.execute(
        select(DecisionArchive, ResearchArchive.completed_at)
        .join(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .where(DecisionArchive.id == request.decision_id)
    ).first()
    if row is None:
        raise MemoryNotFoundError(f"评估结果档案不存在: {request.decision_id}")
    decision, completed_at = row

    obs_days = resolve_observation_days(decision, request.observation_days)
    start_date, due_date, due_at = compute_trading_calendar_timeline(
        reference_time=completed_at,
        observation_days=obs_days,
    )
    now = datetime.now(UTC)
    payload_industry = (
        ((decision.report_payload or {}).get("bundle") or {}).get("fundamental_fact") or {}
    ).get("industry")
    industry = (
        (request.industry or "").strip()
        or (str(payload_industry).strip() if payload_industry else "")
        or "UNKNOWN"
    )
    strategy = _resolve_strategy_label(decision, request.strategy)

    memory = AgentMemory(
        id=uuid.uuid4(),
        decision_id=decision.id,
        observation_days=obs_days,
        industry=industry,
        strategy=strategy,
        start_date=start_date,
        due_date=due_date,
        due_at=due_at,
        status=MemoryStatus.PENDING.value,
        stock_code=decision.stock_code,
        rating=decision.rating,
        data_gaps=[],
        evidence_limitations=[],
        created_at=now,
        updated_at=now,
    )
    session.add(memory)
    session.flush()
    return _to_response(memory)


def ensure_observations_for_decisions(
    session: Session,
    decision_ids: list[uuid.UUID],
) -> list[AgentMemoryResponse]:
    """为新归档的裁决批量幂等创建观察计划。"""
    unique_ids = list(dict.fromkeys(decision_ids))
    if not unique_ids:
        return []
    existing_ids = set(
        session.execute(
            select(AgentMemory.decision_id).where(AgentMemory.decision_id.in_(unique_ids))
        ).scalars()
    )
    created: list[AgentMemoryResponse] = []
    for dec_id in unique_ids:
        if dec_id not in existing_ids:
            created.append(create_memory_observation(session, MemoryCreateRequest(decision_id=dec_id)))
    return created


def get_memory(session: Session, memory_id: uuid.UUID) -> AgentMemoryResponse:
    """按 ID 获取单条观察记忆记录。"""
    memory = session.execute(
        select(AgentMemory).where(AgentMemory.id == memory_id)
    ).scalar_one_or_none()
    if memory is None:
        raise MemoryNotFoundError(f"记忆记录不存在: {memory_id}")
    return _to_response(memory)


def list_memories(
    session: Session,
    *,
    decision_id: uuid.UUID | None = None,
    status: MemoryStatus | None = None,
    stock_code: str | None = None,
    reflection_type: ReflectionType | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[AgentMemoryResponse]:
    """分页查询观察记忆列表。"""
    stmt = select(AgentMemory)
    if decision_id is not None:
        stmt = stmt.where(AgentMemory.decision_id == decision_id)
    if status is not None:
        stmt = stmt.where(AgentMemory.status == status.value)
    if stock_code:
        stmt = stmt.where(AgentMemory.stock_code == stock_code)
    if reflection_type is not None:
        stmt = stmt.where(AgentMemory.reflection_type == reflection_type.value)
    rows = (
        session.execute(
            stmt.order_by(AgentMemory.created_at.desc(), AgentMemory.id.desc())
            .limit(limit)
            .offset(offset)
        )
        .scalars()
        .all()
    )
    return [_to_response(m) for m in rows]


def _load_linked_trades(
    session: Session, decision_id: uuid.UUID, cutoff: datetime
) -> list[dict[str, Any]]:
    trades = list(
        session.execute(
            select(LedgerEntry)
            .where(LedgerEntry.decision_id == decision_id)
            .order_by(LedgerEntry.sequence.asc())
        )
        .scalars()
        .all()
    )
    if not trades:
        return []

    trade_ids = [t.id for t in trades]
    reversals = list(
        session.execute(
            select(LedgerEntry).where(
                LedgerEntry.kind == "REVERSAL",
                LedgerEntry.reverses_entry_id.in_(trade_ids),
            )
        )
        .scalars()
        .all()
    )
    cutoff_utc = ensure_utc(cutoff) or cutoff
    rows = [*trades, *reversals]
    result: list[dict[str, Any]] = []
    for e in rows:
        occ = ensure_utc(e.occurred_at)
        if occ is not None and occ > cutoff_utc:
            continue
        result.append(
            {
                "id": e.id,
                "kind": e.kind,
                "quantity": e.quantity,
                "price": e.price,
                "fees": e.fees,
                "reverses_entry_id": e.reverses_entry_id,
                "occurred_at": occ,
            }
        )
    return result


def _load_subsequent_exit_decisions(
    session: Session,
    decision: DecisionArchive,
    after_completed_at: datetime | None,
    cutoff: datetime,
) -> list[dict[str, Any]]:
    if after_completed_at is None:
        return []
    after_utc = ensure_utc(after_completed_at) or after_completed_at
    cutoff_utc = ensure_utc(cutoff) or cutoff
    rows = session.execute(
        select(DecisionArchive, ResearchArchive.completed_at)
        .join(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .where(
            DecisionArchive.stock_code == decision.stock_code,
            DecisionArchive.id != decision.id,
            DecisionArchive.rating.in_(["HIGH_RISK_AVOID", "REDUCE"]),
            ResearchArchive.completed_at > after_utc,
            ResearchArchive.completed_at <= cutoff_utc,
        )
        .order_by(ResearchArchive.completed_at.asc())
    ).all()
    return [
        {
            "id": d.id,
            "rating": d.rating,
            "recommended_position_pct": ((d.report_payload or {}).get("decision") or {}).get(
                "recommended_position_pct"
            ),
            "completed_at": ensure_utc(comp_at) or comp_at,
        }
        for d, comp_at in rows
    ]


def _extract_run_bars_and_unfilled(
    backtest_run: BacktestRun | None,
    stock_code: str,
    start_date: date,
    end_date: date,
) -> tuple[list[dict[str, Any]], str | None]:
    if backtest_run is None:
        return [], None
    bundle = ((backtest_run.frozen_input or {}).get("request") or {}).get("data_bundle") or {}
    obs_bars: list[dict[str, Any]] = []
    for bar in bundle.get("bars") or []:
        if bar.get("stock_code") != stock_code:
            continue
        td = str(bar.get("trade_date") or "")[:10]
        if start_date.isoformat() <= td <= end_date.isoformat():
            obs_bars.append(bar)
    unfilled_reason = next(
        (
            od.get("rejection_reason") or "未成交"
            for od in ((backtest_run.result_payload or {}).get("orders") or [])
            if od.get("status") in ("REJECTED", "EXPIRED")
        ),
        None,
    )
    return obs_bars, unfilled_reason


def settle_memory(
    session: Session,
    memory_id: uuid.UUID,
    request: SettlementCreateRequest,
    *,
    defer_circuit_breaker: bool = False,
) -> AgentMemoryResponse:
    """对观察记忆执行建议侧与实际侧结算，满足条件时落成 FACT_ONLY 经验。"""
    memory = session.execute(
        select(AgentMemory).where(AgentMemory.id == memory_id)
    ).scalar_one_or_none()
    if memory is None:
        raise MemoryNotFoundError(f"记忆记录不存在: {memory_id}")

    if memory.decision_id is None:
        raise InvalidMemoryOperationError("历史导入记忆无关联本地裁决档案，不支持重新结算")
    dec_row = session.execute(
        select(DecisionArchive, ResearchArchive.completed_at)
        .outerjoin(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .where(DecisionArchive.id == memory.decision_id)
    ).first()
    if dec_row is None:
        raise InvalidMemoryOperationError(f"关联裁决档案已丢失: {memory.decision_id}")
    decision, orig_completed_at = dec_row

    backtest_run: BacktestRun | None = None
    if request.backtest_run_id is not None:
        backtest_run = session.execute(
            select(BacktestRun).where(BacktestRun.id == request.backtest_run_id)
        ).scalar_one_or_none()
        if backtest_run is None:
            raise InvalidMemoryOperationError(f"未找到模拟回测记录: {request.backtest_run_id}")

    replay_run: BacktestRun | None = None
    if request.replay_run_id is not None:
        replay_run = session.execute(
            select(BacktestRun).where(BacktestRun.id == request.replay_run_id)
        ).scalar_one_or_none()
        if replay_run is None:
            raise InvalidMemoryOperationError(f"未找到账本回放记录: {request.replay_run_id}")

    now = ensure_utc(request.as_of) or datetime.now(UTC)
    linked_trades = _load_linked_trades(session, decision.id, cutoff=now)
    subsequent_exits = _load_subsequent_exit_decisions(session, decision, orig_completed_at, now)
    run_bars, unfilled_reason = _extract_run_bars_and_unfilled(
        backtest_run, decision.stock_code, memory.start_date, memory.due_date
    )

    trigger, effective_end_date, effective_due_at = detect_early_settlement(
        decision=decision,
        start_date=memory.start_date,
        due_date=memory.due_date,
        due_at=memory.due_at,
        obs_bars=run_bars,
        linked_trades=linked_trades,
        subsequent_exit_decisions=subsequent_exits,
        cutoff_time=now,
        unfilled_reason=unfilled_reason,
    )

    advice_res, advice_gaps, advice_avail_at = evaluate_advice_settlement(
        decision=decision,
        backtest_run=backtest_run,
        start_date=memory.start_date,
        due_date=memory.due_date,
        effective_end_date=effective_end_date,
        benchmark_return_pct=request.benchmark_return_pct,
        settlement_trigger=trigger,
    )
    actual_res, actual_gaps = evaluate_actual_execution(
        linked_trades=linked_trades,
        replay_run=replay_run,
        decision=decision,
        start_date=memory.start_date,
        due_at=effective_due_at,
        cutoff_time=now,
    )
    needs_deep, gate_reasons = evaluate_reflection_gate(decision, advice_res, actual_res)
    advice_res = advice_res.model_copy(
        update={
            "needs_deep_reflection": needs_deep,
            "reflection_gate_reasons": gate_reasons,
        }
    )

    overall_status = determine_memory_status(effective_due_at, advice_res, now)
    snapshot_bars = [
        b
        for b in run_bars
        if memory.start_date.isoformat()
        <= str(b.get("trade_date") or "")[:10]
        <= effective_end_date.isoformat()
    ]
    prev_snapshot = memory.evidence_snapshot if isinstance(memory.evidence_snapshot, dict) else None
    snapshot_payload: dict[str, Any] = {"observation_bars": snapshot_bars}
    if trigger != SettlementTrigger.MATURITY and overall_status == MemoryStatus.SETTLED:
        snapshot_payload["original_due_date"] = memory.due_date.isoformat()
        snapshot_payload["original_due_at"] = (ensure_utc(memory.due_at) or memory.due_at).isoformat()
        memory.due_date = effective_end_date
        memory.due_at = effective_due_at

    if overall_status == MemoryStatus.SETTLED:
        apply_playbook_feedback_for_decision(
            session=session,
            decision=decision,
            outcome=advice_res.outcome,
            stock_return_pct=advice_res.stock_return_pct,
            prev_snapshot=prev_snapshot,
            snapshot_payload=snapshot_payload,
            now=now,
            defer_circuit_breaker=defer_circuit_breaker,
        )

    memory.status = overall_status.value
    memory.backtest_run_id = request.backtest_run_id
    memory.replay_run_id = request.replay_run_id
    memory.settled_at = now
    memory.available_at = calculate_available_at(memory.due_at, advice_avail_at, now)
    memory.advice_result = serialize_canonical(advice_res.model_dump(mode="json"))
    memory.actual_result = serialize_canonical(actual_res.model_dump(mode="json"))
    memory.data_gaps = [*advice_gaps, *actual_gaps]
    memory.updated_at = now
    memory.evidence_snapshot = serialize_canonical(snapshot_payload)

    if overall_status == MemoryStatus.SETTLED:
        summary_text, limitations = build_fact_reflection_summary(
            stock_code=memory.stock_code,
            industry=memory.industry,
            strategy=memory.strategy,
            rating=memory.rating,
            observation_days=memory.observation_days,
            advice_result=advice_res,
            actual_result=actual_res,
        )
        memory.reflection_type = ReflectionType.FACT_ONLY.value
        memory.summary = summary_text
        memory.evidence_limitations = limitations
        memory.structured_analysis = None
        memory.model_name = None
        refresh_memory_embedding(memory)

    session.flush()
    return _to_response(memory)


def generate_memory_reflection(
    session: Session,
    memory_id: uuid.UUID,
    request: ReflectionGenerateRequest,
    *,
    model: BaseChatModel | ChatOpenAI | None = None,
    now: datetime | None = None,
    evidence_collector: Callable[..., SubsequentEvidencePack] | None = None,
    distill_model: BaseChatModel | ChatOpenAI | None = None,
) -> AgentMemoryResponse:
    """对已结算记忆采集四维增量事实并调用模型执行可追溯复盘，原地升级为 ANALYZED。"""
    memory = session.execute(
        select(AgentMemory).where(AgentMemory.id == memory_id)
    ).scalar_one_or_none()
    if memory is None:
        raise MemoryNotFoundError(f"记忆记录不存在: {memory_id}")

    if memory.decision_id is None:
        raise InvalidMemoryOperationError("历史导入记忆无关联本地裁决档案，不支持重新生成复盘")
    row = session.execute(
        select(DecisionArchive, ResearchArchive)
        .join(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .where(DecisionArchive.id == memory.decision_id)
    ).first()
    if row is None:
        raise InvalidMemoryOperationError(f"关联裁决档案已丢失: {memory.decision_id}")
    decision, research = row

    current_time = ensure_utc(now) or datetime.now(UTC)
    due_utc = ensure_utc(memory.due_at)
    avail_utc = ensure_utc(memory.available_at)
    if memory.status != MemoryStatus.SETTLED.value:
        raise InvalidMemoryOperationError(f"当前记忆状态为 {memory.status}，仅已结算(SETTLED)记录允许复盘")
    if due_utc is None or due_utc > current_time:
        raise InvalidMemoryOperationError("观察期尚未到期，不允许提前复盘")
    if avail_utc is None or avail_utc > current_time:
        raise InvalidMemoryOperationError("结算证据尚未到达可用时点，不允许提前复盘")

    snapshot = dict(memory.evidence_snapshot or {})
    if request.collect_evidence and "subsequent_pack" not in snapshot:
        if evidence_collector is not None:
            pack = evidence_collector(memory, decision, research.completed_at)
        else:
            pack = collect_subsequent_evidence(
                memory,
                decision,
                research.completed_at,
                enable_web_search=request.enable_web_search,
            )
        snapshot["subsequent_pack"] = serialize_canonical(pack.model_dump(mode="json"))
        memory.evidence_snapshot = snapshot

    try:
        catalog = build_evidence_catalog(memory, decision, research, now=current_time)
        analysis, summary_text, used_model = generate_structured_reflection(
            catalog=catalog,
            stock_code=memory.stock_code,
            rating=memory.rating,
            observation_days=memory.observation_days,
            model_name=request.model_name,
            model=model,
        )
    except (EvidenceValidationError, ReflectionGenerationError) as exc:
        raise InvalidMemoryOperationError(str(exc)) from exc

    merged_limitations = list(
        dict.fromkeys([*analysis.evidence_limitations, *catalog.missing_dimensions])
    )
    memory.reflection_type = ReflectionType.ANALYZED.value
    memory.summary = summary_text
    memory.structured_analysis = analysis.model_dump(mode="json")
    memory.evidence_limitations = merged_limitations
    memory.model_name = used_model
    prev_avail = ensure_utc(memory.available_at) or current_time
    memory.available_at = max(prev_avail, current_time)
    memory.updated_at = current_time
    refresh_memory_embedding(memory)
    session.flush()
    if request.auto_distill:
        from fin_arbiter.memory.playbook import distill_playbook
        from fin_arbiter.memory.schema import PlaybookDistillRequest

        try:
            distill_playbook(
                session,
                PlaybookDistillRequest(as_of=current_time, model_name=request.model_name),
                model=distill_model,
            )
        except Exception as exc:
            logger.warning("生成深度复盘后检查自动蒸馏 Playbook 失败 (%s): %s", memory_id, exc)
    return _to_response(memory)


_CITED_RULE_RE = re.compile(r"(?<![A-Za-z0-9_])(PB-\d{3,})(?!\d)")


def evaluate_playbook_circuit_breakers(
    session: Session,
    *,
    now: datetime,
    rule_ids: list[str] | None = None,
) -> list[str]:
    """对自动生效的 ACTIVE 准则统一执行负反馈熔断判定。"""
    stmt = select(AgentPlaybookRule).where(
        AgentPlaybookRule.status == PlaybookStatus.ACTIVE.value,
        AgentPlaybookRule.approved_by == "AUTO",
    )
    if rule_ids is not None:
        if not rule_ids:
            return []
        stmt = stmt.where(AgentPlaybookRule.rule_id.in_(rule_ids))
    retired: list[str] = []
    for rule in session.execute(stmt).scalars().all():
        total = rule.helpful_count + rule.contradicted_count
        if (total >= 4 and rule.contradicted_count > rule.helpful_count) or (
            total >= 6 and rule.contradicted_count >= rule.helpful_count
        ):
            rule.status = PlaybookStatus.RETIRED.value
            rule.retired_at = now
            rule.updated_at = now
            retired.append(rule.rule_id)
    return retired


def apply_playbook_feedback_for_decision(
    *,
    session: Session,
    decision: DecisionArchive,
    outcome: AdviceOutcome,
    stock_return_pct: Decimal | float | None = None,
    prev_snapshot: dict[str, Any] | None,
    snapshot_payload: dict[str, Any],
    now: datetime,
    defer_circuit_breaker: bool = False,
) -> None:
    """观察结算完成后，按决策引用的 Playbook 规则及版本精准回写正负反馈计数（幂等防重）。"""
    if prev_snapshot and prev_snapshot.get("playbook_feedback_applied"):
        snapshot_payload["playbook_feedback_applied"] = True
        return

    payload = decision.report_payload or {}
    prov = payload.get("memory_provenance") or {}
    rule_ids = [str(rid) for rid in (prov.get("playbook_rule_ids") or []) if rid]
    if not rule_ids:
        return
    raw_versions = prov.get("playbook_rule_versions") or {}
    rule_versions = {
        str(k): int(v)
        for k, v in raw_versions.items()
        if k and isinstance(v, int) and not isinstance(v, bool) and v > 0
    }

    if outcome == AdviceOutcome.PROFIT or (
        outcome == AdviceOutcome.WATCH_OBSERVED
        and stock_return_pct is not None
        and float(stock_return_pct) <= -3.0
    ):
        helpful = True
    elif outcome in (AdviceOutcome.LOSS, AdviceOutcome.MISSED_OPPORTUNITY):
        helpful = False
    else:
        return

    summary_text = str((payload.get("decision") or {}).get("executive_summary") or "")
    debate_verdict = str(((payload.get("debate_record") or {}).get("memo") or {}).get("debate_verdict") or "")
    combined_cite_text = f"{summary_text}\n{debate_verdict}"
    cited = [rid for rid in dict.fromkeys(_CITED_RULE_RE.findall(combined_cite_text)) if rid in rule_ids]
    if not cited:
        snapshot_payload["playbook_feedback_applied"] = True
        return

    matched_rules = list(
        session.execute(
            select(AgentPlaybookRule).where(
                AgentPlaybookRule.rule_id.in_(cited),
            )
        )
        .scalars()
        .all()
    )
    for rule in matched_rules:
        expected_ver = rule_versions.get(rule.rule_id)
        if expected_ver is not None:
            if int(rule.version) != expected_ver:
                continue
        elif rule.status != PlaybookStatus.ACTIVE.value:
            continue
        if helpful:
            rule.helpful_count += 1
        else:
            rule.contradicted_count += 1
        rule.updated_at = now
    if not defer_circuit_breaker:
        evaluate_playbook_circuit_breakers(session, now=now, rule_ids=cited)
    snapshot_payload["playbook_feedback_applied"] = True


def update_memory_reflection(
    session: Session,
    memory_id: uuid.UUID,
    request: MemoryUpdateRequest,
) -> AgentMemoryResponse:
    """人工纠偏情景记忆反思解读字段。"""
    memory = session.execute(
        select(AgentMemory).where(AgentMemory.id == memory_id)
    ).scalar_one_or_none()
    if memory is None:
        raise MemoryNotFoundError(f"记忆记录不存在: {memory_id}")
    if memory.status != MemoryStatus.SETTLED.value:
        raise InvalidMemoryOperationError("仅已结算（SETTLED）记忆允许纠偏反思解读内容")

    if (
        request.summary is None
        and request.reusable_lessons is None
        and request.evidence_limitations is None
    ):
        raise InvalidMemoryOperationError("至少需提供一项待修改的反思字段")

    if request.summary is not None:
        cleaned = request.summary.strip()
        if not cleaned:
            raise InvalidMemoryOperationError("反思摘要 summary 不能为空")
        memory.summary = cleaned

    if request.reusable_lessons is not None:
        if memory.structured_analysis is None:
            raise InvalidMemoryOperationError(
                "FACT_ONLY 记录无结构化复盘，不可直接修改教训列表，请先生成深度复盘或仅修改 summary"
            )
        analysis = dict(memory.structured_analysis)
        analysis["reusable_lessons"] = [
            item.model_dump(mode="json") for item in request.reusable_lessons
        ]
        memory.structured_analysis = analysis

    if request.evidence_limitations is not None:
        memory.evidence_limitations = list(request.evidence_limitations)

    memory.updated_at = datetime.now(UTC)
    refresh_memory_embedding(memory)
    session.flush()
    return _to_response(memory)


def delete_memory(
    session: Session,
    memory_id: uuid.UUID,
) -> AgentMemoryResponse:
    """人工物理删除失真或噪音情景记忆，并返回删除前快照。"""
    memory = session.execute(
        select(AgentMemory).where(AgentMemory.id == memory_id)
    ).scalar_one_or_none()
    if memory is None:
        raise MemoryNotFoundError(f"记忆记录不存在: {memory_id}")
    snapshot = _to_response(memory)
    session.delete(memory)
    session.flush()
    return snapshot


def search_memories(
    session: Session,
    query: MemorySearchQuery,
    *,
    embedder: EmbedderFn | None = None,
) -> MemorySearchResponse:
    """严格按 Point-in-Time 可用时刻执行精确或混合语义 RAG 记忆检索。"""
    return _search_memories_hybrid(
        session,
        query,
        to_response=_to_response,
        embedder=embedder,
    )


class MemoryContext:
    """请求级反思记忆作用域配置。"""

    def __init__(
        self,
        as_of: datetime,
        use_memory: bool = True,
        max_memories: int | None = None,
        max_chars: int = 1500,
        lazy_settle: bool = True,
        session_factory: Callable[[], Generator[Session]] | None = None,
    ) -> None:
        from fin_arbiter.core.config import settings

        self.as_of = ensure_utc(as_of) or as_of
        self.use_memory = use_memory
        self.max_memories = max_memories if max_memories is not None else settings.memory_rag_max_items
        self.max_chars = max_chars
        self.lazy_settle = lazy_settle
        self.session_factory = session_factory


_current_memory_context: ContextVar[MemoryContext | None] = ContextVar(
    "_current_memory_context", default=None
)


@contextmanager
def memory_context_scope(context: MemoryContext | None) -> Generator[MemoryContext | None]:
    """在作用域内绑定请求级反思记忆配置。"""
    token = _current_memory_context.set(context)
    try:
        yield context
    finally:
        _current_memory_context.reset(token)


def get_current_memory_context() -> MemoryContext | None:
    """获取当前上下文中的反思记忆配置。"""
    return _current_memory_context.get()


def fetch_memory_evidence_for_judge(
    stock_code: str,
    session: Session | None = None,
    *,
    industry: str | None = None,
    strategy: str | None = None,
    query_text: str | None = None,
    current_regime: str | None = None,
    embedder: EmbedderFn | None = None,
) -> JudgeMemoryEvidence:
    """在辩论与终审阶段按点时分离检索全局 Playbook 与场景化历史个案经验。"""
    ctx = get_current_memory_context()
    if ctx is None or not ctx.use_memory:
        return JudgeMemoryEvidence(
            provenance=MemoryProvenanceRecord(use_memory=False, status="DISABLED"),
        )

    as_of = ctx.as_of or datetime.now(UTC)

    def _run_query(s: Session) -> JudgeMemoryEvidence:
        if ctx.lazy_settle:
            has_pending = (
                s.execute(
                    select(AgentMemory.id)
                    .where(
                        AgentMemory.stock_code == stock_code,
                        AgentMemory.status == MemoryStatus.PENDING.value,
                    )
                    .limit(1)
                ).first()
                is not None
            )
            if has_pending:
                from fin_arbiter.memory.batch import settle_due_memories

                try:
                    batch_res = settle_due_memories(
                        s,
                        BatchSettleRequest(
                            stock_code=stock_code,
                            as_of=as_of,
                            limit=10,
                            auto_reflect=False,
                            auto_distill=False,
                        ),
                    )
                    if batch_res.settled_count or batch_res.insufficient_data_count:
                        if session is None:
                            s.commit()
                        else:
                            s.flush()
                except Exception as exc:
                    logger.warning("评估前按需懒结算 %s 失败: %s", stock_code, exc)
                    if session is None:
                        s.rollback()

        from fin_arbiter.memory.playbook import render_active_playbook_prompt

        playbook_versions: dict[str, int] = {}
        playbook_text, playbook_rule_ids = render_active_playbook_prompt(
            s,
            as_of=as_of,
            current_regime=current_regime,
            rule_versions_out=playbook_versions,
        )
        fetch_limit = min(20, max(ctx.max_memories * 4, 10))
        resp = search_memories(
            s,
            MemorySearchQuery(
                query_text=query_text,
                stock_code=stock_code,
                industry=industry,
                strategy=strategy,
                as_of=as_of,
                limit=fetch_limit,
                offset=0,
            ),
            embedder=embedder,
        )

        rag_text: str | None = None
        hit_ids: list[str] = []
        if resp.items:
            raw_candidates = [
                it
                for it in resp.items
                if it.memory.stock_code == stock_code
                or it.memory.reflection_type == ReflectionType.ANALYZED
            ]
            norm_cur_regime = (current_regime or "").strip().upper()
            regime_by_dec: dict[uuid.UUID, str] = {}
            dec_ids = list({it.memory.decision_id for it in raw_candidates if it.memory.decision_id is not None})
            if dec_ids:
                dec_rows = s.execute(
                    select(DecisionArchive.id, DecisionArchive.report_payload).where(
                        DecisionArchive.id.in_(dec_ids)
                    )
                ).all()
                for did, payload in dec_rows:
                    lbl = (payload or {}).get("market_regime_label") if isinstance(payload, dict) else None
                    if isinstance(lbl, str) and lbl.strip():
                        regime_by_dec[did] = lbl.strip().upper()

            def _is_risk_case(item: MemorySearchItem) -> bool:
                adv = item.memory.advice_result
                if adv is None:
                    return False
                if adv.outcome == AdviceOutcome.LOSS:
                    return True
                if adv.stock_return_pct is not None:
                    return float(adv.stock_return_pct) < 0.0
                return False

            same_stock_items = [it for it in raw_candidates if it.memory.stock_code == stock_code]
            raw_cross = [it for it in raw_candidates if it.memory.stock_code != stock_code]
            # 跨标的按 stock_code 去重（每个历史标的仅保留 RRF 最高分 1 条，扩大情景覆盖多样性）
            seen_cross_codes: set[str] = set()
            cross_items: list[MemorySearchItem] = []
            for it in raw_cross:
                if it.memory.stock_code not in seen_cross_codes:
                    seen_cross_codes.add(it.memory.stock_code)
                    cross_items.append(it)

            # 跨标的个案按体制隔离：非牛市不召回纯牛市上涨样板，避免单边体制情绪跨周期误导
            if norm_cur_regime in {"BEARISH", "NEUTRAL"}:
                cross_items = [
                    it
                    for it in cross_items
                    if not (
                        it.memory.decision_id is not None
                        and regime_by_dec.get(it.memory.decision_id) == "BULLISH"
                        and not _is_risk_case(it)
                    )
                ]

            # 正反对照均衡召回：有跨标的候选时为跨标的预留槽位，无跨标的候选时允许同标的填满上限
            same_cap = max(1, ctx.max_memories - 1) if cross_items else ctx.max_memories
            selected_same = same_stock_items[: min(len(same_stock_items), same_cap)]
            cross_slots = max(0, ctx.max_memories - len(selected_same))
            selected_cross: list[MemorySearchItem] = []
            if cross_slots > 0 and cross_items:
                if cross_slots == 1:
                    selected_cross = cross_items[:1]
                else:
                    risk_pool = [it for it in cross_items if _is_risk_case(it)]
                    upside_pool = [it for it in cross_items if not _is_risk_case(it)]
                    picked_ids: set[uuid.UUID] = set()
                    if risk_pool and upside_pool:
                        # 优先各取最高分 1 条，剩余槽位按原 RRF 顺序补齐
                        for first_it in (risk_pool[0], upside_pool[0]):
                            if len(selected_cross) < cross_slots and first_it.memory.id not in picked_ids:
                                selected_cross.append(first_it)
                                picked_ids.add(first_it.memory.id)
                    for it in cross_items:
                        if len(selected_cross) >= cross_slots:
                            break
                        if it.memory.id not in picked_ids:
                            selected_cross.append(it)
                            picked_ids.add(it.memory.id)
                    # 按 RRF 原始顺序呈现
                    order_idx = {it.memory.id: idx for idx, it in enumerate(cross_items)}
                    selected_cross.sort(key=lambda x: order_idx.get(x.memory.id, 999))

            filtered_items = [*selected_same, *selected_cross][: ctx.max_memories]

            header = "【历史类似裁决结算与反思经验参考（仅作客观证据，不可覆盖硬风控与账户约束）】:\n"
            usable_budget = max(0, ctx.max_chars - len(header))
            per_item_budget = max(260, usable_budget // max(len(filtered_items), 1))
            blocks: list[str] = []
            used_len = len(header)
            for it in filtered_items:
                m = it.memory
                is_same_stock = m.stock_code == stock_code
                scope_tag = "【同标的历史】" if is_same_stock else "【跨标的相似情景参考，非当前标的】"
                label = (
                    f"模型可追溯复盘 ({m.model_name or 'LLM'})"
                    if m.reflection_type == ReflectionType.ANALYZED
                    else "客观事实摘要"
                )
                reason_tag = f" | 召回: {'、'.join(it.match_reasons)}" if it.match_reasons else ""
                outcome_tag = ""
                if m.advice_result is not None:
                    out_val = m.advice_result.outcome.value
                    ret_val = m.advice_result.stock_return_pct
                    ret_str = f" {float(ret_val):+.2f}%" if ret_val is not None else ""
                    outcome_tag = f" | 结果: {out_val}{ret_str}"
                prefix = f"- {scope_tag}[{label} | 标的: {m.stock_code} | 评级: {m.rating}{outcome_tag}{reason_tag}]"

                body_lines: list[str] = []
                raw_summary = (m.summary or "").strip()
                if m.reflection_type == ReflectionType.ANALYZED and m.structured_analysis is not None:
                    lessons = [
                        le.lesson.strip()
                        for le in m.structured_analysis.reusable_lessons
                        if le.lesson_type == "TRADING_RULE"
                        and le.confidence in ("HIGH", "MEDIUM")
                        and le.lesson.strip()
                    ][:2]
                    if raw_summary:
                        first_line = raw_summary.splitlines()[0].strip()
                        summary_clip = first_line if len(first_line) <= 160 else first_line[:157] + "..."
                        body_lines.append(f"{prefix} {summary_clip}")
                    else:
                        body_lines.append(prefix)
                    dedup_lessons = [ls for ls in lessons if ls and ls not in body_lines[0]]
                    if dedup_lessons:
                        body_lines.append("  核心教训: " + "；".join(ls[:140] for ls in dedup_lessons))
                else:
                    summary_clip = raw_summary if len(raw_summary) <= 220 else raw_summary[:217] + "..."
                    body_lines.append(f"{prefix} {summary_clip}".rstrip())

                if m.evidence_limitations:
                    lim_text = "；".join(m.evidence_limitations)
                    body_lines.append(
                        f"  局限提示: {lim_text if len(lim_text) <= 90 else lim_text[:87] + '...'}"
                    )

                block_text = "\n".join(body_lines)
                if len(block_text) > per_item_budget:
                    block_text = block_text[: max(40, per_item_budget - 3)] + "..."
                sep = 2 if blocks else 0
                if used_len + sep + len(block_text) > ctx.max_chars:
                    if blocks:
                        break
                    remain = ctx.max_chars - used_len
                    if remain <= 16:
                        break
                    block_text = block_text[: remain - 3] + "..."
                blocks.append(block_text)
                hit_ids.append(str(m.id))
                used_len += sep + len(block_text)

            if blocks:
                rag_text = header + "\n\n".join(blocks)

        if not playbook_text and not hit_ids:
            return JudgeMemoryEvidence(
                provenance=MemoryProvenanceRecord(use_memory=True, as_of=as_of, status="EMPTY"),
            )

        combined_text = "\n\n".join(part for part in (playbook_text, rag_text) if part) or None
        return JudgeMemoryEvidence(
            playbook_text=playbook_text,
            rag_text=rag_text,
            provenance=MemoryProvenanceRecord(
                use_memory=True,
                as_of=as_of,
                hit_memory_ids=hit_ids,
                playbook_rule_ids=playbook_rule_ids,
                playbook_rule_versions=playbook_versions,
                injected_text_snapshot=combined_text,
                status="HIT",
            ),
        )

    try:
        if session is not None:
            return _run_query(session)
        gen = ctx.session_factory() if ctx.session_factory is not None else get_db_session()
        s = next(gen)
        try:
            return _run_query(s)
        finally:
            try:
                next(gen)
            except StopIteration:
                pass
    except Exception as exc:
        logger.warning("记忆检索异常: %s", exc)
        return JudgeMemoryEvidence(
            provenance=MemoryProvenanceRecord(
                use_memory=True,
                as_of=as_of,
                status="UNAVAILABLE",
                error_reason=str(exc),
            ),
        )
