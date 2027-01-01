"""版本化可演进全局反思准则（Semantic Playbook）引擎。"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import UTC, datetime
from itertools import zip_longest
from typing import Any, Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from fin_arbiter.core.config import settings
from fin_arbiter.core.llm import generate_structured_output, get_chat_model
from fin_arbiter.memory.models import AgentMemory, AgentPlaybookRule
from fin_arbiter.memory.schema import (
    MemoryStatus,
    PlaybookCreateRequest,
    PlaybookDistillRequest,
    PlaybookDistillResponse,
    PlaybookOperation,
    PlaybookRollbackResponse,
    PlaybookRuleResponse,
    PlaybookStatus,
    PlaybookUpdateRequest,
    ReflectionType,
)
from fin_arbiter.memory.service import InvalidMemoryOperationError, MemoryNotFoundError
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive

logger = logging.getLogger(__name__)

_NOISE_CATEGORIES = {"MARKET_CHANCE", "UNATTRIBUTED"}
_RULE_ID_RE = re.compile(r"^PB-(\d+)$")
_REGIME_BUCKETS: tuple[str, ...] = ("ALL", "BULLISH", "NEUTRAL", "BEARISH")


def _norm_regime(value: str | None) -> str:
    norm = (value or "ALL").strip().upper()
    return norm if norm in _REGIME_BUCKETS else "ALL"

PLAYBOOK_DISTILL_SYSTEM_PROMPT = (
    "你是一名投资研究系统的全局准则提炼人员。消费方为未来多空辩论与终审裁决。\n"
    "基于现有生效准则与增量高质量个案复盘教训，输出结构化的 Playbook 演进操作计划。\n"
    "【核心契约】\n"
    "1. 仅提炼跨多样本、事前可执行的投研分析、入场节奏、风控与赔率准则；不写入单只股票代码、具体价位、复盘方法、结算口径或脱敏/缺失说明；不覆盖程序级硬风控护栏（T+1、账本校验、ATR 止损底线）；WATCH 评级在执行层固定为空仓观察（0% 仓位），规则不得要求在 WATCH 评级下附加预挂仓、试探仓或突破自动成交条款。\n"
    "2. 可观测指标与量化窗口：规则条件仅引用系统实际采集的指标（收盘价、MA5/MA10/MA20/MA60、量比、ATR14、RSI14、主力净流入及占比、两融余额与净买入、ROE/扣非ROE/经营现金流/净现比、PE/PB 分位、龙虎榜、全市场人气排名），不引用非龙虎榜“机构净卖”等未采集指标；时间窗口写明具体交易日数（如“连续 2 个交易日”）。\n"
    "3. 适用体制区分：通用风控、止损缓冲、赔率核验、财务排雷与资金确认类规则标注 applicable_regime=ALL；仅与特定行情体制强相关的进攻节奏或洗盘过滤规则标注对应的 BULLISH、NEUTRAL 或 BEARISH。\n"
    "4. 原子化与 REVISE 整体重写：单条聚焦单一原则，rule_text 控制在 100 字以内（硬上限 160 字），applicable_scope 控制在 40 字以内（硬上限 64 字），ADD/MERGE/REVISE 均须提供 1~2 条具体 invalidation_conditions。执行 REVISE 修订旧规则时，输出逻辑自洽、优先级清晰的完整新表述以替代旧条件，不在旧句末尾拼接反向条款，并与其余 ACTIVE 规则保持均线、止损、减仓口径一致。\n"
    "5. ADD 新增准则须由至少 2 条不同复盘记忆共同支撑，单次蒸馏新增上限为 2 条；依据现有准则的 helpful_count / contradicted_count 净反馈优先执行 MERGE（合并相似规则）、REVISE（修正细化旧规则）、RETIRE（淘汰失效或净负规则）；缺乏跨样本共性时返回空动作列表 actions=[]。\n"
    "6. source_memory_ids 仅引用本次提供的记忆 ID 白名单，target_rule_ids 仅引用现有 ACTIVE 规则编号。\n"
    "7. 核对近期已淘汰准则历史与现有 ACTIVE 准则，输出的新提案须与现存 ACTIVE 准则逻辑自洽，且不得与因负反馈淘汰的历史准则语义重复。"
)


class _DistillAction(BaseModel):
    operation: PlaybookOperation
    rule_text: str = Field(default="", max_length=160)
    applicable_scope: str = Field(default="ALL", max_length=64)
    applicable_regime: Literal["ALL", "BULLISH", "NEUTRAL", "BEARISH"] = "ALL"
    invalidation_conditions: list[str] = Field(default_factory=list, max_length=2)
    target_rule_ids: list[str] = Field(default_factory=list)
    source_memory_ids: list[str] = Field(default_factory=list)
    rationale: str = Field(default="")


class _DistillPlan(BaseModel):
    actions: list[_DistillAction] = Field(default_factory=list)


def _to_playbook_response(row: AgentPlaybookRule) -> PlaybookRuleResponse:
    return PlaybookRuleResponse(
        id=row.id,
        rule_id=row.rule_id,
        version=row.version,
        rule_text=row.rule_text,
        applicable_scope=row.applicable_scope,
        applicable_regime=row.applicable_regime,  # type: ignore[arg-type]
        invalidation_conditions=list(row.invalidation_conditions or []),
        source_memory_ids=list(row.source_memory_ids or []),
        operation=PlaybookOperation(row.operation),
        replaces_rule_ids=list(row.replaces_rule_ids or []),
        helpful_count=row.helpful_count,
        contradicted_count=row.contradicted_count,
        status=PlaybookStatus(row.status),
        effective_at=row.effective_at,
        retired_at=row.retired_at,
        approved_by=row.approved_by,
        rationale=row.rationale,
        created_at=row.created_at,
        updated_at=row.updated_at,
    )


def _sort_rules(rows: list[AgentPlaybookRule]) -> list[AgentPlaybookRule]:
    def _key(r: AgentPlaybookRule) -> tuple[int, float, str, int]:
        net_score = r.helpful_count - r.contradicted_count
        ts = ensure_utc(r.effective_at) or ensure_utc(r.created_at) or datetime.min.replace(tzinfo=UTC)
        return -net_score, -ts.timestamp(), r.rule_id, -r.version

    return sorted(rows, key=_key)


def _collect_consumed_memory_ids(session: Session) -> set[str]:
    rows = session.execute(select(AgentPlaybookRule.source_memory_ids)).scalars().all()
    consumed: set[str] = set()
    for ids in rows:
        for item in ids or []:
            consumed.add(item)
    return consumed


def select_distillable_memories(
    session: Session,
    *,
    as_of: datetime,
    memory_ids: list[uuid.UUID] | None = None,
) -> list[tuple[AgentMemory, list[dict[str, Any]]]]:
    """筛选尚未消费、非纯噪音且含中高置信教训的 ANALYZED 复盘记忆。"""
    max_memories = settings.playbook_distill_max_memories
    as_of_utc = ensure_utc(as_of) or as_of
    stmt = select(AgentMemory).where(
        AgentMemory.status == MemoryStatus.SETTLED.value,
        AgentMemory.reflection_type == ReflectionType.ANALYZED.value,
        AgentMemory.available_at.is_not(None),
        AgentMemory.available_at <= as_of_utc,
        AgentMemory.structured_analysis.is_not(None),
    )
    if memory_ids is not None:
        if not memory_ids:
            return []
        stmt = stmt.where(AgentMemory.id.in_(memory_ids))

    rows = list(
        session.execute(stmt.order_by(AgentMemory.available_at.asc(), AgentMemory.id.asc())).scalars().all()
    )
    consumed = set() if memory_ids is not None else _collect_consumed_memory_ids(session)

    selected: list[tuple[AgentMemory, list[dict[str, Any]]]] = []
    for mem in rows:
        if str(mem.id) in consumed:
            continue
        analysis = mem.structured_analysis or {}
        hypotheses = analysis.get("causal_hypotheses") or []
        if hypotheses and all(str(h.get("category") or "") in _NOISE_CATEGORIES for h in hypotheses):
            continue
        qualified = [
            lesson
            for lesson in (analysis.get("reusable_lessons") or [])
            if str(lesson.get("lesson_type") or "TRADING_RULE").upper() == "TRADING_RULE"
            and str(lesson.get("confidence") or "").upper() in ("HIGH", "MEDIUM")
            and str(lesson.get("lesson") or "").strip()
        ]
        if not qualified:
            continue
        selected.append((mem, qualified))
        if len(selected) >= max_memories:
            break
    return selected


def list_playbook_rules(
    session: Session,
    *,
    status: PlaybookStatus | None = None,
    as_of: datetime | None = None,
    current_regime: str | None = None,
) -> list[PlaybookRuleResponse]:
    """查询全局准则；传入 as_of 时按 PIT 时点精确还原历史生效版本，传入 current_regime 时硬过滤体制。"""
    stmt = select(AgentPlaybookRule)
    if as_of is not None and (status is None or status == PlaybookStatus.ACTIVE):
        as_of_utc = ensure_utc(as_of) or as_of
        stmt = stmt.where(
            AgentPlaybookRule.effective_at.is_not(None),
            AgentPlaybookRule.effective_at <= as_of_utc,
            or_(AgentPlaybookRule.retired_at.is_(None), AgentPlaybookRule.retired_at > as_of_utc),
        )
    elif status is not None:
        stmt = stmt.where(AgentPlaybookRule.status == status.value)

    norm_regime = (current_regime or "").strip().upper()
    if norm_regime in {"BULLISH", "NEUTRAL", "BEARISH"}:
        stmt = stmt.where(AgentPlaybookRule.applicable_regime.in_(("ALL", norm_regime)))

    rows = list(session.execute(stmt).scalars().all())
    return [_to_playbook_response(r) for r in _sort_rules(rows)]


def render_active_playbook_prompt(
    session: Session,
    *,
    as_of: datetime | None = None,
    max_chars: int | None = None,
    current_regime: str | None = None,
    rule_versions_out: dict[str, int] | None = None,
) -> tuple[str | None, list[str]]:
    """按净有效分稳定排序并严控字符预算渲染生效中的 Playbook 文本块。"""
    char_budget = settings.playbook_prompt_max_chars if max_chars is None else max_chars
    rules = list_playbook_rules(
        session,
        status=PlaybookStatus.ACTIVE,
        as_of=as_of,
        current_regime=current_regime,
    )
    if not rules:
        return None, []

    norm_regime = (current_regime or "").strip().upper()
    if norm_regime in {"BULLISH", "NEUTRAL", "BEARISH"}:
        universal = [r for r in rules if r.applicable_regime == "ALL"]
        specific = [r for r in rules if r.applicable_regime == norm_regime]
        rules = [
            item
            for pair in zip_longest(universal, specific)
            for item in pair
            if item is not None
        ]

    header = "【全局交易准则 Playbook（跨标的经验沉淀，严禁覆盖程序硬风控护栏）】:\n"
    if len(header) >= char_budget:
        return None, []

    lines: list[str] = []
    used_ids: list[str] = []
    used_len = len(header)
    for r in rules:
        conds = "；".join(r.invalidation_conditions) if r.invalidation_conditions else ""
        suffix = f"（失效条件: {conds}）" if conds else ""
        entry = (
            f"- [{r.rule_id} v{r.version} | 体制: {r.applicable_regime} | 适用: {r.applicable_scope}] "
            f"{r.rule_text}{suffix}"
        )
        sep = 1 if lines else 0
        if used_len + sep + len(entry) > char_budget:
            continue
        lines.append(entry)
        used_ids.append(r.rule_id)
        if rule_versions_out is not None:
            rule_versions_out[r.rule_id] = int(r.version)
        used_len += sep + len(entry)

    if not lines:
        return None, []
    return header + "\n".join(lines), used_ids


def approve_playbook_rule(
    session: Session,
    playbook_id: uuid.UUID,
    *,
    as_of: datetime | None = None,
    approved_by: str = "HUMAN",
    allow_evict_weakest: bool = False,
) -> PlaybookRuleResponse:
    """审批启用 DRAFT 规则，同步淘汰被修订/合并的旧规则并强校验生效数量上限。"""
    max_active_rules = settings.playbook_max_active_rules
    row = session.execute(
        select(AgentPlaybookRule).where(AgentPlaybookRule.id == playbook_id)
    ).scalar_one_or_none()
    if row is None:
        raise MemoryNotFoundError(f"Playbook 准则不存在: {playbook_id}")
    if row.status != PlaybookStatus.DRAFT.value:
        raise InvalidMemoryOperationError(f"当前准则状态为 {row.status}，仅 DRAFT 允许审批生效")

    ts = ensure_utc(as_of) or datetime.now(UTC)
    active_rows = list(
        session.execute(
            select(AgentPlaybookRule).where(AgentPlaybookRule.status == PlaybookStatus.ACTIVE.value)
        )
        .scalars()
        .all()
    )

    if row.operation == PlaybookOperation.RETIRE.value:
        target_ids = set(row.replaces_rule_ids or [])
        for old in active_rows:
            if old.rule_id in target_ids:
                old.status = PlaybookStatus.RETIRED.value
                old.retired_at = ts
                old.updated_at = ts
        row.status = PlaybookStatus.RETIRED.value
        row.retired_at = ts
        row.approved_by = approved_by
        row.updated_at = ts
        session.flush()
        return _to_playbook_response(row)

    target_ids = set(row.replaces_rule_ids or [])
    if row.operation == PlaybookOperation.REVISE.value:
        target_ids.add(row.rule_id)

    to_retire = [r for r in active_rows if r.rule_id in target_ids]
    remaining = [r for r in active_rows if r.rule_id not in target_ids]
    target_regime = _norm_regime(row.applicable_regime)
    same_regime_remaining = [
        r for r in remaining if _norm_regime(r.applicable_regime) == target_regime
    ]
    projected_active = len(same_regime_remaining) + 1

    if projected_active > max_active_rules:
        if not allow_evict_weakest:
            raise InvalidMemoryOperationError(
                f"{target_regime} 体制生效规则数将达 {projected_active}，超过上限 {max_active_rules}，请先淘汰同体制旧规则或采用合并修订"
            )
        need_evict = projected_active - max_active_rules
        same_regime_remaining.sort(
            key=lambda r: (
                r.helpful_count - r.contradicted_count,
                (ensure_utc(r.effective_at) or ensure_utc(r.created_at) or ts).timestamp(),
                r.rule_id,
            )
        )
        if len(same_regime_remaining) < need_evict:
            raise InvalidMemoryOperationError(
                f"{target_regime} 体制无法腾出足够规则槽位（上限 {max_active_rules}）"
            )
        to_retire.extend(same_regime_remaining[:need_evict])

    for old in to_retire:
        old.status = PlaybookStatus.RETIRED.value
        old.retired_at = ts
        old.updated_at = ts

    if to_retire:
        row.replaces_rule_ids = list(
            dict.fromkeys([*(row.replaces_rule_ids or []), *(o.rule_id for o in to_retire)])
        )

    row.status = PlaybookStatus.ACTIVE.value
    row.effective_at = ts
    row.approved_by = approved_by
    row.updated_at = ts
    session.flush()
    return _to_playbook_response(row)


def retire_playbook_rule(
    session: Session,
    playbook_id: uuid.UUID,
    *,
    as_of: datetime | None = None,
) -> PlaybookRuleResponse:
    """手动淘汰 ACTIVE 或 DRAFT 规则。"""
    row = session.execute(
        select(AgentPlaybookRule).where(AgentPlaybookRule.id == playbook_id)
    ).scalar_one_or_none()
    if row is None:
        raise MemoryNotFoundError(f"Playbook 准则不存在: {playbook_id}")
    if row.status == PlaybookStatus.RETIRED.value:
        return _to_playbook_response(row)

    ts = ensure_utc(as_of) or datetime.now(UTC)
    row.status = PlaybookStatus.RETIRED.value
    row.retired_at = ts
    row.updated_at = ts
    session.flush()
    return _to_playbook_response(row)


def record_playbook_feedback(
    session: Session,
    playbook_id: uuid.UUID,
    *,
    helpful: bool,
) -> PlaybookRuleResponse:
    """记录后续实战核验对 Playbook 准则的正负反馈计数。"""
    row = session.execute(
        select(AgentPlaybookRule).where(AgentPlaybookRule.id == playbook_id)
    ).scalar_one_or_none()
    if row is None:
        raise MemoryNotFoundError(f"Playbook 准则不存在: {playbook_id}")
    if helpful:
        row.helpful_count += 1
    else:
        row.contradicted_count += 1
    row.updated_at = datetime.now(UTC)
    session.flush()
    return _to_playbook_response(row)


def _next_rule_version(session: Session, rule_id: str) -> int:
    versions = session.execute(
        select(AgentPlaybookRule.version).where(AgentPlaybookRule.rule_id == rule_id)
    ).scalars().all()
    return max((v for v in versions), default=0) + 1


def create_playbook_rule(
    session: Session,
    request: PlaybookCreateRequest,
) -> PlaybookRuleResponse:
    """人工直接新建并立即激活一条 Playbook 准则。"""
    text = request.rule_text.strip()
    if not text:
        raise InvalidMemoryOperationError("准则正文 rule_text 不能为空")

    max_active_rules = settings.playbook_max_active_rules
    target_regime = _norm_regime(request.applicable_regime)
    active_rows = session.execute(
        select(AgentPlaybookRule.id).where(
            AgentPlaybookRule.status == PlaybookStatus.ACTIVE.value,
            AgentPlaybookRule.applicable_regime == target_regime,
        )
    ).scalars().all()
    if len(active_rows) + 1 > max_active_rules:
        raise InvalidMemoryOperationError(
            f"{target_regime} 体制生效规则数将达 {len(active_rows) + 1}，超过上限 {max_active_rules}，请先淘汰同体制旧规则或修改现有规则"
        )

    existing_ids = session.execute(select(AgentPlaybookRule.rule_id)).scalars().all()
    rid = f"PB-{_next_rule_seq(list(existing_ids)):03d}"
    ts = ensure_utc(request.as_of) or datetime.now(UTC)
    row = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id=rid,
        version=1,
        rule_text=text,
        applicable_scope=request.applicable_scope.strip() or "ALL",
        applicable_regime=request.applicable_regime,
        invalidation_conditions=list(request.invalidation_conditions),
        source_memory_ids=[],
        operation=PlaybookOperation.ADD.value,
        replaces_rule_ids=[],
        status=PlaybookStatus.ACTIVE.value,
        effective_at=ts,
        approved_by="HUMAN",
        rationale=request.rationale,
        created_at=ts,
        updated_at=ts,
    )
    session.add(row)
    session.flush()
    return _to_playbook_response(row)


def update_playbook_rule(
    session: Session,
    playbook_id: uuid.UUID,
    request: PlaybookUpdateRequest,
) -> PlaybookRuleResponse:
    """人工修改 Playbook 准则：DRAFT 原地更新，ACTIVE 按版本修订并保留历史。"""
    row = session.execute(
        select(AgentPlaybookRule).where(AgentPlaybookRule.id == playbook_id)
    ).scalar_one_or_none()
    if row is None:
        raise MemoryNotFoundError(f"Playbook 准则不存在: {playbook_id}")
    if row.status == PlaybookStatus.RETIRED.value:
        raise InvalidMemoryOperationError("已淘汰的历史版本不可修改")

    if (
        request.rule_text is None
        and request.applicable_scope is None
        and request.applicable_regime is None
        and request.invalidation_conditions is None
        and request.rationale is None
    ):
        raise InvalidMemoryOperationError("至少需提供一项待修改字段")

    new_text = row.rule_text
    if request.rule_text is not None:
        stripped = request.rule_text.strip()
        if not stripped:
            raise InvalidMemoryOperationError("准则正文 rule_text 不能为空")
        new_text = stripped

    new_scope = row.applicable_scope
    if request.applicable_scope is not None:
        new_scope = request.applicable_scope.strip() or "ALL"

    new_regime = (
        request.applicable_regime
        if request.applicable_regime is not None
        else row.applicable_regime
    )

    new_conds = (
        list(request.invalidation_conditions)
        if request.invalidation_conditions is not None
        else list(row.invalidation_conditions or [])
    )
    new_rationale = request.rationale if request.rationale is not None else row.rationale
    ts = ensure_utc(request.as_of) or datetime.now(UTC)

    if row.status == PlaybookStatus.DRAFT.value:
        row.rule_text = new_text
        row.applicable_scope = new_scope
        row.applicable_regime = new_regime
        row.invalidation_conditions = new_conds
        row.rationale = new_rationale
        row.updated_at = ts
        session.flush()
        return _to_playbook_response(row)

    target_regime = _norm_regime(new_regime)
    if target_regime != _norm_regime(row.applicable_regime):
        max_active_rules = settings.playbook_max_active_rules
        target_active = session.execute(
            select(AgentPlaybookRule.id).where(
                AgentPlaybookRule.status == PlaybookStatus.ACTIVE.value,
                AgentPlaybookRule.applicable_regime == target_regime,
                AgentPlaybookRule.id != row.id,
            )
        ).scalars().all()
        if len(target_active) + 1 > max_active_rules:
            raise InvalidMemoryOperationError(
                f"{target_regime} 体制生效规则数将达 {len(target_active) + 1}，超过上限 {max_active_rules}，请先淘汰目标体制旧规则"
            )

    new_ver = _next_rule_version(session, row.rule_id)
    row.status = PlaybookStatus.RETIRED.value
    row.retired_at = ts
    row.updated_at = ts

    revised = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id=row.rule_id,
        version=new_ver,
        rule_text=new_text,
        applicable_scope=new_scope,
        applicable_regime=new_regime,
        invalidation_conditions=new_conds,
        source_memory_ids=list(row.source_memory_ids or []),
        operation=PlaybookOperation.REVISE.value,
        replaces_rule_ids=[row.rule_id],
        status=PlaybookStatus.ACTIVE.value,
        effective_at=ts,
        approved_by="HUMAN",
        rationale=new_rationale,
        created_at=ts,
        updated_at=ts,
    )
    session.add(revised)
    session.flush()
    return _to_playbook_response(revised)


def rollback_playbook_rule(
    session: Session,
    playbook_id: uuid.UUID,
    *,
    as_of: datetime | None = None,
) -> PlaybookRollbackResponse:
    """人工撤回已生效演进动作（或 RETIRE 动作），并恢复被其替换的旧版规则。"""
    max_active_rules = settings.playbook_max_active_rules
    row = session.execute(
        select(AgentPlaybookRule).where(AgentPlaybookRule.id == playbook_id)
    ).scalar_one_or_none()
    if row is None:
        raise MemoryNotFoundError(f"Playbook 准则不存在: {playbook_id}")
    if row.status == PlaybookStatus.DRAFT.value:
        raise InvalidMemoryOperationError("DRAFT 草案尚未生效，无需撤回，可直接修改或删除")
    if row.status == PlaybookStatus.RETIRED.value and row.operation != PlaybookOperation.RETIRE.value:
        raise InvalidMemoryOperationError("该规则已淘汰，不可重复撤回")

    ts = ensure_utc(as_of) or datetime.now(UTC)
    active_rows = list(
        session.execute(
            select(AgentPlaybookRule).where(AgentPlaybookRule.status == PlaybookStatus.ACTIVE.value)
        )
        .scalars()
        .all()
    )
    active_by_rule_id = {r.rule_id: r for r in active_rows}

    target_ts = ensure_utc(row.effective_at if row.status == PlaybookStatus.ACTIVE.value else row.retired_at)
    to_restore: list[AgentPlaybookRule] = []
    for old_rid in dict.fromkeys(rid for rid in (row.replaces_rule_ids or [])):
        existing_active = active_by_rule_id.get(old_rid)
        if existing_active is not None and existing_active.id != row.id:
            continue
        candidates = list(
            session.execute(
                select(AgentPlaybookRule)
                .where(
                    AgentPlaybookRule.rule_id == old_rid,
                    AgentPlaybookRule.id != row.id,
                    AgentPlaybookRule.status == PlaybookStatus.RETIRED.value,
                    AgentPlaybookRule.operation != PlaybookOperation.RETIRE.value,
                )
                .order_by(AgentPlaybookRule.version.desc())
            )
            .scalars()
            .all()
        )
        if not candidates:
            continue
        matched = (
            next((c for c in candidates if ensure_utc(c.retired_at) == target_ts), None)
            if target_ts is not None
            else None
        )
        to_restore.append(matched or candidates[0])

    regime_counts: dict[str, int] = {}
    for active in active_rows:
        if row.status == PlaybookStatus.ACTIVE.value and active.id == row.id:
            continue
        reg = _norm_regime(active.applicable_regime)
        regime_counts[reg] = regime_counts.get(reg, 0) + 1
    for old in to_restore:
        reg = _norm_regime(old.applicable_regime)
        regime_counts[reg] = regime_counts.get(reg, 0) + 1
        if regime_counts[reg] > max_active_rules:
            raise InvalidMemoryOperationError(
                f"撤回恢复后 {reg} 体制生效规则数将达 {regime_counts[reg]}，超过上限 {max_active_rules}，请先淘汰部分准则"
            )

    if row.status == PlaybookStatus.ACTIVE.value:
        row.status = PlaybookStatus.RETIRED.value
        row.retired_at = ts
        row.updated_at = ts

    restored: list[AgentPlaybookRule] = []
    for old in to_restore:
        new_ver = _next_rule_version(session, old.rule_id)
        revived = AgentPlaybookRule(
            id=uuid.uuid4(),
            rule_id=old.rule_id,
            version=new_ver,
            rule_text=old.rule_text,
            applicable_scope=old.applicable_scope,
            applicable_regime=old.applicable_regime,
            invalidation_conditions=list(old.invalidation_conditions or []),
            source_memory_ids=list(old.source_memory_ids or []),
            operation=PlaybookOperation.REVISE.value,
            replaces_rule_ids=[row.rule_id],
            status=PlaybookStatus.ACTIVE.value,
            effective_at=ts,
            approved_by="HUMAN_ROLLBACK",
            rationale=f"人工撤回 {row.rule_id} v{row.version}",
            created_at=ts,
            updated_at=ts,
        )
        session.add(revived)
        restored.append(revived)

    session.flush()
    return PlaybookRollbackResponse(
        rolled_back_rule=_to_playbook_response(row),
        restored_rules=[_to_playbook_response(r) for r in restored],
    )


def delete_playbook_rule(
    session: Session,
    playbook_id: uuid.UUID,
) -> PlaybookRuleResponse:
    """人工物理删除指定 Playbook 准则记录。"""
    row = session.execute(
        select(AgentPlaybookRule).where(AgentPlaybookRule.id == playbook_id)
    ).scalar_one_or_none()
    if row is None:
        raise MemoryNotFoundError(f"Playbook 准则不存在: {playbook_id}")
    snapshot = _to_playbook_response(row)
    session.delete(row)
    session.flush()
    return snapshot


def _next_rule_seq(existing_rule_ids: list[str]) -> int:
    max_num = 0
    for rid in existing_rule_ids:
        m = _RULE_ID_RE.match(rid)
        if m:
            max_num = max(max_num, int(m.group(1)))
    return max_num + 1


def distill_playbook(
    session: Session,
    request: PlaybookDistillRequest,
    *,
    model: BaseChatModel | ChatOpenAI | None = None,
) -> PlaybookDistillResponse:
    """从增量高质量 ANALYZED 记忆中蒸馏演进 Playbook 草案，并按需自动审批生效。"""
    as_of = ensure_utc(request.as_of) or datetime.now(UTC)
    min_memories = settings.playbook_distill_min_memories
    max_active_rules = settings.playbook_max_active_rules
    selected = select_distillable_memories(
        session,
        as_of=as_of,
        memory_ids=request.memory_ids,
    )
    if request.memory_ids is None and len(selected) < min_memories:
        return PlaybookDistillResponse(
            triggered=False,
            skipped_reason=f"未消费高质量复盘记忆仅 {len(selected)} 条，未达蒸馏门槛 {min_memories} 条",
        )
    if not selected:
        return PlaybookDistillResponse(
            triggered=False,
            skipped_reason="指定记忆中没有符合蒸馏条件的中高置信度非噪音教训",
        )

    active_rows = list(
        session.execute(
            select(AgentPlaybookRule)
            .where(AgentPlaybookRule.status == PlaybookStatus.ACTIVE.value)
            .order_by(AgentPlaybookRule.rule_id.asc())
        )
        .scalars()
        .all()
    )
    active_by_id = {r.rule_id: r for r in active_rows}

    active_lines = [
        f"- [{r.rule_id} v{r.version} | 体制: {r.applicable_regime} | 适用: {r.applicable_scope} | 正反:{r.helpful_count}/{r.contradicted_count}] "
        f"{r.rule_text}"
        for r in active_rows
    ] or ["（当前无生效准则）"]

    retired_rows = list(
        session.execute(
            select(AgentPlaybookRule)
            .where(AgentPlaybookRule.status == PlaybookStatus.RETIRED.value)
            .order_by(AgentPlaybookRule.retired_at.desc(), AgentPlaybookRule.updated_at.desc())
            .limit(6)
        )
        .scalars()
        .all()
    )
    retired_block = ""
    if retired_rows:
        retired_lines = [
            f"- [{r.rule_id} v{r.version} | 体制: {r.applicable_regime} | 正反:{r.helpful_count}/{r.contradicted_count}] "
            f"{r.rule_text}"
            for r in retired_rows
        ]
        retired_block = "【近期已淘汰准则历史（供查重与逻辑一致性核对）】:\n" + "\n".join(retired_lines) + "\n\n"

    dec_ids = list({m.decision_id for m, _ in selected if m.decision_id is not None})
    regime_by_decision: dict[uuid.UUID, str] = {}
    if dec_ids:
        dec_rows = session.execute(
            select(DecisionArchive.id, DecisionArchive.report_payload).where(
                DecisionArchive.id.in_(dec_ids)
            )
        ).all()
        for did, payload in dec_rows:
            label = (payload or {}).get("market_regime_label") if isinstance(payload, dict) else None
            if label:
                regime_by_decision[did] = str(label).strip().upper()

    valid_mem_ids = [str(m.id) for m, _ in selected]
    valid_mem_set = set(valid_mem_ids)
    lesson_lines: list[str] = []
    for mem, lessons in selected:
        items_text = "；".join(
            f"[{le.get('confidence')}] {le.get('lesson')} (适用: {', '.join(le.get('applicability_conditions') or []) or '通用'})"
            for le in lessons
        )
        regime_label = regime_by_decision.get(mem.decision_id) if mem.decision_id is not None else None
        regime_tag = f" | 体制: {regime_label}" if regime_label else ""
        lesson_lines.append(
            f"- [memory_id: {mem.id}{regime_tag} | 行业: {mem.industry} | 策略: {mem.strategy}] {items_text}"
        )

    bucket_counts = {reg: 0 for reg in _REGIME_BUCKETS}
    for r in active_rows:
        bucket_counts[_norm_regime(r.applicable_regime)] += 1
    bucket_summary = " | ".join(
        f"{reg} {bucket_counts[reg]}/{max_active_rules}" for reg in _REGIME_BUCKETS
    )

    user_prompt = (
        f"当前 ACTIVE 准则分布（单体制上限 {max_active_rules} 条）: {bucket_summary}。\n\n"
        f"【现有 ACTIVE 准则】:\n" + "\n".join(active_lines) + "\n\n"
        f"{retired_block}"
        f"【待蒸馏增量高质量复盘教训（共 {len(selected)} 条）】:\n" + "\n".join(lesson_lines)
    )

    resolved_model_name = request.model_name or settings.deep_model or settings.quick_model
    llm = model or get_chat_model(model_name=resolved_model_name, temperature=0.2)
    plan = generate_structured_output(
        system_prompt=PLAYBOOK_DISTILL_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        response_model=_DistillPlan,
        model_name=resolved_model_name,
        model=llm,
    )

    all_rule_rows = session.execute(select(AgentPlaybookRule.rule_id, AgentPlaybookRule.version)).all()
    next_seq = _next_rule_seq([r[0] for r in all_rule_rows])
    max_ver_by_id: dict[str, int] = {}
    for rid, ver in all_rule_rows:
        max_ver_by_id[rid] = max(max_ver_by_id.get(rid, 0), int(ver))

    drafts: list[AgentPlaybookRule] = []
    warnings: list[str] = []
    add_count = 0
    max_adds_per_batch = 2
    require_multi_source = request.memory_ids is None and len(valid_mem_ids) >= 2
    for act in plan.actions:
        raw_srcs = list(dict.fromkeys(sid for sid in act.source_memory_ids if sid in valid_mem_set))
        targets = [tid for tid in act.target_rule_ids if tid in active_by_id]
        text = act.rule_text.strip()
        scope = (act.applicable_scope or "ALL").strip() or "ALL"

        if act.operation == PlaybookOperation.RETIRE:
            if not targets:
                warnings.append("跳过无有效目标规则的 RETIRE 动作")
                continue
            srcs = raw_srcs or valid_mem_ids[:2]
            for tid in targets:
                ver = max_ver_by_id.get(tid, 0) + 1
                max_ver_by_id[tid] = ver
                drafts.append(
                    AgentPlaybookRule(
                        id=uuid.uuid4(),
                        rule_id=tid,
                        version=ver,
                        rule_text=text or f"淘汰失效准则 {tid}",
                        applicable_scope=active_by_id[tid].applicable_scope,
                        applicable_regime=active_by_id[tid].applicable_regime,
                        invalidation_conditions=act.invalidation_conditions,
                        source_memory_ids=srcs,
                        operation=PlaybookOperation.RETIRE.value,
                        replaces_rule_ids=[tid],
                        status=PlaybookStatus.DRAFT.value,
                        rationale=act.rationale or None,
                        created_at=as_of,
                        updated_at=as_of,
                    )
                )
            continue

        if not text:
            warnings.append(f"跳过空文本的 {act.operation.value} 动作")
            continue

        carried_helpful = 0
        carried_contradicted = 0
        invalidation_conds = [
            s.strip() for s in (act.invalidation_conditions or []) if isinstance(s, str) and s.strip()
        ]
        if act.operation == PlaybookOperation.REVISE:
            if len(targets) != 1:
                warnings.append("REVISE 动作须精确指定 1 条现有 ACTIVE 目标规则，已跳过")
                continue
            rid = targets[0]
            old_rule = active_by_id[rid]
            if not (old_rule.approved_by == "HUMAN" and request.auto_approve):
                carried_helpful = old_rule.helpful_count // 2
                carried_contradicted = old_rule.contradicted_count // 2
            if not invalidation_conds and old_rule.invalidation_conditions:
                invalidation_conds = list(old_rule.invalidation_conditions)
            if scope.upper() == "ALL" and old_rule.applicable_scope.strip().upper() != "ALL":
                scope = old_rule.applicable_scope
            ver = max_ver_by_id.get(rid, 0) + 1
            max_ver_by_id[rid] = ver
            replaces = [rid]
            srcs = raw_srcs or valid_mem_ids[:2]
        elif act.operation == PlaybookOperation.MERGE:
            if not targets:
                warnings.append("MERGE 动作缺少有效目标规则，已跳过")
                continue
            if not invalidation_conds:
                inherited: list[str] = []
                for tid in targets:
                    for cond in active_by_id[tid].invalidation_conditions or []:
                        c_str = str(cond).strip()
                        if c_str and c_str not in inherited:
                            inherited.append(c_str)
                invalidation_conds = inherited[:2]
            rid = f"PB-{next_seq:03d}"
            next_seq += 1
            ver = 1
            max_ver_by_id[rid] = ver
            replaces = targets
            srcs = raw_srcs or valid_mem_ids[:2]
        else:
            if require_multi_source and len(raw_srcs) < 2:
                warnings.append("跳过缺少跨多样本支撑（<2 条记忆）的 ADD 动作")
                continue
            if add_count >= max_adds_per_batch:
                warnings.append(f"单次蒸馏 ADD 数量超过上限 {max_adds_per_batch}，已跳过多余新增")
                continue
            add_count += 1
            rid = f"PB-{next_seq:03d}"
            next_seq += 1
            ver = 1
            max_ver_by_id[rid] = ver
            replaces = []
            srcs = raw_srcs or valid_mem_ids[:2]

        drafts.append(
            AgentPlaybookRule(
                id=uuid.uuid4(),
                rule_id=rid,
                version=ver,
                rule_text=text,
                applicable_scope=scope,
                applicable_regime=act.applicable_regime,
                invalidation_conditions=invalidation_conds,
                source_memory_ids=srcs,
                operation=act.operation.value,
                replaces_rule_ids=replaces,
                helpful_count=carried_helpful,
                contradicted_count=carried_contradicted,
                status=PlaybookStatus.DRAFT.value,
                rationale=act.rationale or None,
                created_at=as_of,
                updated_at=as_of,
            )
        )

    for d in drafts:
        session.add(d)
    session.flush()

    activated: list[PlaybookRuleResponse] = []
    retired_ids: list[str] = []
    if request.auto_approve and drafts:
        op_order = {
            PlaybookOperation.RETIRE.value: 0,
            PlaybookOperation.MERGE.value: 1,
            PlaybookOperation.REVISE.value: 2,
            PlaybookOperation.ADD.value: 3,
        }
        for d in sorted(drafts, key=lambda x: op_order.get(x.operation, 9)):
            try:
                res = approve_playbook_rule(
                    session,
                    d.id,
                    as_of=as_of,
                    approved_by="AUTO",
                    allow_evict_weakest=True,
                )
                if res.status == PlaybookStatus.RETIRED:
                    retired_ids.extend(res.replaces_rule_ids or [res.rule_id])
                else:
                    activated.append(res)
                    retired_ids.extend(res.replaces_rule_ids)
            except InvalidMemoryOperationError as exc:
                warnings.append(f"规则 {d.rule_id} 自动审批未通过: {exc}")

    return PlaybookDistillResponse(
        triggered=True,
        consumed_memory_ids=[m.id for m, _ in selected],
        draft_rules=[_to_playbook_response(d) for d in drafts if d.status == PlaybookStatus.DRAFT.value],
        activated_rules=activated,
        retired_rule_ids=list(dict.fromkeys(retired_ids)),
        warnings=warnings,
    )
