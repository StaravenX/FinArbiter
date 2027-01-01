"""观察结算与反思记忆数据契约及请求响应模型。"""

from __future__ import annotations

import enum
import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator

from fin_arbiter.records.ledger import ensure_utc


class MemoryStatus(str, enum.Enum):
    """观察结算状态流转。"""

    PENDING = "PENDING"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"
    SETTLED = "SETTLED"


class AdviceSettlementStatus(str, enum.Enum):
    """建议侧结算状态。"""

    SETTLED = "SETTLED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class ActualExecutionStatus(str, enum.Enum):
    """实际执行侧结算状态。"""

    SETTLED = "SETTLED"
    NOT_EXECUTED = "NOT_EXECUTED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class AdviceOutcome(str, enum.Enum):
    """建议侧结果判定。"""

    PROFIT = "PROFIT"
    LOSS = "LOSS"
    BREAK_EVEN = "BREAK_EVEN"
    WATCH_OBSERVED = "WATCH_OBSERVED"
    MISSED_OPPORTUNITY = "MISSED_OPPORTUNITY"
    UNEXECUTED = "UNEXECUTED"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


class SettlementTrigger(str, enum.Enum):
    """观察结算触发原因。"""

    MATURITY = "MATURITY"
    ACTUAL_LIQUIDATION = "ACTUAL_LIQUIDATION"
    STRATEGY_EXIT = "STRATEGY_EXIT"
    STOP_LOSS_HIT = "STOP_LOSS_HIT"
    TARGET_PROFIT_HIT = "TARGET_PROFIT_HIT"


class ReflectionType(str, enum.Enum):
    """反思生成模式。"""

    FACT_ONLY = "FACT_ONLY"
    ANALYZED = "ANALYZED"


class JudgmentVerdict(str, enum.Enum):
    """原判断复核结论。"""

    FULFILLED = "FULFILLED"
    FALSIFIED = "FALSIFIED"
    UNVERIFIABLE = "UNVERIFIABLE"


class ProcessQuality(str, enum.Enum):
    """决策过程质量评价。"""

    SOUND = "SOUND"
    FLAWED = "FLAWED"
    INCONCLUSIVE = "INCONCLUSIVE"


class CausalCategory(str, enum.Enum):
    """得失原因分类。"""

    ANALYTICAL_JUDGMENT = "ANALYTICAL_JUDGMENT"
    INFORMATION_GAP = "INFORMATION_GAP"
    EXECUTION_DEVIATION = "EXECUTION_DEVIATION"
    MARKET_CHANCE = "MARKET_CHANCE"
    UNATTRIBUTED = "UNATTRIBUTED"


class EvidenceStrength(str, enum.Enum):
    """证据支撑强度或结论置信度。"""

    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class PlaybookStatus(str, enum.Enum):
    """全局准则生命周期状态。"""

    DRAFT = "DRAFT"
    ACTIVE = "ACTIVE"
    RETIRED = "RETIRED"


class PlaybookOperation(str, enum.Enum):
    """Playbook 准则演进动作类型。"""

    ADD = "ADD"
    MERGE = "MERGE"
    REVISE = "REVISE"
    RETIRE = "RETIRE"


class BaseMemorySchema(BaseModel):
    """反思记忆模型基类。"""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class JudgmentReviewItem(BaseMemorySchema):
    """逐项原判断复核结论。"""

    statement: str = Field(min_length=1, description="原核心论断概述")
    verdict: JudgmentVerdict = Field(description="复核结论: FULFILLED / FALSIFIED / UNVERIFIABLE")
    original_evidence_ids: list[str] = Field(
        default_factory=list,
        description="引用的原始裁决证据编号（仅填 ORIG_ 开头编号；verdict 为 FULFILLED 或 FALSIFIED 时必填）",
    )
    subsequent_evidence_ids: list[str] = Field(
        default_factory=list,
        description="引用的后续观察事实编号（仅填 SUBS_ 开头编号；verdict 为 FULFILLED 或 FALSIFIED 时必填）",
    )
    reasoning: str = Field(min_length=1, description="复核逻辑说明")


class OutcomeEvaluation(BaseMemorySchema):
    """观察期投资结果评价。"""

    outcome_type: str = Field(min_length=1, description="结果类型，须与程序建议侧判定一致")
    narrative: str = Field(min_length=1, description="基于事实数据的结果叙述")


class ProcessEvaluation(BaseMemorySchema):
    """决策过程独立质量评价。"""

    process_quality: ProcessQuality = Field(description="过程质量: SOUND / FLAWED / INCONCLUSIVE")
    narrative: str = Field(min_length=1, description="独立过程质量评价")
    evidence_ids: list[str] = Field(default_factory=list, description="支撑过程评价的证据编号")


class CausalHypothesisItem(BaseMemorySchema):
    """得失原因归因假设。"""

    category: CausalCategory
    hypothesis: str = Field(min_length=1)
    evidence_strength: EvidenceStrength
    evidence_ids: list[str] = Field(default_factory=list)


class ReusableLessonItem(BaseMemorySchema):
    """条件性可复用经验条目。"""

    lesson: str = Field(min_length=1)
    lesson_type: Literal["TRADING_RULE", "PROCESS_OR_DATA_NOTE"] = Field(
        default="TRADING_RULE",
        description="教训分类：TRADING_RULE 表示可用于未来个股研判、入场节奏、风险收益比或仓位风控的事前规则；PROCESS_OR_DATA_NOTE 表示复盘方法、结算口径、数据缺失或脱敏说明",
    )
    applicability_conditions: list[str] = Field(default_factory=list)
    invalidation_conditions: list[str] = Field(default_factory=list)
    confidence: EvidenceStrength
    evidence_ids: list[str] = Field(default_factory=list)


class StructuredReflectionAnalysis(BaseMemorySchema):
    """模型输出的结构化可追溯复盘报告。"""

    judgment_reviews: list[JudgmentReviewItem] = Field(
        default_factory=list,
        description="逐项原判断复核列表（至少 1 条）",
    )
    outcome_evaluation: OutcomeEvaluation
    process_evaluation: ProcessEvaluation
    causal_hypotheses: list[CausalHypothesisItem] = Field(default_factory=list)
    reusable_lessons: list[ReusableLessonItem] = Field(default_factory=list)
    evidence_limitations: list[str] = Field(default_factory=list)


class AdviceEvaluationResult(BaseMemorySchema):
    """建议侧模拟结算评估结果。"""

    status: AdviceSettlementStatus
    outcome: AdviceOutcome
    simulated_return_pct: Decimal | None = None
    max_drawdown_pct: Decimal | None = None
    simulated_fees: Decimal = Decimal(0)
    position_exposure_pct: Decimal | None = None
    unfilled_reason: str | None = None
    stock_return_pct: Decimal | None = None
    benchmark_return_pct: Decimal | None = None
    excess_return_pct: Decimal | None = None
    atr_pct_baseline: Decimal | None = None
    volatility_multiple: Decimal | None = None
    settlement_trigger: SettlementTrigger = SettlementTrigger.MATURITY
    effective_end_date: date | None = None
    needs_deep_reflection: bool = False
    reflection_gate_reasons: list[str] = Field(default_factory=list)
    narrative: str


class ActualExecutionResult(BaseMemorySchema):
    """实际执行侧账本归因核算结果。"""

    status: ActualExecutionStatus
    has_linked_trades: bool
    executed_quantity: int = 0
    avg_execution_price: Decimal | None = None
    total_fees: Decimal = Decimal(0)
    slippage_pct: Decimal | None = None
    unexecuted_reason: str | None = None
    attributed_pnl: Decimal | None = None
    account_total_pnl: Decimal | None = None
    narrative: str


class MemoryCreateRequest(BaseMemorySchema):
    """创建观察计划请求。"""

    decision_id: uuid.UUID
    observation_days: int | None = Field(default=None, ge=1, le=250)
    industry: str | None = Field(default=None, max_length=64)
    strategy: str | None = Field(default=None, max_length=64)


class SettlementCreateRequest(BaseMemorySchema):
    """提交观察计划结算请求。"""

    backtest_run_id: uuid.UUID | None = None
    replay_run_id: uuid.UUID | None = None
    as_of: AwareDatetime | None = None
    benchmark_return_pct: Decimal | None = None


class SubsequentEvidencePack(BaseMemorySchema):
    """观察期内按 PIT 时间窗采掘的四维增量客观事实包。"""

    window_start: date
    window_end: date
    market_summary: str | None = None
    fund_flow_summary: str | None = None
    notices: list[dict[str, Any]] = Field(default_factory=list)
    web_facts: list[dict[str, Any]] = Field(default_factory=list)
    unavailable_dimensions: list[str] = Field(default_factory=list)


class BatchSettleRequest(BaseMemorySchema):
    """盘后批量扫描并结算到期观察记忆请求。"""

    memory_id: uuid.UUID | None = None
    stock_code: str | None = Field(default=None, max_length=16)
    as_of: AwareDatetime | None = None
    limit: int = Field(default=50, ge=1, le=200)
    auto_reflect: bool = False
    reflection_model_name: str | None = Field(default=None, max_length=64)
    enable_web_search: bool = False
    auto_distill: bool | None = None
    auto_approve_playbook: bool = True


class ReflectionGenerateRequest(BaseMemorySchema):
    """触发模型深度复盘生成请求。"""

    model_name: str | None = Field(default=None, max_length=64)
    collect_evidence: bool = True
    enable_web_search: bool = False
    auto_distill: bool = True


class MemorySearchQuery(BaseMemorySchema):
    """点时反思经验检索参数。"""

    query_text: str | None = Field(default=None, max_length=500)
    stock_code: str | None = None
    industry: str | None = None
    strategy: str | None = None
    as_of: AwareDatetime | None = None
    limit: int = Field(default=5, ge=1, le=20)
    offset: int = Field(default=0, ge=0)


class MemoryUpdateRequest(BaseMemorySchema):
    """人工纠偏情景记忆反思解读字段请求（严禁修改客观结算与 PIT 字段）。"""

    summary: str | None = None
    reusable_lessons: list[ReusableLessonItem] | None = None
    evidence_limitations: list[str] | None = None


class AgentMemoryResponse(BaseMemorySchema):
    """观察结算与反思记忆单表完整响应。"""

    id: uuid.UUID
    decision_id: uuid.UUID | None = None
    observation_days: int
    industry: str
    strategy: str
    start_date: date
    due_date: date
    due_at: datetime
    status: MemoryStatus
    backtest_run_id: uuid.UUID | None = None
    replay_run_id: uuid.UUID | None = None
    settled_at: datetime | None = None
    available_at: datetime | None = None
    advice_result: AdviceEvaluationResult | None = None
    actual_result: ActualExecutionResult | None = None
    data_gaps: list[str] = Field(default_factory=list)
    reflection_type: ReflectionType | None = None
    stock_code: str
    rating: str
    summary: str | None = None
    structured_analysis: StructuredReflectionAnalysis | None = None
    evidence_limitations: list[str] = Field(default_factory=list)
    model_name: str | None = None
    created_at: datetime
    updated_at: datetime

    @field_validator("due_at", "settled_at", "available_at", "created_at", "updated_at")
    @classmethod
    def normalize_dt(cls, v: datetime | None) -> datetime | None:
        return ensure_utc(v)


class MemorySearchItem(BaseMemorySchema):
    """记忆检索命中条目。"""

    memory: AgentMemoryResponse
    match_reasons: list[str]
    score: float | None = None


class MemorySearchResponse(BaseMemorySchema):
    """点时反思经验检索结果。"""

    items: list[MemorySearchItem]
    total: int
    as_of: datetime


class MemoryProvenanceRecord(BaseMemorySchema):
    """评估阶段注入的历史经验凭据。"""

    use_memory: bool
    as_of: datetime | None = None
    hit_memory_ids: list[str] = Field(default_factory=list)
    playbook_rule_ids: list[str] = Field(default_factory=list)
    playbook_rule_versions: dict[str, int] = Field(default_factory=dict)
    injected_text_snapshot: str | None = None
    status: str = "DISABLED"
    error_reason: str | None = None


class JudgeMemoryEvidence(BaseMemorySchema):
    """辩论与终审阶段使用的结构化长期记忆证据（分离静态 Playbook 与动态 RAG）。"""

    playbook_text: str | None = None
    rag_text: str | None = None
    provenance: MemoryProvenanceRecord

    @property
    def combined_text(self) -> str | None:
        parts = [p for p in (self.playbook_text, self.rag_text) if p and p.strip()]
        return "\n\n".join(parts) if parts else None


class BatchSettleResponse(BaseMemorySchema):
    """批量结算扫描结果响应。"""

    as_of: datetime
    scanned_count: int
    settled_count: int
    insufficient_data_count: int
    skipped_not_due: int
    deep_reflection_candidate_ids: list[uuid.UUID] = Field(default_factory=list)
    reflected_memory_ids: list[uuid.UUID] = Field(default_factory=list)
    reflection_errors: dict[str, str] = Field(default_factory=dict)
    distilled_playbook_rule_ids: list[str] = Field(default_factory=list)
    items: list[AgentMemoryResponse] = Field(default_factory=list)


class PlaybookRuleResponse(BaseMemorySchema):
    """Playbook 全局准则单条响应。"""

    id: uuid.UUID
    rule_id: str
    version: int
    rule_text: str
    applicable_scope: str
    applicable_regime: Literal["ALL", "BULLISH", "NEUTRAL", "BEARISH"] = "ALL"
    invalidation_conditions: list[str] = Field(default_factory=list)
    source_memory_ids: list[str] = Field(default_factory=list)
    operation: PlaybookOperation
    replaces_rule_ids: list[str] = Field(default_factory=list)
    helpful_count: int = 0
    contradicted_count: int = 0
    status: PlaybookStatus
    effective_at: datetime | None = None
    retired_at: datetime | None = None
    approved_by: str | None = None
    rationale: str | None = None
    created_at: datetime
    updated_at: datetime

    @field_validator("effective_at", "retired_at", "created_at", "updated_at")
    @classmethod
    def normalize_dt(cls, v: datetime | None) -> datetime | None:
        return ensure_utc(v)


class PlaybookDistillRequest(BaseMemorySchema):
    """Playbook 增量蒸馏请求。"""

    memory_ids: list[uuid.UUID] | None = None
    auto_approve: bool = True
    as_of: AwareDatetime | None = None
    model_name: str | None = Field(default=None, max_length=64)


class PlaybookDistillResponse(BaseMemorySchema):
    """Playbook 增量蒸馏结果响应。"""

    triggered: bool
    skipped_reason: str | None = None
    consumed_memory_ids: list[uuid.UUID] = Field(default_factory=list)
    draft_rules: list[PlaybookRuleResponse] = Field(default_factory=list)
    activated_rules: list[PlaybookRuleResponse] = Field(default_factory=list)
    retired_rule_ids: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class PlaybookApproveRequest(BaseMemorySchema):
    """审批启用 DRAFT 准则请求。"""

    as_of: AwareDatetime | None = None


class PlaybookFeedbackRequest(BaseMemorySchema):
    """记录 Playbook 准则实战反馈请求。"""

    helpful: bool


class PlaybookCreateRequest(BaseMemorySchema):
    """人工直接新建 Playbook 准则请求。"""

    rule_text: str
    applicable_scope: str = Field(default="ALL", max_length=128)
    applicable_regime: Literal["ALL", "BULLISH", "NEUTRAL", "BEARISH"] = "ALL"
    invalidation_conditions: list[str] = Field(default_factory=list)
    rationale: str | None = None
    as_of: AwareDatetime | None = None


class PlaybookUpdateRequest(BaseMemorySchema):
    """人工修改 Playbook 准则请求。"""

    rule_text: str | None = None
    applicable_scope: str | None = Field(default=None, max_length=128)
    applicable_regime: Literal["ALL", "BULLISH", "NEUTRAL", "BEARISH"] | None = None
    invalidation_conditions: list[str] | None = None
    rationale: str | None = None
    as_of: AwareDatetime | None = None


class PlaybookRollbackResponse(BaseMemorySchema):
    """人工撤回并恢复旧版准则响应。"""

    rolled_back_rule: PlaybookRuleResponse
    restored_rules: list[PlaybookRuleResponse] = Field(default_factory=list)
