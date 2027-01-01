"""观察结算与反思记忆单表持久化 ORM 模型定义。"""

from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    JSON,
    CheckConstraint,
    Date,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from fin_arbiter.core.database import Base

_JSONVariant = JSON().with_variant(JSONB, "postgresql")
_VectorVariant = JSON().with_variant(Vector(), "postgresql")


class AgentMemory(Base):
    """集观察计划、结算评估与反思经验于一体的单表实体。"""

    __tablename__ = "agent_memories"
    __table_args__ = (
        CheckConstraint(
            "status IN ('PENDING', 'INSUFFICIENT_DATA', 'SETTLED')",
            name="ck_agent_memories_status",
        ),
        CheckConstraint(
            "reflection_type IS NULL OR reflection_type IN ('FACT_ONLY', 'ANALYZED')",
            name="ck_agent_memories_reflection_type",
        ),
        Index("ix_agent_memories_status_available", "status", "available_at"),
        Index("ix_agent_memories_lookup", "stock_code", "industry", "strategy"),
        Index("ix_agent_memories_embedding_model", "embedding_model"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    decision_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("decision_archives.id", ondelete="CASCADE"),
        nullable=True,
        index=True,
    )
    observation_days: Mapped[int] = mapped_column(Integer, nullable=False)
    industry: Mapped[str] = mapped_column(String(64), nullable=False, default="UNKNOWN")
    strategy: Mapped[str] = mapped_column(String(64), nullable=False, default="UNKNOWN")
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    due_date: Mapped[date] = mapped_column(Date, nullable=False)
    due_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="PENDING")

    backtest_run_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("backtest_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    replay_run_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("backtest_runs.id", ondelete="SET NULL"),
        nullable=True,
    )
    settled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    available_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    advice_result: Mapped[dict[str, Any] | None] = mapped_column(_JSONVariant, nullable=True)
    actual_result: Mapped[dict[str, Any] | None] = mapped_column(_JSONVariant, nullable=True)
    data_gaps: Mapped[list[str]] = mapped_column(_JSONVariant, nullable=False, default=list)

    reflection_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    stock_code: Mapped[str] = mapped_column(String(16), nullable=False)
    rating: Mapped[str] = mapped_column(String(32), nullable=False)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    structured_analysis: Mapped[dict[str, Any] | None] = mapped_column(_JSONVariant, nullable=True)
    evidence_limitations: Mapped[list[str]] = mapped_column(_JSONVariant, nullable=False, default=list)
    evidence_snapshot: Mapped[dict[str, Any] | None] = mapped_column(_JSONVariant, nullable=True)
    model_name: Mapped[str | None] = mapped_column(String(64), nullable=True)
    embedding: Mapped[list[float] | None] = mapped_column(_VectorVariant, nullable=True)
    embedding_model: Mapped[str | None] = mapped_column(String(64), nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)


class AgentPlaybookRule(Base):
    """版本化全局反思准则（Semantic Playbook）实体。"""

    __tablename__ = "agent_playbooks"
    __table_args__ = (
        UniqueConstraint("rule_id", "version", name="uq_agent_playbooks_rule_version"),
        CheckConstraint(
            "operation IN ('ADD', 'MERGE', 'REVISE', 'RETIRE')",
            name="ck_agent_playbooks_operation",
        ),
        CheckConstraint(
            "status IN ('DRAFT', 'ACTIVE', 'RETIRED')",
            name="ck_agent_playbooks_status",
        ),
        CheckConstraint(
            "applicable_regime IN ('ALL', 'BULLISH', 'NEUTRAL', 'BEARISH')",
            name="ck_agent_playbooks_applicable_regime",
        ),
        Index("ix_agent_playbooks_status_effective", "status", "effective_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4)
    rule_id: Mapped[str] = mapped_column(String(64), nullable=False)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    rule_text: Mapped[str] = mapped_column(Text, nullable=False)
    applicable_scope: Mapped[str] = mapped_column(String(128), nullable=False, default="ALL")
    applicable_regime: Mapped[str] = mapped_column(String(16), nullable=False, default="ALL")
    invalidation_conditions: Mapped[list[str]] = mapped_column(_JSONVariant, nullable=False, default=list)
    source_memory_ids: Mapped[list[str]] = mapped_column(_JSONVariant, nullable=False, default=list)
    operation: Mapped[str] = mapped_column(String(16), nullable=False, default="ADD")
    replaces_rule_ids: Mapped[list[str]] = mapped_column(_JSONVariant, nullable=False, default=list)
    helpful_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    contradicted_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="DRAFT")
    effective_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    retired_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    approved_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    rationale: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
