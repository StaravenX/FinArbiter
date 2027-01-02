"""持仓账户、交易流水与投研档案持久化 ORM 模型定义。"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from fin_arbiter.core.database import Base

_JSONVariant = JSON().with_variant(JSONB, "postgresql")


class PortfolioAccount(Base):
    """投资组合账户实体。"""

    __tablename__ = "portfolio_accounts"
    __table_args__ = (
        CheckConstraint(
            "mode IN ('REAL', 'SIMULATION', 'BACKTEST')",
            name="ck_portfolio_accounts_mode",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    version: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    fee_config: Mapped[dict[str, Any] | None] = mapped_column(_JSONVariant, nullable=True, default=None)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    entries: Mapped[list[LedgerEntry]] = relationship(
        "LedgerEntry",
        back_populates="account",
        cascade="all, delete-orphan",
        order_by="LedgerEntry.sequence",
    )


class LedgerEntry(Base):
    """账本单条财务事实分录实体。"""

    __tablename__ = "ledger_entries"
    __table_args__ = (
        UniqueConstraint("account_id", "sequence", name="uq_ledger_entries_account_sequence"),
        Index(
            "ix_ledger_entries_account_reverses",
            "account_id",
            "reverses_entry_id",
            unique=True,
            postgresql_where=text("reverses_entry_id IS NOT NULL"),
            sqlite_where=text("reverses_entry_id IS NOT NULL"),
        ),
        Index("ix_ledger_entries_account_occurred_at", "account_id", "occurred_at"),
        CheckConstraint(
            "kind IN ('DEPOSIT', 'WITHDRAW', 'OPENING_POSITION', 'BUY', 'SELL', 'REVERSAL')",
            name="ck_ledger_entries_kind",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    account_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("portfolio_accounts.id", ondelete="CASCADE"),
        nullable=False,
    )
    sequence: Mapped[int] = mapped_column(BigInteger, nullable=False)
    kind: Mapped[str] = mapped_column(String(32), nullable=False)
    amount: Mapped[Decimal | None] = mapped_column(Numeric(28, 8), nullable=True)
    price: Mapped[Decimal | None] = mapped_column(Numeric(28, 8), nullable=True)
    fees: Mapped[Decimal] = mapped_column(Numeric(28, 8), nullable=False, default=Decimal(0))
    quantity: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    stock_code: Mapped[str | None] = mapped_column(String(16), nullable=True)
    decision_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("decision_archives.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    reverses_entry_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("ledger_entries.id", ondelete="RESTRICT"),
        nullable=True,
    )
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
    occurred_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    account: Mapped[PortfolioAccount] = relationship(
        "PortfolioAccount",
        back_populates="entries",
    )
    reverses_entry: Mapped[LedgerEntry | None] = relationship(
        "LedgerEntry",
        remote_side=[id],
    )


class ResearchArchive(Base):
    """研究档案实体。"""

    __tablename__ = "research_archives"
    __table_args__ = (
        Index("ix_research_archives_completed_id", "completed_at", "id"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    query: Mapped[str] = mapped_column(Text, nullable=False)
    stock_codes: Mapped[list[str]] = mapped_column(_JSONVariant, nullable=False, default=list)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    request_payload: Mapped[dict[str, Any]] = mapped_column(_JSONVariant, nullable=False)
    response_payload: Mapped[dict[str, Any]] = mapped_column(_JSONVariant, nullable=False)
    model_info: Mapped[dict[str, Any]] = mapped_column(_JSONVariant, nullable=False, default=dict)

    decisions: Mapped[list[DecisionArchive]] = relationship(
        "DecisionArchive",
        back_populates="research",
        cascade="all, delete-orphan",
        order_by="DecisionArchive.ordinal",
    )


class DecisionArchive(Base):
    """评估结果档案实体。"""

    __tablename__ = "decision_archives"
    __table_args__ = (
        UniqueConstraint("research_id", "ordinal", name="uq_decision_archives_research_ordinal"),
        Index("ix_decision_archives_research_id", "research_id"),
        Index("ix_decision_archives_stock_code", "stock_code"),
        Index("ix_decision_archives_rating", "rating"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    research_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("research_archives.id", ondelete="CASCADE"),
        nullable=False,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    stock_code: Mapped[str] = mapped_column(String(16), nullable=False)
    rating: Mapped[str] = mapped_column(String(32), nullable=False)
    dates: Mapped[dict[str, Any]] = mapped_column(_JSONVariant, nullable=False)
    report_payload: Mapped[dict[str, Any]] = mapped_column(_JSONVariant, nullable=False)
    account_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("portfolio_accounts.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    account_version: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    context_source: Mapped[str | None] = mapped_column(String(32), nullable=True)

    research: Mapped[ResearchArchive] = relationship(
        "ResearchArchive",
        back_populates="decisions",
    )
