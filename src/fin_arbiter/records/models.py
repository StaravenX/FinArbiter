"""持仓账户与交易流水持久化 ORM 模型定义。"""

from __future__ import annotations

import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Numeric,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from fin_arbiter.core.database import Base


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
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    entries: Mapped[list[LedgerEntry]] = relationship(
        "LedgerEntry",
        back_populates="account",
        cascade="all, delete-orphan",
        order_by="LedgerEntry.sequence",
    )


class LedgerEntry(Base):
    """账本财务事实分录实体。"""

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
