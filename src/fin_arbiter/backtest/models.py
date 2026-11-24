"""回测与成交回放持久化 ORM 模型定义。"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import (
    JSON,
    BigInteger,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Uuid,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from fin_arbiter.core.database import Base
from fin_arbiter.records.models import PortfolioAccount

_JSONVariant = JSON().with_variant(JSONB, "postgresql")


class BacktestRun(Base):
    """回测与账本回放评估运行记录实体。"""

    __tablename__ = "backtest_runs"
    __table_args__ = (
        CheckConstraint(
            "mode IN ('LEDGER_REPLAY', 'DECISION_SIMULATION')",
            name="ck_backtest_runs_mode",
        ),
        Index("ix_backtest_runs_mode_created", "mode", "created_at"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    mode: Mapped[str] = mapped_column(String(32), nullable=False)
    source_account_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("portfolio_accounts.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    source_account_version: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    frozen_input: Mapped[dict[str, Any]] = mapped_column(_JSONVariant, nullable=False)
    result_payload: Mapped[dict[str, Any]] = mapped_column(_JSONVariant, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    source_account: Mapped[PortfolioAccount | None] = relationship("PortfolioAccount")
