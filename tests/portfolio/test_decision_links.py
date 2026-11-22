"""评估结果与成交分录关联测试（基于内存 SQLite）。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from fin_arbiter.records.accounts import (
    InvalidLedgerOperationError,
    create_account,
    record_entries,
)
from fin_arbiter.records.archives import get_decision_trades
from fin_arbiter.records.models import DecisionArchive, LedgerEntry, ResearchArchive
from fin_arbiter.records.schema import (
    AccountMode,
    CreateAccountRequest,
    LedgerEntryCreateRequest,
    LedgerEntryKind,
    RecordEntriesRequest,
)


def _seed_decision(
    session: Session,
    *,
    stock_code: str = "600519",
    account_id: uuid.UUID | None = None,
    completed_at: datetime | None = None,
) -> uuid.UUID:
    research_id = uuid.uuid4()
    decision_id = uuid.uuid4()
    c_at = completed_at or datetime(2026, 10, 20, 10, 0, tzinfo=UTC)

    research = ResearchArchive(
        id=research_id,
        query="研究茅台",
        stock_codes=[stock_code],
        started_at=c_at - timedelta(minutes=2),
        completed_at=c_at,
        request_payload={"query": "研究茅台"},
        response_payload={"answer": "建议买入"},
        model_info={"quick_model": "q", "deep_model": "d"},
    )
    research.decisions.append(
        DecisionArchive(
            id=decision_id,
            research_id=research_id,
            ordinal=0,
            stock_code=stock_code,
            rating="BUY",
            dates={"trade_date": "2026-10-20"},
            report_payload={"decision": {"rating": "BUY"}},
            account_id=account_id,
            account_version=1 if account_id else None,
            context_source="ACCOUNT" if account_id else "HYPOTHETICAL",
        )
    )
    session.add(research)
    session.flush()
    return decision_id


def test_decision_link_validation_and_trades_query(db_session: Session):
    """验证关联 decision_id 记账校验规则、冲正状态查询及删除档案 SET NULL 行为。"""
    acc_main = create_account(
        db_session, CreateAccountRequest(name="主账户", mode=AccountMode.REAL)
    )
    acc_other = create_account(
        db_session, CreateAccountRequest(name="副账户", mode=AccountMode.SIMULATION)
    )

    t0 = datetime(2026, 10, 20, 9, 0, tzinfo=UTC)
    record_entries(
        db_session,
        acc_main.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.DEPOSIT, amount=Decimal(500000), occurred_at=t0
                )
            ]
        ),
    )

    dec_main = _seed_decision(
        db_session,
        stock_code="600519",
        account_id=acc_main.id,
        completed_at=datetime(2026, 10, 20, 10, 0, tzinfo=UTC),
    )

    with pytest.raises(InvalidLedgerOperationError, match="decision_id 须为空"):
        record_entries(
            db_session,
            acc_main.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.DEPOSIT,
                        amount=Decimal(1000),
                        decision_id=dec_main,
                        occurred_at=datetime(2026, 10, 20, 11, 0, tzinfo=UTC),
                    )
                ]
            ),
        )

    with pytest.raises(InvalidLedgerOperationError, match="不存在"):
        record_entries(
            db_session,
            acc_main.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.BUY,
                        stock_code="600519",
                        quantity=100,
                        price=Decimal(1500),
                        decision_id=uuid.uuid4(),
                        occurred_at=datetime(2026, 10, 20, 11, 0, tzinfo=UTC),
                    )
                ]
            ),
        )

    with pytest.raises(InvalidLedgerOperationError, match="标的代码"):
        record_entries(
            db_session,
            acc_main.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.BUY,
                        stock_code="000001",
                        quantity=100,
                        price=Decimal(10),
                        decision_id=dec_main,
                        occurred_at=datetime(2026, 10, 20, 11, 0, tzinfo=UTC),
                    )
                ]
            ),
        )

    record_entries(
        db_session,
        acc_other.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.DEPOSIT, amount=Decimal(500000), occurred_at=t0
                )
            ]
        ),
    )
    with pytest.raises(InvalidLedgerOperationError, match="其他账户"):
        record_entries(
            db_session,
            acc_other.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.BUY,
                        stock_code="600519",
                        quantity=100,
                        price=Decimal(1500),
                        decision_id=dec_main,
                        occurred_at=datetime(2026, 10, 20, 11, 0, tzinfo=UTC),
                    )
                ]
            ),
        )

    with pytest.raises(InvalidLedgerOperationError, match="早于或等于"):
        record_entries(
            db_session,
            acc_main.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.BUY,
                        stock_code="600519",
                        quantity=100,
                        price=Decimal(1500),
                        decision_id=dec_main,
                        occurred_at=datetime(2026, 10, 20, 9, 59, tzinfo=UTC),
                    )
                ]
            ),
        )

    _, _, buy_entries = record_entries(
        db_session,
        acc_main.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.BUY,
                    stock_code="600519",
                    quantity=100,
                    price=Decimal(1500),
                    decision_id=dec_main,
                    occurred_at=datetime(2026, 10, 20, 10, 30, tzinfo=UTC),
                )
            ]
        ),
    )
    _, _, rev_entries = record_entries(
        db_session,
        acc_main.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.REVERSAL,
                    reverses_entry_id=buy_entries[0].id,
                    note="误操作冲正",
                )
            ]
        ),
    )

    trades = get_decision_trades(db_session, dec_main)
    assert trades is not None
    assert len(trades) == 1
    assert trades[0].id == buy_entries[0].id
    assert trades[0].is_reversed is True
    assert trades[0].reversal_entry_id == rev_entries[0].id

    dec_row = db_session.execute(
        select(DecisionArchive).where(DecisionArchive.id == dec_main)
    ).scalar_one()
    res_row = db_session.execute(
        select(ResearchArchive).where(ResearchArchive.id == dec_row.research_id)
    ).scalar_one()
    db_session.delete(res_row)
    db_session.flush()
    db_session.expire_all()

    kept_entry = db_session.execute(
        select(LedgerEntry).where(LedgerEntry.id == buy_entries[0].id)
    ).scalar_one()
    assert kept_entry.decision_id is None
    assert get_decision_trades(db_session, dec_main) is None
