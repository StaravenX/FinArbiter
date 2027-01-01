"""持仓账户持久化、时序回放与数据库连接规范单元测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from sqlalchemy.orm import Session

from fin_arbiter.core.database import (
    DatabaseUnconfiguredError,
    get_db_session,
    normalize_database_url,
)
from fin_arbiter.records.accounts import (
    AccountNotFoundError,
    InvalidLedgerOperationError,
    create_account,
    get_account,
    get_entries,
    get_snapshot,
    list_accounts,
    record_entries,
)
from fin_arbiter.records.schema import (
    AccountMode,
    CreateAccountRequest,
    LedgerEntryCreateRequest,
    LedgerEntryKind,
    RecordEntriesRequest,
)


def test_normalize_database_url():
    assert normalize_database_url("postgresql://u:p@localhost:5432/db").startswith(
        "postgresql+psycopg://"
    )
    assert normalize_database_url("postgres://u:p@localhost:5432/db").startswith(
        "postgresql+psycopg://"
    )
    assert normalize_database_url("sqlite:///data/finarbiter.db") == "sqlite:///data/finarbiter.db"
    with pytest.raises(ValueError, match="PostgreSQL"):
        normalize_database_url("mysql://u:p@localhost:3306/db")


def test_get_db_session_requires_config(monkeypatch):
    monkeypatch.setattr("fin_arbiter.core.config.settings.database_url", None)
    gen = get_db_session()
    with pytest.raises(DatabaseUnconfiguredError):
        next(gen)


def test_account_crud_and_not_found(db_session: Session):
    acc1 = create_account(
        db_session,
        CreateAccountRequest(name="实盘主账户", mode=AccountMode.REAL),
    )
    create_account(
        db_session,
        CreateAccountRequest(name="模拟账户", mode=AccountMode.SIMULATION),
    )

    assert len(list_accounts(db_session)) == 2
    assert get_account(db_session, acc1.id).name == "实盘主账户"
    with pytest.raises(AccountNotFoundError):
        get_account(db_session, uuid.uuid4())


def test_record_entries_and_backdate_rollback(db_session: Session):
    acc = create_account(
        db_session,
        CreateAccountRequest(name="测试账户", mode=AccountMode.SIMULATION),
    )
    t0 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=1)

    v_before, v_after, entries = record_entries(
        db_session,
        acc.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.DEPOSIT,
                    amount="10000",
                    occurred_at=t0,
                ),
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.BUY,
                    stock_code="600519",
                    quantity=100,
                    price="50",
                    fees="5",
                    occurred_at=t1,
                ),
            ]
        ),
    )
    assert (v_before, v_after) == (0, 2)
    assert len(entries) == 2

    # 省略 occurred_at 时默认当前时间并基于最新版本顺延
    v_b2, v_a2, auto_entries = record_entries(
        db_session,
        acc.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.DEPOSIT,
                    amount=500,
                )
            ]
        ),
    )
    assert (v_b2, v_a2) == (2, 3)
    assert auto_entries[0].amount == Decimal("500.00000000")

    # 在 t0+1h 补录提现 6000 会使 t1 的买入 (需要 5005，剩余只有 4000) 时序透支，应整批拒绝
    with pytest.raises(InvalidLedgerOperationError, match="财务时序校验失败"):
        record_entries(
            db_session,
            acc.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.WITHDRAW,
                        amount="6000",
                        occurred_at=t0 + timedelta(hours=1),
                    )
                ]
            ),
        )
    assert acc.version == 3


def test_reversal_inherits_occurred_at_and_updates_snapshot(db_session: Session):
    acc = create_account(
        db_session,
        CreateAccountRequest(name="冲正测试账户", mode=AccountMode.REAL),
    )
    t0 = datetime(2026, 3, 1, 9, 30, tzinfo=UTC)
    t1 = t0 + timedelta(hours=2)

    _, _, initial = record_entries(
        db_session,
        acc.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.DEPOSIT,
                    amount="10000",
                    occurred_at=t0,
                ),
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.BUY,
                    stock_code="000001",
                    quantity=100,
                    price="20",
                    occurred_at=t1,
                ),
            ]
        ),
    )
    buy_entry_id = initial[1].id

    _, version_after, rev_entries = record_entries(
        db_session,
        acc.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.REVERSAL,
                    reverses_entry_id=buy_entry_id,
                    note="误操作冲正",
                )
            ]
        ),
    )
    assert version_after == 3
    assert len(get_entries(db_session, acc.id)) == 3
    assert rev_entries[0].occurred_at.replace(tzinfo=UTC) == t1

    snap = get_snapshot(db_session, acc.id)
    assert snap.cash == Decimal("10000.00000000")
    assert snap.positions == []

    # 未知冲正目标拒绝
    with pytest.raises(InvalidLedgerOperationError, match="冲正目标不存在"):
        record_entries(
            db_session,
            acc.id,
            RecordEntriesRequest(
                entries=[
                    LedgerEntryCreateRequest(
                        kind=LedgerEntryKind.REVERSAL,
                        reverses_entry_id=uuid.uuid4(),
                    )
                ]
            ),
        )


def test_delete_account_with_reversals_and_missing_id(db_session):
    from fin_arbiter.records.accounts import AccountNotFoundError, delete_account, list_accounts

    acc = create_account(
        db_session,
        CreateAccountRequest(name="待删除账户", mode=AccountMode.SIMULATION),
    )
    _, _, entries = record_entries(
        db_session,
        acc.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(kind=LedgerEntryKind.DEPOSIT, amount=Decimal(10000)),
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.BUY,
                    stock_code="600519",
                    price=Decimal(10),
                    quantity=100,
                ),
            ]
        ),
    )
    record_entries(
        db_session,
        acc.id,
        RecordEntriesRequest(
            entries=[
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.REVERSAL,
                    reverses_entry_id=entries[1].id,
                )
            ]
        ),
    )

    delete_account(db_session, acc.id)
    assert all(item.id != acc.id for item in list_accounts(db_session))
    with pytest.raises(AccountNotFoundError):
        delete_account(db_session, acc.id)
