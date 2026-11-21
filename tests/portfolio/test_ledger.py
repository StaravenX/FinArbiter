"""纯内存财务时序回放引擎单元测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest

from fin_arbiter.records.ledger import (
    AccountingEntry,
    LedgerReplayError,
    quantize_8,
    replay_ledger,
)


def _entry(
    kind: str,
    sequence: int,
    occurred_at: datetime,
    amount: Decimal | None = None,
    price: Decimal | None = None,
    fees: Decimal = Decimal(0),
    quantity: int | None = None,
    stock_code: str | None = None,
    reverses_entry_id: uuid.UUID | None = None,
    entry_id: uuid.UUID | None = None,
) -> AccountingEntry:
    return AccountingEntry(
        id=entry_id or uuid.uuid4(),
        sequence=sequence,
        kind=kind,
        amount=amount,
        price=price,
        fees=fees,
        quantity=quantity,
        stock_code=stock_code,
        reverses_entry_id=reverses_entry_id,
        occurred_at=occurred_at,
    )


def test_deposit_and_withdraw():
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    entries = [
        _entry(kind="DEPOSIT", sequence=1, occurred_at=t0, amount=Decimal("10000.00")),
        _entry(
            kind="WITHDRAW",
            sequence=2,
            occurred_at=t0 + timedelta(hours=1),
            amount=Decimal("3000.00"),
        ),
    ]
    res = replay_ledger(entries)
    assert res.cash == Decimal("7000.00000000")
    assert res.total_realized_pnl == Decimal(0)
    assert res.positions == {}


def test_withdraw_insufficient_cash():
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    entries = [
        _entry(kind="DEPOSIT", sequence=1, occurred_at=t0, amount=Decimal("1000.00")),
        _entry(
            kind="WITHDRAW",
            sequence=2,
            occurred_at=t0 + timedelta(hours=1),
            amount=Decimal("1000.01"),
        ),
    ]
    with pytest.raises(LedgerReplayError, match="现金不足"):
        replay_ledger(entries)


def test_opening_position_and_first_activity_rule():
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    res = replay_ledger(
        [
            _entry(
                kind="OPENING_POSITION",
                sequence=1,
                occurred_at=t0,
                stock_code="000001",
                quantity=1000,
                price=Decimal("15.25"),
            )
        ]
    )
    assert res.cash == Decimal(0)
    assert res.positions["000001"].quantity == 1000
    assert res.positions["000001"].average_cost == Decimal("15.25000000")

    bad_entries = [
        _entry(kind="DEPOSIT", sequence=1, occurred_at=t0, amount=Decimal(20000)),
        _entry(
            kind="BUY",
            sequence=2,
            occurred_at=t0 + timedelta(hours=1),
            stock_code="000001",
            quantity=100,
            price=Decimal(10),
        ),
        _entry(
            kind="OPENING_POSITION",
            sequence=3,
            occurred_at=t0 + timedelta(hours=2),
            stock_code="000001",
            quantity=500,
            price=Decimal(10),
        ),
    ]
    with pytest.raises(LedgerReplayError, match="期初持仓必须是标的 000001 的首笔财务记录"):
        replay_ledger(bad_entries)


def test_weighted_average_cost_partial_and_full_sell():
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    entries = [
        _entry(kind="DEPOSIT", sequence=1, occurred_at=t0, amount=Decimal(50000)),
        _entry(
            kind="BUY",
            sequence=2,
            occurred_at=t0 + timedelta(hours=1),
            stock_code="600519",
            quantity=100,
            price=Decimal(100),
            fees=Decimal(10),
        ),
        _entry(
            kind="BUY",
            sequence=3,
            occurred_at=t0 + timedelta(hours=2),
            stock_code="600519",
            quantity=100,
            price=Decimal(120),
            fees=Decimal(10),
        ),
        _entry(
            kind="SELL",
            sequence=4,
            occurred_at=t0 + timedelta(hours=3),
            stock_code="600519",
            quantity=50,
            price=Decimal(130),
            fees=Decimal(15),
        ),
    ]
    res = replay_ledger(entries)
    pos = res.positions["600519"]
    # 总买入成本 = 10010 + 12010 = 22020; 卖出 50 股 (1/4) 结转成本 = 5505; 净收益 = 6500 - 15 - 5505 = 980
    assert pos.quantity == 150
    assert pos.remaining_total_cost == Decimal("16515.00000000")
    assert pos.average_cost == Decimal("110.10000000")
    assert res.total_realized_pnl == Decimal("980.00000000")

    entries.append(
        _entry(
            kind="SELL",
            sequence=5,
            occurred_at=t0 + timedelta(hours=4),
            stock_code="600519",
            quantity=150,
            price=Decimal(130),
            fees=Decimal(20),
        )
    )
    cleared = replay_ledger(entries)
    assert "600519" not in cleared.positions
    assert cleared.total_realized_pnl == Decimal("3945.00000000")


def test_oversell_and_buy_insufficient_cash():
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    with pytest.raises(LedgerReplayError, match="持仓不足"):
        replay_ledger(
            [
                _entry(
                    kind="SELL",
                    sequence=1,
                    occurred_at=t0,
                    stock_code="000001",
                    quantity=100,
                    price=Decimal(10),
                )
            ]
        )

    with pytest.raises(LedgerReplayError, match="现金不足"):
        replay_ledger(
            [
                _entry(kind="DEPOSIT", sequence=1, occurred_at=t0, amount=Decimal(999)),
                _entry(
                    kind="BUY",
                    sequence=2,
                    occurred_at=t0 + timedelta(minutes=1),
                    stock_code="000001",
                    quantity=100,
                    price=Decimal(10),
                ),
            ]
        )


def test_reversal_and_as_of_slicing():
    t0 = datetime(2026, 1, 1, 10, 0, tzinfo=UTC)
    t1 = t0 + timedelta(days=1)
    buy_id = uuid.uuid4()
    entries = [
        _entry(kind="DEPOSIT", sequence=1, occurred_at=t0, amount=Decimal(20000)),
        _entry(
            entry_id=buy_id,
            kind="BUY",
            sequence=2,
            occurred_at=t0 + timedelta(hours=1),
            stock_code="000001",
            quantity=100,
            price=Decimal(50),
        ),
        _entry(
            kind="BUY",
            sequence=3,
            occurred_at=t1,
            stock_code="000001",
            quantity=200,
            price=Decimal(60),
        ),
        _entry(
            kind="REVERSAL",
            sequence=4,
            occurred_at=t0 + timedelta(hours=1),
            reverses_entry_id=buy_id,
        ),
    ]

    full = replay_ledger(entries)
    assert full.cash == Decimal("8000.00000000")
    assert full.positions["000001"].quantity == 200

    at_t0 = replay_ledger(entries, as_of=t0 + timedelta(hours=2))
    assert at_t0.cash == Decimal("20000.00000000")
    assert at_t0.positions == {}

    with pytest.raises(LedgerReplayError, match="已冲正"):
        replay_ledger(
            [
                *entries,
                _entry(
                    kind="REVERSAL",
                    sequence=5,
                    occurred_at=t0 + timedelta(hours=1),
                    reverses_entry_id=buy_id,
                ),
            ]
        )

    with pytest.raises(LedgerReplayError, match="有限数值"):
        quantize_8(Decimal("NaN"))
    with pytest.raises(LedgerReplayError, match="有限数值"):
        quantize_8(Decimal("Infinity"))
