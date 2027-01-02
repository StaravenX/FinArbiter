"""投资组合账户与交易分录持久化服务。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import delete, select, update
from sqlalchemy.orm import Session

from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.records.ledger import LedgerReplayError, ensure_utc, replay_ledger
from fin_arbiter.records.models import (
    DecisionArchive,
    LedgerEntry,
    PortfolioAccount,
    ResearchArchive,
)
from fin_arbiter.records.schema import (
    CreateAccountRequest,
    LedgerEntryCreateRequest,
    LedgerEntryKind,
    PositionSnapshot,
    RecordEntriesRequest,
    SnapshotResponse,
    UpdateAccountRequest,
)
from fin_arbiter.research.data.market_data import normalize_stock_code


class AccountNotFoundError(Exception):
    """账户不存在。"""


class InvalidLedgerOperationError(Exception):
    """账本财务逻辑校验不通过。"""


def create_account(session: Session, request: CreateAccountRequest) -> PortfolioAccount:
    """创建投资组合账户。"""
    account = PortfolioAccount(
        id=uuid.uuid4(),
        name=request.name.strip(),
        mode=str(request.mode),
        version=0,
        fee_config=request.fee_config.model_dump(mode="json") if request.fee_config is not None else None,
        created_at=datetime.now(UTC),
    )
    session.add(account)
    session.flush()
    return account


def update_account(
    session: Session,
    account_id: uuid.UUID,
    request: UpdateAccountRequest,
) -> PortfolioAccount:
    """更新投资组合账户名称或自定义交易费率配置。"""
    account = get_account(session, account_id)
    if request.name is not None:
        account.name = request.name.strip()
    if request.fee_config is not None:
        account.fee_config = request.fee_config.model_dump(mode="json")
    session.flush()
    return account


def get_account(session: Session, account_id: uuid.UUID) -> PortfolioAccount:
    """按 ID 获取单个账户。"""
    account = session.execute(
        select(PortfolioAccount).where(PortfolioAccount.id == account_id)
    ).scalar_one_or_none()
    if account is None:
        raise AccountNotFoundError("账户不存在")
    return account


def list_accounts(session: Session) -> list[PortfolioAccount]:
    """获取全部账户列表。"""
    return list(
        session.execute(select(PortfolioAccount).order_by(PortfolioAccount.created_at.asc()))
        .scalars()
        .all()
    )


def delete_account(session: Session, account_id: uuid.UUID) -> None:
    """删除投资组合账户及其全部账本分录，解绑关联的历史档案与回测记录。"""
    account = get_account(session, account_id)
    session.execute(
        update(DecisionArchive)
        .where(DecisionArchive.account_id == account.id)
        .values(account_id=None)
    )
    session.execute(
        update(BacktestRun)
        .where(BacktestRun.source_account_id == account.id)
        .values(source_account_id=None)
    )
    # 先删除冲正分录，避免触碰 reverses_entry_id 的 RESTRICT 外键约束
    session.execute(
        delete(LedgerEntry).where(
            LedgerEntry.account_id == account.id,
            LedgerEntry.reverses_entry_id.is_not(None),
        )
    )
    session.execute(delete(LedgerEntry).where(LedgerEntry.account_id == account.id))
    session.delete(account)
    session.flush()


def _validate_decision_link(
    session: Session,
    account: PortfolioAccount,
    req_entry: LedgerEntryCreateRequest,
    occurred_at: datetime,
) -> None:
    """校验成交分录与关联评估结果档案的标的一致性、账户归属与时间因果顺序。"""
    if req_entry.decision_id is None:
        return
    if req_entry.kind not in (LedgerEntryKind.BUY, LedgerEntryKind.SELL):
        raise InvalidLedgerOperationError(f"{req_entry.kind} 分录的 decision_id 须为空")

    row = session.execute(
        select(DecisionArchive, ResearchArchive.completed_at)
        .join(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .where(DecisionArchive.id == req_entry.decision_id)
    ).first()
    if row is None:
        raise InvalidLedgerOperationError(f"关联评估结果不存在: {req_entry.decision_id}")
    decision, completed_at = row

    if normalize_stock_code(decision.stock_code) != normalize_stock_code(req_entry.stock_code or ""):
        raise InvalidLedgerOperationError("关联评估结果标的代码与成交分录不一致")
    if decision.account_id is not None and decision.account_id != account.id:
        raise InvalidLedgerOperationError("关联评估结果归属于其他账户")

    completed_utc = ensure_utc(completed_at)
    if completed_utc is not None and completed_utc > occurred_at:
        raise InvalidLedgerOperationError("评估结果完成时间须早于或等于成交时间")


def record_entries(
    session: Session,
    account_id: uuid.UUID,
    request: RecordEntriesRequest,
) -> tuple[int, int, list[LedgerEntry]]:
    """原子写入一笔或多笔账本分录，经全历史回放校验后落库并推进版本号。"""
    account = get_account(session, account_id)
    existing_entries = list(
        session.execute(
            select(LedgerEntry)
            .where(LedgerEntry.account_id == account_id)
            .order_by(LedgerEntry.sequence.asc())
        )
        .scalars()
        .all()
    )
    existing_by_id = {e.id: e for e in existing_entries}

    version_before = account.version
    current_seq = version_before
    candidate_entries: list[LedgerEntry] = []

    for req_entry in request.entries:
        current_seq += 1
        occurred_at = ensure_utc(req_entry.occurred_at)
        if (
            req_entry.kind == LedgerEntryKind.REVERSAL
            and occurred_at is None
            and req_entry.reverses_entry_id in existing_by_id
        ):
            occurred_at = ensure_utc(existing_by_id[req_entry.reverses_entry_id].occurred_at)
        if occurred_at is None:
            occurred_at = datetime.now(UTC)

        _validate_decision_link(session, account, req_entry, occurred_at)

        candidate_entries.append(
            LedgerEntry(
                id=uuid.uuid4(),
                account_id=account.id,
                sequence=current_seq,
                kind=str(req_entry.kind),
                amount=req_entry.amount,
                price=req_entry.price,
                fees=req_entry.fees,
                quantity=req_entry.quantity,
                stock_code=req_entry.stock_code,
                decision_id=req_entry.decision_id,
                reverses_entry_id=req_entry.reverses_entry_id,
                note=req_entry.note,
                occurred_at=occurred_at,
            )
        )

    try:
        replay_ledger([*existing_entries, *candidate_entries])
    except LedgerReplayError as exc:
        raise InvalidLedgerOperationError(f"财务时序校验失败: {exc}") from exc

    account.version = current_seq
    session.add_all(candidate_entries)
    session.flush()
    return version_before, current_seq, candidate_entries


def get_snapshot(
    session: Session,
    account_id: uuid.UUID,
    as_of: datetime | None = None,
) -> SnapshotResponse:
    """获取账户在指定时间切片下的持仓与资金快照。"""
    account = get_account(session, account_id)
    entries = list(
        session.execute(
            select(LedgerEntry)
            .where(LedgerEntry.account_id == account_id, LedgerEntry.sequence <= account.version)
            .order_by(LedgerEntry.sequence.asc())
        )
        .scalars()
        .all()
    )
    replay_res = replay_ledger(entries, as_of=as_of)

    positions = [
        PositionSnapshot(
            stock_code=pos.stock_code,
            quantity=pos.quantity,
            remaining_total_cost=pos.remaining_total_cost,
            average_cost=pos.average_cost,
        )
        for pos in sorted(replay_res.positions.values(), key=lambda p: p.stock_code)
    ]
    return SnapshotResponse(
        account_id=account.id,
        account_version=account.version,
        cash=replay_res.cash,
        positions=positions,
        total_realized_pnl=replay_res.total_realized_pnl,
        as_of=ensure_utc(as_of),
    )


def get_entries(session: Session, account_id: uuid.UUID) -> list[LedgerEntry]:
    """获取账户按 sequence 升序排列的完整分录流水。"""
    get_account(session, account_id)
    return list(
        session.execute(
            select(LedgerEntry)
            .where(LedgerEntry.account_id == account_id)
            .order_by(LedgerEntry.sequence.asc())
        )
        .scalars()
        .all()
    )
