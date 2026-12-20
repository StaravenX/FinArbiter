"""回测运行持久化服务与源数据冻结加载。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, time
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from fin_arbiter.backtest.data import (
    SHANGHAI,
    IndexedDataBundle,
    build_auto_data_bundle,
    resolve_signal_time,
    serialize_canonical,
)
from fin_arbiter.backtest.engine import run_backtest
from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.backtest.schema import (
    BacktestDataBundle,
    BacktestMode,
    BacktestResultPayload,
    CreateBacktestRunRequest,
    OrderSide,
    OrderStatus,
)
from fin_arbiter.records.accounts import create_account, record_entries
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import (
    DecisionArchive,
    LedgerEntry,
    PortfolioAccount,
    ResearchArchive,
)
from fin_arbiter.records.schema import (
    AccountMode,
    CreateAccountRequest,
    LedgerEntryCreateRequest,
    LedgerEntryKind,
    RecordEntriesRequest,
)


class BacktestRunNotFoundError(Exception):
    """回测记录、关联账户或评估档案不存在。"""


def _load_sources(session: Session, request: CreateBacktestRunRequest) -> dict[str, Any]:
    if request.mode == BacktestMode.LEDGER_REPLAY:
        account = session.execute(
            select(PortfolioAccount).where(PortfolioAccount.id == request.account_id)
        ).scalar_one_or_none()
        if account is None:
            raise BacktestRunNotFoundError("账户不存在")

        entries = (
            session.execute(
                select(LedgerEntry)
                .where(LedgerEntry.account_id == account.id)
                .order_by(LedgerEntry.sequence)
            )
            .scalars()
            .all()
        )
        return {
            "account_id": account.id,
            "account_version": account.version,
            "entries": [
                {
                    "id": e.id,
                    "sequence": e.sequence,
                    "kind": e.kind,
                    "amount": e.amount,
                    "price": e.price,
                    "fees": e.fees,
                    "quantity": e.quantity,
                    "stock_code": e.stock_code,
                    "reverses_entry_id": e.reverses_entry_id,
                    "occurred_at": ensure_utc(e.occurred_at),
                }
                for e in entries
            ],
        }

    rows = session.execute(
        select(DecisionArchive, ResearchArchive.completed_at)
        .join(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .where(DecisionArchive.id.in_(request.decision_ids))
        .order_by(ResearchArchive.completed_at, DecisionArchive.id)
    ).all()
    if len(rows) != len(request.decision_ids):
        raise BacktestRunNotFoundError("部分或全部评估结果档案不存在")

    return {
        "decisions": [
            {
                "decision": {
                    "id": d.id,
                    "stock_code": d.stock_code,
                    "rating": d.rating,
                    "dates": d.dates,
                    "report_payload": d.report_payload,
                },
                "research": {"completed_at": ensure_utc(completed_at)},
            }
            for d, completed_at in rows
        ]
    }


def _evaluate(
    request: CreateBacktestRunRequest,
    sources: dict[str, Any],
    data_bundle: BacktestDataBundle,
) -> BacktestResultPayload:
    data = IndexedDataBundle(data_bundle)
    if request.mode == BacktestMode.LEDGER_REPLAY:
        return run_backtest(
            indexed_data=data,
            mode=request.mode,
            raw_entries=sources["entries"],
            source_account_id=sources.get("account_id"),
            source_account_version=sources.get("account_version"),
            start_date=request.start_date,
            end_date=request.end_date,
        )

    decisions = [
        dict(
            item["decision"],
            signal_available_at=resolve_signal_time(item["decision"], item["research"]),
        )
        for item in sources["decisions"]
    ]
    return run_backtest(
        indexed_data=data,
        mode=request.mode,
        initial_cash=request.initial_cash,
        initial_positions=[p.model_dump() for p in request.initial_positions],
        decisions=decisions,
        start_date=request.start_date,
        end_date=request.end_date,
    )


def _persist_backtest_account(
    session: Session,
    account_name: str,
    request: CreateBacktestRunRequest,
    data_bundle: BacktestDataBundle,
    result: BacktestResultPayload,
) -> tuple[uuid.UUID, int]:
    """将模拟成交结果落为一个独立的 BACKTEST 账本，便于在持仓账本页统一可视化。"""
    account = create_account(
        session,
        CreateAccountRequest(name=account_name, mode=AccountMode.BACKTEST),
    )
    first_day = min(d.trade_date for d in data_bundle.calendar)
    open_ts = datetime.combine(first_day, time.min, SHANGHAI).astimezone(UTC)

    entries: list[LedgerEntryCreateRequest] = []
    if request.initial_cash and request.initial_cash > 0:
        entries.append(
            LedgerEntryCreateRequest(
                kind=LedgerEntryKind.DEPOSIT,
                amount=request.initial_cash,
                occurred_at=open_ts,
                note="回测初始资金",
            )
        )
    for pos in request.initial_positions:
        entries.append(
            LedgerEntryCreateRequest(
                kind=LedgerEntryKind.OPENING_POSITION,
                stock_code=pos.stock_code,
                quantity=pos.quantity,
                price=pos.cost_price,
                occurred_at=open_ts,
                note="回测期初持仓",
            )
        )
    filled_orders = sorted(
        (o for o in result.orders if o.status == OrderStatus.FILLED and o.executed_quantity > 0 and o.executed_price is not None),
        key=lambda o: (o.executed_at or o.signal_time, str(o.order_id)),
    )
    for order in filled_orders:
        entries.append(
            LedgerEntryCreateRequest(
                kind=LedgerEntryKind.BUY if order.side == OrderSide.BUY else LedgerEntryKind.SELL,
                stock_code=order.stock_code,
                quantity=order.executed_quantity,
                price=order.executed_price,
                fees=order.executed_fees,
                decision_id=order.decision_id,
                occurred_at=order.executed_at or order.signal_time,
                note=f"模拟撮合 ({order.trigger_type or order.side.value})",
            )
        )

    latest_version = account.version
    for idx in range(0, len(entries), 100):
        batch = entries[idx : idx + 100]
        _, latest_version, _ = record_entries(session, account.id, RecordEntriesRequest(entries=batch))
    return account.id, latest_version


def create_backtest_run(
    session: Session,
    request: CreateBacktestRunRequest,
) -> BacktestRun:
    """加载源账本/档案、按需自动补齐行情数据包、执行回测并持久化。"""
    sources = serialize_canonical(_load_sources(session, request))
    resolved_bundle = request.data_bundle or build_auto_data_bundle(
        request.mode,
        sources,
        start_date=request.start_date,
        end_date=request.end_date,
        initial_positions=[p.model_dump() for p in request.initial_positions],
    )
    frozen_request = serialize_canonical(request.model_dump())
    frozen_request["data_bundle"] = serialize_canonical(resolved_bundle.model_dump())

    result = _evaluate(request, sources, resolved_bundle)
    source_account_id = uuid.UUID(sources["account_id"]) if sources.get("account_id") else None
    source_account_version = sources.get("account_version")

    if request.mode == BacktestMode.DECISION_SIMULATION and request.save_as_account_name:
        acc_id, acc_ver = _persist_backtest_account(
            session,
            request.save_as_account_name,
            request,
            resolved_bundle,
            result,
        )
        source_account_id = acc_id
        source_account_version = acc_ver
        result = result.model_copy(
            update={"source_account_id": acc_id, "source_account_version": acc_ver}
        )

    run = BacktestRun(
        id=uuid.uuid4(),
        mode=request.mode.value,
        source_account_id=source_account_id,
        source_account_version=source_account_version,
        frozen_input={"request": frozen_request, "sources": sources},
        result_payload=serialize_canonical(result.model_dump()),
        created_at=datetime.now(UTC),
    )
    session.add(run)
    session.flush()
    return run


def list_backtest_runs(
    session: Session,
    mode: BacktestMode | None = None,
    account_id: uuid.UUID | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[BacktestRun]:
    """分页查询回测评估记录列表，支持按模式与关联账户过滤。"""
    stmt = select(BacktestRun)
    if mode is not None:
        stmt = stmt.where(BacktestRun.mode == mode.value)
    if account_id is not None:
        stmt = stmt.where(BacktestRun.source_account_id == account_id)
    return list(
        session.execute(
            stmt.order_by(BacktestRun.created_at.desc(), BacktestRun.id).limit(limit).offset(offset)
        ).scalars()
    )


def get_backtest_run(session: Session, run_id: uuid.UUID) -> BacktestRun:
    """按 ID 查询单条回测运行记录。"""
    run = session.execute(select(BacktestRun).where(BacktestRun.id == run_id)).scalar_one_or_none()
    if run is None:
        raise BacktestRunNotFoundError("回测运行记录不存在")
    return run
