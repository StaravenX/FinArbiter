"""回测运行持久化服务与源数据冻结加载。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from fin_arbiter.backtest.data import (
    IndexedDataBundle,
    resolve_signal_time,
    serialize_canonical,
)
from fin_arbiter.backtest.engine import run_backtest
from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.backtest.schema import (
    BacktestMode,
    BacktestResultPayload,
    CreateBacktestRunRequest,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import (
    DecisionArchive,
    LedgerEntry,
    PortfolioAccount,
    ResearchArchive,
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
) -> BacktestResultPayload:
    data = IndexedDataBundle(request.data_bundle)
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


def create_backtest_run(
    session: Session,
    request: CreateBacktestRunRequest,
) -> BacktestRun:
    """加载源账本/档案、执行回测并持久化冻结快照与评估结果。"""
    frozen_request = serialize_canonical(request.model_dump())
    sources = serialize_canonical(_load_sources(session, request))
    result = _evaluate(request, sources)

    run = BacktestRun(
        id=uuid.uuid4(),
        mode=request.mode.value,
        source_account_id=(
            uuid.UUID(sources["account_id"]) if sources.get("account_id") else None
        ),
        source_account_version=sources.get("account_version"),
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
    limit: int = 20,
    offset: int = 0,
) -> list[BacktestRun]:
    """分页查询回测评估记录列表，支持按模式过滤。"""
    stmt = select(BacktestRun)
    if mode is not None:
        stmt = stmt.where(BacktestRun.mode == mode.value)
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
