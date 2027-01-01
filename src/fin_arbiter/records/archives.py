"""投研与评估结果档案业务逻辑与数据库持久化服务。"""

from __future__ import annotations

import asyncio
import logging
import uuid
from datetime import datetime
from decimal import Decimal
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from fin_arbiter.agent.schema import ArchiveReceipt, ArchiveReceiptStatus, DispatchResponse
from fin_arbiter.core.config import settings
from fin_arbiter.core.database import get_session_factory
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive, LedgerEntry, ResearchArchive
from fin_arbiter.records.schema import (
    ArchiveStatsResponse,
    DecisionArchiveDetail,
    DecisionArchiveSummary,
    LinkedTradeDetail,
    ResearchArchiveDetail,
    ResearchArchiveSummary,
)
from fin_arbiter.research.data.market_data import normalize_stock_code

logger = logging.getLogger(__name__)


def _research_stock_codes(response: DispatchResponse) -> list[str]:
    """提取本次研究产物涉及的规范化标的代码。"""
    artifacts = response.artifacts
    raw_codes = [
        *(item.get("stock_code") for item in artifacts.resolved_stocks if isinstance(item, dict)),
        *(item.stock_code for item in artifacts.screening_candidates),
        *(item.stock_code for item in artifacts.analyst_bundles),
        *(item.stock_code for item in artifacts.arbitration_reports),
    ]
    codes: set[str] = set()
    for code in raw_codes:
        if not isinstance(code, str):
            continue
        try:
            codes.add(normalize_stock_code(code))
        except ValueError:
            continue
    return sorted(codes)


def extract_decision_dates(bundle: Any) -> dict[str, str | None]:
    """从分析师事实底稿中提取数据源真实日期；未披露的日期保留为 None。"""
    if bundle is None:
        return {
            "trade_date": None,
            "sentiment_date": None,
            "news_date": None,
            "report_period": None,
        }
    tech = getattr(bundle, "technical_fact", None)
    sent = getattr(bundle, "sentiment_fact", None)
    news = getattr(bundle, "news_fact", None)
    fund = getattr(bundle, "fundamental_fact", None)
    return {
        "trade_date": getattr(tech, "trade_date", None) or None,
        "sentiment_date": getattr(sent, "trade_date", None) or None,
        "news_date": getattr(news, "as_of_date", None) or None,
        "report_period": getattr(fund, "report_period", None) or None,
    }


def extract_model_info() -> dict[str, Any]:
    """提取当前运行时使用的轻量模型配置。"""
    return {
        "quick_model": settings.quick_model,
        "deep_model": settings.deep_model,
    }


def _to_decision_summary(
    d: DecisionArchive,
    completed_at: datetime | None,
) -> DecisionArchiveSummary:
    return DecisionArchiveSummary(
        id=d.id,
        research_id=d.research_id,
        ordinal=d.ordinal,
        stock_code=d.stock_code,
        rating=d.rating,
        dates=d.dates,
        completed_at=completed_at,
        account_id=d.account_id,
        account_version=d.account_version,
        context_source=d.context_source,
    )


def save_research_archive(
    session: Session,
    query: str,
    request_payload: dict[str, Any],
    response: DispatchResponse,
    started_at: datetime,
    completed_at: datetime,
    model_info: dict[str, Any] | None = None,
) -> DispatchResponse:
    """原子保存研究档案及其关联评估结果档案，并返回附带凭据的响应副本。"""
    research_id = uuid.uuid4()
    decision_ids = [uuid.uuid4() for _ in response.artifacts.arbitration_reports]

    saved_receipt = ArchiveReceipt(
        status=ArchiveReceiptStatus.SAVED,
        research_id=research_id,
        decision_ids=decision_ids,
    )
    persisted_response = response.model_copy(update={"archive": saved_receipt})
    response_payload = persisted_response.model_dump(mode="json")

    resolved_model_info = dict(model_info) if model_info is not None else extract_model_info()
    if response.token_usage is not None and "token_usage" not in resolved_model_info:
        resolved_model_info["token_usage"] = response.token_usage.model_dump(mode="json")

    research = ResearchArchive(
        id=research_id,
        query=query,
        stock_codes=_research_stock_codes(response),
        started_at=ensure_utc(started_at) or started_at,
        completed_at=ensure_utc(completed_at) or completed_at,
        request_payload=request_payload,
        response_payload=response_payload,
        model_info=resolved_model_info,
    )

    for i, (dec_id, report) in enumerate(zip(decision_ids, response.artifacts.arbitration_reports)):
        rating = (
            report.decision.rating.value
            if hasattr(report.decision.rating, "value")
            else str(report.decision.rating)
        )
        ctx = report.holding_context
        context_source = ctx.source or "HYPOTHETICAL"
        account_id: uuid.UUID | None = None
        account_version: int | None = None
        if context_source == "ACCOUNT":
            if ctx.account_id:
                try:
                    account_id = uuid.UUID(str(ctx.account_id))
                except ValueError:
                    account_id = None
            account_version = ctx.account_version

        research.decisions.append(
            DecisionArchive(
                id=dec_id,
                research_id=research_id,
                ordinal=i,
                stock_code=report.stock_code,
                rating=rating,
                dates=extract_decision_dates(report.bundle),
                report_payload=report.model_dump(mode="json"),
                account_id=account_id,
                account_version=account_version,
                context_source=context_source,
            )
        )

    session.add(research)
    session.flush()
    return persisted_response


async def archive_dispatch_result(
    response: DispatchResponse,
    *,
    request_payload: dict[str, Any],
    started_at: datetime,
    completed_at: datetime,
    model_info: dict[str, Any] | None = None,
) -> DispatchResponse:
    """在独立短事务中持久化调度结果；落库异常时返回 FAILED 凭据。"""

    def _sync_save() -> DispatchResponse:
        factory = get_session_factory()
        with factory() as session, session.begin():
            return save_research_archive(
                session=session,
                query=str(request_payload.get("query") or response.query),
                request_payload=request_payload,
                response=response,
                started_at=started_at,
                completed_at=completed_at,
                model_info=model_info,
            )

    try:
        return await asyncio.to_thread(_sync_save)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("投研档案持久化失败")
        return response.model_copy(
            update={
                "archive": ArchiveReceipt(
                    status=ArchiveReceiptStatus.FAILED,
                    error="归档持久化失败",
                )
            }
        )


def list_researches(
    session: Session,
    limit: int = 20,
    offset: int = 0,
    stock_code: str | None = None,
    completed_from: datetime | None = None,
    completed_to: datetime | None = None,
) -> list[ResearchArchiveSummary]:
    """查询研究档案列表，支持标的代码与完成时间区间过滤。"""
    stmt = select(ResearchArchive).options(
        selectinload(ResearchArchive.decisions),
    )
    if completed_from is not None:
        stmt = stmt.where(ResearchArchive.completed_at >= ensure_utc(completed_from))
    if completed_to is not None:
        stmt = stmt.where(ResearchArchive.completed_at <= ensure_utc(completed_to))

    is_pg = session.bind is not None and session.bind.dialect.name == "postgresql"
    if stock_code and is_pg:
        stmt = stmt.where(ResearchArchive.stock_codes.contains([stock_code]))

    stmt = stmt.order_by(ResearchArchive.completed_at.desc(), ResearchArchive.id.desc())
    if stock_code and not is_pg:
        rows = [
            r
            for r in session.execute(stmt).scalars().all()
            if stock_code in (r.stock_codes or [])
        ][offset : offset + limit]
    else:
        rows = list(session.execute(stmt.limit(limit).offset(offset)).scalars().all())

    return [
        ResearchArchiveSummary(
            id=r.id,
            query=r.query,
            started_at=r.started_at,
            completed_at=r.completed_at,
            decision_ids=[d.id for d in r.decisions],
            stock_codes=list(r.stock_codes or []),
        )
        for r in rows
    ]


def get_research(
    session: Session,
    research_id: uuid.UUID,
) -> ResearchArchiveDetail | None:
    """查询单条研究档案详情。"""
    r = session.execute(
        select(ResearchArchive)
        .options(selectinload(ResearchArchive.decisions))
        .where(ResearchArchive.id == research_id)
    ).scalar_one_or_none()
    if r is None:
        return None

    return ResearchArchiveDetail(
        id=r.id,
        query=r.query,
        started_at=r.started_at,
        completed_at=r.completed_at,
        request_payload=r.request_payload,
        response_payload=r.response_payload,
        model_info=r.model_info or {},
        decisions=[_to_decision_summary(d, r.completed_at) for d in r.decisions],
    )


def list_decisions(
    session: Session,
    limit: int = 20,
    offset: int = 0,
    stock_code: str | None = None,
    rating: str | None = None,
    completed_from: datetime | None = None,
    completed_to: datetime | None = None,
) -> list[DecisionArchiveSummary]:
    """查询评估结果档案列表，支持标的、评级与完成时间区间过滤。"""
    stmt = select(DecisionArchive, ResearchArchive.completed_at).join(
        ResearchArchive, DecisionArchive.research_id == ResearchArchive.id
    )
    if stock_code:
        stmt = stmt.where(DecisionArchive.stock_code == stock_code)
    if rating:
        stmt = stmt.where(DecisionArchive.rating == rating)
    if completed_from is not None:
        stmt = stmt.where(ResearchArchive.completed_at >= ensure_utc(completed_from))
    if completed_to is not None:
        stmt = stmt.where(ResearchArchive.completed_at <= ensure_utc(completed_to))

    stmt = (
        stmt.order_by(
            ResearchArchive.completed_at.desc(),
            DecisionArchive.research_id.desc(),
            DecisionArchive.ordinal.desc(),
            DecisionArchive.id.desc(),
        )
        .limit(limit)
        .offset(offset)
    )
    return [_to_decision_summary(d, completed_at) for d, completed_at in session.execute(stmt).all()]


def get_decision(
    session: Session,
    decision_id: uuid.UUID,
) -> DecisionArchiveDetail | None:
    """查询单条评估结果档案详情。"""
    row = session.execute(
        select(DecisionArchive, ResearchArchive.completed_at)
        .join(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .where(DecisionArchive.id == decision_id)
    ).first()
    if row is None:
        return None
    d, completed_at = row
    return DecisionArchiveDetail(
        id=d.id,
        research_id=d.research_id,
        ordinal=d.ordinal,
        stock_code=d.stock_code,
        rating=d.rating,
        dates=d.dates,
        completed_at=completed_at,
        account_id=d.account_id,
        account_version=d.account_version,
        context_source=d.context_source,
        report_payload=d.report_payload,
    )


def get_decision_trades(
    session: Session,
    decision_id: uuid.UUID,
) -> list[LinkedTradeDetail] | None:
    """查询评估结果关联的成交分录及其冲正状态；评估结果不存在返回 None。"""
    if (
        session.execute(
            select(DecisionArchive.id).where(DecisionArchive.id == decision_id)
        ).scalar_one_or_none()
        is None
    ):
        return None

    entries = list(
        session.execute(
            select(LedgerEntry)
            .where(LedgerEntry.decision_id == decision_id)
            .order_by(LedgerEntry.sequence.asc())
        )
        .scalars()
        .all()
    )
    if not entries:
        return []

    entry_ids = [e.id for e in entries]
    reversals_map: dict[uuid.UUID, uuid.UUID] = {
        target_id: rev_id
        for target_id, rev_id in session.execute(
            select(LedgerEntry.reverses_entry_id, LedgerEntry.id).where(
                LedgerEntry.kind == "REVERSAL",
                LedgerEntry.reverses_entry_id.in_(entry_ids),
            )
        ).all()
        if target_id is not None
    }

    return [
        LinkedTradeDetail(
            id=e.id,
            account_id=e.account_id,
            sequence=e.sequence,
            kind=str(e.kind),
            stock_code=e.stock_code or "",
            quantity=e.quantity or 0,
            price=e.price or Decimal(0),
            fees=e.fees,
            occurred_at=e.occurred_at,
            decision_id=decision_id,
            is_reversed=e.id in reversals_map,
            reversal_entry_id=reversals_map.get(e.id),
        )
        for e in entries
    ]


def get_archive_stats(
    session: Session,
    *,
    stock_code: str | None = None,
    rating: str | None = None,
    completed_from: datetime | None = None,
    completed_to: datetime | None = None,
) -> ArchiveStatsResponse:
    """按筛选条件统计全量决策档案与研究档案汇总指标。"""
    dec_stmt = (
        select(DecisionArchive.rating, func.count(DecisionArchive.id))
        .join(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .group_by(DecisionArchive.rating)
    )
    if stock_code:
        dec_stmt = dec_stmt.where(DecisionArchive.stock_code == stock_code)
    if rating:
        dec_stmt = dec_stmt.where(DecisionArchive.rating == rating)
    if completed_from is not None:
        dec_stmt = dec_stmt.where(ResearchArchive.completed_at >= ensure_utc(completed_from))
    if completed_to is not None:
        dec_stmt = dec_stmt.where(ResearchArchive.completed_at <= ensure_utc(completed_to))

    dec_total = dec_bullish = dec_watch = dec_high_risk = 0
    for r_label, cnt in session.execute(dec_stmt).all():
        n = int(cnt)
        dec_total += n
        if r_label in ("STRONG_BUY", "BUY"):
            dec_bullish += n
        elif r_label in ("WATCH", "HOLD"):
            dec_watch += n
        elif r_label in ("HIGH_RISK_AVOID", "REDUCE"):
            dec_high_risk += n

    res_stmt = select(
        ResearchArchive.id,
        ResearchArchive.stock_codes,
        ResearchArchive.completed_at,
    )
    if completed_from is not None:
        res_stmt = res_stmt.where(ResearchArchive.completed_at >= ensure_utc(completed_from))
    if completed_to is not None:
        res_stmt = res_stmt.where(ResearchArchive.completed_at <= ensure_utc(completed_to))
    is_pg = session.bind is not None and session.bind.dialect.name == "postgresql"
    if stock_code and is_pg:
        res_stmt = res_stmt.where(ResearchArchive.stock_codes.contains([stock_code]))

    res_rows = session.execute(res_stmt).all()
    if stock_code and not is_pg:
        res_rows = [r for r in res_rows if stock_code in (r[1] or [])]

    res_ids = [r[0] for r in res_rows]
    unique_stocks: set[str] = set()
    latest_at: datetime | None = None
    for _, codes, comp_at in res_rows:
        for code in codes or []:
            if code:
                unique_stocks.add(str(code))
        norm_comp = ensure_utc(comp_at)
        if norm_comp is not None and (latest_at is None or norm_comp > latest_at):
            latest_at = norm_comp

    linked_decisions = 0
    if res_ids:
        linked_decisions = int(
            session.execute(
                select(func.count(DecisionArchive.id)).where(
                    DecisionArchive.research_id.in_(res_ids)
                )
            ).scalar()
            or 0
        )

    return ArchiveStatsResponse(
        decision_total=dec_total,
        decision_bullish=dec_bullish,
        decision_watch=dec_watch,
        decision_high_risk=dec_high_risk,
        research_total=len(res_rows),
        research_unique_stocks=len(unique_stocks),
        research_linked_decisions=linked_decisions,
        research_latest_at=latest_at,
    )
