"""投研与评估结果档案 HTTP 路由接口模块。"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.api.routes.portfolio import _map_portfolio_errors, get_portfolio_db
from fin_arbiter.records.archives import (
    get_archive_stats,
    get_decision,
    get_decision_trades,
    get_research,
    list_decisions,
    list_researches,
)
from fin_arbiter.records.schema import (
    ArchiveStatsResponse,
    DecisionArchiveDetail,
    DecisionArchiveSummary,
    LinkedTradeDetail,
    ResearchArchiveDetail,
    ResearchArchiveSummary,
)
from fin_arbiter.research.data.market_data import normalize_stock_code

router = APIRouter(prefix="/archives", tags=["投研档案"])


def _validate_time_and_code(
    stock_code: str | None,
    completed_from: datetime | None,
    completed_to: datetime | None,
) -> str | None:
    if completed_from is not None and completed_to is not None and completed_from > completed_to:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="时间范围无效：起始时间须早于或等于结束时间",
        )
    if not stock_code:
        return None
    try:
        return normalize_stock_code(stock_code)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.get("/stats", response_model=ApiResponse[ArchiveStatsResponse])
def get_archive_stats_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
    stock_code: Annotated[str | None, Query(description="标的代码过滤")] = None,
    rating: Annotated[str | None, Query(description="评级动作过滤")] = None,
    completed_from: Annotated[datetime | None, Query(description="完成时间下限")] = None,
    completed_to: Annotated[datetime | None, Query(description="完成时间上限")] = None,
) -> ApiResponse[ArchiveStatsResponse]:
    """统计当前筛选条件下的全量投研与决策档案汇总指标。"""
    norm_code = _validate_time_and_code(stock_code, completed_from, completed_to)
    norm_rating = rating.strip().upper() if rating else None
    with _map_portfolio_errors():
        stats = get_archive_stats(
            session=session,
            stock_code=norm_code,
            rating=norm_rating,
            completed_from=completed_from,
            completed_to=completed_to,
        )
    return ApiResponse(data=stats)


@router.get("/research", response_model=ApiResponse[list[ResearchArchiveSummary]])
def list_researches_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
    limit: Annotated[int, Query(ge=1, le=100, description="分页条数限制 (1-100)")] = 20,
    offset: Annotated[int, Query(ge=0, description="分页偏移量 (>=0)")] = 0,
    stock_code: Annotated[str | None, Query(description="标的代码过滤")] = None,
    completed_from: Annotated[datetime | None, Query(description="完成时间下限")] = None,
    completed_to: Annotated[datetime | None, Query(description="完成时间上限")] = None,
) -> ApiResponse[list[ResearchArchiveSummary]]:
    """查询研究档案列表，支持标的与时间范围过滤。"""
    norm_code = _validate_time_and_code(stock_code, completed_from, completed_to)
    with _map_portfolio_errors():
        items = list_researches(
            session=session,
            limit=limit,
            offset=offset,
            stock_code=norm_code,
            completed_from=completed_from,
            completed_to=completed_to,
        )
    return ApiResponse(data=items)


@router.get("/research/{research_id}", response_model=ApiResponse[ResearchArchiveDetail])
def get_research_endpoint(
    research_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[ResearchArchiveDetail]:
    """查询单条研究档案详情。"""
    with _map_portfolio_errors():
        detail = get_research(session=session, research_id=research_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="档案不存在")
    return ApiResponse(data=detail)


@router.get("/decisions", response_model=ApiResponse[list[DecisionArchiveSummary]])
def list_decisions_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
    limit: Annotated[int, Query(ge=1, le=100, description="分页条数限制 (1-100)")] = 20,
    offset: Annotated[int, Query(ge=0, description="分页偏移量 (>=0)")] = 0,
    stock_code: Annotated[str | None, Query(description="标的代码过滤")] = None,
    rating: Annotated[str | None, Query(description="评级动作过滤")] = None,
    completed_from: Annotated[datetime | None, Query(description="完成时间下限")] = None,
    completed_to: Annotated[datetime | None, Query(description="完成时间上限")] = None,
) -> ApiResponse[list[DecisionArchiveSummary]]:
    """查询评估结果档案列表，支持标的、评级与时间范围过滤。"""
    norm_code = _validate_time_and_code(stock_code, completed_from, completed_to)
    norm_rating = rating.strip().upper() if rating else None
    with _map_portfolio_errors():
        items = list_decisions(
            session=session,
            limit=limit,
            offset=offset,
            stock_code=norm_code,
            rating=norm_rating,
            completed_from=completed_from,
            completed_to=completed_to,
        )
    return ApiResponse(data=items)


@router.get("/decisions/{decision_id}", response_model=ApiResponse[DecisionArchiveDetail])
def get_decision_endpoint(
    decision_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[DecisionArchiveDetail]:
    """查询单条评估结果档案详情。"""
    with _map_portfolio_errors():
        detail = get_decision(session=session, decision_id=decision_id)
    if detail is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="档案不存在")
    return ApiResponse(data=detail)


@router.get("/decisions/{decision_id}/trades", response_model=ApiResponse[list[LinkedTradeDetail]])
def get_decision_trades_endpoint(
    decision_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[list[LinkedTradeDetail]]:
    """查询评估结果关联的成交记录及冲正状态。"""
    with _map_portfolio_errors():
        trades = get_decision_trades(session=session, decision_id=decision_id)
    if trades is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="档案不存在")
    return ApiResponse(data=trades)
