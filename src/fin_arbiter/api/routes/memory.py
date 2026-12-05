"""观察结算与反思记忆 HTTP 路由接口模块。"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.api.routes.portfolio import _map_portfolio_errors, get_portfolio_db
from fin_arbiter.memory.batch import settle_due_memories
from fin_arbiter.memory.schema import (
    AgentMemoryResponse,
    BatchSettleRequest,
    BatchSettleResponse,
    MemoryCreateRequest,
    MemorySearchQuery,
    MemorySearchResponse,
    MemoryStatus,
    ReflectionGenerateRequest,
    SettlementCreateRequest,
)
from fin_arbiter.memory.service import (
    InvalidMemoryOperationError,
    MemoryNotFoundError,
    create_memory_observation,
    generate_memory_reflection,
    get_memory,
    list_memories,
    search_memories,
    settle_memory,
)
from fin_arbiter.research.data.market_data import normalize_stock_code

router = APIRouter(prefix="/memories", tags=["反思记忆"])


@contextmanager
def _map_memory_errors() -> Generator[None]:
    """统一映射记忆域异常与数据库异常为标准 HTTP 状态码。"""
    try:
        with _map_portfolio_errors():
            yield
    except MemoryNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except (InvalidMemoryOperationError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.post("", response_model=ApiResponse[AgentMemoryResponse])
def create_memory_endpoint(
    request: MemoryCreateRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AgentMemoryResponse]:
    """为评估档案创建观察计划记录。"""
    with _map_memory_errors(), session.begin():
        data = create_memory_observation(session, request)
    return ApiResponse(data=data)


@router.get("", response_model=ApiResponse[list[AgentMemoryResponse]])
def list_memories_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
    decision_id: Annotated[uuid.UUID | None, Query(description="关联评估结果 ID 过滤")] = None,
    status_filter: Annotated[
        MemoryStatus | None, Query(alias="status", description="状态过滤")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="分页条数限制")] = 20,
    offset: Annotated[int, Query(ge=0, description="分页偏移量")] = 0,
) -> ApiResponse[list[AgentMemoryResponse]]:
    """分页查询观察与反思记忆列表。"""
    with _map_memory_errors():
        data = list_memories(
            session, decision_id=decision_id, status=status_filter, limit=limit, offset=offset
        )
    return ApiResponse(data=data)


@router.get("/search", response_model=ApiResponse[MemorySearchResponse])
def search_memories_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
    stock_code: Annotated[str | None, Query(description="标的代码过滤")] = None,
    industry: Annotated[str | None, Query(description="行业过滤")] = None,
    strategy: Annotated[str | None, Query(description="策略过滤")] = None,
    as_of: Annotated[datetime | None, Query(description="点时检索截止时刻")] = None,
    limit: Annotated[int, Query(ge=1, le=20, description="返回条数")] = 5,
    offset: Annotated[int, Query(ge=0, description="分页偏移")] = 0,
) -> ApiResponse[MemorySearchResponse]:
    """按 Point-in-Time 可用时刻检索历史结算与反思经验。"""
    norm_code = None
    if stock_code:
        try:
            norm_code = normalize_stock_code(stock_code)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    query = MemorySearchQuery(
        stock_code=norm_code,
        industry=industry,
        strategy=strategy,
        as_of=as_of,
        limit=limit,
        offset=offset,
    )
    with _map_memory_errors():
        data = search_memories(session, query)
    return ApiResponse(data=data)


@router.post("/settle-due", response_model=ApiResponse[BatchSettleResponse])
def settle_due_memories_endpoint(
    request: BatchSettleRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[BatchSettleResponse]:
    """扫描到期或满足提前结算条件的观察记忆并执行批量结算。"""
    if request.stock_code:
        try:
            norm_code = normalize_stock_code(request.stock_code)
            request = request.model_copy(update={"stock_code": norm_code})
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc

    with _map_memory_errors(), session.begin():
        data = settle_due_memories(session, request)
    return ApiResponse(data=data)


@router.get("/{memory_id}", response_model=ApiResponse[AgentMemoryResponse])
def get_memory_endpoint(
    memory_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AgentMemoryResponse]:
    """查询单条记忆详情。"""
    with _map_memory_errors():
        data = get_memory(session, memory_id)
    return ApiResponse(data=data)


@router.post("/{memory_id}/settle", response_model=ApiResponse[AgentMemoryResponse])
def settle_memory_endpoint(
    memory_id: uuid.UUID,
    request: SettlementCreateRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AgentMemoryResponse]:
    """对观察记忆执行建议侧与实际成交侧结算。"""
    with _map_memory_errors(), session.begin():
        data = settle_memory(session, memory_id, request)
    return ApiResponse(data=data)


@router.post("/{memory_id}/reflect", response_model=ApiResponse[AgentMemoryResponse])
def reflect_memory_endpoint(
    memory_id: uuid.UUID,
    request: ReflectionGenerateRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AgentMemoryResponse]:
    """对已结算记忆生成结构化可追溯模型复盘。"""
    with _map_memory_errors(), session.begin():
        data = generate_memory_reflection(session, memory_id, request)
    return ApiResponse(data=data)
