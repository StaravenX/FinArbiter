"""回测与成交回放 HTTP 路由接口模块。"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.api.routes.portfolio import _map_portfolio_errors, get_portfolio_db
from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.backtest.schema import (
    BacktestMode,
    BacktestResultPayload,
    BacktestRunResponse,
    BacktestRunSummaryResponse,
    CreateBacktestRunRequest,
)
from fin_arbiter.backtest.service import (
    BacktestRunNotFoundError,
    create_backtest_run,
    get_backtest_run,
    list_backtest_runs,
)

router = APIRouter(prefix="/backtests", tags=["回测与回放评估"])


@contextmanager
def _map_backtest_errors() -> Generator[None]:
    """统一映射回测领域异常与数据库异常为标准 HTTP 状态码。"""
    try:
        with _map_portfolio_errors():
            yield
    except BacktestRunNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


def _to_run_response(run: BacktestRun) -> BacktestRunResponse:
    return BacktestRunResponse(
        id=run.id,
        mode=BacktestMode(run.mode),
        source_account_id=run.source_account_id,
        source_account_version=run.source_account_version,
        created_at=run.created_at,
        result=BacktestResultPayload.model_validate(run.result_payload),
    )


@router.post("/runs", response_model=ApiResponse[BacktestRunResponse])
def create_backtest_run_endpoint(
    request: CreateBacktestRunRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[BacktestRunResponse]:
    """创建并执行决策模拟或账本回放任务。"""
    with _map_backtest_errors(), session.begin():
        run = create_backtest_run(session=session, request=request)
        data = _to_run_response(run)
    return ApiResponse(data=data)


@router.get("/runs", response_model=ApiResponse[list[BacktestRunSummaryResponse]])
def list_backtest_runs_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
    mode: Annotated[BacktestMode | None, Query(description="回测模式过滤")] = None,
    account_id: Annotated[uuid.UUID | None, Query(description="关联账本账户 ID 过滤")] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="分页条数限制 (1-100)")] = 20,
    offset: Annotated[int, Query(ge=0, description="分页偏移量 (>=0)")] = 0,
) -> ApiResponse[list[BacktestRunSummaryResponse]]:
    """分页查询回测运行记录列表。"""
    with _map_backtest_errors():
        runs = list_backtest_runs(
            session=session,
            mode=mode,
            account_id=account_id,
            limit=limit,
            offset=offset,
        )

    summaries = []
    for r in runs:
        perf = r.result_payload.get("performance", {})
        summaries.append(
            BacktestRunSummaryResponse(
                id=r.id,
                mode=BacktestMode(r.mode),
                source_account_id=r.source_account_id,
                created_at=r.created_at,
                is_complete=perf.get("is_complete", False),
                total_return=perf.get("total_return"),
                max_drawdown=perf.get("max_drawdown"),
            )
        )
    return ApiResponse(data=summaries)


@router.get("/runs/{run_id}", response_model=ApiResponse[BacktestRunResponse])
def get_backtest_run_endpoint(
    run_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[BacktestRunResponse]:
    """查询单条回测运行的完整明细。"""
    with _map_backtest_errors():
        run = get_backtest_run(session=session, run_id=run_id)
        data = _to_run_response(run)
    return ApiResponse(data=data)
