"""回测与成交回放 HTTP 路由接口模块。"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from contextlib import contextmanager
from datetime import date
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from sqlalchemy.orm import Session

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.api.routes.portfolio import _map_portfolio_errors, get_portfolio_db
from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.backtest.pit_runner import (
    BenchmarkKey,
    PitBacktestConflictError,
    PitBacktestCreateRequest,
    PitBacktestNotFoundError,
    PitBacktestRunDetail,
    PitBacktestRunSummary,
    PitBenchmarkSeriesResponse,
    get_pit_backtest_manager,
    load_pit_benchmark_series,
)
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


@contextmanager
def _map_pit_errors() -> Generator[None]:
    try:
        yield
    except PitBacktestNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except PitBacktestConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc


@router.get("/pit/benchmarks/series", response_model=ApiResponse[PitBenchmarkSeriesResponse])
def get_pit_benchmark_series_endpoint(
    start_date: Annotated[date, Query(description="起始日期 YYYY-MM-DD")],
    end_date: Annotated[date, Query(description="结束日期 YYYY-MM-DD")],
    benchmark: Annotated[BenchmarkKey, Query(description="基准指数代码")] = "csi300",
) -> ApiResponse[PitBenchmarkSeriesResponse]:
    """拉取指定区间的宽基指数归一化净值序列，供前端动态切换对比基准。"""
    with _map_pit_errors():
        data = load_pit_benchmark_series(benchmark=benchmark, start_date=start_date, end_date=end_date)
    return ApiResponse(data=data)


@router.get("/pit/runs", response_model=ApiResponse[list[PitBacktestRunSummary]])
def list_pit_backtest_runs_endpoint() -> ApiResponse[list[PitBacktestRunSummary]]:
    """列出 eval_runs 目录下的全部 PIT 历史策略回测记录。"""
    return ApiResponse(data=get_pit_backtest_manager().list_runs())


@router.post(
    "/pit/runs",
    response_model=ApiResponse[PitBacktestRunSummary],
    status_code=status.HTTP_202_ACCEPTED,
)
def create_pit_backtest_run_endpoint(
    request: PitBacktestCreateRequest,
) -> ApiResponse[PitBacktestRunSummary]:
    """启动新的时间段 PIT 历史策略回测后台任务。"""
    with _map_pit_errors():
        summary = get_pit_backtest_manager().start_run(request)
    return ApiResponse(data=summary)


@router.get("/pit/runs/{run_id}", response_model=ApiResponse[PitBacktestRunDetail])
def get_pit_backtest_run_endpoint(run_id: str) -> ApiResponse[PitBacktestRunDetail]:
    """获取单条 PIT 策略回测的完整多臂曲线、绩效、周度日志与运行日志。"""
    with _map_pit_errors():
        detail = get_pit_backtest_manager().get_run(run_id)
    return ApiResponse(data=detail)


@router.post("/pit/runs/{run_id}/cancel", response_model=ApiResponse[PitBacktestRunSummary])
def cancel_pit_backtest_run_endpoint(run_id: str) -> ApiResponse[PitBacktestRunSummary]:
    """停止运行中的 PIT 策略回测任务（保留已生成缓存供断点续跑）。"""
    with _map_pit_errors():
        summary = get_pit_backtest_manager().cancel_run(run_id)
    return ApiResponse(data=summary)


@router.post("/pit/runs/{run_id}/resume", response_model=ApiResponse[PitBacktestRunSummary])
def resume_pit_backtest_run_endpoint(run_id: str) -> ApiResponse[PitBacktestRunSummary]:
    """复用已有缓存目录断点续跑已停止或失败的 PIT 策略回测任务。"""
    with _map_pit_errors():
        summary = get_pit_backtest_manager().resume_run(run_id)
    return ApiResponse(data=summary)


@router.delete("/pit/runs/{run_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_pit_backtest_run_endpoint(run_id: str) -> Response:
    """删除非运行中的 PIT 策略回测记录及目录。"""
    with _map_pit_errors():
        get_pit_backtest_manager().delete_run(run_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
