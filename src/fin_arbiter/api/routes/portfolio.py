"""持仓与交易流水 HTTP 路由接口模块。"""

from __future__ import annotations

import uuid
from collections.abc import Generator
from contextlib import contextmanager
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.core.database import (
    DatabaseUnavailableError,
    DatabaseUnconfiguredError,
    get_db_session,
)
from fin_arbiter.records.accounts import (
    AccountNotFoundError,
    InvalidLedgerOperationError,
    create_account,
    get_entries,
    get_snapshot,
    list_accounts,
    record_entries,
)
from fin_arbiter.records.schema import (
    AccountResponse,
    CreateAccountRequest,
    LedgerEntryResponse,
    RecordEntriesRequest,
    RecordEntriesResponse,
    SnapshotResponse,
)

router = APIRouter(prefix="/portfolio", tags=["Portfolio"])


@contextmanager
def _map_portfolio_errors() -> Generator[None]:
    """统一将持仓账本领域异常与数据库异常映射为标准 HTTP 状态码。"""
    try:
        yield
    except AccountNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidLedgerOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (DatabaseUnconfiguredError, DatabaseUnavailableError, SQLAlchemyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="数据库服务不可用",
        ) from exc


def get_portfolio_db() -> Generator[Session]:
    """提供数据库会话，并在初始化阶段将数据库异常映射为 503。"""
    with _map_portfolio_errors():
        yield from get_db_session()


@router.post("/accounts", response_model=ApiResponse[AccountResponse])
def create_account_endpoint(
    request: CreateAccountRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AccountResponse]:
    """创建投资组合账户。"""
    with _map_portfolio_errors(), session.begin():
        data = AccountResponse.model_validate(create_account(session, request))
    return ApiResponse(data=data)


@router.get("/accounts", response_model=ApiResponse[list[AccountResponse]])
def list_accounts_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[list[AccountResponse]]:
    """查询全部投资组合账户。"""
    with _map_portfolio_errors():
        accounts = list_accounts(session)
    return ApiResponse(data=[AccountResponse.model_validate(acc) for acc in accounts])


@router.get("/accounts/{account_id}/snapshot", response_model=ApiResponse[SnapshotResponse])
def get_snapshot_endpoint(
    account_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
    as_of: Annotated[datetime | None, Query(description="可选业务事实截止时间")] = None,
) -> ApiResponse[SnapshotResponse]:
    """获取账户持仓与资金快照。"""
    with _map_portfolio_errors():
        snapshot = get_snapshot(session, account_id, as_of=as_of)
    return ApiResponse(data=snapshot)


@router.get(
    "/accounts/{account_id}/entries",
    response_model=ApiResponse[list[LedgerEntryResponse]],
)
def get_entries_endpoint(
    account_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[list[LedgerEntryResponse]]:
    """获取账户按序号升序排列的分录流水。"""
    with _map_portfolio_errors():
        entries = get_entries(session, account_id)
    return ApiResponse(data=[LedgerEntryResponse.model_validate(e) for e in entries])


@router.post(
    "/accounts/{account_id}/entries",
    response_model=ApiResponse[RecordEntriesResponse],
)
def record_entries_endpoint(
    account_id: uuid.UUID,
    request: RecordEntriesRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[RecordEntriesResponse]:
    """原子记录一笔或多笔账本分录。"""
    with _map_portfolio_errors(), session.begin():
        version_before, version_after, entries = record_entries(session, account_id, request)
        data = RecordEntriesResponse(
            account_id=account_id,
            version_before=version_before,
            version_after=version_after,
            entries=[LedgerEntryResponse.model_validate(e) for e in entries],
        )
    return ApiResponse(data=data)
