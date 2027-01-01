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
from fin_arbiter.memory.playbook import (
    approve_playbook_rule,
    create_playbook_rule,
    delete_playbook_rule,
    distill_playbook,
    list_playbook_rules,
    record_playbook_feedback,
    retire_playbook_rule,
    rollback_playbook_rule,
    update_playbook_rule,
)
from fin_arbiter.memory.scheduler import (
    AutoSettleLastResult,
    AutoSettleStatusResponse,
    get_evolution_scheduler,
)
from fin_arbiter.memory.schema import (
    AgentMemoryResponse,
    BatchSettleRequest,
    BatchSettleResponse,
    MemoryCreateRequest,
    MemorySearchQuery,
    MemorySearchResponse,
    MemoryStatus,
    MemoryUpdateRequest,
    PlaybookApproveRequest,
    PlaybookCreateRequest,
    PlaybookDistillRequest,
    PlaybookDistillResponse,
    PlaybookFeedbackRequest,
    PlaybookRollbackResponse,
    PlaybookRuleResponse,
    PlaybookStatus,
    PlaybookUpdateRequest,
    ReflectionGenerateRequest,
    ReflectionType,
    SettlementCreateRequest,
)
from fin_arbiter.memory.service import (
    InvalidMemoryOperationError,
    MemoryNotFoundError,
    create_memory_observation,
    delete_memory,
    generate_memory_reflection,
    get_memory,
    list_memories,
    search_memories,
    settle_memory,
    update_memory_reflection,
)
from fin_arbiter.research.data.market_data import normalize_stock_code

router = APIRouter(prefix="/memories", tags=["反思记忆"])
playbook_router = APIRouter(prefix="/playbooks", tags=["全局准则 Playbook"])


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
    stock_code: Annotated[str | None, Query(description="标的代码过滤")] = None,
    reflection_type: Annotated[
        ReflectionType | None, Query(description="复盘类型过滤（ANALYZED / FACT_ONLY）")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=200, description="分页条数限制")] = 20,
    offset: Annotated[int, Query(ge=0, description="分页偏移量")] = 0,
) -> ApiResponse[list[AgentMemoryResponse]]:
    """分页查询观察与反思记忆列表。"""
    norm_code = None
    if stock_code:
        try:
            norm_code = normalize_stock_code(stock_code)
        except ValueError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail=str(exc),
            ) from exc
    with _map_memory_errors():
        data = list_memories(
            session,
            decision_id=decision_id,
            status=status_filter,
            stock_code=norm_code,
            reflection_type=reflection_type,
            limit=limit,
            offset=offset,
        )
    return ApiResponse(data=data)


@router.get("/auto-settle/status", response_model=ApiResponse[AutoSettleStatusResponse])
def get_auto_settle_status_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AutoSettleStatusResponse]:
    """查询每日盘后自动结算调度状态与上次运行摘要。"""
    with _map_memory_errors():
        data = get_evolution_scheduler().get_status(session=session)
    return ApiResponse(data=data)


@router.post("/auto-settle/run", response_model=ApiResponse[AutoSettleLastResult | None])
def run_auto_settle_now_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AutoSettleLastResult | None]:
    """手动立即触发一次完整进化结算并刷新上次运行摘要。"""
    with _map_memory_errors(), session.begin():
        data = get_evolution_scheduler().tick_sync(
            session=session,
            force=True,
            trigger="MANUAL",
        )
    return ApiResponse(data=data)


@router.get("/search", response_model=ApiResponse[MemorySearchResponse])
def search_memories_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
    q: Annotated[str | None, Query(description="自然语言语义检索关键词")] = None,
    stock_code: Annotated[str | None, Query(description="标的代码过滤")] = None,
    industry: Annotated[str | None, Query(description="行业过滤")] = None,
    strategy: Annotated[str | None, Query(description="策略过滤")] = None,
    as_of: Annotated[datetime | None, Query(description="点时检索截止时刻")] = None,
    limit: Annotated[int, Query(ge=1, le=20, description="返回条数")] = 5,
    offset: Annotated[int, Query(ge=0, description="分页偏移")] = 0,
) -> ApiResponse[MemorySearchResponse]:
    """按 Point-in-Time 可用时刻检索历史结算与反思经验（支持混合语义 RAG）。"""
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
        query_text=q,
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


@router.patch("/{memory_id}", response_model=ApiResponse[AgentMemoryResponse])
def update_memory_endpoint(
    memory_id: uuid.UUID,
    request: MemoryUpdateRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AgentMemoryResponse]:
    """人工纠偏情景记忆的反思解读字段（不改客观结算事实与 PIT 字段）。"""
    with _map_memory_errors(), session.begin():
        data = update_memory_reflection(session, memory_id, request)
    return ApiResponse(data=data)


@router.delete("/{memory_id}", response_model=ApiResponse[AgentMemoryResponse])
def delete_memory_endpoint(
    memory_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AgentMemoryResponse]:
    """人工物理删除失真或噪音情景记忆。"""
    with _map_memory_errors(), session.begin():
        data = delete_memory(session, memory_id)
    return ApiResponse(data=data)


@playbook_router.get("", response_model=ApiResponse[list[PlaybookRuleResponse]])
def list_playbook_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
    status_filter: Annotated[
        PlaybookStatus | None, Query(alias="status", description="准则状态过滤")
    ] = None,
    as_of: Annotated[datetime | None, Query(description="点时还原生效准则时刻")] = None,
) -> ApiResponse[list[PlaybookRuleResponse]]:
    """查询全局交易准则列表，支持按状态或 PIT 历史时刻查看。"""
    with _map_memory_errors():
        data = list_playbook_rules(session, status=status_filter, as_of=as_of)
    return ApiResponse(data=data)


@playbook_router.post("", response_model=ApiResponse[PlaybookRuleResponse])
def create_playbook_endpoint(
    request: PlaybookCreateRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[PlaybookRuleResponse]:
    """人工直接新建并激活一条 Playbook 全局准则。"""
    with _map_memory_errors(), session.begin():
        data = create_playbook_rule(session, request)
    return ApiResponse(data=data)


@playbook_router.post("/distill", response_model=ApiResponse[PlaybookDistillResponse])
def distill_playbook_endpoint(
    request: PlaybookDistillRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[PlaybookDistillResponse]:
    """从增量高质量 ANALYZED 记忆蒸馏全局 Playbook 草案。"""
    with _map_memory_errors(), session.begin():
        data = distill_playbook(session, request)
    return ApiResponse(data=data)


@playbook_router.post("/{playbook_id}/approve", response_model=ApiResponse[PlaybookRuleResponse])
def approve_playbook_endpoint(
    playbook_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
    request: PlaybookApproveRequest | None = None,
) -> ApiResponse[PlaybookRuleResponse]:
    """人工审批启用 DRAFT 准则。"""
    req = request or PlaybookApproveRequest()
    with _map_memory_errors(), session.begin():
        data = approve_playbook_rule(
            session,
            playbook_id,
            as_of=req.as_of,
            approved_by="HUMAN",
        )
    return ApiResponse(data=data)


@playbook_router.post("/{playbook_id}/retire", response_model=ApiResponse[PlaybookRuleResponse])
def retire_playbook_endpoint(
    playbook_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[PlaybookRuleResponse]:
    """手动淘汰过时或失效的 Playbook 准则。"""
    with _map_memory_errors(), session.begin():
        data = retire_playbook_rule(session, playbook_id)
    return ApiResponse(data=data)


@playbook_router.post("/{playbook_id}/feedback", response_model=ApiResponse[PlaybookRuleResponse])
def feedback_playbook_endpoint(
    playbook_id: uuid.UUID,
    request: PlaybookFeedbackRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[PlaybookRuleResponse]:
    """记录后续实战对 Playbook 准则的正负验证反馈。"""
    with _map_memory_errors(), session.begin():
        data = record_playbook_feedback(session, playbook_id, helpful=request.helpful)
    return ApiResponse(data=data)


@playbook_router.patch("/{playbook_id}", response_model=ApiResponse[PlaybookRuleResponse])
def update_playbook_endpoint(
    playbook_id: uuid.UUID,
    request: PlaybookUpdateRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[PlaybookRuleResponse]:
    """人工修改 Playbook 准则（DRAFT 原地更新，ACTIVE 按版本修订）。"""
    with _map_memory_errors(), session.begin():
        data = update_playbook_rule(session, playbook_id, request)
    return ApiResponse(data=data)


@playbook_router.post("/{playbook_id}/rollback", response_model=ApiResponse[PlaybookRollbackResponse])
def rollback_playbook_endpoint(
    playbook_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
    request: PlaybookApproveRequest | None = None,
) -> ApiResponse[PlaybookRollbackResponse]:
    """人工撤回已生效的 Playbook 演进或淘汰动作，并恢复被替换的旧版规则。"""
    req = request or PlaybookApproveRequest()
    with _map_memory_errors(), session.begin():
        data = rollback_playbook_rule(
            session,
            playbook_id,
            as_of=req.as_of,
        )
    return ApiResponse(data=data)


@playbook_router.delete("/{playbook_id}", response_model=ApiResponse[PlaybookRuleResponse])
def delete_playbook_endpoint(
    playbook_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[PlaybookRuleResponse]:
    """人工物理删除指定 Playbook 准则记录。"""
    with _map_memory_errors(), session.begin():
        data = delete_playbook_rule(session, playbook_id)
    return ApiResponse(data=data)
