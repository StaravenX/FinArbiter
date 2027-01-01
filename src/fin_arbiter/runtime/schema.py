"""投研任务运行时 DTO 与请求/响应契约定义。"""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fin_arbiter.agent.schema import DispatchResponse
from fin_arbiter.core.token_budget import ContextWindowSnapshot


class TaskCreateRequest(BaseModel):
    """创建异步投研任务请求契约。"""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(default="", description="用户自然语言投研问题")
    images: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="已上传的图片附件文件名列表（最多 4 张）",
    )
    idempotency_key: str = Field(..., min_length=1, max_length=128, description="客户端幂等键")
    thread_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="对话会话线程 ID；传入相同 ID 可延续多轮上下文或在中断后继续执行",
    )
    history: list[dict[str, Any]] | None = Field(
        default=None,
        description="历史对话消息序列",
    )
    archive: bool = Field(
        default=False,
        description="是否持久化归档完整研究与裁决结果",
    )
    use_account: bool = Field(
        default=False,
        description="是否启用服务端绑定的可信账户持仓分析",
    )
    account_id: uuid.UUID | None = Field(
        default=None,
        description="指定绑定的持仓账户 ID；留空按服务端默认规则解析",
    )
    use_memory: bool = Field(
        default=False,
        description="是否启用基于历史观察结算的反思经验记忆",
    )
    timeout_seconds: int = Field(
        default=900,
        ge=10,
        le=3600,
        description="最大允许执行总时长预算（秒）",
    )
    max_model_calls: int = Field(
        default=64,
        ge=1,
        le=200,
        description="最大模型调用总次数预算",
    )
    max_retries: int = Field(
        default=4,
        ge=0,
        le=20,
        description="格式错误或空回复最大重试次数预算",
    )

    @model_validator(mode="after")
    def validate_query_or_images(self) -> TaskCreateRequest:
        if not self.query.strip():
            if not self.images:
                raise ValueError("请输入投研问题或上传至少一张图片")
            self.query = "请结合上传的图片进行投研分析"
        return self


class TaskCreateResponse(BaseModel):
    """异步投研任务创建响应。"""

    task_id: uuid.UUID
    thread_id: str | None = None
    status: str
    created_at: datetime


class TaskEventItem(BaseModel):
    """阶段执行事件条目。"""

    seq: int
    stage: str
    event: str
    message: str
    payload: dict[str, Any] | None = None
    created_at: datetime


class TaskSummaryResponse(BaseModel):
    """投研任务摘要信息。"""

    id: uuid.UUID
    idempotency_key: str
    thread_id: str | None = None
    query: str | None = None
    status: str
    stop_reason: str | None = None
    budget_limits: dict[str, Any]
    budget_usage: dict[str, int]
    error_message: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None


class TaskDetailResponse(TaskSummaryResponse):
    """投研任务详情响应（含请求载荷与最近阶段事件）。"""

    request_payload: dict[str, Any]
    events: list[TaskEventItem] = Field(default_factory=list)


class TaskListResponse(BaseModel):
    """投研任务分页列表响应。"""

    items: list[TaskSummaryResponse]
    total: int
    limit: int
    offset: int


class TaskResultResponse(BaseModel):
    """已完成投研任务最终决策结果响应。"""

    task_id: uuid.UUID
    status: str
    result: DispatchResponse | dict[str, Any] | None = None
    error_message: str | None = None
    completed_at: datetime | None = None


class ThreadMessageItem(BaseModel):
    """会话线程持久化消息条目。"""

    role: str
    content: str
    images: list[str] | None = None
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None
    name: str | None = None


class ThreadMessagesResponse(BaseModel):
    """会话线程历史消息列表响应。"""

    thread_id: str
    messages: list[ThreadMessageItem] = Field(default_factory=list)
    context_window: ContextWindowSnapshot | None = None


class ThreadTruncateRequest(BaseModel):
    """按轮次截断会话历史请求契约。"""

    model_config = ConfigDict(extra="forbid")

    keep_turns: int = Field(
        ...,
        ge=0,
        description="保留前 N 轮完整对话，丢弃第 N+1 轮及之后的旧回复",
    )
