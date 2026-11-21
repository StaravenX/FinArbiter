"""研究服务 API 请求与响应数据契约 (DTO)。"""

from typing import Any

from pydantic import BaseModel, Field

from fin_arbiter.agent.schema import DispatchResponse
from fin_arbiter.api.dto.base import ApiResponse


class DispatchChatRequest(BaseModel):
    """研究服务自然语言交互请求契约。"""

    query: str = Field(
        ...,
        min_length=1,
        description="用户输入的自然语言诉求",
    )
    history: list[dict[str, Any]] | None = Field(
        default=None,
        description="历史对话消息序列",
    )
    max_steps: int = Field(
        default=5,
        ge=1,
        le=10,
        description="最大自主思考与工具调用步数限制",
    )


class DispatchChatResponse(ApiResponse[DispatchResponse]):
    """研究服务对话响应契约。"""
