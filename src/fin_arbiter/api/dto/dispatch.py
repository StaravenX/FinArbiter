"""研究服务 API 请求与响应数据契约 (DTO)。"""

import uuid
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
    use_account: bool = Field(
        default=False,
        description="是否绑定当前配置的持仓账本账户进行约束校验",
    )
    account_id: uuid.UUID | None = Field(
        default=None,
        description="指定绑定的持仓账户 ID；留空按默认规则解析",
    )
    use_memory: bool = Field(
        default=False,
        description="是否启用基于历史观察结算的反思经验记忆",
    )
    archive: bool = Field(
        default=False,
        description="是否持久化保存本次投研与评估结果档案",
    )


class DispatchChatResponse(ApiResponse[DispatchResponse]):
    """研究服务对话响应契约。"""
