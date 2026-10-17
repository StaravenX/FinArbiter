"""通用 API 传输对象与响应外壳定义。"""

from typing import Generic, TypeVar
from pydantic import BaseModel, Field

T = TypeVar("T")


class ApiResponse(BaseModel, Generic[T]):
    """统一标准 API 业务响应封装。"""

    code: int = Field(default=200, description="业务状态码，200 表示成功")
    message: str = Field(default="success", description="状态说明信息")
    data: T | None = Field(default=None, description="业务载荷数据")
