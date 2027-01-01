"""通用 API 传输对象与响应外壳定义。"""

from pydantic import BaseModel, Field


class ApiResponse[T](BaseModel):
    """统一标准 API 业务响应封装。"""

    code: int = Field(default=200, description="业务状态码，200 表示成功")
    message: str = Field(default="success", description="状态说明信息")
    data: T | None = Field(default=None, description="业务载荷数据")
