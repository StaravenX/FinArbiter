"""FastAPI 应用程序初始化与工厂模块。"""

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from fin_arbiter.api.routes.arbitrate import router as arbitrate_router
from fin_arbiter.api.routes.archives import router as archives_router
from fin_arbiter.api.routes.backtests import router as backtests_router
from fin_arbiter.api.routes.dispatch import router as dispatch_router
from fin_arbiter.api.routes.health import router as health_router
from fin_arbiter.api.routes.memory import playbook_router
from fin_arbiter.api.routes.memory import router as memory_router
from fin_arbiter.api.routes.portfolio import router as portfolio_router
from fin_arbiter.api.routes.screener import router as screener_router
from fin_arbiter.api.routes.tasks import router as tasks_router
from fin_arbiter.core.database import dispose_engine, ensure_schema
from fin_arbiter.core.observability import shutdown_langfuse
from fin_arbiter.runtime.manager import get_task_manager

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """应用程序生命周期管理：幂等建表、启动恢复遗留任务，停机收尾并释放连接池。"""
    try:
        ensure_schema()
    except Exception as exc:
        logger.warning("启动自动建表检查跳过（数据库未就绪或不可连接）: %s", exc)
    manager = get_task_manager()
    await manager.startup()
    try:
        yield
    finally:
        await manager.shutdown()
        shutdown_langfuse()
        dispose_engine()


def create_app() -> FastAPI:
    """创建并配置 FastAPI 应用实例。"""
    app = FastAPI(
        title="FinArbiter API",
        description="多智能体股票深度投研与决策评估结果系统 Web 服务接口",
        version="0.1.0",
        docs_url="/docs",
        redoc_url="/redoc",
        lifespan=lifespan,
    )

    # 1. 跨域 CORS 中间件配置
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 2. 根路由挂载存活探针
    app.include_router(health_router)

    # 3. v1 版本业务 API 路由分组挂载
    api_v1_router = APIRouter(prefix="/api/v1")
    api_v1_router.include_router(arbitrate_router)
    api_v1_router.include_router(archives_router)
    api_v1_router.include_router(backtests_router)
    api_v1_router.include_router(dispatch_router)
    api_v1_router.include_router(memory_router)
    api_v1_router.include_router(playbook_router)
    api_v1_router.include_router(portfolio_router)
    api_v1_router.include_router(screener_router)
    api_v1_router.include_router(tasks_router)

    app.include_router(api_v1_router)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("fin_arbiter.api.app:app", host="127.0.0.1", port=8000, reload=True, reload_dirs=["src"])
