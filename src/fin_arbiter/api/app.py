"""FastAPI 应用程序初始化与工厂模块。"""

import logging
import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from fin_arbiter.api.routes.arbitrate import router as arbitrate_router
from fin_arbiter.api.routes.archives import router as archives_router
from fin_arbiter.api.routes.backtests import router as backtests_router
from fin_arbiter.api.routes.dispatch import router as dispatch_router
from fin_arbiter.api.routes.health import router as health_router
from fin_arbiter.api.routes.memory import playbook_router
from fin_arbiter.api.routes.memory import router as memory_router
from fin_arbiter.api.routes.portfolio import router as portfolio_router
from fin_arbiter.api.routes.screener import router as screener_router
from fin_arbiter.api.routes.settings import router as settings_router
from fin_arbiter.api.routes.tasks import router as tasks_router
from fin_arbiter.backtest.pit_runner import get_pit_backtest_manager
from fin_arbiter.core.config import load_runtime_settings_from_db
from fin_arbiter.core.database import dispose_engine, ensure_schema, get_session_factory
from fin_arbiter.core.observability import shutdown_langfuse
from fin_arbiter.memory.scheduler import get_evolution_scheduler
from fin_arbiter.research.analysts.cache import get_analyst_cache
from fin_arbiter.runtime.manager import get_task_manager
from fin_arbiter.runtime.media_cleanup import purge_orphan_media

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """应用程序生命周期管理：幂等建表、启动恢复遗留任务，停机收尾并释放连接池。"""
    try:
        if ensure_schema():
            load_runtime_settings_from_db()
            factory = get_session_factory()
            with factory() as session:
                sbx_del, upl_del = purge_orphan_media(session, session_factory=factory)
                if sbx_del or upl_del:
                    logger.info("启动回收超期孤儿媒体文件：配图 %d 张，附件 %d 张", sbx_del, upl_del)
    except Exception as exc:
        logger.warning("启动自动建表或配置加载跳过（数据库未就绪或不可连接）: %s", exc)
    try:
        purged = get_analyst_cache().purge_expired()
        if purged:
            logger.info("启动清理过期分析师缓存 %d 条", purged)
    except Exception as exc:
        logger.debug("启动清理分析师缓存跳过: %s", exc)
    manager = get_task_manager()
    await manager.startup()
    scheduler = get_evolution_scheduler()
    await scheduler.startup()
    try:
        yield
    finally:
        await scheduler.shutdown()
        get_pit_backtest_manager().shutdown()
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
    api_v1_router.include_router(settings_router)
    api_v1_router.include_router(tasks_router)

    app.include_router(api_v1_router)

    # 4. 静态前端托管（Docker 单容器或本地构建 web/dist 后启用）
    _mount_frontend_static(app)

    return app


def _resolve_static_dir() -> Path | None:
    """定位前端构建产物目录；不存在 index.html 时返回 None。"""
    configured = os.getenv("FIN_ARBITER_STATIC_DIR", "").strip()
    candidates = [Path(configured)] if configured else [Path(__file__).resolve().parents[3] / "web" / "dist"]
    for path in candidates:
        if (path / "index.html").is_file():
            return path.resolve()
    return None


def _mount_frontend_static(app: FastAPI) -> None:
    """挂载前端构建静态资源并提供 SPA 路由回退。"""
    static_dir = _resolve_static_dir()
    if static_dir is None:
        return

    assets_dir = static_dir / "assets"
    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="web-assets")

    index_file = static_dir / "index.html"
    reserved_roots = {"api", "health", "docs", "redoc", "openapi.json"}

    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str) -> FileResponse:
        first_segment = full_path.split("/", 1)[0]
        if first_segment in reserved_roots:
            raise HTTPException(status_code=404, detail="Not Found")

        if full_path:
            candidate = (static_dir / full_path).resolve()
            if candidate.is_relative_to(static_dir) and candidate.is_file():
                return FileResponse(candidate)
        return FileResponse(index_file)


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("fin_arbiter.api.app:app", host="127.0.0.1", port=8000, reload=True, reload_dirs=["src"])
