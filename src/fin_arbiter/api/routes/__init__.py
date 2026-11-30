"""API 路由模块。"""

from fin_arbiter.api.routes.arbitrate import router as arbitrate_router
from fin_arbiter.api.routes.archives import router as archives_router
from fin_arbiter.api.routes.backtests import router as backtests_router
from fin_arbiter.api.routes.dispatch import router as dispatch_router
from fin_arbiter.api.routes.health import router as health_router
from fin_arbiter.api.routes.memory import router as memory_router
from fin_arbiter.api.routes.portfolio import router as portfolio_router
from fin_arbiter.api.routes.screener import router as screener_router
from fin_arbiter.api.routes.tasks import router as tasks_router

__all__ = [
    "arbitrate_router",
    "archives_router",
    "backtests_router",
    "dispatch_router",
    "health_router",
    "memory_router",
    "portfolio_router",
    "screener_router",
    "tasks_router",
]
