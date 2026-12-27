"""数据库连接与会话生命周期管理模块。"""

import logging
from collections.abc import Generator
from threading import RLock

from sqlalchemy import Engine, create_engine, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from fin_arbiter.core.config import settings

logger = logging.getLogger(__name__)

# 老数据卷增量补列清单：(表名, 列名, DDL 定义)
_INCREMENTAL_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("agent_playbooks", "applicable_regime", "VARCHAR(16) NOT NULL DEFAULT 'ALL'"),
)


class Base(DeclarativeBase):
    """持久化实体声明式基类。"""


class DatabaseUnconfiguredError(RuntimeError):
    """数据库连接未配置异常。"""


class DatabaseUnavailableError(RuntimeError):
    """数据库无法连接或服务不可用异常。"""


_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None
_engine_lock = RLock()


def normalize_database_url(raw_url: str) -> str:
    """标准化 PostgreSQL 连接串"""
    url = make_url(raw_url)
    if url.get_backend_name() not in ("postgres", "postgresql"):
        raise ValueError("账本仅支持 PostgreSQL 数据库")
    if url.drivername in ("postgresql", "postgres"):
        url = url.set(drivername="postgresql+psycopg")
    return url.render_as_string(hide_password=False)


def get_engine(database_url: str | None = None) -> Engine | None:
    """获取或惰性初始化 SQLAlchemy Engine 单例。"""
    global _engine, _session_factory
    target_url = database_url or settings.database_url
    if not target_url:
        raise DatabaseUnconfiguredError("数据库连接未配置")

    normalized = normalize_database_url(target_url)

    with _engine_lock:
        if _engine is None or _engine.url.render_as_string(hide_password=False) != normalized:
            if _engine is not None:
                _engine.dispose()
            _engine = create_engine(
                normalized,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                connect_args={"connect_timeout": 3},
            )
            _session_factory = sessionmaker(bind=_engine, expire_on_commit=False)
        return _engine


def get_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """获取当前绑定的会话工厂。"""
    with _engine_lock:
        get_engine(database_url)
        assert _session_factory is not None
        return _session_factory


def get_db_session() -> Generator[Session]:
    """提供只读/显式提交的数据库会话。"""
    if not settings.database_url:
        raise DatabaseUnconfiguredError("数据库连接未配置")
    try:
        factory = get_session_factory()
    except DatabaseUnconfiguredError:
        raise
    except Exception as exc:
        raise DatabaseUnavailableError("数据库服务不可用") from exc

    session = factory()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def ensure_schema(
    engine: Engine | None = None,
    *,
    database_url: str | None = None,
) -> bool:
    """幂等初始化数据库扩展、业务表及增量缺失列；未配置数据库时返回 False。"""
    target_engine = engine
    if target_engine is None:
        if not (database_url or settings.database_url):
            return False
        target_engine = get_engine(database_url)
        if target_engine is None:
            return False

    # 延迟导入全部 ORM 模型以确保完整注册到 Base.metadata
    import fin_arbiter.backtest.models
    import fin_arbiter.memory.models
    import fin_arbiter.records.models
    import fin_arbiter.runtime.models

    _ = (
        fin_arbiter.backtest.models,
        fin_arbiter.memory.models,
        fin_arbiter.records.models,
        fin_arbiter.runtime.models,
    )

    if target_engine.dialect.name == "postgresql":
        with target_engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))

    Base.metadata.create_all(bind=target_engine, checkfirst=True)

    inspector = inspect(target_engine)
    existing_tables = set(inspector.get_table_names())
    with target_engine.begin() as conn:
        for table_name, col_name, col_ddl in _INCREMENTAL_COLUMNS:
            if table_name not in existing_tables:
                continue
            existing_cols = {c["name"] for c in inspector.get_columns(table_name)}
            if col_name not in existing_cols:
                conn.execute(text(f"ALTER TABLE {table_name} ADD COLUMN {col_name} {col_ddl}"))
                logger.info("数据库增量补列完成: %s.%s", table_name, col_name)

    return True


def dispose_engine() -> None:
    """关闭并释放当前引擎连接池。"""
    global _engine, _session_factory
    with _engine_lock:
        if _engine is not None:
            _engine.dispose()
            _engine = None
            _session_factory = None
