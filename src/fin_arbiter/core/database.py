"""数据库连接与会话生命周期管理模块。"""

import logging
from collections.abc import Generator
from pathlib import Path
from threading import RLock
from typing import Any

from sqlalchemy import Engine, create_engine, event, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker
from sqlalchemy.pool import StaticPool

from fin_arbiter.core.config import settings

logger = logging.getLogger(__name__)

# 老数据卷增量补列清单：(表名, 列名, DDL 定义)
_INCREMENTAL_COLUMNS: tuple[tuple[str, str, str], ...] = (
    ("agent_playbooks", "applicable_regime", "VARCHAR(16) NOT NULL DEFAULT 'ALL'"),
    ("portfolio_accounts", "fee_config", "JSON"),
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
    """标准化 PostgreSQL / SQLite 数据库连接串。"""
    url = make_url(raw_url)
    backend = url.get_backend_name()
    if backend in ("postgres", "postgresql"):
        if url.drivername in ("postgresql", "postgres"):
            url = url.set(drivername="postgresql+psycopg")
        return url.render_as_string(hide_password=False)
    if backend == "sqlite":
        return url.render_as_string(hide_password=False)
    raise ValueError("仅支持 PostgreSQL 或 SQLite 数据库")


def _configure_sqlite_connection(dbapi_conn: Any, _connection_record: Any) -> None:
    """启用 SQLite WAL 模式、外键约束与忙等待超时。"""
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=15000")
    finally:
        cursor.close()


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
            parsed = make_url(normalized)
            if parsed.get_backend_name() == "sqlite":
                db_path = parsed.database
                is_memory = not db_path or db_path == ":memory:"
                if not is_memory:
                    Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
                engine_kwargs: dict[str, Any] = {
                    "connect_args": {"check_same_thread": False, "timeout": 15},
                }
                if is_memory:
                    engine_kwargs["poolclass"] = StaticPool
                _engine = create_engine(normalized, **engine_kwargs)
                event.listen(_engine, "connect", _configure_sqlite_connection)
            else:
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
    import fin_arbiter.core.models
    import fin_arbiter.memory.models
    import fin_arbiter.records.models
    import fin_arbiter.runtime.models

    _ = (
        fin_arbiter.backtest.models,
        fin_arbiter.core.models,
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

        # 允许历史回测导入的先验情景记忆无本地裁决档案外键
        if target_engine.dialect.name == "postgresql" and "agent_memories" in existing_tables:
            for col in inspector.get_columns("agent_memories"):
                if col["name"] == "decision_id" and not col.get("nullable", True):
                    conn.execute(text("ALTER TABLE agent_memories ALTER COLUMN decision_id DROP NOT NULL"))
                    logger.info("数据库增量放宽非空约束完成: agent_memories.decision_id")
                    break

    return True


def dispose_engine() -> None:
    """关闭并释放当前引擎连接池。"""
    global _engine, _session_factory
    with _engine_lock:
        if _engine is not None:
            _engine.dispose()
            _engine = None
            _session_factory = None
