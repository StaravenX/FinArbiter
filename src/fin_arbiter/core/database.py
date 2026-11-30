"""数据库连接与会话生命周期管理模块。"""

from collections.abc import Generator
from threading import RLock

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from fin_arbiter.core.config import settings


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


def dispose_engine() -> None:
    """关闭并释放当前引擎连接池。"""
    global _engine, _session_factory
    with _engine_lock:
        if _engine is not None:
            _engine.dispose()
            _engine = None
            _session_factory = None
