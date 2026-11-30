import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

import fin_arbiter.records.models
import fin_arbiter.runtime.models  # noqa: F401
from fin_arbiter.api.app import create_app
from fin_arbiter.api.routes.portfolio import get_portfolio_db
from fin_arbiter.core.config import settings
from fin_arbiter.core.database import Base

# 测试默认环境变量配置
os.environ.setdefault("OPENAI_API_KEY", "mock-test-key")
os.environ.setdefault("QUICK_MODEL_NAME", "mock-quick-model")
os.environ.setdefault("DEEP_MODEL_NAME", "mock-deep-model")


@pytest.fixture(autouse=True)
def _isolate_default_database_url(monkeypatch: pytest.MonkeyPatch):
    """默认隔离开发者本地 .env 数据库配置，避免非数据库用例在 TestClient 启动时误连库。"""
    monkeypatch.setattr(settings, "database_url", None)


@pytest.fixture
def sample_stock_code():
    return "600519"


@pytest.fixture
def sqlite_session_factory():
    """创建开启外键约束的内存 SQLite 会话工厂。"""
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record):
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    try:
        yield factory
    finally:
        Base.metadata.drop_all(engine)
        engine.dispose()


@pytest.fixture
def db_session(sqlite_session_factory) -> Session:
    """提供独立的 SQLAlchemy 测试会话。"""
    session = sqlite_session_factory()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture
def portfolio_client(sqlite_session_factory, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """提供绑定内存 SQLite 的 TestClient。"""

    def _override_db():
        session = sqlite_session_factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr(settings, "database_url", "configured")

    app = create_app()
    app.dependency_overrides[get_portfolio_db] = _override_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
