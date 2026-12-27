"""数据库幂等建表与增量补列单元测试。"""

from __future__ import annotations

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text

from fin_arbiter.core.database import ensure_schema


def test_ensure_schema_skips_when_unconfigured(monkeypatch):
    import fin_arbiter.core.database as db_mod

    monkeypatch.setattr(db_mod.settings, "database_url", None)
    assert ensure_schema() is False


def test_ensure_schema_creates_all_tables_idempotently():
    engine = create_engine("sqlite:///:memory:")
    try:
        assert ensure_schema(engine) is True
        tables = set(inspect(engine).get_table_names())
        assert {
            "portfolio_accounts",
            "ledger_entries",
            "research_archives",
            "decision_archives",
            "backtest_runs",
            "agent_memories",
            "agent_playbooks",
            "research_tasks",
            "research_task_events",
            "langgraph_checkpoints",
            "langgraph_checkpoint_writes",
        } <= tables
        # 重复调用幂等无异常
        assert ensure_schema(engine) is True
    finally:
        engine.dispose()


def test_ensure_schema_adds_missing_incremental_column():
    engine = create_engine("sqlite:///:memory:")
    try:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "CREATE TABLE agent_playbooks ("
                    "id VARCHAR(36) PRIMARY KEY, "
                    "rule_id VARCHAR(64) NOT NULL, "
                    "version INTEGER NOT NULL DEFAULT 1, "
                    "rule_text TEXT NOT NULL)"
                )
            )
        cols_before = {c["name"] for c in inspect(engine).get_columns("agent_playbooks")}
        assert "applicable_regime" not in cols_before

        assert ensure_schema(engine) is True
        cols_after = {c["name"] for c in inspect(engine).get_columns("agent_playbooks")}
        assert "applicable_regime" in cols_after
    finally:
        engine.dispose()


def test_app_lifespan_invokes_ensure_schema_and_handles_error(monkeypatch):
    import sys

    import fin_arbiter.api.app  # noqa: F401

    app_mod = sys.modules["fin_arbiter.api.app"]
    called: list[str] = []

    def _fake_ensure():
        called.append("ensure")
        raise RuntimeError("pg down")

    monkeypatch.setattr(app_mod, "ensure_schema", _fake_ensure)
    test_app = app_mod.create_app()
    with TestClient(test_app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
    assert called == ["ensure"]
