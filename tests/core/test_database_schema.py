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
            "app_settings",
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


def test_sqlite_file_engine_end_to_end_api(tmp_path, monkeypatch):
    """验证本地文件 SQLite 模式（WAL + 外键）下全栈核心 API 读写正常。"""
    import fin_arbiter.core.database as db_mod
    from fin_arbiter.api.app import create_app

    db_file = tmp_path / "nested" / "finarbiter.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    monkeypatch.setattr(db_mod.settings, "database_url", db_url)
    db_mod.dispose_engine()
    try:
        engine = db_mod.get_engine()
        assert engine is not None
        assert db_file.parent.is_dir()
        with engine.connect() as conn:
            journal_mode = conn.execute(text("PRAGMA journal_mode")).scalar()
            fk_enabled = conn.execute(text("PRAGMA foreign_keys")).scalar()
        assert str(journal_mode).lower() == "wal"
        assert fk_enabled == 1

        test_app = create_app()
        with TestClient(test_app) as client:
            assert client.get("/health").status_code == 200
            assert client.get("/api/v1/settings").status_code == 200
            assert client.get("/api/v1/archives/stats").status_code == 200
            assert client.get("/api/v1/memories").status_code == 200
            assert client.get("/api/v1/playbooks").status_code == 200
            assert client.get("/api/v1/tasks").status_code == 200

            create_resp = client.post(
                "/api/v1/portfolio/accounts",
                json={"name": "SQLite 本地模拟盘", "mode": "SIMULATION"},
            )
            assert create_resp.status_code == 200
            account_id = create_resp.json()["data"]["id"]

            list_resp = client.get("/api/v1/portfolio/accounts")
            assert list_resp.status_code == 200
            assert any(item["id"] == account_id for item in list_resp.json()["data"])
    finally:
        db_mod.dispose_engine()


def test_app_serves_frontend_static_and_spa_fallback(tmp_path, monkeypatch):
    """验证存在前端构建产物时，后端单端口正确托管静态资源并保留 API 404。"""
    from fin_arbiter.api.app import create_app

    dist_dir = tmp_path / "dist"
    assets_dir = dist_dir / "assets"
    assets_dir.mkdir(parents=True)
    (dist_dir / "index.html").write_text("<html><body>FINARBITER_SPA</body></html>", encoding="utf-8")
    (dist_dir / "favicon.svg").write_text("<svg></svg>", encoding="utf-8")
    (assets_dir / "app.js").write_text("console.log('ok');", encoding="utf-8")

    monkeypatch.setenv("FIN_ARBITER_STATIC_DIR", str(dist_dir))
    test_app = create_app()
    client = TestClient(test_app)

    root_resp = client.get("/")
    assert root_resp.status_code == 200
    assert "FINARBITER_SPA" in root_resp.text

    spa_resp = client.get("/portfolio/accounts")
    assert spa_resp.status_code == 200
    assert "FINARBITER_SPA" in spa_resp.text

    favicon_resp = client.get("/favicon.svg")
    assert favicon_resp.status_code == 200
    assert "<svg>" in favicon_resp.text

    asset_resp = client.get("/assets/app.js")
    assert asset_resp.status_code == 200
    assert "console.log" in asset_resp.text

    missing_api = client.get("/api/v1/nonexistent-endpoint")
    assert missing_api.status_code == 404
