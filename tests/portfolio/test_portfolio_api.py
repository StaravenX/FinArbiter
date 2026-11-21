"""持仓账本 HTTP API 接口端到端集成测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from fin_arbiter.api.app import app
from fin_arbiter.core.config import settings


def test_unconfigured_and_unreachable_database_return_503(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "database_url", None)
    with TestClient(app) as client:
        assert client.get("/api/v1/portfolio/accounts").status_code == 503
        assert client.get("/health").status_code == 200
        paths = list(app.openapi()["paths"].keys())
        assert "/api/v1/portfolio/accounts" in paths
        assert "/api/v1/portfolio/accounts/{account_id}/entries" in paths
        assert "/api/v1/portfolio/accounts/{account_id}/snapshot" in paths

    monkeypatch.setattr(settings, "database_url", "postgresql://bad:bad@127.0.0.1:1/none")
    monkeypatch.setattr(
        "fin_arbiter.core.database.get_session_factory",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("secret://password@host")),
    )
    with TestClient(app) as client:
        resp = client.get("/api/v1/portfolio/accounts")
        assert resp.status_code == 503
        assert "secret" not in resp.text


def test_api_account_and_ledger_lifecycle(portfolio_client: TestClient):
    create_resp = portfolio_client.post(
        "/api/v1/portfolio/accounts",
        json={"name": "A股核心仓", "mode": "SIMULATION"},
    )
    assert create_resp.status_code == 200
    acc_data = create_resp.json()["data"]
    acc_id = acc_data["id"]
    assert acc_data["version"] == 0

    list_resp = portfolio_client.get("/api/v1/portfolio/accounts")
    assert list_resp.status_code == 200
    assert len(list_resp.json()["data"]) == 1

    t0 = (datetime.now(UTC) - timedelta(days=2)).isoformat()
    t1 = (datetime.now(UTC) - timedelta(days=1)).isoformat()

    rec_resp = portfolio_client.post(
        f"/api/v1/portfolio/accounts/{acc_id}/entries",
        json={
            "entries": [
                {
                    "kind": "DEPOSIT",
                    "amount": "50000.00",
                    "occurred_at": t0,
                },
                {
                    "kind": "BUY",
                    "stock_code": "600519",
                    "quantity": 100,
                    "price": "100.50",
                    "fees": "5.00",
                    "occurred_at": t1,
                },
            ],
        },
    )
    assert rec_resp.status_code == 200
    rec_data = rec_resp.json()["data"]
    assert rec_data["version_before"] == 0
    assert rec_data["version_after"] == 2
    assert len(rec_data["entries"]) == 2
    assert rec_data["entries"][0]["occurred_at"].endswith(("Z", "+00:00"))

    # 超卖 -> 422
    oversell_resp = portfolio_client.post(
        f"/api/v1/portfolio/accounts/{acc_id}/entries",
        json={
            "entries": [
                {
                    "kind": "SELL",
                    "stock_code": "600519",
                    "quantity": 200,
                    "price": "110.00",
                }
            ],
        },
    )
    assert oversell_resp.status_code == 422

    # 流水与时间切片快照查询
    entries_resp = portfolio_client.get(f"/api/v1/portfolio/accounts/{acc_id}/entries")
    assert entries_resp.status_code == 200
    assert len(entries_resp.json()["data"]) == 2

    snap_now = portfolio_client.get(
        f"/api/v1/portfolio/accounts/{acc_id}/snapshot"
    ).json()["data"]
    assert snap_now["cash"] == "39945.00000000"
    assert snap_now["positions"][0]["stock_code"] == "600519"
    assert snap_now["positions"][0]["quantity"] == 100

    snap_past = portfolio_client.get(
        f"/api/v1/portfolio/accounts/{acc_id}/snapshot",
        params={"as_of": t0},
    ).json()["data"]
    assert snap_past["cash"] == "50000.00000000"
    assert snap_past["positions"] == []


def test_api_flexible_inputs_and_not_found(portfolio_client: TestClient):
    missing = uuid.uuid4()
    assert (
        portfolio_client.get(f"/api/v1/portfolio/accounts/{missing}/snapshot").status_code == 404
    )

    acc_id = portfolio_client.post(
        "/api/v1/portfolio/accounts",
        json={"name": "单机宽进账户", "mode": "REAL"},
    ).json()["data"]["id"]

    # 兼容 JSON 浮点数值与缺省 occurred_at
    ok_resp = portfolio_client.post(
        f"/api/v1/portfolio/accounts/{acc_id}/entries",
        json={"entries": [{"kind": "DEPOSIT", "amount": 100.5}]},
    )
    assert ok_resp.status_code == 200
    assert ok_resp.json()["data"]["entries"][0]["amount"] == "100.50000000"

    # 非法股票代码拒绝 -> 422
    bad_code = portfolio_client.post(
        f"/api/v1/portfolio/accounts/{acc_id}/entries",
        json={
            "entries": [
                {
                    "kind": "BUY",
                    "stock_code": "123",
                    "quantity": 100,
                    "price": 10,
                }
            ],
        },
    )
    assert bad_code.status_code == 422
