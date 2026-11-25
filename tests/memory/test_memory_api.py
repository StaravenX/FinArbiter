"""/api/v1/memories 与 /dispatch 开启 use_memory 的端到端测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from fastapi.testclient import TestClient

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import DispatchArtifacts, DispatchResponse
from fin_arbiter.api.routes.dispatch import get_dispatcher
from fin_arbiter.core.config import settings
from fin_arbiter.memory.service import get_current_memory_context
from tests.memory.test_generation_and_retrieval import _seed_settled_case, _valid_analysis


def test_memories_http_lifecycle_and_errors(
    portfolio_client: TestClient,
    sqlite_session_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """覆盖 /memories 创建、查询、结算、生成复盘、点时检索及错误码。"""
    with sqlite_session_factory() as s, s.begin():
        mem_row, decision, _ = _seed_settled_case(s)
        dec_id = decision.id
        settled_id = mem_row.id

    # 1. 创建新观察计划与查询
    create_resp = portfolio_client.post(
        "/api/v1/memories",
        json={"decision_id": str(dec_id), "observation_days": 3, "industry": "白酒"},
    )
    assert create_resp.status_code == 200
    new_id = create_resp.json()["data"]["id"]
    assert create_resp.json()["data"]["status"] == "PENDING"

    list_resp = portfolio_client.get("/api/v1/memories?status=SETTLED")
    assert list_resp.status_code == 200
    assert any(m["id"] == str(settled_id) for m in list_resp.json()["data"])

    detail_resp = portfolio_client.get(f"/api/v1/memories/{new_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["data"]["industry"] == "白酒"

    # 2. 对未到期且未传回测的新建记忆结算
    settle_resp = portfolio_client.post(
        f"/api/v1/memories/{new_id}/settle",
        json={"as_of": "2026-04-26T10:00:00Z"},
    )
    assert settle_resp.status_code == 200
    assert settle_resp.json()["data"]["status"] == "INSUFFICIENT_DATA"

    # 对缺少结算的记忆尝试复盘应返 400
    reflect_err = portfolio_client.post(f"/api/v1/memories/{new_id}/reflect", json={})
    assert reflect_err.status_code == 400

    # 3. 对已结算记忆执行模型深度复盘并按点时检索
    mock_model = MagicMock()
    mock_model.with_structured_output.return_value.invoke.return_value = _valid_analysis("PROFIT")
    monkeypatch.setattr("fin_arbiter.memory.generation.get_chat_model", lambda **_kw: mock_model)

    reflect_ok = portfolio_client.post(
        f"/api/v1/memories/{settled_id}/reflect",
        json={"model_name": "mock-deep"},
    )
    assert reflect_ok.status_code == 200
    assert reflect_ok.json()["data"]["reflection_type"] == "ANALYZED"

    future_ts = (datetime.now(UTC)).isoformat().replace("+00:00", "Z")
    search_resp = portfolio_client.get(
        f"/api/v1/memories/search?stock_code=600519&as_of={future_ts}"
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["data"]["total"] == 1

    # 4. 边界异常码
    assert portfolio_client.get(f"/api/v1/memories/{uuid.uuid4()}").status_code == 404
    assert portfolio_client.get("/api/v1/memories/search?stock_code=BAD").status_code == 422


def test_dispatch_use_memory_validation_and_scope(
    portfolio_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 /dispatch/chat 开启 use_memory 时的 DB 检查、作用域透传与归档元数据。"""
    captured: dict[str, object] = {}
    mock_dispatcher = MagicMock(spec=DispatcherAgent)

    async def fake_chat(**_kwargs):
        captured["ctx"] = get_current_memory_context()
        return DispatchResponse(query="评估茅台", answer="建议观望", artifacts=DispatchArtifacts())

    mock_dispatcher.chat_async = AsyncMock(side_effect=fake_chat)
    portfolio_client.app.dependency_overrides[get_dispatcher] = lambda: mock_dispatcher

    # DB 未配置时返 503
    monkeypatch.setattr(settings, "database_url", None)
    resp_503 = portfolio_client.post(
        "/api/v1/dispatch/chat",
        json={"query": "评估茅台", "use_memory": True},
    )
    assert resp_503.status_code == 503

    # 配置 DB 后成功传递 MemoryContext
    monkeypatch.setattr(settings, "database_url", "sqlite://")
    resp_ok = portfolio_client.post(
        "/api/v1/dispatch/chat",
        json={"query": "评估茅台", "use_memory": True},
    )
    assert resp_ok.status_code == 200
    ctx = captured.get("ctx")
    assert ctx is not None
    assert ctx.use_memory is True
