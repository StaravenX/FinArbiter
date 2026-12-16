"""研究服务 HTTP 与 SSE API 端到端集成测试。"""

import json
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.api.app import app
from fin_arbiter.api.dto.dispatch import DispatchChatRequest
from fin_arbiter.api.routes.dispatch import get_dispatcher
from fin_arbiter.core.config import settings
from fin_arbiter.runtime.schema import TaskCreateRequest
from tests.agent.conftest import BindableFakeChatModel


def test_api_dispatch_chat_success():
    """验证 POST /api/v1/dispatch/chat 端到端工具调度与响应结构。"""
    ai_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "resolve_stock_code",
                "args": {"keyword": "贵州茅台"},
                "id": "call_resolve_1",
                "type": "tool_call",
            }
        ],
    )
    fake_model = BindableFakeChatModel(
        messages=iter([ai_call, AIMessage(content="贵州茅台代码已确认为 600519。")])
    )

    screener = MagicMock()
    screener.resolve_stock_code.return_value = [
        {"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1680.0, "industry": "白酒"}
    ]
    executor = DispatchToolExecutor(screener_engine=screener)
    dispatcher = DispatcherAgent(model=fake_model, tool_executor=executor)

    app.dependency_overrides[get_dispatcher] = lambda: dispatcher
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/dispatch/chat",
                json={"query": "查一下茅台代码"},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["code"] == 200
            assert body["message"] == "成功"
            data = body["data"]
            assert "600519" in data["answer"]
            assert len(data["tool_records"]) == 1
            assert data["tool_records"][0]["tool_name"] == "resolve_stock_code"
            assert data["artifacts"]["resolved_stocks"][0]["stock_code"] == "600519"
    finally:
        app.dependency_overrides.clear()


def test_api_dispatch_stream_success():
    """验证 POST /api/v1/dispatch/stream 端到端 SSE 事件流推送规范。"""
    ai_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "resolve_stock_code",
                "args": {"keyword": "宁德时代"},
                "id": "call_stream_1",
                "type": "tool_call",
            }
        ],
    )
    fake_model = BindableFakeChatModel(
        messages=iter([ai_call, AIMessage(content="宁德时代代码为 300750。")])
    )

    screener = MagicMock()
    screener.resolve_stock_code.return_value = [
        {"stock_code": "300750", "stock_name": "宁德时代", "current_price": 250.0, "industry": "电池"}
    ]
    executor = DispatchToolExecutor(screener_engine=screener)
    dispatcher = DispatcherAgent(model=fake_model, tool_executor=executor)

    app.dependency_overrides[get_dispatcher] = lambda: dispatcher
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/dispatch/stream",
                json={"query": "查宁德时代"},
            )
            assert resp.status_code == 200
            assert "text/event-stream" in resp.headers["content-type"]

            events = [
                json.loads(line[len("data: ") :])
                for line in resp.text.strip().split("\n\n")
                if line.startswith("data: ")
            ]
            event_types = [e["event"] for e in events]
            assert "think" in event_types
            assert "tool_start" in event_types
            assert "tool_done" in event_types
            assert "complete" in event_types

            complete_event = next(e for e in events if e["event"] == "complete")
            assert complete_event["data"]["query"] == "查宁德时代"
            assert "300750" in complete_event["data"]["answer"]
    finally:
        app.dependency_overrides.clear()


def test_api_dispatch_stream_error_handling():
    """验证流式处理出现异常时正确推送 error 事件帧。"""
    dispatcher = MagicMock(spec=DispatcherAgent)

    async def _failing_stream(*args, **kwargs):
        yield MagicMock(event="think", model_dump_json=lambda: json.dumps({"event": "think"}))
        raise RuntimeError("底层引擎连接异常")

    dispatcher.stream_chat = _failing_stream
    app.dependency_overrides[get_dispatcher] = lambda: dispatcher
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/dispatch/stream", json={"query": "测试异常流"})
            assert resp.status_code == 200
            events = [
                json.loads(line[len("data: ") :])
                for line in resp.text.strip().split("\n\n")
                if line.startswith("data: ")
            ]
            assert any(e.get("event") == "error" for e in events)
    finally:
        app.dependency_overrides.clear()


def test_api_dispatch_budget_cap_via_http(monkeypatch):
    """验证默认读取后端 max_dispatch_steps 上限，且对外 DTO 不再暴露 max_steps。"""
    assert "max_steps" not in DispatchChatRequest.model_fields
    assert "max_steps" not in TaskCreateRequest.model_fields
    with pytest.raises(ValidationError):
        TaskCreateRequest(query="查茅台", idempotency_key="k1", max_steps=3)

    monkeypatch.setattr(settings, "max_dispatch_steps", 1)
    msg_1 = AIMessage(
        content="",
        tool_calls=[
            {"name": "resolve_stock_code", "args": {"keyword": "茅台"}, "id": "c1", "type": "tool_call"}
        ],
    )
    msg_2 = AIMessage(
        content="",
        tool_calls=[
            {"name": "resolve_stock_code", "args": {"keyword": "五粮液"}, "id": "c2", "type": "tool_call"}
        ],
    )
    fake_model = BindableFakeChatModel(messages=iter([msg_1, msg_2]))
    screener = MagicMock()
    screener.resolve_stock_code.return_value = [
        {"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1680.0}
    ]
    executor = DispatchToolExecutor(screener_engine=screener)
    dispatcher = DispatcherAgent(model=fake_model, tool_executor=executor)

    app.dependency_overrides[get_dispatcher] = lambda: dispatcher
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/dispatch/chat", json={"query": "多次查询"})
            assert resp.status_code == 200
            body = resp.json()
            assert "【调度超限】" in body["data"]["answer"]
            assert "max_steps=1" in body["data"]["answer"]
    finally:
        app.dependency_overrides.clear()


def test_api_dispatch_malformed_tool_input():
    """验证模型提供非法参数时工具捕获校验错误并不使接口崩溃。"""
    msg_1 = AIMessage(
        content="",
        tool_calls=[
            {"name": "resolve_stock_code", "args": {"keyword": ""}, "id": "c_bad", "type": "tool_call"}
        ],
    )
    fake_model = BindableFakeChatModel(messages=iter([msg_1, AIMessage(content="参数不合规，未找到标的。")]))
    dispatcher = DispatcherAgent(model=fake_model)

    app.dependency_overrides[get_dispatcher] = lambda: dispatcher
    try:
        with TestClient(app) as client:
            resp = client.post("/api/v1/dispatch/chat", json={"query": "空参数查询"})
            assert resp.status_code == 200
            body = resp.json()
            assert "未找到标的" in body["data"]["answer"]
            assert len(body["data"]["tool_records"]) == 1
    finally:
        app.dependency_overrides.clear()


def test_compatibility_routes_preserved():
    """验证 /dispatch, /screener, /arbitrate 与 /health 路由均正常挂载。"""
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        paths = list(app.openapi()["paths"].keys())
        assert "/api/v1/dispatch/chat" in paths
        assert "/api/v1/dispatch/stream" in paths
        assert any(p.startswith("/api/v1/arbitrate") for p in paths)
        assert any(p.startswith("/api/v1/screener") for p in paths)
