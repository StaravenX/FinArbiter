"""/api/v1/tasks 接口与 SSE 断线续传单元测试。"""

from __future__ import annotations

import json
import time
import uuid

import pytest
from langchain_core.messages import AIMessage

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.runtime.manager import get_task_manager
from fin_arbiter.runtime.models import TaskStatus
from fin_arbiter.runtime.service import claim_pending_task
from tests.agent.conftest import BindableFakeChatModel


def _parse_sse_frames(raw_text: str) -> list[dict[str, str]]:
    frames: list[dict[str, str]] = []
    for block in raw_text.strip().split("\n\n"):
        block = block.strip()
        if not block or block.startswith(":"):
            continue
        frame: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                frame[k.strip()] = v.strip()
        if frame:
            frames.append(frame)
    return frames


@pytest.fixture
def configured_manager(sqlite_session_factory):
    manager = get_task_manager()
    manager.configure(session_factory=sqlite_session_factory, dispatcher=None)
    try:
        yield manager
    finally:
        manager.configure(session_factory=None, dispatcher=None)


def test_tasks_create_idempotency_list_detail_and_result(
    portfolio_client,
    configured_manager,
):
    """验证创建任务(202)、幂等重放、409 冲突、列表分页与完成后读取 /result。"""
    model = BindableFakeChatModel(messages=iter([AIMessage(content="任务执行结果：推荐持有。")]))
    configured_manager.configure(
        session_factory=configured_manager._session_factory,
        dispatcher=DispatcherAgent(model=model),
    )

    resp = portfolio_client.post(
        "/api/v1/tasks",
        json={"query": "分析贵州茅台", "idempotency_key": "api-k-1"},
    )
    assert resp.status_code == 202
    created = resp.json()
    task_id = created["task_id"]
    assert created["status"] == TaskStatus.PENDING.value

    # 同幂等键同参数重放
    replay = portfolio_client.post(
        "/api/v1/tasks",
        json={"query": "分析贵州茅台", "idempotency_key": "api-k-1"},
    )
    assert replay.status_code == 202
    assert replay.json()["task_id"] == task_id

    # 同幂等键不同参数冲突
    conflict = portfolio_client.post(
        "/api/v1/tasks",
        json={"query": "分析五粮液", "idempotency_key": "api-k-1"},
    )
    assert conflict.status_code == 409

    # 等待后台任务完成
    deadline = time.monotonic() + 3.0
    detail = None
    while time.monotonic() < deadline:
        r = portfolio_client.get(f"/api/v1/tasks/{task_id}")
        assert r.status_code == 200
        detail = r.json()
        if detail["status"] == TaskStatus.SUCCEEDED.value:
            break
        time.sleep(0.02)

    assert detail is not None
    assert detail["status"] == TaskStatus.SUCCEEDED.value
    assert detail["budget_usage"]["model_calls"] == 1
    assert len(detail["events"]) >= 2

    lst = portfolio_client.get("/api/v1/tasks?limit=10&offset=0")
    assert lst.status_code == 200
    assert lst.json()["total"] == 1

    res = portfolio_client.get(f"/api/v1/tasks/{task_id}/result")
    assert res.status_code == 200
    assert "推荐持有" in res.json()["result"]["answer"]


def test_task_result_returns_409_before_terminal_and_cancel_pending(
    portfolio_client,
    sqlite_session_factory,
    configured_manager,
):
    """验证未完成任务查 /result 返回 409，以及取消不存在/存在任务的语义。"""
    assert portfolio_client.post(f"/api/v1/tasks/{uuid.uuid4()}/cancel").status_code == 404

    with sqlite_session_factory() as sess:
        from fin_arbiter.runtime.schema import TaskCreateRequest
        from fin_arbiter.runtime.service import create_research_task

        task, _ = create_research_task(
            sess,
            TaskCreateRequest(query="待取消", idempotency_key="api-cancel-1"),
        )
        claim_pending_task(sess, task.id)

    res_409 = portfolio_client.get(f"/api/v1/tasks/{task.id}/result")
    assert res_409.status_code == 409

    cancel_resp = portfolio_client.post(f"/api/v1/tasks/{task.id}/cancel")
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == TaskStatus.CANCELLING.value


def test_task_events_sse_resume_with_last_event_id_and_cursor_validation(
    portfolio_client,
    sqlite_session_factory,
    configured_manager,
):
    """验证 SSE 事件流支持 Last-Event-ID 断线重连、无 id 终态控制帧及游标越界校验。"""
    model = BindableFakeChatModel(messages=iter([AIMessage(content="最终结论")]))
    configured_manager.configure(
        session_factory=sqlite_session_factory,
        dispatcher=DispatcherAgent(model=model),
    )

    resp = portfolio_client.post(
        "/api/v1/tasks",
        json={"query": "SSE 测试", "idempotency_key": "sse-k-1"},
    )
    assert resp.status_code == 202
    task_id = resp.json()["task_id"]

    # 等待任务到达 SUCCEEDED
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        r = portfolio_client.get(f"/api/v1/tasks/{task_id}")
        if r.json()["status"] == TaskStatus.SUCCEEDED.value:
            break
        time.sleep(0.02)

    # 非法游标 422
    assert portfolio_client.get(f"/api/v1/tasks/{task_id}/events?after_seq=-1").status_code == 422
    assert (
        portfolio_client.get(
            f"/api/v1/tasks/{task_id}/events",
            headers={"Last-Event-ID": "abc"},
        ).status_code
        == 422
    )
    # 超出最大序号 409
    assert portfolio_client.get(f"/api/v1/tasks/{task_id}/events?after_seq=999").status_code == 409

    # 从头拉取全量事件 + task_status 控制帧
    full_stream = portfolio_client.get(f"/api/v1/tasks/{task_id}/events?after_seq=0")
    assert full_stream.status_code == 200
    frames = _parse_sse_frames(full_stream.text)
    assert [f.get("event") for f in frames] == ["think", "complete", "task_status"]
    assert frames[0]["id"] == "1"
    assert frames[1]["id"] == "2"
    assert "id" not in frames[2]
    status_payload = json.loads(frames[2]["data"])
    assert status_payload["status"] == TaskStatus.SUCCEEDED.value

    # 使用 Last-Event-ID=1 断线重连（优先级高于 after_seq=0），应只收到 seq=2 和 task_status
    resumed_stream = portfolio_client.get(
        f"/api/v1/tasks/{task_id}/events?after_seq=0",
        headers={"Last-Event-ID": "1"},
    )
    assert resumed_stream.status_code == 200
    resumed_frames = _parse_sse_frames(resumed_stream.text)
    assert [f.get("event") for f in resumed_frames] == ["complete", "task_status"]
    assert resumed_frames[0]["id"] == "2"

    # 若客户端已收到最后一条事件 (Last-Event-ID=2)，重连仅返回 task_status 不重发 complete
    tail_stream = portfolio_client.get(
        f"/api/v1/tasks/{task_id}/events",
        headers={"Last-Event-ID": "2"},
    )
    assert tail_stream.status_code == 200
    tail_frames = _parse_sse_frames(tail_stream.text)
    assert [f.get("event") for f in tail_frames] == ["task_status"]
