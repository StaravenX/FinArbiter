"""LangGraph 持久化会话检查点、多轮记忆与中断续聊单元测试。"""

from __future__ import annotations

import asyncio
import time
import uuid
from decimal import Decimal
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import Field

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.records.schema import AccountPositionsSnapshot
from fin_arbiter.runtime.checkpointer import SqlAlchemyCheckpointSaver, get_thread_messages
from fin_arbiter.runtime.manager import TaskManager, get_task_manager
from fin_arbiter.runtime.models import TaskStatus
from fin_arbiter.runtime.schema import TaskCreateRequest
from fin_arbiter.runtime.service import (
    create_research_task,
    get_research_task,
    request_task_cancellation,
)
from tests.agent.conftest import BindableFakeChatModel


class _RecordingFakeChatModel(BindableFakeChatModel):
    """记录每轮实际收到消息列表的测试假模型。"""

    recorded_inputs: list[list[object]] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.recorded_inputs.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@pytest.mark.asyncio
async def test_sqlalchemy_checkpointer_multi_turn_persists_across_instances(
    sqlite_session_factory,
):
    """验证跨新实例与新 Saver 的多轮上下文持久化，并安全剥离结构化 artifact。"""
    saver_turn1 = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    snap = AccountPositionsSnapshot(
        account_id=uuid.uuid4(),
        account_name="模拟盘",
        mode="SIMULATION",
        account_version=1,
        cash=Decimal(100000),
        positions=[],
        total_market_value=Decimal(0),
        total_equity=Decimal(100000),
        valuation_complete=True,
    )

    async def _fake_positions() -> tuple[str, AccountPositionsSnapshot]:
        return "账户现金 100000 元，零持仓。", snap

    pos_tool = StructuredTool.from_function(
        coroutine=_fake_positions,
        name="get_account_positions",
        description="读取账户持仓",
        response_format="content_and_artifact",
    )

    m1 = _RecordingFakeChatModel(
        recorded_inputs=[],
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "get_account_positions",
                            "args": {},
                            "id": "call_pos_1",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="当前账户可用现金 100000 元。"),
            ]
        ),
    )
    agent1 = DispatcherAgent(model=m1, tools=[pos_tool], checkpointer=saver_turn1)
    res1 = await agent1.chat_async("看看我的持仓", thread_id="thread-multi-1")
    assert res1.artifacts.account_positions is not None
    assert res1.artifacts.account_positions.cash == Decimal(100000)

    # 模拟重启：全新 Saver + 全新 DispatcherAgent 实例，仅传同一 thread_id 不传 history
    saver_turn2 = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    m2 = _RecordingFakeChatModel(
        recorded_inputs=[],
        messages=iter([AIMessage(content="结合刚才的 100000 元现金，可分批建仓。")]),
    )
    agent2 = DispatcherAgent(model=m2, tools=[pos_tool], checkpointer=saver_turn2)
    res2 = await agent2.chat_async("那我能买多少？", thread_id="thread-multi-1")

    assert "100000" in res2.answer
    seen_msgs = m2.recorded_inputs[0]
    assert any(isinstance(m, HumanMessage) and "看看我的持仓" in m.content for m in seen_msgs)
    assert any(isinstance(m, ToolMessage) and "100000" in m.content for m in seen_msgs)
    assert any(isinstance(m, HumanMessage) and "那我能买多少" in m.content for m in seen_msgs)

    persisted = get_thread_messages("thread-multi-1", session_factory=sqlite_session_factory)
    roles = [item["role"] for item in persisted]
    assert roles == ["user", "assistant", "tool", "assistant", "user", "assistant"]


@pytest.mark.asyncio
async def test_mid_tool_cancel_then_continue_preserves_context_and_repairs_dangling_call(
    sqlite_session_factory,
):
    """验证任务在工具执行中途被取消后，同 thread_id 发送“继续”能自动修补悬空 tool_call 并携带前序上下文。"""
    tool_started = asyncio.Event()

    async def _slow_lookup(keyword: str) -> tuple[str, list[dict[str, str]]]:
        if keyword == "五粮液":
            tool_started.set()
            await asyncio.sleep(10.0)
        return f"查询 {keyword} 结果: 600519", [{"stock_code": "600519", "stock_name": keyword}]

    lookup_tool = StructuredTool.from_function(
        coroutine=_slow_lookup,
        name="resolve_stock_code",
        description="查询代码",
        response_format="content_and_artifact",
    )

    saver = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    m1 = _RecordingFakeChatModel(
        recorded_inputs=[],
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "resolve_stock_code",
                            "args": {"keyword": "茅台"},
                            "id": "tc_done",
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "resolve_stock_code",
                            "args": {"keyword": "五粮液"},
                            "id": "tc_interrupted",
                            "type": "tool_call",
                        }
                    ],
                ),
            ]
        ),
    )

    manager = TaskManager()
    manager.configure(
        session_factory=sqlite_session_factory,
        dispatcher=DispatcherAgent(model=m1, tools=[lookup_tool], checkpointer=saver),
    )

    with sqlite_session_factory() as sess:
        t1, _ = create_research_task(
            sess,
            TaskCreateRequest(
                query="查茅台和五粮液",
                idempotency_key="cont-1",
                thread_id="conv-cancel-continue",
            ),
        )

    await manager.submit_task(t1.id)
    await asyncio.wait_for(tool_started.wait(), timeout=2.0)

    # 在第 2 个工具执行中途主动取消
    with sqlite_session_factory() as sess:
        request_task_cancellation(sess, t1.id)
    assert await manager.cancel_task(t1.id) is True

    deadline = time.monotonic() + 2.0
    while manager.running_count > 0 and time.monotonic() < deadline:
        await asyncio.sleep(0.02)

    with sqlite_session_factory() as sess:
        t1_row = get_research_task(sess, t1.id)
        assert t1_row.status == TaskStatus.CANCELLED.value

    # 用户发送“继续”，复用同一 thread_id
    m2 = _RecordingFakeChatModel(
        recorded_inputs=[],
        messages=iter([AIMessage(content="已基于前序茅台查询结果继续完成分析。")]),
    )
    manager.configure(
        session_factory=sqlite_session_factory,
        dispatcher=DispatcherAgent(model=m2, tools=[lookup_tool], checkpointer=saver),
    )

    with sqlite_session_factory() as sess:
        t2, _ = create_research_task(
            sess,
            TaskCreateRequest(
                query="继续",
                idempotency_key="cont-2",
                thread_id="conv-cancel-continue",
            ),
        )

    t2_exec = await manager.submit_task(t2.id)
    await t2_exec

    with sqlite_session_factory() as sess:
        t2_row = get_research_task(sess, t2.id)
        assert t2_row.status == TaskStatus.SUCCEEDED.value
        assert "继续完成分析" in t2_row.result_payload["answer"]

    # 校验 LLM 在第 2 轮收到了第 1 个工具真实结果 + 第 2 个工具自动补全的中断 ToolMessage + “继续”
    seen_turn2 = m2.recorded_inputs[0]
    tool_msgs = [m for m in seen_turn2 if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2
    assert any(m.tool_call_id == "tc_done" and "600519" in m.content for m in tool_msgs)
    assert any(m.tool_call_id == "tc_interrupted" and "中断" in m.content for m in tool_msgs)
    assert any(isinstance(m, HumanMessage) and m.content == "继续" for m in seen_turn2)


def test_tasks_api_thread_filter_messages_and_delete(portfolio_client, sqlite_session_factory):
    """验证 /api/v1/tasks 支持 thread_id 透传、按线程筛选及读写/清空会话历史接口。"""
    saver = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    engine = MagicMock()
    engine.resolve_stock_code.return_value = [
        {"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1680.0, "industry": "白酒"}
    ]
    model = BindableFakeChatModel(messages=iter([AIMessage(content="已记录对话上下文。")]))
    manager = get_task_manager()
    manager.configure(
        session_factory=sqlite_session_factory,
        dispatcher=DispatcherAgent(
            model=model,
            tool_executor=DispatchToolExecutor(screener_engine=engine),
            checkpointer=saver,
        ),
    )

    try:
        resp = portfolio_client.post(
            "/api/v1/tasks",
            json={
                "query": "聊聊茅台",
                "idempotency_key": "thread-api-1",
                "thread_id": "ui-session-1",
            },
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["thread_id"] == "ui-session-1"
        task_id = body["task_id"]

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            r = portfolio_client.get(f"/api/v1/tasks/{task_id}")
            if r.json()["status"] == TaskStatus.SUCCEEDED.value:
                break
            time.sleep(0.02)

        filtered = portfolio_client.get("/api/v1/tasks?thread_id=ui-session-1")
        assert filtered.status_code == 200
        assert filtered.json()["total"] == 1
        assert filtered.json()["items"][0]["thread_id"] == "ui-session-1"

        empty_filtered = portfolio_client.get("/api/v1/tasks?thread_id=other-session")
        assert empty_filtered.status_code == 200
        assert empty_filtered.json()["total"] == 0

        msgs_resp = portfolio_client.get("/api/v1/tasks/threads/ui-session-1/messages")
        assert msgs_resp.status_code == 200
        msgs_data = msgs_resp.json()
        assert msgs_data["thread_id"] == "ui-session-1"
        assert [m["role"] for m in msgs_data["messages"]] == ["user", "assistant"]
        snapshot = msgs_data["context_window"]
        assert snapshot["estimated_input_tokens"] > 0
        assert snapshot["input_limit_tokens"] > 0
        result = portfolio_client.get(f"/api/v1/tasks/{task_id}/result").json()
        assert result["result"]["context_window"] == snapshot
        other = portfolio_client.get("/api/v1/tasks/threads/other-session/messages").json()
        assert other["context_window"] is None

        del_resp = portfolio_client.delete("/api/v1/tasks/threads/ui-session-1")
        assert del_resp.status_code == 204

        after_del = portfolio_client.get("/api/v1/tasks/threads/ui-session-1/messages")
        assert after_del.status_code == 200
        assert after_del.json()["messages"] == []
        assert after_del.json()["context_window"] is None
    finally:
        manager.configure(session_factory=None, dispatcher=None)
