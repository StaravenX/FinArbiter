"""LangGraph 持久化会话检查点、多轮记忆与中断续聊单元测试。"""

from __future__ import annotations

import asyncio
import time
import uuid
from decimal import Decimal
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import Field

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.records.context import AccountBinding, bound_account_context
from fin_arbiter.records.schema import AccountPositionsSnapshot, AccountValuationPosition
from fin_arbiter.runtime.checkpointer import SqlAlchemyCheckpointSaver, get_thread_messages
from fin_arbiter.runtime.manager import TaskManager, get_task_manager
from fin_arbiter.runtime.models import TaskStatus
from fin_arbiter.runtime.schema import TaskCreateRequest
from fin_arbiter.runtime.service import (
    create_research_task,
    get_research_task,
    request_task_cancellation,
)
from tests.agent.conftest import BindableFakeChatModel, mock_analyst_bundle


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
        assert filtered.json()["items"][0]["query"] == "聊聊茅台"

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

        after_del_tasks = portfolio_client.get("/api/v1/tasks?thread_id=ui-session-1")
        assert after_del_tasks.status_code == 200
        assert after_del_tasks.json()["total"] == 0
    finally:
        manager.configure(session_factory=None, dispatcher=None)


@pytest.mark.asyncio
async def test_multi_stock_follow_up_and_reopen(
    sqlite_session_factory,
):
    """验证 300724/000338 多轮追问、行情与账户版本更新及重启恢复。"""
    base_bundle = mock_analyst_bundle.__wrapped__()
    saver1 = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    acc_1 = uuid.uuid4()
    state = {"price_300724": 100.0, "trade_date": "2026-10-15"}

    def _make_bundle(code: str, price: float, trade_date: str):
        b = base_bundle.model_copy(deep=True)
        b.stock_code = code
        b.technical_fact.stock_code = code
        b.technical_fact.trade_date = trade_date
        b.technical_fact.current_price = price
        b.fundamental_fact.stock_code = code
        b.sentiment_fact.stock_code = code
        b.sentiment_fact.trade_date = trade_date
        b.news_fact.stock_code = code
        b.news_fact.as_of_date = trade_date
        return b

    team = MagicMock()
    team.run_async = AsyncMock(
        side_effect=lambda stock_code, **_kw: _make_bundle(
            stock_code,
            state["price_300724"] if stock_code == "300724" else 18.5,
            state["trade_date"] if stock_code == "300724" else "2026-10-15",
        )
    )
    executor = DispatchToolExecutor(analyst_team=team)

    def _binding(acc_id: uuid.UUID, name: str, ver: int, price: float) -> AccountBinding:
        snap = AccountPositionsSnapshot(
            account_id=acc_id,
            account_name=name,
            mode="SIMULATION",
            account_version=ver,
            cash=Decimal(100000),
            positions=[
                AccountValuationPosition(
                    stock_code="300724",
                    quantity=200,
                    average_cost=Decimal(95),
                    remaining_total_cost=Decimal(19000),
                    current_price=Decimal(str(price)),
                    sellable_shares=200,
                    trade_date=state["trade_date"],
                    quote_source="mock",
                )
            ],
            total_market_value=Decimal(str(price * 200)),
            total_equity=Decimal(100000) + Decimal(str(price * 200)),
            valuation_complete=True,
        )
        return AccountBinding(
            account_id=acc_id,
            account_name=name,
            account_mode="SIMULATION",
            version=ver,
            cash=Decimal(100000),
            snapshot=snap,
        )

    m1 = _RecordingFakeChatModel(
        recorded_inputs=[],
        messages=iter(
            [
                AIMessage(
                    content="先查账户和 300724",
                    tool_calls=[
                        {"name": "get_account_positions", "args": {}, "id": "t_acc1", "type": "tool_call"},
                        {"name": "run_analysts", "args": {"stock_code": "300724"}, "id": "t_300724_1", "type": "tool_call"},
                    ],
                ),
                AIMessage(content="300724 基准价 100.0 元。"),
                AIMessage(
                    content="再查 000338",
                    tool_calls=[
                        {"name": "run_analysts", "args": {"stock_code": "000338"}, "id": "t_000338_1", "type": "tool_call"},
                    ],
                ),
                AIMessage(content="000338 现价 18.5 元。"),
                AIMessage(content="300724(100.0元) 与 000338(18.5元) 对比完成。"),
                AIMessage(
                    content="更新账户版本与 300724 新行情",
                    tool_calls=[
                        {"name": "get_account_positions", "args": {}, "id": "t_acc2", "type": "tool_call"},
                        {"name": "run_analysts", "args": {"stock_code": "300724"}, "id": "t_300724_2", "type": "tool_call"},
                    ],
                ),
                AIMessage(content="300724 已更新至 108.0 元，账户版本 v2。"),
            ]
        ),
    )
    disp1 = DispatcherAgent(model=m1, tool_executor=executor, checkpointer=saver1)
    tid = "multi-stock-session"

    with bound_account_context(_binding(acc_1, "主账户A", 1, 100.0)):
        await disp1.chat_async("研究 300724", thread_id=tid)
        await disp1.chat_async("再研究 000338", thread_id=tid)
        await disp1.chat_async("比较两只股票", thread_id=tid)

    state["price_300724"] = 108.0
    state["trade_date"] = "2026-10-16"
    with bound_account_context(_binding(acc_1, "主账户A", 2, 108.0)):
        await disp1.chat_async("第一只行情和账户更新了，重新核对", thread_id=tid)

    assert len(m1.recorded_inputs[2]) > len(m1.recorded_inputs[1])
    assert [getattr(x, "content", None) for x in m1.recorded_inputs[2][: len(m1.recorded_inputs[1])]] == [
        getattr(x, "content", None) for x in m1.recorded_inputs[1]
    ]

    saver2 = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    cp = saver2.get_tuple({"configurable": {"thread_id": tid}})
    assert cp is not None
    ch = cp.checkpoint["channel_values"]
    assert ch["session_facts"]["stocks"]["300724"]["latest"]["current_price"] == 108.0
    assert ch["session_facts"]["stocks"]["300724"]["by_date"]["2026-10-15"]["current_price"] == 100.0
    assert ch["session_facts"]["account"]["account_version"] == 2
    assert len(get_thread_messages(tid, session_factory=sqlite_session_factory)) == len(ch["messages"])


@pytest.mark.asyncio
async def test_truncate_thread_to_turns_overwrites_regenerated_turn(
    sqlite_session_factory,
):
    """验证按轮次截断检查点会移除目标轮次旧回复并保留前序上下文，重生成后仅保留新回复。"""
    saver = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    m1 = _RecordingFakeChatModel(
        recorded_inputs=[],
        messages=iter(
            [
                AIMessage(content="第一轮回答：茅台估值合理。"),
                AIMessage(content="第二轮旧回答：五粮液偏弱。"),
            ]
        ),
    )
    agent1 = DispatcherAgent(model=m1, tools=[], checkpointer=saver)
    tid = "thread-truncate-regen"
    await agent1.chat_async("分析茅台", thread_id=tid)
    await agent1.chat_async("分析五粮液", thread_id=tid)

    before = get_thread_messages(tid, session_factory=sqlite_session_factory)
    assert [m["content"] for m in before] == [
        "分析茅台",
        "第一轮回答：茅台估值合理。",
        "分析五粮液",
        "第二轮旧回答：五粮液偏弱。",
    ]

    # 回滚到仅保留第 1 轮，再重新生成第 2 轮
    saver.truncate_thread_to_turns(tid, keep_turns=1)
    after_trunc = get_thread_messages(tid, session_factory=sqlite_session_factory)
    assert [m["content"] for m in after_trunc] == [
        "分析茅台",
        "第一轮回答：茅台估值合理。",
    ]

    m2 = _RecordingFakeChatModel(
        recorded_inputs=[],
        messages=iter([AIMessage(content="第二轮新回答：五粮液股息率具吸引力。")]),
    )
    agent2 = DispatcherAgent(model=m2, tools=[], checkpointer=saver)
    res_new = await agent2.chat_async("分析五粮液", thread_id=tid)
    assert "股息率" in res_new.answer

    after_regen = get_thread_messages(tid, session_factory=sqlite_session_factory)
    assert [m["content"] for m in after_regen] == [
        "分析茅台",
        "第一轮回答：茅台估值合理。",
        "分析五粮液",
        "第二轮新回答：五粮液股息率具吸引力。",
    ]
    assert not any("偏弱" in m["content"] for m in after_regen)

    # 截断到 0 轮应清空全部对话
    saver.truncate_thread_to_turns(tid, keep_turns=0)
    assert get_thread_messages(tid, session_factory=sqlite_session_factory) == []


def test_tasks_api_thread_truncate_endpoint_and_active_conflict(
    portfolio_client,
    sqlite_session_factory,
):
    """验证 POST /api/v1/tasks/threads/{thread_id}/truncate 正常截断及运行中任务 409 拦截。"""
    saver = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(content="第一轮答复"),
                AIMessage(content="第二轮旧答复"),
            ]
        )
    )
    manager = get_task_manager()
    manager.configure(
        session_factory=sqlite_session_factory,
        dispatcher=DispatcherAgent(model=model, tools=[], checkpointer=saver),
    )

    try:
        tid = "ui-session-truncate"
        for idx, q in enumerate(["问题一", "问题二"], start=1):
            resp = portfolio_client.post(
                "/api/v1/tasks",
                json={"query": q, "idempotency_key": f"trunc-k-{idx}", "thread_id": tid},
            )
            assert resp.status_code == 202
            task_id = resp.json()["task_id"]
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline:
                if portfolio_client.get(f"/api/v1/tasks/{task_id}").json()["status"] == TaskStatus.SUCCEEDED.value:
                    break
                time.sleep(0.02)

        trunc_resp = portfolio_client.post(
            f"/api/v1/tasks/threads/{tid}/truncate",
            json={"keep_turns": 1},
        )
        assert trunc_resp.status_code == 200
        body = trunc_resp.json()
        assert body["thread_id"] == tid
        assert [m["content"] for m in body["messages"]] == ["问题一", "第一轮答复"]

        # 制造一个未终态任务，验证截断返回 409
        with sqlite_session_factory() as sess:
            create_research_task(
                sess,
                TaskCreateRequest(
                    query="运行中任务",
                    idempotency_key="trunc-active-1",
                    thread_id=tid,
                ),
            )

        conflict_resp = portfolio_client.post(
            f"/api/v1/tasks/threads/{tid}/truncate",
            json={"keep_turns": 0},
        )
        assert conflict_resp.status_code == 409
    finally:
        manager.configure(session_factory=None, dispatcher=None)
