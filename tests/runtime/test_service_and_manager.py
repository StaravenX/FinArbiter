"""单机投研任务运行时服务与 TaskManager 单元测试。"""

from __future__ import annotations

import asyncio
import time

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import select

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import ArchiveReceiptStatus, DispatchResponse, DispatchStreamEvent
from fin_arbiter.core.execution import get_current_execution_context
from fin_arbiter.records.models import ResearchArchive
from fin_arbiter.runtime.manager import TaskManager
from fin_arbiter.runtime.models import TaskStatus
from fin_arbiter.runtime.schema import TaskCreateRequest
from fin_arbiter.runtime.service import (
    TaskPayloadConflictError,
    claim_pending_task,
    create_research_task,
    fetch_task_batch_and_status,
    finish_task_success,
    finish_task_terminal,
    get_research_task,
    get_task_events,
    get_task_max_seq,
    reap_stale_running_tasks,
    record_task_event,
    request_task_cancellation,
)
from tests.agent.conftest import BindableFakeChatModel


def test_create_task_idempotency_and_conflict(db_session):
    """验证幂等键重放复用与参数冲突拒绝。"""
    req = TaskCreateRequest(query="分析贵州茅台", idempotency_key="k-1")
    task1, is_new1 = create_research_task(db_session, req)
    assert is_new1 is True
    assert task1.status == TaskStatus.PENDING.value

    task2, is_new2 = create_research_task(db_session, req)
    assert is_new2 is False
    assert task2.id == task1.id

    with pytest.raises(TaskPayloadConflictError, match="不一致"):
        create_research_task(
            db_session,
            TaskCreateRequest(query="分析五粮液", idempotency_key="k-1"),
        )


def test_finish_task_success_atomic_archive_and_fallback(db_session):
    """验证成功终态同事务提交档案，归档异常时降级保存 FAILED 凭据但不丢失结果。"""
    task_ok, _ = create_research_task(
        db_session,
        TaskCreateRequest(query="查 600519", idempotency_key="k-ok", archive=True),
    )
    assert claim_pending_task(db_session, task_ok.id) is not None
    resp_ok = DispatchResponse(query="查 600519", answer="买入结论")

    def _save_ok(sess, resp):
        from datetime import UTC, datetime

        from fin_arbiter.records.archives import save_research_archive

        now = datetime.now(UTC)
        return save_research_archive(
            session=sess,
            query="查 600519",
            request_payload=task_ok.request_payload,
            response=resp,
            started_at=now,
            completed_at=now,
        )

    assert finish_task_success(
        db_session,
        task_ok.id,
        result_obj=resp_ok,
        complete_seq=1,
        complete_stage="评估总结",
        complete_event="complete",
        complete_message="完成",
        archive_fn=_save_ok,
    )
    refreshed_ok = get_research_task(db_session, task_ok.id)
    assert refreshed_ok.status == TaskStatus.SUCCEEDED.value
    assert refreshed_ok.result_payload["archive"]["status"] == ArchiveReceiptStatus.SAVED.value
    assert db_session.scalar(select(ResearchArchive)) is not None

    # 模拟归档阶段异常回滚，仍能降级记录 FAILED 凭据并提交任务 SUCCEEDED
    task_fb, _ = create_research_task(
        db_session,
        TaskCreateRequest(query="查 000858", idempotency_key="k-fb", archive=True),
    )
    assert claim_pending_task(db_session, task_fb.id) is not None
    resp_fb = DispatchResponse(query="查 000858", answer="观望结论")

    def _save_fail(_sess, _resp):
        raise RuntimeError("archive disk full")

    assert finish_task_success(
        db_session,
        task_fb.id,
        result_obj=resp_fb,
        complete_seq=1,
        complete_stage="评估总结",
        complete_event="complete",
        complete_message="完成",
        archive_fn=_save_fail,
    )
    refreshed_fb = get_research_task(db_session, task_fb.id)
    assert refreshed_fb.status == TaskStatus.SUCCEEDED.value
    assert refreshed_fb.result_payload["archive"]["status"] == ArchiveReceiptStatus.FAILED.value


def test_reap_stale_running_tasks_and_terminal_guard(db_session):
    """验证启动收敛遗留任务，以及终态任务不被取消或失败覆盖。"""
    t_run, _ = create_research_task(db_session, TaskCreateRequest(query="q1", idempotency_key="r1"))
    t_canc, _ = create_research_task(db_session, TaskCreateRequest(query="q2", idempotency_key="r2"))
    claim_pending_task(db_session, t_run.id)
    claim_pending_task(db_session, t_canc.id)
    request_task_cancellation(db_session, t_canc.id)

    reaped = reap_stale_running_tasks(db_session)
    assert set(reaped) == {t_run.id, t_canc.id}

    t1 = get_research_task(db_session, t_run.id)
    t2 = get_research_task(db_session, t_canc.id)
    assert t1.status == TaskStatus.INTERRUPTED.value
    assert t1.stop_reason == "PROCESS_RESTART"
    assert t2.status == TaskStatus.CANCELLED.value
    assert t2.stop_reason == "USER_CANCELLED"

    assert (
        finish_task_terminal(
            db_session,
            t_canc.id,
            target_status=TaskStatus.FAILED,
            error_message="不应覆盖",
        )
        is False
    )


def test_events_cursor_and_record_guard(db_session):
    """验证事件按 seq 查询以及已取消任务禁止继续落盘事件。"""
    t, _ = create_research_task(db_session, TaskCreateRequest(query="q", idempotency_key="ev-1"))
    claim_pending_task(db_session, t.id)
    assert record_task_event(db_session, t.id, seq=1, stage="s1", event="think", message="m1") is not None
    assert get_task_max_seq(db_session, t.id) == 1

    request_task_cancellation(db_session, t.id)
    assert record_task_event(db_session, t.id, seq=2, stage="s2", event="tool_start", message="m2") is None

    events = get_task_events(db_session, t.id)
    assert [e.seq for e in events] == [1]
    batch = fetch_task_batch_and_status(db_session, t.id, after_seq=0)
    assert batch is not None
    assert len(batch[0]) == 1
    assert batch[1] == TaskStatus.CANCELLING.value


@pytest.mark.asyncio
async def test_task_manager_success_and_budget_exhaustion(sqlite_session_factory):
    """验证 TaskManager 后台执行成功流转及模型调用超预算拦截。"""
    model = BindableFakeChatModel(messages=iter([AIMessage(content="茅台经营稳健。")]))
    dispatcher = DispatcherAgent(model=model)
    manager = TaskManager()
    manager.configure(session_factory=sqlite_session_factory, dispatcher=dispatcher)

    with sqlite_session_factory() as sess:
        t_ok, _ = create_research_task(
            sess,
            TaskCreateRequest(query="分析茅台", idempotency_key="mgr-ok"),
        )
    async_task = await manager.submit_task(t_ok.id)
    await async_task

    with sqlite_session_factory() as sess:
        done_task = get_research_task(sess, t_ok.id)
        events = get_task_events(sess, t_ok.id)
        assert done_task.status == TaskStatus.SUCCEEDED.value
        assert done_task.model_calls_count == 1
        assert "茅台经营稳健" in done_task.result_payload["answer"]
        assert events[-1].event == "complete"

    # 模拟超出预算触发 BudgetExhaustedError
    class _BudgetDispatcher:
        async def stream_chat(self, **_kwargs):
            ctx = get_current_execution_context()
            assert ctx is not None
            ctx.reserve_model_call()
            ctx.reserve_model_call()
            yield DispatchStreamEvent(event="think", stage="s", message="never")

    budget_manager = TaskManager()
    budget_manager.configure(session_factory=sqlite_session_factory, dispatcher=_BudgetDispatcher())  # type: ignore[arg-type]
    with sqlite_session_factory() as sess:
        t_bad, _ = create_research_task(
            sess,
            TaskCreateRequest(query="预算超限测试", idempotency_key="mgr-budget", max_model_calls=1),
        )
    t_exec = await budget_manager.submit_task(t_bad.id)
    await t_exec

    with sqlite_session_factory() as sess:
        failed = get_research_task(sess, t_bad.id)
        assert failed.status == TaskStatus.FAILED.value
        assert failed.stop_reason == "BUDGET_EXHAUSTED"


@pytest.mark.asyncio
async def test_task_manager_cancel_and_shutdown_interrupts(sqlite_session_factory):
    """验证运行中主动取消标为 CANCELLED，而停机收尾标为 INTERRUPTED (SHUTDOWN)。"""
    started_event = asyncio.Event()

    class _SlowDispatcher:
        async def stream_chat(self, **_kwargs):
            yield DispatchStreamEvent(event="think", stage="意图研判", message="开始分析")
            started_event.set()
            await asyncio.sleep(10.0)
            yield DispatchStreamEvent(event="complete", stage="完成", message="done")

    manager = TaskManager()
    manager.configure(session_factory=sqlite_session_factory, dispatcher=_SlowDispatcher())  # type: ignore[arg-type]

    # 1. 主动取消
    with sqlite_session_factory() as sess:
        t_cancel, _ = create_research_task(
            sess,
            TaskCreateRequest(query="取消测试", idempotency_key="mgr-cancel"),
        )
    await manager.submit_task(t_cancel.id)
    await asyncio.wait_for(started_event.wait(), timeout=2.0)

    with sqlite_session_factory() as sess:
        request_task_cancellation(sess, t_cancel.id)
    assert await manager.cancel_task(t_cancel.id) is True

    # 等待任务协程结束
    deadline = time.monotonic() + 2.0
    while manager.running_count > 0 and time.monotonic() < deadline:
        await asyncio.sleep(0.02)

    with sqlite_session_factory() as sess:
        cancelled_row = get_research_task(sess, t_cancel.id)
        assert cancelled_row.status == TaskStatus.CANCELLED.value
        assert cancelled_row.stop_reason == "USER_CANCELLED"

    # 2. 停机中断（不能误标为 USER_CANCELLED）
    started_event.clear()
    with sqlite_session_factory() as sess:
        t_shut, _ = create_research_task(
            sess,
            TaskCreateRequest(query="停机测试", idempotency_key="mgr-shutdown"),
        )
    await manager.submit_task(t_shut.id)
    await asyncio.wait_for(started_event.wait(), timeout=2.0)

    await manager.shutdown(timeout=2.0)
    assert manager.running_count == 0
    with sqlite_session_factory() as sess:
        shut_row = get_research_task(sess, t_shut.id)
        assert shut_row.status == TaskStatus.INTERRUPTED.value
        assert shut_row.stop_reason == "INTERRUPTED"


@pytest.mark.asyncio
async def test_task_manager_startup_reaps_stale_and_resumes_pending(sqlite_session_factory):
    """验证服务重启启动时收敛遗留 RUNNING 任务为 INTERRUPTED 并拉起 PENDING 任务。"""
    with sqlite_session_factory() as sess:
        t_stale, _ = create_research_task(
            sess,
            TaskCreateRequest(query="崩溃残留", idempotency_key="startup-stale"),
        )
        claim_pending_task(sess, t_stale.id)
        t_pending, _ = create_research_task(
            sess,
            TaskCreateRequest(query="排队待跑", idempotency_key="startup-pending"),
        )

    model = BindableFakeChatModel(messages=iter([AIMessage(content="重启拉起完成。")]))
    manager = TaskManager()
    manager.configure(
        session_factory=sqlite_session_factory,
        dispatcher=DispatcherAgent(model=model),
    )
    await manager.startup()

    deadline = time.monotonic() + 2.0
    while manager.running_count > 0 and time.monotonic() < deadline:
        await asyncio.sleep(0.02)

    with sqlite_session_factory() as sess:
        stale_row = get_research_task(sess, t_stale.id)
        pending_row = get_research_task(sess, t_pending.id)
        assert stale_row.status == TaskStatus.INTERRUPTED.value
        assert stale_row.stop_reason == "PROCESS_RESTART"
        assert pending_row.status == TaskStatus.SUCCEEDED.value
