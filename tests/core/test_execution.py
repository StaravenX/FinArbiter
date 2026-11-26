"""核心执行控制上下文与 LLM 预算拦截单元测试。"""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from fin_arbiter.core import llm as llm_module
from fin_arbiter.core.execution import (
    BudgetExhaustedError,
    ExecutionBudget,
    ExecutionBudgetUsage,
    ExecutionContext,
    TaskCancelledError,
    check_execution_active,
    execution_context_scope,
    get_current_execution_context,
)
from fin_arbiter.core.llm import chat_completion, generate_structured_output, get_chat_model
from fin_arbiter.research.debate.schema import DebateMemo


def test_execution_context_cancellation_and_deadline():
    ctx = ExecutionContext(
        task_id="t-1",
        deadline=datetime.now(UTC) - timedelta(seconds=1),
    )
    with pytest.raises(BudgetExhaustedError, match="截止时间"):
        ctx.check_active()

    ctx_cb = ExecutionContext(task_id="t-2", is_cancelled_callback=lambda: True)
    with pytest.raises(TaskCancelledError, match="取消"):
        ctx_cb.check_active()

    ctx_mem = ExecutionContext(task_id="t-3")
    ctx_mem.mark_cancelled()
    with execution_context_scope(ctx_mem):
        assert get_current_execution_context() is ctx_mem
        with pytest.raises(TaskCancelledError):
            check_execution_active()
    assert get_current_execution_context() is None


def test_execution_context_budget_and_callback():
    recorded: list[tuple[int, int]] = []
    ctx = ExecutionContext(
        task_id="t-budget",
        budget=ExecutionBudget(max_model_calls=3, max_retries=1),
        initial_usage=ExecutionBudgetUsage(model_calls=0, retries=0),
        on_budget_consume=lambda calls, retries: recorded.append((calls, retries)),
    )

    ctx.reserve_model_call(retrying=False)
    ctx.reserve_model_call(retrying=True)
    assert recorded == [(1, 0), (2, 1)]

    with pytest.raises(BudgetExhaustedError, match="重试次数达到上限"):
        ctx.reserve_model_call(retrying=True)

    ctx.reserve_model_call(retrying=False)
    with pytest.raises(BudgetExhaustedError, match="调用次数达到上限"):
        ctx.reserve_model_call(retrying=False)


def test_get_chat_model_clamps_timeout_under_execution_context(monkeypatch):
    monkeypatch.setattr(llm_module.settings, "openai_api_key", "k")
    monkeypatch.setattr(llm_module.settings, "quick_model", "m-quick")

    ctx = ExecutionContext(
        task_id="t-timeout",
        deadline=datetime.now(UTC) + timedelta(seconds=12),
    )
    with execution_context_scope(ctx):
        model = get_chat_model(timeout=300.0)
        assert model.request_timeout <= 12.5
        assert model.max_retries == 0


def test_llm_helpers_propagate_execution_control_without_swallowing():
    mock_model = MagicMock()
    structured = MagicMock()
    mock_model.with_structured_output.return_value = structured

    ctx = ExecutionContext(
        task_id="t-llm-budget",
        budget=ExecutionBudget(max_model_calls=1, max_retries=1),
    )
    structured.invoke.return_value = {"raw": None, "parsed": None, "parsing_error": ValueError("bad")}

    with execution_context_scope(ctx), pytest.raises(BudgetExhaustedError):
        generate_structured_output(
            system_prompt="sys",
            user_prompt="usr",
            response_model=DebateMemo,
            model=mock_model,
        )
    assert structured.invoke.call_count == 1

    cancelled_ctx = ExecutionContext(task_id="t-llm-cancel")
    cancelled_ctx.mark_cancelled()
    text_model = MagicMock()
    text_model.invoke.return_value = SimpleNamespace(content="ok")
    with execution_context_scope(cancelled_ctx), pytest.raises(TaskCancelledError):
        chat_completion("sys", "usr", model=text_model)
    text_model.invoke.assert_not_called()
