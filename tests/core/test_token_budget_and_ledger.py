"""全链路 Token 估算器、上下文预算与用量账本单元测试。"""

from __future__ import annotations

import asyncio
import contextvars
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy.orm import Session

from fin_arbiter.agent.dispatcher import SYSTEM_PROMPT, DispatcherAgent, _context_window
from fin_arbiter.agent.schema import DispatchArtifacts, DispatchResponse
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import (
    BudgetExhaustedError,
    ExecutionContext,
    execution_context_scope,
    execution_stage_scope,
)
from fin_arbiter.core.llm import chat_completion, generate_structured_output
from fin_arbiter.core.token_budget import (
    ContextBudget,
    ContextWindowSnapshot,
    TokenUsageLedger,
    TokenUsageSummary,
    estimate_messages_tokens,
    estimate_model_input_tokens,
    estimate_text_tokens,
    estimate_tool_definitions_tokens,
    extract_usage_from_message,
)
from fin_arbiter.records.archives import get_research, save_research_archive
from fin_arbiter.research.debate.schema import DebateMemo
from fin_arbiter.research.screener.schema import ScreenerStrategy, ScreeningResult
from tests.agent.conftest import BindableFakeChatModel


def test_estimate_text_and_messages_tokens():
    assert estimate_text_tokens(None) == 0
    assert estimate_text_tokens("") == 0
    assert estimate_messages_tokens([]) == 0

    base_count = estimate_text_tokens("贵州茅台 600519 PE(TTM)=25.3")
    assert base_count > 0
    assert estimate_text_tokens("贵州茅台 600519", safety_margin=1.1) >= estimate_text_tokens(
        "贵州茅台 600519"
    )

    # 原始文本包含 tiktoken 保留标记时不抛异常
    special_text = "前文 <|endoftext|> 中间 <|im_start|> 后文"
    assert estimate_text_tokens(special_text) > 0

    msgs = [
        HumanMessage(content=[{"type": "text", "text": "分析 600519"}, {"type": "thinking", "thinking": "核对估值"}]),
        AIMessage(
            content="",
            additional_kwargs={"reasoning_content": "先调用联网检索补充事实"},
            tool_calls=[{"id": "tc-1", "name": "web_search", "args": {"query": "贵州茅台"}}],
        ),
        ToolMessage(content="检索完成", tool_call_id="tc-1", name="web_search"),
        {"role": "assistant", "content": "结论如下", "tool_calls": [{"name": "t", "arguments": '{"a": 1}'}]},
    ]
    msg_tokens = estimate_messages_tokens(msgs)
    assert msg_tokens > base_count
    assert estimate_messages_tokens(msgs, safety_margin=1.2) >= msg_tokens


def test_context_budget_calculations():
    budget = ContextBudget(window_tokens=64000, output_reserve_tokens=4000, safety_ratio=0.8)
    assert budget.input_limit == 60000
    assert budget.soft_limit == 48000
    assert budget.remaining(10000) == 50000
    assert budget.remaining(70000) == 0
    assert budget.exceeds_soft_limit(48000) is False
    assert budget.exceeds_soft_limit(48001) is True


def test_extract_usage_from_message_variants():
    assert extract_usage_from_message(None) == (None, None, None)

    lc_msg = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 120,
            "output_tokens": 45,
            "total_tokens": 165,
            "input_token_details": {"cache_read": 80},
        },
    )
    assert extract_usage_from_message(lc_msg) == (120, 45, 80)

    openai_msg = AIMessage(
        content="ok",
        response_metadata={
            "token_usage": {
                "prompt_tokens": 200,
                "completion_tokens": 50,
                "prompt_tokens_details": {"cached_tokens": 64},
            }
        },
    )
    assert extract_usage_from_message(openai_msg) == (200, 50, 64)

    deepseek_msg = {
        "response_metadata": {
            "usage": {
                "prompt_tokens": 300,
                "completion_tokens": 60,
                "prompt_cache_hit_tokens": 192,
            }
        }
    }
    assert extract_usage_from_message(deepseek_msg) == (300, 60, 192)

    missing_msg = AIMessage(content="no usage")
    assert extract_usage_from_message(missing_msg) == (None, None, None)

    bad_bool_msg = {
        "usage_metadata": {"input_tokens": True, "output_tokens": -5, "total_tokens": 0},
    }
    assert extract_usage_from_message(bad_bool_msg) == (None, None, None)


@pytest.mark.asyncio
async def test_execution_context_stage_propagation_and_thread_safe_ledger():
    ctx = ExecutionContext(task_id="t-concurrent")

    def _worker(idx: int) -> None:
        ctx.record_token_usage(
            input_tokens=100 + idx,
            output_tokens=20,
            cached_tokens=10,
            estimated_input_tokens=110,
            estimated_output_tokens=25,
        )

    with execution_context_scope(ctx), execution_stage_scope("analysts"):
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(contextvars.copy_context().run, _worker, i) for i in range(4)]
            for fut in futures:
                fut.result()

        with execution_stage_scope("web_search"):
            await asyncio.to_thread(
                lambda: ctx.record_token_usage(
                    input_tokens=None,
                    output_tokens=None,
                    cached_tokens=None,
                    estimated_input_tokens=50,
                    estimated_output_tokens=15,
                )
            )

    summary = ctx.export_token_usage()
    assert summary.total_calls == 5
    assert summary.input_tokens == 406
    assert summary.output_tokens == 80
    assert summary.total_tokens == 486
    assert summary.effective_input_tokens == 456
    assert summary.effective_output_tokens == 95
    assert summary.cached_tokens == 40
    assert summary.unknown_usage_calls == 1
    assert summary.by_stage["analysts"].calls == 4
    assert summary.by_stage["web_search"].unknown_usage_calls == 1

    # 部分仅有输入缺少输出时，total_tokens 必须保持未知 (None)
    ledger = TokenUsageLedger()
    ledger.record_call(
        stage="s1",
        input_tokens=10,
        output_tokens=None,
        cached_tokens=None,
        estimated_input_tokens=10,
        estimated_output_tokens=5,
    )
    partial = ledger.export_summary()
    assert partial.input_tokens == 10
    assert partial.output_tokens is None
    assert partial.total_tokens is None
    assert partial.effective_input_tokens == 10
    assert partial.effective_output_tokens == 5


def test_llm_helpers_record_real_and_retry_token_usage():
    valid_memo = DebateMemo(
        stock_code="600519",
        bullish_arguments=["基本面稳健"],
        bearish_arguments=["估值承压"],
        consensus_strengths=["护城河深"],
        consensus_risk_factors=["需求波动"],
        key_disagreements=["估值锚定"],
        dominant_side="BALANCED",
        debate_verdict="保持跟踪",
    )
    bad_raw = AIMessage(
        content="",
        usage_metadata={"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
    )
    good_raw = AIMessage(
        content="ok",
        usage_metadata={
            "input_tokens": 140,
            "output_tokens": 60,
            "total_tokens": 200,
            "input_token_details": {"cache_read": 50},
        },
    )

    mock_model = MagicMock()
    structured = MagicMock()
    mock_model.with_structured_output.return_value = structured
    structured.invoke.side_effect = [
        {"raw": bad_raw, "parsed": None, "parsing_error": ValueError("schema error")},
        {"raw": good_raw, "parsed": valid_memo, "parsing_error": None},
    ]

    ctx = ExecutionContext(task_id="t-retry-usage")
    with execution_context_scope(ctx), execution_stage_scope("judgement"):
        memo = generate_structured_output(
            system_prompt="你是风控官",
            user_prompt="评估 600519",
            response_model=DebateMemo,
            model=mock_model,
        )
    assert memo.stock_code == "600519"

    summary = ctx.export_token_usage()
    assert summary.total_calls == 2
    assert summary.total_retries == 1
    assert summary.input_tokens == 240
    assert summary.output_tokens == 80
    assert summary.total_tokens == 320
    assert summary.cached_tokens == 50
    assert summary.by_stage["judgement"].calls == 2
    assert summary.by_stage["judgement"].retries == 1
    assert summary.estimated_input_tokens > 0

    text_model = MagicMock()
    text_model.invoke.side_effect = [
        AIMessage(content="   ", usage_metadata={"input_tokens": 30, "output_tokens": 1, "total_tokens": 31}),
        AIMessage(content="最终结论", usage_metadata={"input_tokens": 30, "output_tokens": 12, "total_tokens": 42}),
    ]
    text_ctx = ExecutionContext(task_id="t-chat-retry")
    with execution_context_scope(text_ctx), execution_stage_scope("debate"):
        text = chat_completion("sys", "usr", model=text_model)
    assert text == "最终结论"
    text_summary = text_ctx.export_token_usage()
    assert text_summary.total_calls == 2
    assert text_summary.total_retries == 1
    assert text_summary.by_stage["debate"].input_tokens == 60
    assert text_summary.by_stage["debate"].output_tokens == 13


@pytest.mark.asyncio
async def test_dispatcher_checks_window_before_charging_model_call(monkeypatch):
    query = "分析" * 1200
    dispatcher = DispatcherAgent(model=BindableFakeChatModel(messages=iter([AIMessage(content="OK")])))
    messages = [{"role": "system", "content": SYSTEM_PROMPT}, HumanMessage(content=query)]
    required = _context_window(messages, dispatcher.tools).estimated_input_tokens
    assert required > estimate_messages_tokens(messages)
    reserve = ContextBudget().output_reserve_tokens
    ctx = ExecutionContext(task_id="window")
    with execution_context_scope(ctx):
        monkeypatch.setattr(settings, "context_window_tokens", required + reserve - 1)
        with pytest.raises(BudgetExhaustedError, match=f"预计需要 {required} Token"):
            await dispatcher.chat_async(query)
        assert ctx.usage.model_calls == 0
        monkeypatch.setattr(settings, "context_window_tokens", required + reserve)
        response = await dispatcher.chat_async(query)
        assert ctx.usage.model_calls == 1
        assert response.context_window.input_limit_tokens == required
        assert response.context_window.estimated_input_tokens > required


@pytest.mark.asyncio
async def test_dispatcher_records_token_usage_without_outer_context():
    screener_pipeline = MagicMock()

    def _fake_screener_run(user_query: str, **_kwargs) -> ScreeningResult:
        # 模拟下游选股流水线内部使用 chat_completion 并归属到 screener 阶段
        chat_model = MagicMock()
        chat_model.invoke.return_value = AIMessage(
            content="筛选逻辑已生成",
            usage_metadata={"input_tokens": 80, "output_tokens": 25, "total_tokens": 105},
        )
        text = chat_completion("sys", user_query, model=chat_model)
        assert text == "筛选逻辑已生成"
        return ScreeningResult(
            user_query=user_query,
            strategy=ScreenerStrategy(strategy_name="低估值策略"),
            summary="命中 0 只标的",
        )

    screener_pipeline.run.side_effect = _fake_screener_run

    fake_model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="先执行选股筛选",
                    tool_calls=[{"id": "call-sc", "name": "filter_stocks", "args": {"query": "低估值"}}],
                    usage_metadata={"input_tokens": 150, "output_tokens": 30, "total_tokens": 180},
                ),
                AIMessage(
                    content="已完成筛选与梳理。",
                    usage_metadata={"input_tokens": 210, "output_tokens": 40, "total_tokens": 250},
                ),
            ]
        )
    )
    executor = DispatchToolExecutor(screener_pipeline=screener_pipeline)
    dispatcher = DispatcherAgent(model=fake_model, tool_executor=executor)

    response = await dispatcher.chat_async(user_query="筛选低估值标的")
    assert response.token_usage is not None
    assert response.token_usage.total_calls == 3
    assert response.token_usage.input_tokens == 440
    assert response.token_usage.output_tokens == 95
    assert response.token_usage.total_tokens == 535
    assert response.token_usage.by_stage["dispatcher"].calls == 2
    assert response.token_usage.by_stage["dispatcher"].estimated_input_tokens > 0
    assert response.token_usage.by_stage["screener"].calls == 1
    assert response.token_usage.by_stage["screener"].input_tokens == 80


def test_archive_persists_token_usage_in_model_info(db_session: Session):
    now = datetime(2026, 12, 8, 12, 0, tzinfo=UTC)
    usage = TokenUsageSummary(total_calls=2, input_tokens=300, output_tokens=90, total_tokens=390)
    resp_with_usage = DispatchResponse(
        query="测试归档用量",
        answer="结论",
        artifacts=DispatchArtifacts(),
        token_usage=usage,
    )
    saved = save_research_archive(
        session=db_session,
        query="测试归档用量",
        request_payload={"query": "测试归档用量", "archive": True},
        response=resp_with_usage,
        started_at=now - timedelta(seconds=3),
        completed_at=now,
        model_info={"quick_model": "q", "deep_model": "d"},
    )
    detail = get_research(db_session, saved.archive.research_id)
    assert detail is not None
    assert detail.model_info["token_usage"]["total_calls"] == 2
    assert detail.model_info["token_usage"]["total_tokens"] == 390

    resp_without_usage = DispatchResponse(query="无用量", answer="ok")
    saved_plain = save_research_archive(
        session=db_session,
        query="无用量",
        request_payload={"query": "无用量", "archive": True},
        response=resp_without_usage,
        started_at=now - timedelta(seconds=1),
        completed_at=now,
        model_info={"quick_model": "q", "deep_model": "d"},
    )
    detail_plain = get_research(db_session, saved_plain.archive.research_id)
    assert detail_plain is not None
    assert detail_plain.model_info == {"quick_model": "q", "deep_model": "d"}


def test_context_budget_estimation_and_governance_ledger():
    default_budget = ContextBudget()
    assert default_budget.input_limit == 123904
    assert default_budget.soft_limit == 105318
    assert default_budget.effective_recent_target == 32000
    assert default_budget.effective_compaction_output_tokens == 4096

    small_budget = ContextBudget(window_tokens=16000, output_reserve_tokens=4096, safety_ratio=0.85)
    assert small_budget.effective_recent_target < 32000
    assert small_budget.effective_compaction_output_tokens < 4096

    t_tokens = estimate_tool_definitions_tokens(
        [
            {"type": "function", "function": {"name": "tool_a", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "tool_b", "parameters": {"type": "object"}}},
        ]
    )
    assert t_tokens > 0

    sys_msg = SystemMessage(content="sys")
    m1 = HumanMessage(content="查 300724" * 400, id="u1")
    m2 = AIMessage(content="好的，正在分析 300724。", id="a1")
    est = estimate_model_input_tokens(
        messages=[m1, m2],
        system_message=sys_msg,
        tool_tokens=t_tokens,
        budget=default_budget,
    )
    assert est.tool_tokens == t_tokens
    assert est.estimated_input_tokens > t_tokens

    exact_budget = ContextBudget(
        window_tokens=est.estimated_input_tokens + 4096,
        output_reserve_tokens=4096,
    )
    assert estimate_model_input_tokens(
        messages=[m1, m2],
        system_message=sys_msg,
        tool_tokens=t_tokens,
        budget=exact_budget,
    ).exceeds_hard_limit is False

    over_budget = ContextBudget(
        window_tokens=est.estimated_input_tokens + 4096 - 1,
        output_reserve_tokens=4096,
    )
    assert estimate_model_input_tokens(
        messages=[m1, m2],
        system_message=sys_msg,
        tool_tokens=t_tokens,
        budget=over_budget,
    ).exceeds_hard_limit is True

    ledger = TokenUsageLedger()
    ledger.record_context_governance(folded_groups=2, compacted=True, saved_tokens=1800)
    ledger.record_context_governance(folded_groups=1, compacted=False, saved_tokens=400)
    summary = ledger.export_summary()
    assert summary.folded_tool_groups == 3
    assert summary.compaction_count == 1
    assert summary.saved_input_tokens == 2200


def test_context_window_breakdown_alignment_and_legacy_compat():
    """校验上下文内容分类 Token 总和严格对齐，并兼容旧版最小快照。"""
    from langchain_core.tools import StructuredTool

    def _dummy_tool(code: str) -> str:
        return code

    tools = [
        StructuredTool.from_function(func=_dummy_tool, name="resolve_stock_code", description="查代码"),
        StructuredTool.from_function(func=_dummy_tool, name="web_search", description="搜索资讯"),
    ]
    raw_messages = [
        HumanMessage(content="看看茅台", id="u-old"),
        AIMessage(
            content="",
            tool_calls=[{"id": "tc-1", "name": "resolve_stock_code", "args": {"code": "600519"}}],
            id="ai-1",
        ),
        ToolMessage(content="贵州茅台 600519 现价 1680 元", tool_call_id="tc-1", name="resolve_stock_code", id="t-1"),
        HumanMessage(content="再查最新资讯", id="u-new"),
        AIMessage(
            content="结论已给出。",
            additional_kwargs={"reasoning_content": "先核对价格再查资讯"},
            id="ai-2",
        ),
    ]
    assembled = [
        HumanMessage(content="P0 锚点事实：600519=1680", name="session_p0_facts", id="p0-1"),
        *raw_messages,
    ]
    ledger = TokenUsageLedger()
    ledger.record_call(
        stage="dispatcher",
        input_tokens=1000,
        output_tokens=120,
        cached_tokens=800,
        estimated_input_tokens=1000,
        estimated_output_tokens=120,
    )
    ledger.record_context_governance(folded_groups=1, compacted=True, saved_tokens=640)

    snap = _context_window(
        assembled,
        tools,
        system_message=SystemMessage(content=SYSTEM_PROMPT),
        model_name="deepseek-chat",
        token_usage=ledger.export_summary(),
        raw_messages=raw_messages,
        folded_tool_groups_count=2,
        compaction_count=1,
    )
    assert snap.model_name == "deepseek-chat"
    assert snap.turn_count == 2
    assert snap.tool_call_count == 1
    assert snap.folded_tool_groups == 2
    assert snap.compaction_count == 1
    assert snap.saved_input_tokens == 640
    assert snap.cache_hit_rate == 0.8
    assert snap.total_model_calls == 1
    assert snap.soft_limit_tokens is not None

    assert sum(item.tokens for item in snap.by_category) == snap.estimated_input_tokens
    cat_keys = {item.key for item in snap.by_category}
    assert {
        "system_prompt",
        "tool_definitions",
        "anchors_and_summary",
        "user_messages",
        "tool_results",
        "assistant_thinking",
        "assistant_reply",
    } <= cat_keys

    # 向下兼容仅含旧两字段的历史快照 JSON
    legacy = ContextWindowSnapshot.model_validate(
        {"estimated_input_tokens": 1200, "input_limit_tokens": 123904}
    )
    assert legacy.by_category == []
    assert legacy.turn_count == 0
