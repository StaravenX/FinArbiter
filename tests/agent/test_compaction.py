"""Dispatcher 上下文两步治理（确定性折叠、安全边界增量摘要与溢出恢复）单元测试。"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from fin_arbiter.agent.compaction import (
    _choose_kept_start_group,
    is_context_overflow_error,
    prepare_model_context,
)
from fin_arbiter.agent.session_context import (
    assemble_session_messages,
    msg_role,
    msg_tool_call_id,
    msg_tool_calls,
    split_message_groups,
)
from fin_arbiter.core.execution import (
    BudgetExhaustedError,
    ExecutionBudget,
    ExecutionContext,
    execution_context_scope,
)
from fin_arbiter.core.token_budget import ContextBudget, estimate_model_input_tokens
from tests.agent.conftest import BindableFakeChatModel


def _assert_valid_tool_pairing(messages: Sequence[Any]) -> None:
    pending: set[str] = set()
    for msg in messages:
        role = msg_role(msg)
        if role == "assistant":
            assert not pending
            for tc in msg_tool_calls(msg):
                if isinstance(tc, Mapping) and tc.get("id"):
                    pending.add(str(tc["id"]))
        elif role == "tool":
            tc_id = msg_tool_call_id(msg)
            assert tc_id and tc_id in pending
            pending.discard(tc_id)
        else:
            assert not pending
    assert not pending


def _build_large_tool_history(
    turns: int = 4,
    body_repeat: int = 260,
    assistant_repeat: int = 1,
) -> list[object]:
    msgs: list[object] = []
    for idx in range(turns):
        code = "300724" if idx % 2 == 0 else "000338"
        msgs.append(HumanMessage(content=f"第{idx + 1}轮研究 {code}", id=f"u_{idx}"))
        msgs.append(
            AIMessage(
                content="",
                id=f"ai_tc_{idx}",
                tool_calls=[
                    {"name": "web_search", "args": {"query": f"{code} 动态"}, "id": f"tc_ws_{idx}", "type": "tool_call"},
                    {"name": "run_analysts", "args": {"stock_code": code}, "id": f"tc_ana_{idx}", "type": "tool_call"},
                ],
            )
        )
        msgs.append(
            ToolMessage(
                content=f"联网详情 {code}: " + ("行业订单增长与产能扩张明细。" * body_repeat),
                tool_call_id=f"tc_ws_{idx}",
                name="web_search",
                id=f"tm_ws_{idx}",
            )
        )
        msgs.append(
            ToolMessage(
                content=f"【分析师采掘报告: {code}】\n" + ("技术面与基本面详细指标拆解。" * body_repeat),
                tool_call_id=f"tc_ana_{idx}",
                name="run_analysts",
                id=f"tm_ana_{idx}",
            )
        )
        msgs.append(
            AIMessage(
                content=f"第{idx + 1}轮 {code} 阶段结论：" + ("综合估值与资金面分析判断。" * assistant_repeat),
                id=f"ai_done_{idx}",
            )
        )
    msgs.append(HumanMessage(content="比较两只股票", id="u_final"))
    return msgs


@pytest.mark.asyncio
async def test_soft_limit_boundary_and_deterministic_folding():
    sys_msg = SystemMessage(content="系统指令")
    short_msgs = [HumanMessage(content="研究 300724", id="u0"), AIMessage(content="收到。", id="a0")]
    exact_tokens = estimate_model_input_tokens(messages=short_msgs, system_message=sys_msg).estimated_input_tokens

    budget_ok = ContextBudget(window_tokens=16384, output_reserve_tokens=4096, safety_ratio=0.85)
    res_ok = await prepare_model_context(
        messages=short_msgs,
        system_message=sys_msg,
        tools=[],
        tool_tokens=0,
        budget=budget_ok,
    )
    assert res_ok.triggered is False
    assert res_ok.estimated_input_tokens == exact_tokens

    hist_msgs = _build_large_tool_history(turns=3, body_repeat=60)
    raw_tokens = estimate_model_input_tokens(messages=hist_msgs, system_message=sys_msg).estimated_input_tokens
    budget_fold = ContextBudget(
        window_tokens=int((raw_tokens - 150) / 0.85) + 4096,
        output_reserve_tokens=4096,
        safety_ratio=0.85,
    )
    session_facts = {
        "stocks": {"300724": {"latest": {"stock_code": "300724", "as_of_date": "2026-10-16", "current_price": 108.0}}}
    }
    res_fold = await prepare_model_context(
        messages=hist_msgs,
        system_message=sys_msg,
        tools=[],
        tool_tokens=0,
        budget=budget_fold,
        session_facts=session_facts,
    )
    assert res_fold.triggered is True
    assert res_fold.folded_count >= 1
    assert res_fold.summarized is False
    assert res_fold.estimated_input_tokens <= budget_fold.soft_limit
    _assert_valid_tool_pairing(res_fold.messages)
    assert res_fold.messages[0].name == "session_p0_facts"
    assert "108.0" in res_fold.messages[0].content
    folded_str = "\n".join(str(m.content) for m in res_fold.messages)
    assert "call_id=tc_ws_0" in folded_str


@pytest.mark.asyncio
async def test_incremental_summary_p0_preservation_and_ledger():
    sys_msg = SystemMessage(content="系统指令")
    hist_msgs = _build_large_tool_history(turns=4, body_repeat=30, assistant_repeat=195)
    session_facts = {
        "stocks": {
            "300724": {
                "latest": {
                    "stock_code": "300724",
                    "as_of_date": "2026-10-16",
                    "current_price": 108.5,
                    "rating": "BUY",
                    "recommended_position_pct": 15.0,
                }
            }
        }
    }
    budget = ContextBudget(
        window_tokens=20000,
        output_reserve_tokens=4096,
        safety_ratio=0.85,
        recent_raw_target_tokens=3000,
    )
    summary_payload_1 = json.dumps(
        {
            "goal": "对比 300724 与 000338",
            "completed": ["完成前序分析"],
            "pending": ["汇总对比"],
            "evidence_refs": ["300724", "tc_ws_0"],
            "conflicts": [],
            "narrative": "第一轮历史摘要完成。",
        },
        ensure_ascii=False,
    )
    summary_payload_2 = json.dumps(
        {
            "goal": "继续追踪 300724",
            "completed": ["更新指标"],
            "pending": ["最终结论"],
            "evidence_refs": ["300724", "000338"],
            "conflicts": [],
            "narrative": "第二次增量摘要完成。",
        },
        ensure_ascii=False,
    )
    summary_model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(content=summary_payload_1, usage_metadata={"input_tokens": 900, "output_tokens": 120, "total_tokens": 1020}),
                AIMessage(content=summary_payload_2, usage_metadata={"input_tokens": 950, "output_tokens": 130, "total_tokens": 1080}),
            ]
        )
    )

    ctx = ExecutionContext(task_id="test-compaction-ledger")
    with execution_context_scope(ctx):
        res1 = await prepare_model_context(
            messages=hist_msgs,
            system_message=sys_msg,
            tools=[],
            tool_tokens=0,
            budget=budget,
            session_facts=session_facts,
            summary_model=summary_model,
        )
    assert res1.summarized is True
    assert res1.compaction_summary["version"] == 1
    assert res1.estimated_input_tokens < res1.before_input_tokens
    _assert_valid_tool_pairing(res1.messages)
    assert res1.messages[0].name == "session_compaction_summary"
    assert "108.5" in res1.messages[0].content and "BUY" in res1.messages[0].content

    # 同一边界不重复摘要
    with execution_context_scope(ctx):
        res_reuse = await prepare_model_context(
            messages=hist_msgs,
            system_message=sys_msg,
            tools=[],
            tool_tokens=0,
            budget=budget,
            compaction_summary=res1.compaction_summary,
            folded_tool_groups=res1.folded_tool_groups,
            session_facts=session_facts,
            summary_model=summary_model,
        )
    assert res_reuse.summarized is False
    assert res_reuse.compaction_summary["version"] == 1

    # 追加大段新对话触发第二次增量摘要
    extra_msgs = [
        *hist_msgs,
        AIMessage(content="第一轮比较结果：" + ("详情对比。" * 800), id="ai_cmp_1"),
        HumanMessage(content="继续补充 300724 最新动态", id="u_next_1"),
        AIMessage(content="补充完成。" + ("最新结论摘要。" * 1000), id="ai_next_done"),
        HumanMessage(content="最终结论呢？", id="u_final_2"),
    ]
    with execution_context_scope(ctx):
        res2 = await prepare_model_context(
            messages=extra_msgs,
            system_message=sys_msg,
            tools=[],
            tool_tokens=0,
            budget=budget,
            compaction_summary=res1.compaction_summary,
            folded_tool_groups=res1.folded_tool_groups,
            session_facts=session_facts,
            summary_model=summary_model,
        )
    assert res2.summarized is True
    assert res2.compaction_summary["version"] == 2
    _assert_valid_tool_pairing(res2.messages)

    usage = ctx.export_token_usage()
    assert usage.by_stage["dispatcher_compaction"].calls == 2
    assert usage.by_stage["dispatcher_compaction"].input_tokens == 1850


@pytest.mark.asyncio
async def test_summary_fallback_budget_reserve_and_oversized_single_group():
    sys_msg = SystemMessage(content="系统指令")
    hist_msgs = _build_large_tool_history(turns=2, body_repeat=40, assistant_repeat=320)
    budget = ContextBudget(
        window_tokens=16000,
        output_reserve_tokens=4096,
        safety_ratio=0.85,
        recent_raw_target_tokens=2000,
    )

    class _ErrorSummaryModel(BindableFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raise RuntimeError("summary_parse_error")

    res_err = await prepare_model_context(
        messages=hist_msgs,
        system_message=sys_msg,
        tools=[],
        tool_tokens=0,
        budget=budget,
        summary_model=_ErrorSummaryModel(messages=iter([])),
    )
    assert res_err.summarized is False
    assert res_err.failure_reason is not None
    assert res_err.estimated_input_tokens <= budget.input_limit

    # 为主控保留调用额度：仅剩 1 次时不调用摘要模型
    ctx_tight = ExecutionContext(task_id="tight", budget=ExecutionBudget(max_model_calls=2))
    ctx_tight.reserve_model_call()
    with execution_context_scope(ctx_tight):
        res_tight = await prepare_model_context(
            messages=hist_msgs,
            system_message=sys_msg,
            tools=[],
            tool_tokens=0,
            budget=budget,
            summary_model=_ErrorSummaryModel(messages=iter([])),
        )
    assert res_tight.failure_reason == "budget_reserved_for_dispatcher"
    assert ctx_tight.usage.model_calls == 1

    # 单组工具结果超过硬上限时仅折叠模型侧正文，保持配对
    single_big = [
        HumanMessage(content="分析 300724", id="su1"),
        AIMessage(
            content="",
            id="sa1",
            tool_calls=[{"name": "run_analysts", "args": {"stock_code": "300724"}, "id": "stc1", "type": "tool_call"}],
        ),
        ToolMessage(
            content="【分析师采掘报告: 300724】\n" + ("超长明细段落。" * 1500),
            tool_call_id="stc1",
            name="run_analysts",
            id="stm1",
        ),
    ]
    tight_budget = ContextBudget(window_tokens=6000, output_reserve_tokens=2000, safety_ratio=0.85)
    res_single = await prepare_model_context(
        messages=single_big,
        system_message=sys_msg,
        tools=[],
        tool_tokens=0,
        budget=tight_budget,
    )
    assert res_single.estimated_input_tokens <= tight_budget.input_limit
    _assert_valid_tool_pairing(res_single.messages)

    with pytest.raises(BudgetExhaustedError):
        await prepare_model_context(
            messages=[HumanMessage(content="分析" * 5000, id="huge_u")],
            system_message=sys_msg,
            tools=[],
            tool_tokens=0,
            budget=tight_budget,
        )


def test_is_context_overflow_error_detection():
    assert is_context_overflow_error(RuntimeError("Error code: 400 - context_length_exceeded")) is True
    assert is_context_overflow_error(RuntimeError("This model's maximum context length is 128000 tokens")) is True
    assert is_context_overflow_error(TimeoutError("network timeout")) is False


@pytest.mark.asyncio
async def test_intra_turn_multi_tool_groups_split_and_restart():
    sys_msg = SystemMessage(content="系统指令")
    msgs: list[object] = [HumanMessage(content="对比两家公司", id="u_turn")]
    for i in range(3):
        msgs.extend(
            [
                AIMessage(
                    content="",
                    id=f"ai_{i}",
                    tool_calls=[{"id": f"id{i}", "name": "web_search", "args": {}, "type": "tool_call"}],
                ),
                ToolMessage(
                    content="300724 待核查；" + ("模拟检索资料" * 1800),
                    name="web_search",
                    tool_call_id=f"id{i}",
                    id=f"tm_{i}",
                ),
            ]
        )

    assert _choose_kept_start_group(split_message_groups(msgs), recent_target_tokens=1500) == 3

    budget = ContextBudget(
        window_tokens=16000,
        output_reserve_tokens=2000,
        safety_ratio=0.85,
        recent_raw_target_tokens=1500,
    )
    payload = json.dumps(
        {
            "goal": "对比两家公司",
            "completed": ["完成前2组检索"],
            "pending": ["整合第3组"],
            "evidence_refs": ["id0", "id1"],
            "conflicts": [],
            "narrative": "轮内首次压缩。",
        },
        ensure_ascii=False,
    )
    sum_model = BindableFakeChatModel(messages=iter([AIMessage(content=payload)]))

    res1 = await prepare_model_context(
        messages=msgs,
        system_message=sys_msg,
        tools=[],
        tool_tokens=0,
        budget=budget,
        summary_model=sum_model,
    )
    assert res1.summarized is True
    assert res1.compaction_summary["version"] == 1
    _assert_valid_tool_pairing(res1.messages)
    assert sum(1 for m in res1.messages if getattr(m, "id", None) == "u_turn") == 1
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "id2" for m in res1.messages)

    restarted_view, used_after_restart = assemble_session_messages(
        messages=msgs,
        compaction_summary=res1.compaction_summary,
        folded_tool_groups=res1.folded_tool_groups,
    )
    assert used_after_restart is True
    assert sum(1 for m in restarted_view if getattr(m, "id", None) == "u_turn") == 1
    assert any(isinstance(m, ToolMessage) and m.tool_call_id == "id2" for m in restarted_view)
