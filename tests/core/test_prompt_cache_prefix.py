"""KV-Cache 前缀字节稳定性与跨工具事实复用回归测试。"""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from fin_arbiter.agent.compaction import prepare_model_context
from fin_arbiter.core.context_assembler import (
    ContextSlot,
    assemble_context,
    assemble_system_prompt,
)
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.core.token_budget import ContextBudget
from fin_arbiter.research.analysts.team import AnalystTeam
from fin_arbiter.research.debate.arena import (
    BEAR_RESEARCHER_SYSTEM,
    BULL_RESEARCHER_SYSTEM,
    _assemble_debate_prompts,
    format_facts_summary,
)
from fin_arbiter.research.fact_store import SessionFactStore, fact_reuse_scope
from fin_arbiter.research.judgement.judge import JUDGEMENT_JUDGE_SYSTEM
from fin_arbiter.research.screener.planner import PLANNER_SYSTEM_PROMPT
from tests.core.test_context_assembler_and_fact_store import _sample_bundle


def _longest_common_prefix_len(a: str, b: str) -> int:
    limit = min(len(a), len(b))
    idx = 0
    while idx < limit and a[idx] == b[idx]:
        idx += 1
    return idx


def test_debate_round1_and_round2_share_byte_identical_facts_prefix():
    """同一标的的两轮多空辩论须保持 system 与 core_facts + p2_evidence 前缀字节级一致。"""
    bundle = _sample_bundle("600519")
    facts_summary = format_facts_summary(
        technical=bundle.technical_report,
        fundamental=bundle.fundamental_report,
        sentiment=bundle.sentiment_report,
        news=bundle.news_report,
        holding_context=StockHoldingContext(stock_code="600519", is_holding=False),
    )
    playbook = "【全局交易准则】\n- [PB-001] 破位须收盘有效跌破均线并伴随放量。"
    memory_ev = "【历史复盘案例】\n- [M-01] 2022-05 高乖离追高触发止损。"
    supp = "【补充事实】\n- 渠道调研显示终端动销平稳。"

    for base_system in (BULL_RESEARCHER_SYSTEM, BEAR_RESEARCHER_SYSTEM):
        sys_r1, user_r1 = _assemble_debate_prompts(
            base_system=base_system,
            stock_code="600519",
            facts_summary=facts_summary,
            task_instruction="【第一轮立论要求】基于底稿陈述核心论点。",
            supplementary_facts=supp,
            memory_evidence=memory_ev,
            playbook_text=playbook,
        )
        sys_r2, user_r2 = _assemble_debate_prompts(
            base_system=base_system,
            stock_code="600519",
            facts_summary=facts_summary,
            debate_history="【第一轮多方陈述】盈利扎实。\n\n【第一轮空方陈述】现金流转化偏弱。",
            task_instruction="【第二轮回应要求】逐项回应对方质询。",
            supplementary_facts=supp,
            memory_evidence=memory_ev,
            playbook_text=playbook,
        )

        assert sys_r1 == sys_r2
        assert playbook in sys_r1

        lcp_len = _longest_common_prefix_len(user_r1, user_r2)
        shared_prefix = user_r1[:lcp_len]
        assert f"【标的代码】: 600519\n\n【客观事实底稿】:\n{facts_summary}" in shared_prefix
        assert supp in shared_prefix
        assert memory_ev in shared_prefix
        assert user_r1.index("【第一轮立论要求】") <= lcp_len
        assert user_r2.index("【第一轮多方陈述】") <= lcp_len


def test_cross_stock_system_prefix_is_byte_identical_across_roles():
    """相同 Playbook 下，跨不同标的的静态 system 前缀须完全一致且无动态时间污染。"""
    playbook = "【全局交易准则】\n- [PB-003] 高波动标的止损缓冲须 >= 2x ATR。"
    slots_a = [
        ContextSlot(name="core_facts", priority="P0", content="标的 A 事实"),
        ContextSlot(name="task_instruction", priority="P0", content="输出决议"),
    ]
    slots_b = [
        ContextSlot(name="core_facts", priority="P0", content="标的 B 事实，完全不同"),
        ContextSlot(name="task_instruction", priority="P0", content="输出决议"),
    ]

    for base_system in (
        JUDGEMENT_JUDGE_SYSTEM,
        BULL_RESEARCHER_SYSTEM,
        BEAR_RESEARCHER_SYSTEM,
        PLANNER_SYSTEM_PROMPT,
    ):
        ctx_a = assemble_context(system_prompt=base_system, slots=slots_a, playbook_text=playbook)
        ctx_b = assemble_context(system_prompt=base_system, slots=slots_b, playbook_text=playbook)
        assert ctx_a.system_prompt == ctx_b.system_prompt
        assert ctx_a.system_prompt == assemble_system_prompt(base_system, playbook)


def test_context_assembler_preserves_slot_order_when_truncating_or_dropping():
    """触发预算裁剪或丢弃 P2 时，剩余槽位仍严格保持原始声明顺序，不按优先级重排。"""
    budget = ContextBudget(window_tokens=4096, output_reserve_tokens=3200)
    slots = [
        ContextSlot(name="core_facts", priority="P0", content="P0-CORE: 600519 现价 1500.00 元"),
        ContextSlot(
            name="rag_memories",
            priority="P2",
            content="P2-RAG: " + ("历史相似案例复盘内容段落。" * 120),
            truncatable=True,
        ),
        ContextSlot(name="debate_memo", priority="P1", content="P1-MEMO: 多空核心分歧在于估值。"),
        ContextSlot(name="task_instruction", priority="P0", content="P0-TASK: 请输出结构化决议。"),
    ]

    assembled = assemble_context(system_prompt="系统规则。", slots=slots, budget=budget)
    pos_core = assembled.user_prompt.index("P0-CORE:")
    pos_memo = assembled.user_prompt.index("P1-MEMO:")
    pos_task = assembled.user_prompt.index("P0-TASK:")
    assert pos_core < pos_memo < pos_task
    assert assembled.truncated_slots or assembled.dropped_slots


def test_dispatcher_prefix_remains_byte_identical_before_compaction():
    """未触发 Compaction 前，多轮追加消息时既有对话前缀须保持字节级不变。"""
    budget = ContextBudget(window_tokens=32000, output_reserve_tokens=4000)
    sys_msg = SystemMessage(content="你是 FinArbiter 主控调度助手。")

    turn1_msgs = [
        HumanMessage(content="帮我查一下 600519 当前技术面", id="u1"),
        AIMessage(
            content="",
            id="a1",
            tool_calls=[{"id": "tc1", "name": "analyze_stock_dimensions", "args": {"stock_code": "600519"}}],
        ),
        ToolMessage(content="600519 现价 1520.00 元，处于均线震荡区间。", tool_call_id="tc1", name="analyze_stock_dimensions", id="t1"),
        AIMessage(content="贵州茅台当前价格 1520 元，短线震荡。", id="a2"),
    ]
    turn2_msgs = [*turn1_msgs, HumanMessage(content="顺便看下它的基本面 PE 和 ROE", id="u2")]

    res1 = asyncio.run(
        prepare_model_context(
            messages=turn1_msgs,
            system_message=sys_msg,
            tools=[],
            tool_tokens=200,
            budget=budget,
        )
    )
    res2 = asyncio.run(
        prepare_model_context(
            messages=turn2_msgs,
            system_message=sys_msg,
            tools=[],
            tool_tokens=200,
            budget=budget,
        )
    )

    assert not res1.triggered
    assert not res2.triggered
    assert len(res2.messages) == len(res1.messages) + 1
    for m1, m2 in zip(res1.messages, res2.messages[: len(res1.messages)], strict=True):
        assert type(m1) is type(m2)
        assert m1.content == m2.content


def test_session_fact_store_reuses_turn1_slices_in_turn2_full_analysis():
    """第 1 轮拉取部分维度后，第 2 轮全四维分析仅调用未缓存维度，已缓存维度耗时为 0。"""
    bundle = _sample_bundle("600519")
    call_counts = {"technical": 0, "fundamental": 0, "sentiment": 0, "news": 0}

    def _make_agent(dim: str, fact: object, report: object) -> MagicMock:
        agent = MagicMock()

        def _audit(**_kwargs: object) -> tuple[object, object]:
            call_counts[dim] += 1
            return fact, report

        agent.audit.side_effect = _audit
        return agent

    team = AnalystTeam(
        technical_agent=_make_agent("technical", bundle.technical_fact, bundle.technical_report),
        fundamental_agent=_make_agent("fundamental", bundle.fundamental_fact, bundle.fundamental_report),
        sentiment_agent=_make_agent("sentiment", bundle.sentiment_fact, bundle.sentiment_report),
        news_agent=_make_agent("news", bundle.news_fact, bundle.news_report),
    )

    store = SessionFactStore()
    with fact_reuse_scope(store):
        b1 = team.run_parallel("600519", dimensions=("technical", "fundamental"))
        assert call_counts == {"technical": 1, "fundamental": 1, "sentiment": 0, "news": 0}
        assert b1.technical_report is not None and b1.fundamental_report is not None

        b2 = team.run_parallel("600519")
        assert call_counts == {"technical": 1, "fundamental": 1, "sentiment": 1, "news": 1}
        assert b2.elapsed_times["technical"] == 0.0
        assert b2.elapsed_times["fundamental"] == 0.0
