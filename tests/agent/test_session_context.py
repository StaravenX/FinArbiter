"""Dispatcher 会话输入组装、P0~P3 事实提取与检查点状态往返测试。"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import Field

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.session_context import (
    assemble_session_messages,
    build_p0_facts_snapshot,
    extract_tool_minimal_fact,
    merge_session_facts,
    msg_role,
    msg_tool_call_id,
    msg_tool_calls,
    split_message_groups,
    validate_compaction_summary,
)
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.records.context import AccountBinding, bound_account_context
from fin_arbiter.records.schema import AccountPositionsSnapshot, AccountValuationPosition
from fin_arbiter.research.analysts.schema import (
    AnalystReportsBundle,
    FundamentalFact,
    TechnicalFact,
)
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.data.web_search import ExtractedWebFact, WebSearchResult
from fin_arbiter.research.screener.schema import (
    ScreenerStrategy,
    ScreeningCandidate,
    ScreeningResult,
)
from fin_arbiter.runtime.checkpointer import SqlAlchemyCheckpointSaver, get_thread_messages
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


class _ProbeModel(BindableFakeChatModel):
    seen_inputs: list[list[object]] = Field(default_factory=list)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen_inputs.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_merge_session_facts_parallel_and_date_ordering():
    d1 = {
        "stocks": {
            "300724": {
                "latest": {"stock_code": "300724", "as_of_date": "2026-10-15", "current_price": 100.0},
                "by_date": {"2026-10-15": {"stock_code": "300724", "current_price": 100.0}},
            }
        },
        "by_tool_call": {"c1": {"tool_call_id": "c1", "stock_code": "300724"}},
    }
    d2 = {
        "stocks": {
            "000338": {
                "latest": {"stock_code": "000338", "as_of_date": "2026-10-15", "current_price": 18.5},
                "by_date": {"2026-10-15": {"stock_code": "000338", "current_price": 18.5}},
            }
        },
        "by_tool_call": {"c2": {"tool_call_id": "c2", "stock_code": "000338"}},
    }
    d1_newer = {
        "stocks": {
            "300724": {
                "latest": {"stock_code": "300724", "as_of_date": "2026-10-16", "current_price": 108.0},
                "by_date": {"2026-10-16": {"stock_code": "300724", "current_price": 108.0}},
            }
        }
    }
    d1_older = {
        "stocks": {
            "300724": {
                "latest": {"stock_code": "300724", "as_of_date": "2026-10-10", "current_price": 92.0},
                "by_date": {"2026-10-10": {"stock_code": "300724", "current_price": 92.0}},
            }
        }
    }

    merged = merge_session_facts(d1, d2)
    merged = merge_session_facts(merged, d1_newer)
    merged = merge_session_facts(merged, d1_older)
    assert set(merged["by_tool_call"].keys()) == {"c1", "c2"}
    assert merged["stocks"]["300724"]["latest"]["current_price"] == 108.0
    assert merged["stocks"]["300724"]["by_date"]["2026-10-15"]["current_price"] == 100.0
    assert merged["stocks"]["300724"]["by_date"]["2026-10-16"]["current_price"] == 108.0
    assert merged["stocks"]["300724"]["by_date"]["2026-10-10"]["current_price"] == 92.0


def test_structured_fact_extraction_constraints_and_pe_basis_isolation():
    # web_search 非结构化文本绝不提升为已核验标的事物
    ws_art_msg = ToolMessage(
        content="300724 待核查；000338 现价: 99.99 评估评级: BUY",
        name="web_search",
        tool_call_id="ws_art",
        id="tm_ws_art",
        artifact=WebSearchResult(
            query="300724 000338",
            provider="bocha",
            raw_hit_count=1,
            time_filtered_out=0,
            facts=[ExtractedWebFact(event_date="2026-10-16", category="NEWS", fact="000338 现价: 99.99", source="新闻")],
            summary="ok",
        ),
    )
    ws_facts = extract_tool_minimal_fact(ws_art_msg)
    assert ws_facts["stocks"] == {}
    assert build_p0_facts_snapshot(ws_facts) == ""

    # filter_stocks 结构化约束与初筛静态 PE / PE(TTM) 跨日正交隔离
    candidates = [
        ScreeningCandidate(
            stock_code=f"3000{i:02d}",
            stock_name=f"候选{i}",
            current_price=10.0 + i,
            pe_ttm=8.0 + i * 0.5,
            matched_factors={"pe_basis": "STATIC", "source": "sina", "snapshot_trade_date": "2026-10-15"},
        )
        for i in range(1, 16)
    ]
    screen_msg = ToolMessage(
        content="初筛命中 15 只",
        name="filter_stocks",
        tool_call_id="tc_screen",
        id="tm_screen",
        artifact=ScreeningResult(
            candidates=candidates,
            user_query="低估值",
            strategy=ScreenerStrategy(strategy_name="低估值策略"),
            summary="命中 15 只",
        ),
    )
    screen_delta = extract_tool_minimal_fact(
        screen_msg,
        {"id": "tc_screen", "name": "filter_stocks", "args": {"query": "低估值", "allow_relaxation": False}},
    )
    ana_msg = ToolMessage(
        content="300001 新分析",
        name="run_analysts",
        tool_call_id="tc_ana_new",
        id="tm_ana_new",
        artifact=AnalystReportsBundle(
            stock_code="300001",
            technical_fact=TechnicalFact(
                stock_code="300001",
                trade_date="2026-10-16",
                current_price=22.5,
                pct_change_1d=1.0,
                pct_change_5d=2.0,
                pct_change_20d=3.0,
                ma5=22.0,
                ma10=21.5,
                ma20=21.0,
                ma60=20.0,
                bias_ma20=1.0,
                ma_trend="多头",
                turnover_rate=1.0,
                vol_ratio_5d=1.0,
                volume_price_pattern="温和",
                rsi_14=55.0,
                macd_signal="金叉",
                bollinger_status="中轨上方",
                recent_20d_low=20.0,
                recent_20d_high=23.0,
                atr_14_pct=2.0,
                summary="多头",
            ),
            fundamental_fact=FundamentalFact(
                stock_code="300001",
                report_period="2026Q3",
                pe_ttm=18.2,
                pe_ttm_source="eastmoney",
                pe_ttm_date="2026-10-16",
                summary="稳健",
            ),
        ),
    )
    ana_delta = extract_tool_minimal_fact(ana_msg)
    merged = merge_session_facts(screen_delta, ana_delta)
    assert len(merged["stocks"]) == 15
    snap = build_p0_facts_snapshot(merged)
    assert "allow_relaxation=False" in snap
    assert "初筛PE:8.5(STATIC,来源:sina,日期:2026-10-15)" in snap
    assert "PE(TTM):18.2(eastmoney@2026-10-16)" in snap


def test_split_groups_folding_p0_pin_and_summary_boundary():
    msgs = [
        HumanMessage(content="研究 300724", id="u1"),
        AIMessage(
            content="",
            id="a1",
            tool_calls=[
                {"name": "run_analysts", "args": {"stock_code": "300724"}, "id": "tc1", "type": "tool_call"},
                {"name": "web_search", "args": {"query": "300724"}, "id": "tc2", "type": "tool_call"},
            ],
        ),
        ToolMessage(content="分析结果", tool_call_id="tc1", name="run_analysts", id="t1"),
        ToolMessage(content="检索结果", tool_call_id="tc2", name="web_search", id="t2"),
        AIMessage(content="300724 分析完成。", id="a2"),
        HumanMessage(content="再看看 000338", id="u2"),
    ]
    _assert_valid_tool_pairing(msgs)
    groups = split_message_groups(msgs)
    assert [g.kind for g in groups] == ["user", "tool_group", "assistant", "user"]
    assert groups[1].tool_call_ids == ["tc1", "tc2"]

    # 仅发生工具折叠时自动在顶部置顶 P0 锚点
    folded_only, used_sum = assemble_session_messages(
        messages=msgs,
        folded_tool_groups={"a1": {"group_id": "a1", "tool_call_ids": ["tc1", "tc2"], "folded_texts": {"tc1": "[已折叠] 300724"}}},
        session_facts={"stocks": {"300724": {"latest": {"stock_code": "300724", "as_of_date": "2026-10-16", "current_price": 120.0}}}},
    )
    assert used_sum is False
    assert folded_only[0].name == "session_p0_facts"
    assert "120.0" in folded_only[0].content
    _assert_valid_tool_pairing(folded_only)

    # 有效摘要与失效边界校验
    valid_summary = {"version": 1, "first_kept_msg_id": "u2", "summary_text": "历史摘要文本"}
    ok, kept_idx = validate_compaction_summary(valid_summary, msgs)
    assert ok is True and kept_idx == 5
    assembled, used = assemble_session_messages(messages=msgs, compaction_summary=valid_summary)
    assert used is True and len(assembled) == 2 and assembled[0].name == "session_compaction_summary"

    bad_boundary = {"version": 1, "first_kept_msg_id": "nonexistent", "summary_text": "bad"}
    assembled_fb, used_fb = assemble_session_messages(messages=msgs, compaction_summary=bad_boundary)
    assert used_fb is False and len(assembled_fb) == len(msgs)


@pytest.mark.asyncio
async def test_state_roundtrip_strips_artifact_but_keeps_session_facts(
    sqlite_session_factory,
    mock_analyst_bundle,
):
    bundle_300724 = mock_analyst_bundle.model_copy(deep=True)
    bundle_300724.stock_code = "300724"
    bundle_300724.technical_fact.stock_code = "300724"
    bundle_300724.technical_fact.current_price = 123.45
    bundle_300724.technical_fact.trade_date = "2026-10-16"
    bundle_300724.fundamental_fact.stock_code = "300724"

    acc_id = uuid.uuid4()
    snap = AccountPositionsSnapshot(
        account_id=acc_id,
        account_name="测试账户",
        mode="SIMULATION",
        account_version=3,
        cash=Decimal(88000),
        positions=[
            AccountValuationPosition(
                stock_code=normalize_stock_code("300724"),
                quantity=200,
                average_cost=Decimal(110),
                remaining_total_cost=Decimal(22000),
                current_price=Decimal("123.45"),
                sellable_shares=200,
                trade_date="2026-10-16",
                quote_source="mock",
            )
        ],
        total_market_value=Decimal(24690),
        total_equity=Decimal(112690),
        valuation_complete=True,
    )
    binding = AccountBinding(
        account_id=acc_id,
        account_name="测试账户",
        account_mode="SIMULATION",
        version=3,
        cash=Decimal(88000),
        snapshot=snap,
    )

    team = MagicMock()
    team.run_async = AsyncMock(return_value=bundle_300724)
    executor = DispatchToolExecutor(analyst_team=team)

    model1 = _ProbeModel(
        seen_inputs=[],
        messages=iter(
            [
                AIMessage(
                    content="并行获取账户与 300724 报告",
                    tool_calls=[
                        {"name": "get_account_positions", "args": {}, "id": "tc_acc", "type": "tool_call"},
                        {"name": "run_analysts", "args": {"stock_code": "300724"}, "id": "tc_ana", "type": "tool_call"},
                    ],
                ),
                AIMessage(content="300724 现价 123.45 元，账户版本 v3。"),
            ]
        ),
    )
    saver1 = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    agent1 = DispatcherAgent(model=model1, tool_executor=executor, checkpointer=saver1)

    with bound_account_context(binding):
        res1 = await agent1.chat_async("查 300724 和持仓", thread_id="state-rt-1")
    assert len(res1.artifacts.analyst_bundles) == 1
    assert res1.artifacts.account_positions is not None

    saver2 = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    cp_tuple = saver2.get_tuple({"configurable": {"thread_id": "state-rt-1"}})
    assert cp_tuple is not None
    ch_vals = cp_tuple.checkpoint["channel_values"]
    tool_msgs = [m for m in ch_vals["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_msgs) == 2
    assert all(m.artifact is None for m in tool_msgs)
    facts = ch_vals["session_facts"]
    assert facts["account"]["account_version"] == 3
    assert facts["stocks"]["300724"]["latest"]["current_price"] == 123.45
    assert set(facts["by_tool_call"].keys()) == {"tc_acc", "tc_ana"}
    assert len(get_thread_messages("state-rt-1", session_factory=sqlite_session_factory)) == 5

    saver2.delete_thread("state-rt-1")
    model2 = _ProbeModel(seen_inputs=[], messages=iter([AIMessage(content="全新会话。")]))
    agent2 = DispatcherAgent(model=model2, tool_executor=executor, checkpointer=saver2)
    await agent2.chat_async("你好", thread_id="state-rt-1")
    assert len(model2.seen_inputs[0]) == 2
