"""分槽位上下文组装器与跨工具事实复用上下文单元测试。"""

from __future__ import annotations

from datetime import date
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.core.context_assembler import (
    ContextSlot,
    assemble_context,
    assemble_system_prompt,
)
from fin_arbiter.core.token_budget import ContextBudget, estimate_text_tokens
from fin_arbiter.research.analysts.schema import (
    AnalystReportsBundle,
    FundamentalFact,
    FundamentalInterpretation,
    NewsFact,
    NewsInterpretation,
    SentimentFact,
    SentimentInterpretation,
    TechnicalFact,
    TechnicalInterpretation,
)
from fin_arbiter.research.analysts.team import AnalystTeam
from fin_arbiter.research.data.web_search import ExtractedWebFact, WebSearchResult
from fin_arbiter.research.debate.arena import DebateArena
from fin_arbiter.research.debate.schema import DebateMemo, DebateRound, FullDebateRecord
from fin_arbiter.research.fact_store import (
    SessionFactStore,
    clear_thread_fact_stores,
    fact_reuse_scope,
)
from fin_arbiter.research.judgement.judge import JudgementJudge
from fin_arbiter.research.sandbox import PythonAnalysisResult
from tests.agent.conftest import BindableFakeChatModel


def _sample_bundle(stock_code: str = "300308", *, chart_path: str | None = None) -> AnalystReportsBundle:
    return AnalystReportsBundle(
        stock_code=stock_code,
        technical_fact=TechnicalFact(
            stock_code=stock_code,
            trade_date="2026-12-09",
            current_price=402.14,
            pct_change_1d=-3.2,
            ma5=430.5,
            ma20=441.9,
            ma60=620.7,
            ma_trend="空头排列",
            rsi_14=37.9,
            macd_signal="绿柱",
            period_high=1415.69,
            drawdown_from_high_pct=-71.59,
            atr_14=38.2,
            atr_14_pct=9.5,
            chart_path=chart_path,
            summary="均线空头压制",
        ),
        technical_report=TechnicalInterpretation(
            stock_code=stock_code,
            trade_date="2026-12-09",
            trend_state="中期下探",
            volume_price_analysis="缩量阴跌",
            bullish_signals=["RSI偏低"],
            bearish_signals=["均线反压"],
            key_supports=[377.96],
            key_resistances=[441.95],
            breakdown_level=377.96,
            summary="技术面处于空头压制区间",
        ),
        fundamental_fact=FundamentalFact(
            stock_code=stock_code,
            industry="光通信",
            report_period="2026Q3",
            pe_ttm=18.87,
            roe_ttm=27.45,
            summary="三季报高增但净现比偏低",
        ),
        fundamental_report=FundamentalInterpretation(
            stock_code=stock_code,
            report_period="2026Q3",
            valuation_assessment="低估值分位",
            profitability_analysis="净利率驱动ROE",
            growth_and_cash_flow="扣非高增但净现比0.34",
            solvency_and_debt="资产负债率低",
            fundamental_strengths=["高盈利能力"],
            fundamental_risks=["现金流转化弱"],
            summary="基本面盈利扎实",
        ),
        sentiment_fact=SentimentFact(
            stock_code=stock_code,
            trade_date="2026-12-09",
            main_net_inflow_3d=-249400.0,
            market_sentiment="BEARISH",
            summary="近3日主力净流出",
        ),
        sentiment_report=SentimentInterpretation(
            stock_code=stock_code,
            trade_date="2026-12-09",
            main_force_intent="主力连续派发",
            retail_divergence="散户与杠杆资金逆势承接",
            market_heat_cycle="情绪降温",
            bullish_signals=["板块资金回暖"],
            bearish_signals=["主力连续流出"],
            summary="筹码结构偏弱",
        ),
        news_fact=NewsFact(
            stock_code=stock_code,
            as_of_date="2026-12-09",
            headline_summaries=["上游并购重塑议价预期"],
            summary="产业链竞争格局变化",
        ),
        news_report=NewsInterpretation(
            stock_code=stock_code,
            as_of_date="2026-12-09",
            macro_policy_impact="海外利率与出口政策扰动",
            company_announcement_impact="50亿回购注销落地",
            catalysts_and_risks="上游议价与CPO长期压制",
            bullish_signals=["回购注销落地"],
            bearish_signals=["上游并购压制议价权"],
            summary="消息面喜忧参半",
        ),
    )


def test_context_assembler_respects_priority_physical_order_and_boundary_truncation():
    # 设定小预算用于触发 P2 裁剪，同时确保 P0 与 P1 完整保留
    budget = ContextBudget(window_tokens=4096, output_reserve_tokens=2800)
    playbook = "【Playbook】禁止在无止损空间时强行追高。"
    rag_lines = "\n".join(
        f"- [历史案例 {i}] 回踩确认后再低吸，严格以 0.8x ATR14 为防守底线。" * 4
        for i in range(1, 20)
    )
    slots = [
        ContextSlot(name="core_facts", priority="P0", content="核心事实：300308 现价 402.14 元"),
        ContextSlot(
            name="supplementary_facts",
            priority="P2",
            content="【补充事实】\n" + "\n".join(f"- 补充条目 {i}: 产业订单跟踪细节" * 3 for i in range(12)),
            truncatable=True,
        ),
        ContextSlot(
            name="rag_memories",
            priority="P2",
            content=rag_lines,
            truncatable=True,
        ),
        ContextSlot(
            name="debate_memo",
            priority="P1",
            content="多空备忘录：证伪触发条件为跌破 377.96 元。",
            truncatable=False,
        ),
        ContextSlot(name="task_instruction", priority="P0", content="请给出完整投资评估结论。"),
    ]

    assembled = assemble_context(
        system_prompt="你是风控评审员。",
        slots=slots,
        budget=budget,
        playbook_text=playbook,
    )

    assert assembled.system_prompt == assemble_system_prompt("你是风控评审员。", playbook)
    assert "核心事实：300308 现价 402.14 元" in assembled.user_prompt
    assert "证伪触发条件为跌破 377.96 元" in assembled.user_prompt
    assert "请给出完整投资评估结论。" in assembled.user_prompt
    assert assembled.total_input_tokens <= budget.input_limit
    assert assembled.truncated_slots == ["rag_memories"]
    assert slots[1].content in assembled.user_prompt

    # 验证物理拼接顺序：P0(核心) -> P2(补充/RAG) -> P1(辩论备忘录) -> P0(指令)
    pos_core = assembled.user_prompt.index("核心事实：300308")
    pos_sup = assembled.user_prompt.index("【补充事实】")
    pos_memo = assembled.user_prompt.index("证伪触发条件为跌破 377.96 元")
    pos_inst = assembled.user_prompt.index("请给出完整投资评估结论。")
    assert pos_core < pos_sup < pos_memo < pos_inst



def test_context_assembler_reports_when_required_slots_exceed_input_limit():
    budget = ContextBudget(window_tokens=4096, output_reserve_tokens=3000)
    slots = [ContextSlot(name="core_facts", priority="P0", content="stock " * 1500)]

    with pytest.raises(ValueError, match="核心上下文需要 .*输入预算为 1096 Token"):
        assemble_context(system_prompt="评估", slots=slots, budget=budget)


def test_debate_and_judge_preserve_kv_prefix_and_protect_p0_p1_under_tight_budget():
    bundle = _sample_bundle("300308")
    standard_budget = ContextBudget(window_tokens=16384, output_reserve_tokens=2000)

    def _build_arena_and_mocks(budget: ContextBudget):
        mock_model = MagicMock()

        def _fake_invoke(msgs):
            sys_txt = msgs[0].content
            usr_txt = msgs[1].content
            if "资深买方多头策略研究员" in sys_txt:
                return AIMessage(content="R2多头答辩" if "【第二轮多头回应要求】" in usr_txt else "R1多头陈述")
            return AIMessage(content="R2空头施压" if "【第二轮空头交叉回应任务】" in usr_txt else "R1空头质询")

        mock_model.invoke.side_effect = _fake_invoke
        memo_args = {
            "stock_code": "300308",
            "bullish_arguments": ["Q3盈利高增"],
            "bearish_arguments": ["主力派发明显"],
            "consensus_strengths": ["净利率高"],
            "consensus_risk_factors": ["净现比偏低"],
            "key_disagreements": ["估值折价还是价值陷阱"],
            "dominant_side": "BEAR_DOMINANT",
            "invalidation_triggers": ["连续两周放量失守377.96元"],
            "debate_verdict": "短期风险大于机会。",
        }
        structured = MagicMock()
        structured.invoke.return_value = {
            "raw": AIMessage(
                content="",
                tool_calls=[
                    {"name": "DebateMemo", "args": memo_args, "id": "c_memo", "type": "tool_call"}
                ],
            ),
            "parsed": None,
            "parsing_error": None,
        }
        mock_model.with_structured_output.return_value = structured
        return DebateArena(model=mock_model, budget=budget), mock_model

    playbook = "【全局交易准则 Playbook】:\n- [PB-001] 缩量阴跌未企稳前严禁提前抄底。"
    long_sup = "\n".join(f"- 补充事件 {i}：上游光子芯片供应紧张情况说明。" * 5 for i in range(40))
    long_rag = "\n".join(f"- 历史案例 {i}：高估值赛道破位后需要放量站稳再入场。" * 5 for i in range(40))

    # 预算充足时完整保留补充证据。
    arena_std, mock_std = _build_arena_and_mocks(standard_budget)
    record = arena_std.conduct_debate(
        stock_code="300308",
        bundle=bundle,
        supplementary_facts=long_sup,
        memory_evidence=long_rag,
        playbook_text=playbook,
    )

    assert len(mock_std.invoke.call_args_list) == 4
    calls_std = [c.args[0] for c in mock_std.invoke.call_args_list]
    r1_bull_msgs = next(
        m for m in calls_std if "资深买方多头策略研究员" in m[0].content and "【第二轮多头回应要求】" not in m[1].content
    )
    r1_bear_msgs = next(m for m in calls_std if "【第一轮空头风险立论要求】" in m[1].content)
    r2_bull_msgs = next(m for m in calls_std if "【第二轮多头回应要求】" in m[1].content)
    r2_bear_msgs = next(m for m in calls_std if "【第二轮空头交叉回应任务】" in m[1].content)

    assert playbook in r1_bull_msgs[0].content
    assert playbook not in r1_bull_msgs[1].content
    assert long_sup in r1_bull_msgs[1].content
    assert long_rag in r1_bull_msgs[1].content
    assert r1_bull_msgs[0].content == r2_bull_msgs[0].content
    assert r1_bear_msgs[0].content == r2_bear_msgs[0].content

    r1_bear_prefix = r1_bear_msgs[1].content.split("【第一轮空头风险立论要求】:")[0]
    r2_bear_user = r2_bear_msgs[1].content
    assert r2_bear_user.startswith(r1_bear_prefix)
    assert "【第一轮你的风险陈述（辩论范围界限）】:" in r2_bear_user

    # 2. 极限紧预算下严格按 P0 -> P1 -> P2 优先裁剪/丢弃 P2，确保 P0 风控锚点与 P1 证伪边界完好
    tight_budget = ContextBudget(window_tokens=8600, output_reserve_tokens=2000)
    arena_tight, mock_tight = _build_arena_and_mocks(tight_budget)
    arena_tight.conduct_debate(
        stock_code="300308",
        bundle=bundle,
        supplementary_facts=long_sup,
        memory_evidence=long_rag,
        playbook_text=playbook,
    )
    calls_tight = [c.args[0] for c in mock_tight.invoke.call_args_list]
    tight_r2_bear = next(m for m in calls_tight if "【第二轮空头交叉回应任务】" in m[1].content)
    assert "300308" in tight_r2_bear[1].content
    assert "R1多头陈述" in tight_r2_bear[1].content
    assert "R1空头质询" in tight_r2_bear[1].content
    assert long_rag not in tight_r2_bear[1].content
    assert sum(estimate_text_tokens(msg.content) for msg in tight_r2_bear) <= tight_budget.input_limit

    judge_model = MagicMock()
    judge_structured = MagicMock()
    judge_structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "FinalArbitrationDecision",
                    "args": {
                        "stock_code": "300308",
                        "current_price": 402.14,
                        "rating": "WATCH",
                        "recommended_position_pct": 0.0,
                        "executive_summary": "等待止跌确认",
                        "review_conditions": ["放量收复MA20"],
                    },
                    "id": "c_judge",
                    "type": "tool_call",
                }
            ],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    judge_model.with_structured_output.return_value = judge_structured

    judge = JudgementJudge(model=judge_model, budget=tight_budget)
    judge.judge(
        stock_code="300308",
        bundle=bundle,
        debate_record=record,
        supplementary_facts=long_sup,
        memory_evidence=long_rag,
        playbook_text=playbook,
    )
    judge_msgs = judge_structured.invoke.call_args.args[0]
    assert playbook in judge_msgs[0].content
    assert playbook not in judge_msgs[1].content
    assert "0.8x ATR14" in judge_msgs[1].content
    assert "连续两周放量失守377.96元" in judge_msgs[1].content
    assert estimate_text_tokens(judge_msgs[0].content + judge_msgs[1].content) <= tight_budget.input_limit


def test_session_fact_store_and_analyst_team_partial_reuse_and_boundaries():
    now_holder = [100.0]
    today_holder = ["2026-12-09"]
    store = SessionFactStore(
        ttl_seconds=60.0,
        clock=lambda: now_holder[0],
        today_fn=lambda: today_holder[0],
    )

    tech_agent = MagicMock()
    fund_agent = MagicMock()
    sent_agent = MagicMock()
    news_agent = MagicMock()
    sample = _sample_bundle("300308", chart_path=None)

    def _tech_audit(stock_code: str, **kwargs):
        chart = f"charts/{stock_code}.png" if kwargs.get("generate_chart") else None
        return sample.technical_fact.model_copy(update={"chart_path": chart}), sample.technical_report

    tech_agent.audit.side_effect = _tech_audit
    fund_agent.audit.return_value = (sample.fundamental_fact, sample.fundamental_report)
    sent_agent.audit.return_value = (sample.sentiment_fact, sample.sentiment_report)
    news_agent.audit.return_value = (sample.news_fact, sample.news_report)

    team = AnalystTeam(
        technical_agent=tech_agent,
        fundamental_agent=fund_agent,
        sentiment_agent=sent_agent,
        news_agent=news_agent,
    )

    with fact_reuse_scope(store):
        # 1. 先运行 technical + news（不带图）
        partial = team.run_parallel("300308", dimensions=["technical", "news"])
        assert tech_agent.audit.call_count == 1
        assert news_agent.audit.call_count == 1
        assert fund_agent.audit.call_count == 0
        assert sent_agent.audit.call_count == 0
        assert partial.technical_fact is not None and partial.fundamental_fact is None

        # 2. 紧接着运行全量四维（不带图）：仅需执行 fundamental + sentiment
        full_1 = team.run_parallel("300308")
        assert tech_agent.audit.call_count == 1
        assert news_agent.audit.call_count == 1
        assert fund_agent.audit.call_count == 1
        assert sent_agent.audit.call_count == 1
        assert full_1.elapsed_times["technical"] == 0.0
        assert full_1.elapsed_times["news"] == 0.0

        # 3. 要求 generate_chart=True 时因缓存无图须重跑 technical，其余 3 维继续复用
        with_chart = team.run_parallel("300308", technical_kwargs={"generate_chart": True})
        assert tech_agent.audit.call_count == 2
        assert fund_agent.audit.call_count == 1
        assert with_chart.technical_fact.chart_path == "charts/300308.png"

        # 4. 传入自定义历史回测日期 as_of_date 时绕过缓存并保留原计数隔离
        team.run_parallel("300308", technical_kwargs={"as_of_date": date(2026, 10, 1)})
        assert tech_agent.audit.call_count == 3

        # 5. 跨自然日自动失效
        today_holder[0] = "2026-12-10"
        team.run_parallel("300308", dimensions=["fundamental"])
        assert fund_agent.audit.call_count == 2

        # 6. TTL 过期后失效
        now_holder[0] += 120.0
        team.run_parallel("300308", dimensions=["sentiment"])
        assert sent_agent.audit.call_count == 2


@pytest.mark.asyncio
async def test_dispatcher_reuses_analysts_and_propagates_cross_tool_facts_with_isolation():
    clear_thread_fact_stores()
    sample_300308 = _sample_bundle("300308")
    tech_agent = MagicMock()
    fund_agent = MagicMock()
    sent_agent = MagicMock()
    news_agent = MagicMock()
    tech_agent.audit.return_value = (sample_300308.technical_fact, sample_300308.technical_report)
    fund_agent.audit.return_value = (sample_300308.fundamental_fact, sample_300308.fundamental_report)
    sent_agent.audit.return_value = (sample_300308.sentiment_fact, sample_300308.sentiment_report)
    news_agent.audit.return_value = (sample_300308.news_fact, sample_300308.news_report)
    analyst_team = AnalystTeam(
        technical_agent=tech_agent,
        fundamental_agent=fund_agent,
        sentiment_agent=sent_agent,
        news_agent=news_agent,
    )

    captured_sup_facts: dict[str, str | None] = {}
    arb_calls = 0

    async def _fake_arbitrate(
        stock_code: str,
        holding_context=None,
        include_chart: bool = False,
        supplementary_facts: str | None = None,
    ):
        nonlocal arb_calls
        arb_calls += 1
        captured_sup_facts[stock_code] = supplementary_facts
        bundle = await analyst_team.run_async(stock_code=stock_code)
        from fin_arbiter.core.schema import RatingAction, StockHoldingContext
        from fin_arbiter.research.judgement.schema import (
            ArbitrationResult,
            FinalArbitrationDecision,
        )

        return ArbitrationResult(
            stock_code=stock_code,
            bundle=bundle,
            debate_record=FullDebateRecord(
                stock_code=stock_code,
                rounds=[DebateRound(round_num=1, bull_statement="b", bear_statement="r")],
                memo=DebateMemo(
                    stock_code=stock_code,
                    bullish_arguments=["盈利稳"],
                    bearish_arguments=["筹码弱"],
                    consensus_strengths=["高毛利"],
                    consensus_risk_factors=["主力流出"],
                    key_disagreements=["买点时机"],
                    dominant_side="BALANCED",
                    debate_verdict="均衡",
                ),
            ),
            decision=FinalArbitrationDecision(
                stock_code=stock_code,
                current_price=402.14,
                rating=RatingAction.WATCH,
                recommended_position_pct=0.0,
                executive_summary="继续观察",
                review_conditions=["主力回流"],
            ),
            holding_context=holding_context or StockHoldingContext(stock_code=stock_code, is_holding=False),
            execution_check=None,
            stage_elapsed={"analysts": 0.1},
            total_elapsed=0.2,
        )

    screener_engine = MagicMock()
    screener_engine.resolve_stock_code.side_effect = lambda kw: (
        [{"stock_code": "300308", "stock_name": "中际旭创", "current_price": 402.14, "industry": "光通信"}]
        if "中际" in kw
        else [{"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1680.0, "industry": "白酒"}]
    )

    def _fake_ws(query: str, **_kwargs) -> WebSearchResult:
        if "中际" in query:
            return WebSearchResult(
                query=query,
                provider="eastmoney",
                facts=[
                    ExtractedWebFact(
                        event_date="2026-12-09",
                        category="NEWS",
                        fact="中际旭创 50 亿回购注销落地，市场担忧上游并购压制议价权。",
                        source="山东财经报道",
                    )
                ],
            )
        return WebSearchResult(
            query=query,
            provider="eastmoney",
            facts=[
                ExtractedWebFact(
                    event_date="2026-12-09",
                    category="POLICY",
                    fact="美联储议息决议即将落地，全球科技成长估值承压。",
                    source="财联社",
                )
            ],
        )

    def _fake_py(_code: str, *, title: str, stock_codes=None, **_kwargs) -> PythonAnalysisResult:
        return PythonAnalysisResult(
            title=title,
            code="print(1)",
            status="SUCCEEDED",
            exit_code=0,
            structured_output={"ret_20d_pct": -25.81},
        )

    executor = DispatchToolExecutor(
        screener_engine=screener_engine,
        analyst_team=analyst_team,
        arbitrate_handler=_fake_arbitrate,
        web_search_handler=_fake_ws,
        python_analysis_handler=_fake_py,
    )

    # 同会话第一轮：检索股票 + 联网 + 沙箱 + 部分维度分析
    fake_model_turn1 = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c1", "name": "resolve_stock_code", "args": {"keyword": "中际旭创"}},
                        {"id": "c2", "name": "web_search", "args": {"query": "中际旭创 下跌原因"}},
                        {"id": "c3", "name": "web_search", "args": {"query": "美联储议息 对科技股影响"}},
                        {
                            "id": "c4",
                            "name": "run_python_analysis",
                            "args": {"title": "300308回撤统计", "code": "print(1)", "stock_codes": ["300308"]},
                        },
                        {
                            "id": "c5",
                            "name": "run_analysts",
                            "args": {"stock_code": "300308", "dimensions": ["technical", "news"]},
                        },
                    ],
                ),
                AIMessage(content="已完成初步排查。"),
            ]
        )
    )
    d1 = DispatcherAgent(model=fake_model_turn1, tool_executor=executor)
    await d1.chat_async("分析中际旭创近期下跌原因", thread_id="tid-reuse-1")
    assert tech_agent.audit.call_count == 1
    assert news_agent.audit.call_count == 1
    assert fund_agent.audit.call_count == 0

    # 同会话第二轮追问：不传 supplementary_facts 调 arbitrate_stock("300308")
    # 应复用 technical/news（计数仍为 1），仅执行 fundamental/sentiment，且自动带上 300308 沙箱/联网 + 宏观联网
    fake_model_turn2 = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "c6", "name": "arbitrate_stock", "args": {"stock_code": "300308"}}],
                ),
                AIMessage(content="评估完成。"),
            ]
        )
    )
    d2 = DispatcherAgent(model=fake_model_turn2, tool_executor=executor)
    await d2.chat_async("帮我做完整评估", thread_id="tid-reuse-1")
    assert arb_calls == 1
    assert tech_agent.audit.call_count == 1
    assert news_agent.audit.call_count == 1
    assert fund_agent.audit.call_count == 1
    assert sent_agent.audit.call_count == 1

    sup_300308 = captured_sup_facts["300308"] or ""
    assert "300308回撤统计" in sup_300308
    assert "-25.81" in sup_300308
    assert "50 亿回购注销落地" in sup_300308
    assert "美联储议息决议即将落地" in sup_300308

    # 同会话第三轮切换至另一标的 600519：不串用 300308 专属沙箱/个股联网，但允许共享宏观通用联网
    fake_model_turn3 = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c7", "name": "resolve_stock_code", "args": {"keyword": "贵州茅台"}},
                        {"id": "c8", "name": "arbitrate_stock", "args": {"stock_code": "600519"}},
                    ],
                ),
                AIMessage(content="600519评估完成。"),
            ]
        )
    )
    d3 = DispatcherAgent(model=fake_model_turn3, tool_executor=executor)
    await d3.chat_async("顺便评估一下贵州茅台", thread_id="tid-reuse-1")
    sup_600519 = captured_sup_facts["600519"] or ""
    assert "300308回撤统计" not in sup_600519
    assert "50 亿回购注销落地" not in sup_600519
    assert "美联储议息决议即将落地" in sup_600519
    clear_thread_fact_stores()
