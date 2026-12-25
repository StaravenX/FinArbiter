"""多空分析竞技场单元测试。

验证事实整合、两轮多空分析流程与 DebateMemo 结构化输出。
"""

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage

from fin_arbiter.core.schema import (
    DebateMemo,
    FullDebateRecord,
    FundamentalInterpretation,
    NewsInterpretation,
    SentimentInterpretation,
    StockHoldingContext,
    TechnicalInterpretation,
)
from fin_arbiter.research.debate.arena import DebateArena, format_facts_summary


def test_format_facts_summary_with_models() -> None:
    """验证使用结构化 Pydantic 研报模型整合事实底稿。"""
    tech = TechnicalInterpretation(
        stock_code="600519",
        trade_date="2026-10-15",
        trend_state="多头排列稳步走强",
        volume_price_analysis="温和放量突破，换手健康",
        bullish_signals=["站上所有均线", "MACD水上金叉"],
        bearish_signals=["接近前高强阻力区"],
        key_supports=[1750.0, 1720.0],
        key_resistances=[1850.0],
        breakdown_level=1720.0,
        summary="技术面均线多头排列，量价稳步配合。",
    )
    fund = FundamentalInterpretation(
        stock_code="600519",
        report_period="2026年中报",
        valuation_assessment="当前估值处于历史中位数偏下",
        profitability_analysis="ROE 保持在 30% 以上水平",
        growth_and_cash_flow="净利润同比增长 15%，经营现金流极其充沛",
        solvency_and_debt="资产负债率不足 15%，无有息负债",
        fundamental_strengths=["高端白酒绝对护城河", "极高净利率与自由现金流"],
        fundamental_risks=["行业商务消费复苏节奏较缓"],
        summary="基本面极度扎实",
    )
    sent = SentimentInterpretation(
        stock_code="600519",
        trade_date="2026-10-15",
        main_force_intent="近 5 日主力资金持续净流入 15 亿元，呈震荡建仓特征",
        retail_divergence="散户筹码加速向主力集中，多空剪刀差走阔",
        market_heat_cycle="全市场人气排名升至第 12 位，板块联动性增强",
        bullish_signals=["主力持续大单净买入", "北向资金重回净买入"],
        bearish_signals=["短期关注度较高面临跟风盘兑现压力"],
        summary="情绪与资金共振偏多",
    )
    news = NewsInterpretation(
        stock_code="600519",
        as_of_date="2026-10-15",
        macro_policy_impact="消费刺激政策有望改善高端白酒需求",
        company_announcement_impact="特别分红预案落地",
        catalysts_and_risks="催化剂为四季度旺季备货",
        bullish_signals=["拟推特别分红方案", "券商一致给予买入评级"],
        bearish_signals=["中高端商务宴请需求复苏弱于预期"],
        summary="消息面偏正面催化",
    )
    holding = StockHoldingContext(
        stock_code="600519",
        stock_name="贵州茅台",
        is_holding=True,
        cost_price=1650.0,
        holding_shares=200,
        unrealized_pnl_pct=7.88,
    )

    facts = format_facts_summary(
        technical=tech,
        fundamental=fund,
        sentiment=sent,
        news=news,
        holding_context=holding,
    )

    assert "贵州茅台" in facts
    assert "持仓成本均价: 1650.0" in facts
    assert "=== 技术面量化客观研报 ===" in facts
    assert "=== 基本面与财报客观研报 ===" in facts
    assert "=== 资金与情绪客观研报 ===" in facts
    assert "=== 消息与宏观政策客观研报 ===" in facts
    assert "特别分红方案" in facts


def test_debate_arena_mock_flow() -> None:
    """使用 Mock 验证两轮完整分析交锋与辩论备忘录结构。"""
    mock_memo_dict = {
        "stock_code": "000001",
        "bullish_arguments": [
            "零售银行业务转型企稳，净息差收窄放缓",
            "主力资金连续净流入，底部放量站上 60 日均线",
        ],
        "bearish_arguments": [
            "房地产对公信贷资产质量仍有暴露风险",
            "宏观经济复苏节奏较缓压制信贷需求",
        ],
        "consensus_strengths": ["拨备覆盖率充足，抗风险底线扎实"],
        "consensus_risk_factors": ["宏观息差收窄与信用成本压力"],
        "key_disagreements": ["估值是否已经充分反映了资产质量包袱"],
        "dominant_side": "BULL_DOMINANT",
        "invalidation_triggers": [
            "跌破 MA60 防守均线",
            "下季度不良贷款率反弹超过 15 个基点",
        ],
        "debate_verdict": "多方在低估值与资金托底上论据更充分，空方提示了房地产敞口风险但已有充分计提，综合判定多方占优。",
    }

    mock_model = MagicMock()
    r1_bull = AIMessage(content="【多方立论】银行估值历史底部，PB 仅 0.5 倍，主力资金持续净买入。")
    r1_bear = AIMessage(content="【空方质询】房地产敞口不良尚未完全出清，息差收窄趋势未逆转。")
    r2_bull = AIMessage(content="【多方答辩】拨备充足已完全吸收不良冲击，证伪条件为破 60 日均线。")
    r2_bear = AIMessage(content="【空方施压】若经济复苏不及预期，下行仍有 15% 估值下探空间。")

    def _route_invoke(messages, **_kwargs):
        sys_text = messages[0].content
        user_text = messages[1].content
        if "多头策略研究员" in sys_text:
            return r2_bull if "第二轮多头回应要求" in user_text else r1_bull
        return r2_bear if "第二轮空头交叉回应任务" in user_text else r1_bear

    mock_model.invoke.side_effect = _route_invoke
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[{"name": "DebateMemo", "args": mock_memo_dict, "id": "call_memo", "type": "tool_call"}],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured

    arena = DebateArena(model=mock_model, model_name="mock-model")

    record = arena.conduct_debate(
        stock_code="000001",
        technical_report={"trend": "uptrend", "signal": "BUY"},
        fundamental_report={"pe": 6.2, "roe": 11.5},
        sentiment_report={"net_inflow": 50000000},
        news_report={"notices": ["分红公告"]},
    )

    assert isinstance(record, FullDebateRecord)
    assert record.stock_code == "000001"
    assert len(record.rounds) == 2
    assert record.rounds[0].round_num == 1
    assert "多方立论" in record.rounds[0].bull_statement
    assert "空方质询" in record.rounds[0].bear_statement
    assert record.rounds[1].round_num == 2
    assert "多方答辩" in record.rounds[1].bull_statement
    assert "空方施压" in record.rounds[1].bear_statement

    assert isinstance(record.memo, DebateMemo)
    assert record.memo.dominant_side == "BULL_DOMINANT"
    assert len(record.memo.bullish_arguments) == 2
    assert len(record.memo.bearish_arguments) == 2
    assert len(record.memo.invalidation_triggers) == 2


def test_debate_prompts_distinguish_tactical_valuation_from_structural_breakdown() -> None:
    """验证辩论与汇总提示词区分底层逻辑破产与估值分位、短线乖离等战术节奏分歧。"""
    mock_memo_dict = {
        "stock_code": "600036",
        "bullish_arguments": ["ROE 与股息率稳健，中期均线结构完整"],
        "bearish_arguments": ["5年PE分位偏高且短期获利盘面临消化"],
        "consensus_strengths": ["资产质量与盈利韧性稳固"],
        "consensus_risk_factors": ["短期估值分位偏高需等待回踩"],
        "key_disagreements": ["估值重估可持续性与短期买点节奏"],
        "dominant_side": "BALANCED",
        "invalidation_triggers": ["有效跌破 MA60 且盈利增速转负"],
        "debate_verdict": "基本面与趋势支撑完好，仅存估值分位与节奏分歧，判定 BALANCED。",
    }

    mock_model = MagicMock()
    captured: dict[str, str] = {}

    def _route_invoke(messages, **_kwargs):
        sys_text = messages[0].content
        user_text = messages[1].content
        if "多头策略研究员" in sys_text:
            if "第二轮多头回应要求" in user_text:
                captured["r2_bull_user"] = user_text
                return AIMessage(content="r2_bull")
            captured["r1_bull_user"] = user_text
            return AIMessage(content="r1_bull")
        if "第二轮空头交叉回应任务" in user_text:
            captured["r2_bear_user"] = user_text
            return AIMessage(content="r2_bear")
        captured["r1_bear_user"] = user_text
        return AIMessage(content="r1_bear")

    mock_model.invoke.side_effect = _route_invoke
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[{"name": "DebateMemo", "args": mock_memo_dict, "id": "call_memo", "type": "tool_call"}],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured

    arena = DebateArena(model=mock_model, model_name="mock-model")
    record = arena.conduct_debate(
        stock_code="600036",
        technical_report={"trend": "uptrend"},
        fundamental_report={"pe_percentile_5y": 95.0, "roe_ttm": 15.0},
        sentiment_report={"net_inflow": 10000000},
        news_report={"notices": []},
    )

    assert record.memo.dominant_side == "BALANCED"

    assert "r1_bull" not in captured["r1_bear_user"]
    assert "r1_bear" not in captured["r1_bull_user"]
    pushback_user_text = captured["r2_bear_user"]
    assert "r1_bull" in pushback_user_text
    assert "r2_bull" not in pushback_user_text
    assert "基本面/趋势实质受损" in pushback_user_text
    assert "短期波动分歧" in pushback_user_text
    assert "证伪或出清" in pushback_user_text

    synth_messages = structured.invoke.call_args.args[0]
    synth_system_text = synth_messages[0].content
    assert "不因发言先后顺序对末尾一方额外加权" in synth_system_text
    assert "双方核心论点力量相当" in synth_system_text
    assert "实质动摇核心看多逻辑" in synth_system_text


def test_debate_prompts_avoid_leading_words() -> None:
    from fin_arbiter.research.debate.arena import (
        BEAR_RESEARCHER_SYSTEM,
        BULL_RESEARCHER_SYSTEM,
        DEBATE_SYNTHESIS_SYSTEM,
    )

    forbidden = ("避免", "防止", "建议", "警惕", "勿")
    for name, prompt in (
        ("BULL_RESEARCHER_SYSTEM", BULL_RESEARCHER_SYSTEM),
        ("BEAR_RESEARCHER_SYSTEM", BEAR_RESEARCHER_SYSTEM),
        ("DEBATE_SYNTHESIS_SYSTEM", DEBATE_SYNTHESIS_SYSTEM),
    ):
        hits = [w for w in forbidden if w in prompt]
        assert not hits, f"{name} contains leading words: {hits}"


def test_debate_dual_dimensions_and_market_regime_injection() -> None:
    """验证 DebateMemo 支持 thesis_status/timing_pressure 双维字段，并注入去噪多周期市场简报。"""
    captured_users: list[str] = []
    mock_model = MagicMock()

    def _route(messages, **_kwargs):
        captured_users.append(messages[1].content)
        return AIMessage(content="statement")

    mock_model.invoke.side_effect = _route
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "DebateMemo",
                    "args": {
                        "stock_code": "300308",
                        "bullish_arguments": ["盈利高增且均线多头"],
                        "bearish_arguments": ["估值分位与乖离偏高"],
                        "dominant_side": "BULL_DOMINANT",
                        "thesis_status": "INTACT",
                        "timing_pressure": "HIGH",
                        "debate_verdict": "底层逻辑完好，仅位置偏高。",
                    },
                    "id": "call_memo",
                    "type": "tool_call",
                }
            ],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured

    regime = {
        "total_count": 5200,
        "decline_ratio": 0.73,
        "adv_20d_ratio": 0.59,
        "median_pct_20d": 2.16,
        "index_trends": {"sh000300": {"name": "沪深300", "pct_20d": 6.21, "above_ma20": True}},
    }
    arena = DebateArena(model=mock_model, model_name="mock-model")
    record = arena.conduct_debate(
        stock_code="300308",
        technical_report={"trend": "uptrend"},
        fundamental_report={"roe": 40.0},
        sentiment_report={"flow": "mixed"},
        news_report={"notices": []},
        market_regime=regime,
    )
    assert record.memo.thesis_status == "INTACT"
    assert record.memo.timing_pressure == "HIGH"
    assert all("宽基趋势" in u and "当日下跌占比" not in u for u in captured_users)
    synth_messages = structured.invoke.call_args.args[0]
    assert "thesis_status" in synth_messages[0].content
    assert "timing_pressure" in synth_messages[0].content
    assert "宽基趋势" in synth_messages[1].content
    assert "当日下跌占比" not in synth_messages[1].content
