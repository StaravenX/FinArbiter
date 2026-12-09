"""研究服务工具执行器与调度智能体单元测试。"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest
from langchain_core.messages import AIMessage

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import ScreenerFailureResult
from fin_arbiter.agent.tools import DispatchToolExecutor, _FilterArguments
from fin_arbiter.core.execution import (
    BudgetExhaustedError,
    ExecutionBudget,
    ExecutionContext,
    execution_context_scope,
)
from fin_arbiter.core.schema import AnalystReportsBundle, StockHoldingContext
from fin_arbiter.research.analysts.team import AnalystTeam
from fin_arbiter.research.data.web_search import ExtractedWebFact, WebSearchResult
from fin_arbiter.research.sandbox import PythonAnalysisResult, SandboxChartArtifact
from fin_arbiter.research.screener.engine import MarketSnapshotUnavailableError
from fin_arbiter.research.screener.industry import IndustryLookupError
from fin_arbiter.research.screener.schema import ScreenerStrategy, ScreeningResult
from tests.agent.conftest import BindableFakeChatModel


@pytest.mark.asyncio
async def test_tool_executor_resolve_stock_code():
    engine = MagicMock()
    engine.resolve_stock_code.return_value = [
        {"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1680.0, "industry": "白酒"}
    ]
    executor = DispatchToolExecutor(screener_engine=engine)
    summary, matches = await executor.resolve_stock_code(keyword="贵州茅台")

    assert "600519" in summary
    assert len(matches) == 1
    engine.resolve_stock_code.assert_called_once_with("贵州茅台")


@pytest.mark.asyncio
async def test_tool_executor_run_analysts_with_real_signature(mock_analyst_bundle):
    real_spec_team = create_autospec(AnalystTeam, instance=True)
    real_spec_team.run_async = AsyncMock(return_value=mock_analyst_bundle)

    executor = DispatchToolExecutor(analyst_team=real_spec_team)
    summary, bundle = await executor.run_analysts(
        stock_code="600519",
        dimensions=["fundamental"],
    )

    assert "分析师采掘报告: 600519" in summary
    assert "质地优" in summary
    assert bundle == mock_analyst_bundle
    real_spec_team.run_async.assert_awaited_once_with(
        stock_code="600519",
        dimensions=["fundamental"],
    )


@pytest.mark.asyncio
async def test_tool_executor_run_analysts_partial_dimension_output(mock_analyst_bundle):
    partial_bundle = AnalystReportsBundle(
        stock_code="600519",
        fundamental_fact=mock_analyst_bundle.fundamental_fact,
        fundamental_report=mock_analyst_bundle.fundamental_report,
        elapsed_times={"fundamental": 0.8},
        total_elapsed=0.8,
    )
    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=partial_bundle)

    executor = DispatchToolExecutor(analyst_team=mock_team)
    summary, bundle = await executor.run_analysts(
        stock_code="600519",
        dimensions=["fundamental"],
    )

    assert bundle == partial_bundle
    assert "基本面财报期: 2026Q3" in summary
    assert "基本面解读: 质地优" in summary
    assert "技术面" not in summary
    assert "资金面" not in summary
    assert "消息舆情" not in summary


@pytest.mark.asyncio
async def test_tool_executor_invalid_code_returns_error_message():
    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(side_effect=ValueError("未检索到股票 999999 的行情数据"))

    executor = DispatchToolExecutor(analyst_team=mock_team)
    summary, data = await executor.run_analysts(stock_code="999999")

    assert "999999 分析失败" in summary
    assert data is None


@pytest.mark.asyncio
async def test_tool_executor_filter_stocks():
    mock_pipeline = MagicMock()
    mock_result = ScreeningResult(
        candidates=[],
        user_query="寻找半导体低估值标的",
        strategy=ScreenerStrategy(strategy_name="低估值策略"),
        iterations=[],
        summary="【选股初筛完成】命中数量: 2 只\n全市场广度: 下跌占比 20.0%",
    )
    mock_pipeline.run.return_value = mock_result

    executor = DispatchToolExecutor(screener_pipeline=mock_pipeline)
    summary, result = await executor.filter_stocks(
        query="寻找半导体低估值标的",
        trend_filter=True,
        allow_relaxation=False,
    )

    assert "命中数量: 2 只" in summary
    assert "下跌占比 20.0%" in summary
    assert result == mock_result
    mock_pipeline.run.assert_called_once_with(
        user_query="寻找半导体低估值标的",
        max_iterations=2,
        trend_filter=True,
        allow_relaxation=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("exc", "expected_category", "expected_prefix"),
    [
        (MarketSnapshotUnavailableError("数据源超时"), "market_data", "【行情数据不可用】"),
        (IndustryLookupError("未知行业"), "industry", "【行业分类不可用】"),
        (ValueError("不支持的因子"), "unsupported_filter", "【筛选条件暂不支持】"),
    ],
)
async def test_tool_executor_filter_stocks_failures(exc, expected_category, expected_prefix):
    mock_pipeline = MagicMock()
    mock_pipeline.run.side_effect = exc

    executor = DispatchToolExecutor(screener_pipeline=mock_pipeline)
    summary, result = await executor.filter_stocks(query="高弹性标的")

    assert isinstance(result, ScreenerFailureResult)
    assert result.category == expected_category
    assert expected_prefix in summary


def test_filter_arguments_preserve_original_query():
    query = "半导体行业、低市盈率高股息"
    args = _FilterArguments.model_validate({"query": query, "trend_filter": True})
    assert args.query == query
    assert args.trend_filter is True


@pytest.mark.asyncio
async def test_tool_executor_arbitrate_stock_holding_context(mock_arbitration_result):
    captured: dict = {}

    async def fake_handler(*, stock_code: str, holding_context: StockHoldingContext, include_chart: bool):
        captured["stock_code"] = stock_code
        captured["holding_context"] = holding_context
        captured["include_chart"] = include_chart
        return mock_arbitration_result

    executor = DispatchToolExecutor(arbitrate_handler=fake_handler)
    summary, result = await executor.arbitrate_stock(
        stock_code="600519",
        is_holding=True,
        cost_price=1500.0,
        holding_shares=200,
        include_chart=True,
    )

    assert result == mock_arbitration_result
    assert "600519 综合评估完成" in summary
    assert captured["stock_code"] == "600519"
    assert captured["include_chart"] is True
    assert captured["holding_context"] == StockHoldingContext(
        stock_code="600519",
        is_holding=True,
        cost_price=1500.0,
        holding_shares=200,
    )


@pytest.mark.asyncio
async def test_tool_executor_arbitrate_stock_exception_returns_safe_message():
    async def failing_handler(**kwargs):
        raise TimeoutError("timeout")

    executor = DispatchToolExecutor(arbitrate_handler=failing_handler)
    summary, result = await executor.arbitrate_stock(stock_code="600519")

    assert "研究请求超时" in summary
    assert result is None


@pytest.mark.asyncio
async def test_tool_executor_arbitrate_concurrency_limit(mock_arbitration_result):
    active = 0
    maximum = 0
    release = asyncio.Event()

    async def tracked_handler(*, stock_code: str, holding_context: StockHoldingContext, include_chart: bool):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        try:
            if maximum >= 3:
                release.set()
            await asyncio.sleep(0.02)
            return mock_arbitration_result.model_copy(update={"stock_code": stock_code}, deep=True)
        finally:
            active -= 1

    executor = DispatchToolExecutor(
        arbitrate_handler=tracked_handler,
        max_arbitrate_concurrency=3,
    )
    codes = ["000001", "000002", "000003", "000004", "000005"]
    results = await asyncio.gather(*(executor.arbitrate_stock(stock_code=c) for c in codes))

    assert release.is_set()
    assert maximum == 3
    assert len(results) == 5


@pytest.mark.asyncio
async def test_create_tools_returns_native_tools(monkeypatch):
    from fin_arbiter.core import config as config_module

    engine = MagicMock()
    engine.resolve_stock_code.return_value = [
        {"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1680.0, "industry": "白酒"}
    ]
    executor = DispatchToolExecutor(screener_engine=engine)

    monkeypatch.setattr(config_module.settings, "web_search_provider", "eastmoney")
    monkeypatch.setattr(config_module.settings, "web_search_api_key", "em-test-key")
    tools = executor.create_tools()

    assert [t.name for t in tools] == [
        "resolve_stock_code",
        "filter_stocks",
        "run_analysts",
        "get_account_positions",
        "arbitrate_stock",
        "web_search",
        "run_python_analysis",
        "search_historical_memories",
    ]
    assert all(t.response_format == "content_and_artifact" for t in tools)

    resolve_tool = tools[0]
    msg = await resolve_tool.ainvoke(
        {"name": "resolve_stock_code", "args": {"keyword": "茅台"}, "id": "t1", "type": "tool_call"}
    )
    assert "600519" in msg.content
    assert msg.artifact[0]["stock_code"] == "600519"

    # 未配置联网搜索 Key 时自动省略 web_search 工具
    monkeypatch.setattr(config_module.settings, "web_search_api_key", "")
    tools_without_ws = executor.create_tools()
    assert "web_search" not in [t.name for t in tools_without_ws]


@pytest.mark.asyncio
async def test_dispatcher_single_turn_no_tools():
    model = BindableFakeChatModel(
        messages=iter([AIMessage(content="您好，我是 FinArbiter 投资研究服务，请问有什么可以帮您？")])
    )
    dispatcher = DispatcherAgent(model=model)
    res = await dispatcher.chat_async("你好")

    assert res.answer == "您好，我是 FinArbiter 投资研究服务，请问有什么可以帮您？"
    assert res.tool_records == []


@pytest.mark.asyncio
async def test_dispatcher_tool_calling_loop(mock_analyst_bundle):
    msg_round_1 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "run_analysts",
                "args": {"stock_code": "600519", "dimensions": ["fundamental"]},
                "id": "call_analyst_123",
                "type": "tool_call",
            }
        ],
    )
    msg_round_2 = AIMessage(content="经过分析，贵州茅台基本面质地优秀，ROE超过30%。")
    model = BindableFakeChatModel(messages=iter([msg_round_1, msg_round_2]))

    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=mock_analyst_bundle)
    executor = DispatchToolExecutor(analyst_team=mock_team)

    dispatcher = DispatcherAgent(model=model, tool_executor=executor)
    res = await dispatcher.chat_async("分析一下 600519 的基本面")

    assert "贵州茅台基本面质地优秀" in res.answer
    assert len(res.tool_records) == 1
    assert res.tool_records[0].tool_name == "run_analysts"
    assert len(res.artifacts.analyst_bundles) == 1
    assert res.artifacts.analyst_bundles[0].stock_code == "600519"
    mock_team.run_async.assert_awaited_once_with(stock_code="600519", dimensions=["fundamental"])


@pytest.mark.asyncio
async def test_dispatcher_stream_chat(mock_analyst_bundle):
    msg_round_1 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "run_analysts",
                "args": {"stock_code": "600519"},
                "id": "call_stream_123",
                "type": "tool_call",
            }
        ],
    )
    msg_round_2 = AIMessage(content="流式研报生成完毕。")
    model = BindableFakeChatModel(messages=iter([msg_round_1, msg_round_2]))

    mock_team = MagicMock()
    mock_team.run_async = AsyncMock(return_value=mock_analyst_bundle)
    executor = DispatchToolExecutor(analyst_team=mock_team)

    dispatcher = DispatcherAgent(model=model, tool_executor=executor)
    events = [ev async for ev in dispatcher.stream_chat("查看 600519 基本面")]

    event_names = [e.event for e in events]
    assert "think" in event_names
    assert "tool_start" in event_names
    assert "tool_done" in event_names
    assert "complete" in event_names


@pytest.mark.asyncio
async def test_dispatcher_snapshot_unavailable():
    msg_round_1 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "filter_stocks",
                "args": {"query": "筛选涨幅大于0的股票"},
                "id": "call_filter_fail",
                "type": "tool_call",
            }
        ],
    )
    model = BindableFakeChatModel(messages=iter([msg_round_1]))

    engine = MagicMock()
    engine.get_market_snapshot.side_effect = MarketSnapshotUnavailableError("数据源异常")
    executor = DispatchToolExecutor(screener_engine=engine)

    dispatcher = DispatcherAgent(model=model, tool_executor=executor)
    res = await dispatcher.chat_async("筛选涨幅大于0的股票")

    assert "【行情数据不可用】" in res.answer
    assert "数据源异常" in res.answer
    assert not res.artifacts.screening_candidates


@pytest.mark.asyncio
async def test_dispatcher_budget_cap():
    msg_call_1 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "resolve_stock_code",
                "args": {"keyword": "茅台"},
                "id": "call_1",
                "type": "tool_call",
            }
        ],
    )
    msg_call_2 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "resolve_stock_code",
                "args": {"keyword": "五粮液"},
                "id": "call_2",
                "type": "tool_call",
            }
        ],
    )
    model = BindableFakeChatModel(messages=iter([msg_call_1, msg_call_2]))

    engine = MagicMock()
    engine.resolve_stock_code.return_value = [
        {"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1680.0}
    ]
    executor = DispatchToolExecutor(screener_engine=engine)

    dispatcher = DispatcherAgent(model=model, tool_executor=executor)
    res = await dispatcher.chat_async("查一下茅台和五粮液", max_steps=1)

    assert res.artifacts.exhausted is True
    assert "【调度超限】" in res.answer
    assert "已达到最大工具调用步数限制" in res.answer


@pytest.mark.asyncio
async def test_dispatcher_malformed_tool_input():
    msg_round_1 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "resolve_stock_code",
                "args": {"keyword": ""},
                "id": "call_malformed",
                "type": "tool_call",
            }
        ],
    )
    msg_round_2 = AIMessage(content="参数校验失败，已向用户提示。")
    model = BindableFakeChatModel(messages=iter([msg_round_1, msg_round_2]))

    dispatcher = DispatcherAgent(model=model)
    res = await dispatcher.chat_async("查询股票代码")

    assert "参数校验失败" in res.answer
    assert len(res.tool_records) == 1
    assert "Error invoking tool" in res.tool_records[0].output_summary


@pytest.mark.asyncio
async def test_dispatcher_isolated_simultaneous_requests(mock_analyst_bundle):
    bundle_a = mock_analyst_bundle
    bundle_b = mock_analyst_bundle.model_copy(deep=True)
    bundle_b.stock_code = "000858"
    bundle_b.fundamental_fact.stock_code = "000858"
    bundle_b.fundamental_fact.summary = "浓香白酒代表"

    team = MagicMock()

    async def _run_team(stock_code, **kwargs):
        if stock_code == "600519":
            await asyncio.sleep(0.02)
            return bundle_a
        await asyncio.sleep(0.01)
        return bundle_b

    team.run_async = AsyncMock(side_effect=_run_team)
    executor = DispatchToolExecutor(analyst_team=team)

    async def _dispatch_one(code: str):
        model = BindableFakeChatModel(
            messages=iter(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "run_analysts",
                                "args": {"stock_code": code},
                                "id": f"call_{code}",
                                "type": "tool_call",
                            }
                        ],
                    ),
                    AIMessage(content=f"完成 {code} 分析"),
                ]
            )
        )
        agent = DispatcherAgent(model=model, tool_executor=executor)
        return await agent.chat_async(f"分析 {code}")

    res_a, res_b = await asyncio.gather(_dispatch_one("600519"), _dispatch_one("000858"))

    assert len(res_a.artifacts.analyst_bundles) == 1
    assert res_a.artifacts.analyst_bundles[0].stock_code == "600519"
    assert len(res_b.artifacts.analyst_bundles) == 1
    assert res_b.artifacts.analyst_bundles[0].stock_code == "000858"


@pytest.mark.asyncio
async def test_dispatcher_execution_budget_guard():
    """验证 @before_model 中间件在超出模型调用预算时中止调度。"""
    msg_round_1 = AIMessage(
        content="",
        tool_calls=[
            {"name": "resolve_stock_code", "args": {"keyword": "茅台"}, "id": "c1", "type": "tool_call"}
        ],
    )
    msg_round_2 = AIMessage(content="完成")
    model = BindableFakeChatModel(messages=iter([msg_round_1, msg_round_2]))

    engine = MagicMock()
    engine.resolve_stock_code.return_value = [
        {"stock_code": "600519", "stock_name": "贵州茅台", "current_price": 1680.0, "industry": "白酒"}
    ]
    agent = DispatcherAgent(model=model, tool_executor=DispatchToolExecutor(screener_engine=engine))
    ctx = ExecutionContext(task_id="dispatch-budget", budget=ExecutionBudget(max_model_calls=1))

    with execution_context_scope(ctx), pytest.raises(BudgetExhaustedError, match="调用次数达到上限"):
        await agent.chat_async("查茅台")


@pytest.mark.asyncio
async def test_dispatcher_web_search_card_and_arbitrate_follow_up(mock_arbitration_result):
    """验证主控先联网追查客观事实并输出 SSE 卡片，再将其传入 arbitrate_stock 完成综合评估。"""
    ws_result = WebSearchResult(
        query="贵州茅台 最新批价",
        provider="bocha",
        raw_hit_count=2,
        time_filtered_out=0,
        facts=[
            ExtractedWebFact(
                event_date="2026-10-15",
                category="INDUSTRY",
                fact="飞天茅台散瓶批价稳于 2250 元附近，渠道库存去化平稳。",
                source="财联社",
                url="https://example.com/maotai",
            )
        ],
        summary="飞天茅台批价稳于 2250 元附近。",
    )
    ws_handler = MagicMock(return_value=ws_result)
    arb_handler = AsyncMock(return_value=mock_arbitration_result)

    executor = DispatchToolExecutor(
        web_search_handler=ws_handler,
        arbitrate_handler=arb_handler,
    )
    msg_1 = AIMessage(
        content="",
        tool_calls=[
            {"name": "web_search", "args": {"query": "贵州茅台 最新批价"}, "id": "ws1", "type": "tool_call"}
        ],
    )
    msg_2 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "arbitrate_stock",
                "args": {
                    "stock_code": "600519",
                    "supplementary_facts": "2026-10-15 飞天茅台散瓶批价稳于 2250 元附近",
                },
                "id": "arb1",
                "type": "tool_call",
            }
        ],
    )
    msg_3 = AIMessage(content="综合分析完成。")
    model = BindableFakeChatModel(messages=iter([msg_1, msg_2, msg_3]))

    agent = DispatcherAgent(model=model, tool_executor=executor)
    events = [ev async for ev in agent.stream_chat("结合最新批价评估一下 600519 能不能买")]

    tool_done_events = [ev for ev in events if ev.event == "tool_done"]
    assert len(tool_done_events) == 2
    ws_card = tool_done_events[0].data["card"]
    assert ws_card["type"] == "web_search_facts"
    assert ws_card["facts"][0]["source"] == "财联社"

    arb_handler.assert_awaited_once()
    assert "2250 元" in arb_handler.call_args.kwargs["supplementary_facts"]

    complete_ev = events[-1]
    assert complete_ev.event == "complete"
    assert len(complete_ev.data["artifacts"]["web_search_results"]) == 1
    assert "【联网补充事实】" in complete_ev.data["answer"]
    assert "2250 元" in complete_ev.data["answer"]


@pytest.mark.asyncio
async def test_dispatcher_python_analysis_card_and_arbitrate_follow_up(mock_arbitration_result):
    """验证主控先调用沙箱计算并输出 SSE 卡片，再将量化结果传入 arbitrate_stock 完成综合评估。"""
    sbx_result = PythonAnalysisResult(
        title="600519 区间最大回撤测算",
        status="SUCCEEDED",
        exit_code=0,
        stdout="60日最大回撤: -8.65%",
        structured_output={"max_drawdown_pct": -8.65, "volatility_pct": 18.2},
        charts=[
            SandboxChartArtifact(
                filename="abc_drawdown.png",
                path="C:/charts/sandbox/abc_drawdown.png",
                mime_type="image/png",
                size_bytes=2048,
            )
        ],
        staged_files=["/data/kline_600519.csv", "/data/manifest.json"],
        elapsed=1.2,
    )
    sbx_handler = MagicMock(return_value=sbx_result)
    arb_handler = AsyncMock(return_value=mock_arbitration_result)

    executor = DispatchToolExecutor(
        python_analysis_handler=sbx_handler,
        arbitrate_handler=arb_handler,
    )
    msg_1 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "run_python_analysis",
                "args": {
                    "title": "600519 区间最大回撤测算",
                    "code": "print('calc')",
                    "stock_codes": ["600519"],
                },
                "id": "sbx1",
                "type": "tool_call",
            }
        ],
    )
    msg_2 = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "arbitrate_stock",
                "args": {
                    "stock_code": "600519",
                    "supplementary_facts": "60日最大回撤 -8.65%，年化波动率 18.2%",
                },
                "id": "arb1",
                "type": "tool_call",
            }
        ],
    )
    msg_3 = AIMessage(content="综合分析完成。")
    model = BindableFakeChatModel(messages=iter([msg_1, msg_2, msg_3]))

    agent = DispatcherAgent(model=model, tool_executor=executor)
    events = [ev async for ev in agent.stream_chat("帮我算一下 600519 回撤再做评估")]

    tool_done_events = [ev for ev in events if ev.event == "tool_done"]
    assert len(tool_done_events) == 2
    sbx_card = tool_done_events[0].data["card"]
    assert sbx_card["type"] == "python_analysis"
    assert sbx_card["status"] == "SUCCEEDED"
    assert sbx_card["structured_output"]["max_drawdown_pct"] == -8.65
    assert sbx_card["charts"][0]["filename"] == "abc_drawdown.png"

    arb_handler.assert_awaited_once()
    assert "-8.65%" in arb_handler.call_args.kwargs["supplementary_facts"]

    complete_ev = events[-1]
    assert complete_ev.event == "complete"
    assert len(complete_ev.data["artifacts"]["analysis_results"]) == 1
    assert "【量化计算与图表】" in complete_ev.data["answer"]
    assert "abc_drawdown.png" in complete_ev.data["answer"]


@pytest.mark.asyncio
async def test_dispatcher_streams_thinking_steps_and_sandbox_code():
    """验证调度流分轮推送思考过程、沙箱前置/后置代码卡片，并在终稿剥离 <think> 标签。"""
    py_code = "import pandas as pd\nprint('drawdown=-8.65%')"
    sbx_result = PythonAnalysisResult(
        title="600519 区间回撤测算",
        code=py_code,
        status="SUCCEEDED",
        exit_code=0,
        stdout="drawdown=-8.65%",
        structured_output={"max_drawdown_pct": -8.65},
        staged_files=["/data/kline_600519.csv"],
        elapsed=0.6,
    )
    executor = DispatchToolExecutor(python_analysis_handler=MagicMock(return_value=sbx_result))

    msg_1 = AIMessage(
        content="<think>先检查回撤</think>我将拉取茅台日线并用沙箱画回撤图。",
        additional_kwargs={"reasoning_content": "先算60日最大回撤"},
        tool_calls=[
            {
                "name": "run_python_analysis",
                "args": {
                    "title": "600519 区间回撤测算",
                    "code": py_code,
                    "stock_codes": ["600519"],
                },
                "id": "sbx_think_1",
                "type": "tool_call",
            }
        ],
    )
    msg_2 = AIMessage(content="<think>结果已确认</think>茅台60日最大回撤为 -8.65%。")
    model = BindableFakeChatModel(messages=iter([msg_1, msg_2]))

    agent = DispatcherAgent(model=model, tool_executor=executor)
    events = [ev async for ev in agent.stream_chat("算一下茅台60日最大回撤")]

    think_events = [ev for ev in events if ev.event == "think"]
    # 第 0 条为初始意图研判，第 1 条为第 1 轮推理规划（含代码），第 2 条为终轮综合推理
    assert len(think_events) == 3
    plan_think = think_events[1]
    assert plan_think.stage == "推理规划"
    assert plan_think.message == "我将拉取茅台日线并用沙箱画回撤图。"
    assert plan_think.data["content"] == "我将拉取茅台日线并用沙箱画回撤图。"
    assert "先算60日最大回撤" not in plan_think.data["content"]
    assert "先算60日最大回撤" in plan_think.data["reasoning"]
    assert "先检查回撤" in plan_think.data["reasoning"]
    assert plan_think.data["planned_tools"] == ["run_python_analysis"]
    assert plan_think.data["code_blocks"][0]["code"] == py_code

    final_think = think_events[2]
    assert final_think.stage == "综合推理"
    assert final_think.message == "已完成综合推理，正在汇总结论..."
    assert final_think.data["content"] == ""
    assert "结果已确认" in final_think.data["reasoning"]

    tool_start_ev = next(ev for ev in events if ev.event == "tool_start")
    assert tool_start_ev.data["card"]["type"] == "python_analysis_code"
    assert tool_start_ev.data["card"]["code"] == py_code

    tool_done_ev = next(ev for ev in events if ev.event == "tool_done")
    assert tool_done_ev.data["card"]["type"] == "python_analysis"
    assert tool_done_ev.data["card"]["code"] == py_code

    # 验证事件顺序：第 1 轮思考早于 tool_start
    assert events.index(plan_think) < events.index(tool_start_ev)

    complete_ev = events[-1]
    assert complete_ev.event == "complete"
    assert "<think>" not in complete_ev.data["answer"]
    assert "茅台60日最大回撤为 -8.65%。" in complete_ev.data["answer"]
    assert len(complete_ev.data["thinking_steps"]) == 2
    assert complete_ev.data["thinking_steps"][0]["content"] == "我将拉取茅台日线并用沙箱画回撤图。"
    assert "先算60日最大回撤" in complete_ev.data["thinking_steps"][0]["reasoning"]
    assert complete_ev.data["thinking_steps"][0]["code_blocks"][0]["code"] == py_code
    assert complete_ev.data["artifacts"]["analysis_results"][0]["code"] == py_code


@pytest.mark.asyncio
async def test_tool_executor_run_analysts_exposes_news_and_global_snapshot(mock_analyst_bundle):
    """验证 run_analysts 工具返回值向主控透出外盘基准及消息面宏观与风险要点。"""
    enriched = mock_analyst_bundle.model_copy(deep=True)
    enriched.news_fact.global_market_snapshot = ["纳斯达克: 23826.04 (-1.49%)"]
    enriched.news_report.macro_policy_impact = "海外算力链短期受纳指回调情绪传导"
    enriched.news_report.catalysts_and_risks = "关注 1.6T 放量与关税边界"
    enriched.news_report.bearish_signals = ["北美需求预期扰动"]

    analyst_team = MagicMock()
    analyst_team.run_async = AsyncMock(return_value=enriched)
    executor = DispatchToolExecutor(analyst_team=analyst_team)

    summary, _ = await executor.run_analysts(stock_code="600519")
    assert "外盘基准: 纳斯达克: 23826.04 (-1.49%)" in summary
    assert "宏观与传导: 海外算力链短期受纳指回调情绪传导" in summary
    assert "偏空风险: 北美需求预期扰动" in summary
