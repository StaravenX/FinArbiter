"""研究服务工具执行器与调度智能体单元测试。"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, create_autospec

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import Field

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
from fin_arbiter.core.token_budget import ContextBudget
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

    monkeypatch.setattr(config_module.settings, "web_search_provider", "baidu")
    monkeypatch.setattr(config_module.settings, "web_search_api_key", "bd-test-key")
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


class _OverflowThenRecoverModel(BindableFakeChatModel):
    seen_inputs: list[list[object]] = Field(default_factory=list)
    fail_first_with: str = ""
    attempts: int = 0

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.attempts += 1
        self.seen_inputs.append(list(messages))
        if self.attempts == 1 and self.fail_first_with:
            raise RuntimeError(self.fail_first_with)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


@pytest.mark.asyncio
async def test_dispatcher_no_checkpointer_compacts_in_run_and_recovers_overflow(mock_analyst_bundle):
    # 1. 无检查点模式下在同一次运行的多轮工具间自动折叠旧工具并完成
    long_bundle = mock_analyst_bundle.model_copy(deep=True)
    long_bundle.stock_code = "300724"
    long_bundle.technical_fact.stock_code = "300724"
    long_bundle.fundamental_fact.stock_code = "300724"
    long_bundle.news_report.summary = "详尽催化事件跟踪。" * 450

    team = MagicMock()
    team.run_async = AsyncMock(return_value=long_bundle)
    executor = DispatchToolExecutor(analyst_team=team)

    model = _OverflowThenRecoverModel(
        seen_inputs=[],
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "run_analysts", "args": {"stock_code": "300724"}, "id": "nc_1", "type": "tool_call"}
                    ],
                ),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "run_analysts", "args": {"stock_code": "300724"}, "id": "nc_2", "type": "tool_call"}
                    ],
                ),
                AIMessage(content="无检查点长对话完成。"),
            ]
        ),
    )
    # 小预算促使第 2/3 次调用时自动折叠第 1 次大工具正文
    budget = ContextBudget(window_tokens=16000, output_reserve_tokens=4096, safety_ratio=0.85)
    dispatcher = DispatcherAgent(
        model=model,
        tool_executor=executor,
        checkpointer=None,
        context_budget=budget,
    )
    res = await dispatcher.chat_async("连续两次深度追踪 300724", max_steps=4)
    assert "无检查点长对话完成" in res.answer
    # 确认早先工具被折叠而未把完整超长重复文本直接塞进最后一次模型输入
    last_tool_msgs = [m for m in model.seen_inputs[-1] if isinstance(m, ToolMessage)]
    assert any("[已折叠工具:run_analysts" in str(m.content) for m in last_tool_msgs)
    assert res.context_window.estimated_input_tokens <= res.context_window.input_limit_tokens
    assert res.token_usage.folded_tool_groups >= 1
    assert res.token_usage.saved_input_tokens > 0

    # 2. 服务商返回上下文超限时单次缩容重试成功，并保留执行预算计数
    recover_model = _OverflowThenRecoverModel(
        seen_inputs=[],
        fail_first_with="Error code: 400 - context_length_exceeded: maximum context length",
        messages=iter([AIMessage(content="缩容重试后恢复完成。")]),
    )
    ctx = ExecutionContext(task_id="overflow-retry")
    disp_recover = DispatcherAgent(
        model=recover_model,
        tool_executor=executor,
        context_budget=ContextBudget(window_tokens=16000, output_reserve_tokens=4096),
    )
    with execution_context_scope(ctx):
        res_rec = await disp_recover.chat_async(
            "恢复测试",
            history=[
                {"role": "user", "content": "早期长背景" * 300},
                {"role": "assistant", "content": "早期分析" * 300},
            ],
        )
    assert "缩容重试后恢复完成" in res_rec.answer
    assert recover_model.attempts == 2
    assert ctx.usage.model_calls == 2
    assert ctx.usage.retries == 1

    # 3. 普通非上下文过长故障不触发缩容重试
    net_model = _OverflowThenRecoverModel(
        seen_inputs=[],
        fail_first_with="502 Bad Gateway",
        messages=iter([AIMessage(content="unused")]),
    )
    disp_net = DispatcherAgent(model=net_model, tool_executor=executor)
    with pytest.raises(RuntimeError, match="502 Bad Gateway"):
        await disp_net.chat_async("网络故障测试")
    assert net_model.attempts == 1


@pytest.mark.asyncio
async def test_dispatcher_compaction_disable_fallback():
    # 关闭压缩开关时保留原始消息并沿用硬上限拦截
    tiny_budget = ContextBudget(window_tokens=6000, output_reserve_tokens=2000)
    disp_disabled = DispatcherAgent(
        model=BindableFakeChatModel(messages=iter([AIMessage(content="ok")])),
        enable_context_compaction=False,
        context_budget=tiny_budget,
    )
    with pytest.raises(BudgetExhaustedError):
        await disp_disabled.chat_async("分析" * 3000)


@pytest.mark.asyncio
async def test_dispatcher_same_count_tool_change_and_overflow_retry_budget():
    async def _t1(x: str) -> tuple[str, None]:
        return x, None

    async def _t2_short(x: str) -> tuple[str, None]:
        return x, None

    async def _t2_long(x: str) -> tuple[str, None]:
        return x, None

    base_tools = [
        StructuredTool.from_function(coroutine=_t1, name="t1", description="短工具1", response_format="content_and_artifact"),
        StructuredTool.from_function(coroutine=_t2_short, name="t2", description="短工具2", response_format="content_and_artifact"),
    ]
    changed_tools = [
        StructuredTool.from_function(coroutine=_t1, name="t1", description="短工具1", response_format="content_and_artifact"),
        StructuredTool.from_function(
            coroutine=_t2_long,
            name="t2",
            description="大幅扩展后的工具描述" * 400,
            response_format="content_and_artifact",
        ),
    ]
    agent = DispatcherAgent(
        model=BindableFakeChatModel(messages=iter([AIMessage(content="ok")])),
        tools=base_tools,
    )

    from langchain.agents.middleware.types import ModelRequest
    from langchain_core.messages import HumanMessage, SystemMessage

    from fin_arbiter.agent.compaction import build_execution_control_guard

    mw = build_execution_control_guard(
        default_tool_ids=agent._tool_ids,
        default_tool_tokens=agent._tool_tokens,
        context_budget=ContextBudget(window_tokens=6000, output_reserve_tokens=2000),
        summary_model=None,
        enable_context_compaction=True,
    )
    req = ModelRequest(
        model=agent.model,
        messages=[HumanMessage(content="你好" * 800, id="u1")],
        system_message=SystemMessage(content="sys"),
        tools=changed_tools,
        state={},
        runtime=MagicMock(),
    )

    async def _fake_handler(_req):
        return AIMessage(content="ok")

    # changed_tools 描述大幅膨胀且无法折叠，应重算 t_tokens 并触发 BudgetExhaustedError
    with pytest.raises(BudgetExhaustedError):
        await mw.awrap_model_call(req, _fake_handler)

    # 溢出恢复在 max_retries=0 时立即因重试预算耗尽中止，不额外消耗摘要模型调用
    sum_calls = 0

    class _CountingSummaryModel(BindableFakeChatModel):
        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            nonlocal sum_calls
            sum_calls += 1
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    overflow_model = _OverflowThenRecoverModel(
        seen_inputs=[],
        fail_first_with="context_length_exceeded",
        messages=iter([AIMessage(content="unused")]),
    )
    disp_no_retry = DispatcherAgent(
        model=overflow_model,
        summary_model=_CountingSummaryModel(messages=iter([AIMessage(content="{}")])),
    )
    ctx_no_retry = ExecutionContext(
        task_id="no-retry",
        budget=ExecutionBudget(max_model_calls=4, max_retries=0),
    )
    with execution_context_scope(ctx_no_retry), pytest.raises(BudgetExhaustedError, match="重试次数达到上限"):
        await disp_no_retry.chat_async("触发溢出")
    assert sum_calls == 0


@pytest.mark.asyncio
async def test_dispatcher_streams_tool_progress_events_live():
    from fin_arbiter.core.execution import emit_tool_progress

    progress_seen_before_done: list[str] = []

    async def _slow_arbitrate(stock_code: str) -> tuple[str, None]:
        emit_tool_progress(
            sub_stage="analysts_start",
            stage="四维分析",
            message=f"正在分析 {stock_code}",
            data={"stock_code": stock_code},
        )
        await asyncio.sleep(0.02)
        await asyncio.to_thread(
            emit_tool_progress,
            sub_stage="analyst_done",
            stage="四维分析",
            message="技术面分析完成",
            data={"dimension": "technical", "elapsed": 0.1},
        )
        return f"{stock_code} 评估完成", None

    tools = [
        StructuredTool.from_function(
            coroutine=_slow_arbitrate,
            name="arbitrate_stock",
            description="模拟评估工具",
            response_format="content_and_artifact",
        )
    ]
    model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="开始评估",
                    tool_calls=[
                        {"id": "tc_live_1", "name": "arbitrate_stock", "args": {"stock_code": "600519"}}
                    ],
                ),
                AIMessage(content="最终结论"),
            ]
        )
    )
    agent = DispatcherAgent(model=model, tools=tools)

    events = []
    async for ev in agent.stream_chat("评估 600519"):
        events.append(ev)
        if ev.event == "tool_progress":
            progress_seen_before_done.append(str((ev.data or {}).get("sub_stage")))

    names = [ev.event for ev in events]
    assert "tool_progress" in names
    assert progress_seen_before_done == ["analysts_start", "analyst_done"]
    idx_start = names.index("tool_start")
    idx_done = names.index("tool_done")
    progress_indices = [i for i, n in enumerate(names) if n == "tool_progress"]
    assert all(idx_start < idx < idx_done for idx in progress_indices)

    for idx in progress_indices:
        payload = events[idx].data or {}
        assert payload.get("parent_tool_call_id") == "tc_live_1"
        assert payload.get("tool_name") == "arbitrate_stock"

    done_payload = events[idx_done].data or {}
    assert done_payload.get("tool_call_id") == "tc_live_1"
    assert isinstance(done_payload.get("elapsed"), float)


def test_web_search_nested_progress_emission():
    from fin_arbiter.core.execution import progress_emitter_scope, tool_call_scope
    from fin_arbiter.research.data.web_search import RawSearchHit, run_web_fact_search

    class _FakeProvider:
        provider_name = "fake"

        def search(self, query: str, *, start_date=None, end_date=None, max_results: int = 8):
            return [
                RawSearchHit(
                    title="订单落地公告",
                    url="https://example.com/1",
                    snippet="某公司签订大额算力设备供货合同。",
                    published_date="2026-12-15",
                    source="证券时报",
                )
            ]

    emitted: list[dict] = []
    with progress_emitter_scope(emitted.append):
        with tool_call_scope("tc_arb", "arbitrate_stock"):
            run_web_fact_search("算力订单", provider=_FakeProvider())
        with tool_call_scope("tc_ws", "web_search"):
            run_web_fact_search("独立搜索", provider=_FakeProvider())

    assert len(emitted) == 1
    data = emitted[0]["data"]
    assert data["parent_tool_call_id"] == "tc_arb"
    assert data["sub_stage"] == "web_search_done"
    assert data["card"]["type"] == "web_search_facts"
    assert data["card"]["query"] == "算力订单"
    assert len(data["card"]["facts"]) == 1


def _make_sample_account_binding():
    import uuid
    from decimal import Decimal

    from fin_arbiter.records.context import AccountBinding
    from fin_arbiter.records.schema import (
        AccountMode,
        AccountPositionsSnapshot,
        AccountValuationPosition,
    )

    acc_id = uuid.uuid4()
    snapshot = AccountPositionsSnapshot(
        account_id=acc_id,
        account_name="模拟测试账户",
        mode=AccountMode.SIMULATION,
        account_version=1,
        cash=Decimal(400000),
        positions=[
            AccountValuationPosition(
                stock_code="600519",
                quantity=100,
                average_cost=Decimal(1500),
                remaining_total_cost=Decimal(150000),
                current_price=Decimal(1600),
                market_value=Decimal(160000),
                unrealized_pnl=Decimal(10000),
                unrealized_pnl_pct=Decimal("6.67"),
                position_pct=Decimal("16.00"),
                quote_source="测试",
                trade_date="2026-10-24",
                sellable_shares=100,
            ),
            AccountValuationPosition(
                stock_code="000858",
                quantity=200,
                average_cost=Decimal(120),
                remaining_total_cost=Decimal(24000),
                current_price=Decimal(130),
                market_value=Decimal(26000),
                unrealized_pnl=Decimal(2000),
                unrealized_pnl_pct=Decimal("8.33"),
                position_pct=Decimal("2.60"),
                quote_source="测试",
                trade_date="2026-10-24",
                sellable_shares=200,
            ),
        ],
        total_market_value=Decimal(186000),
        total_equity=Decimal(1000000),
        valuation_complete=True,
    )
    return AccountBinding(
        account_id=acc_id,
        account_name="模拟测试账户",
        account_mode="SIMULATION",
        version=1,
        cash=Decimal(400000),
        snapshot=snapshot,
    )


@pytest.mark.asyncio
async def test_dispatcher_skips_pm_when_unbound(mock_arbitration_result):
    async def fake_arbitrate(*, stock_code: str, holding_context: StockHoldingContext, include_chart: bool):
        return mock_arbitration_result.model_copy(
            update={"stock_code": stock_code, "holding_context": holding_context},
            deep=True,
        )

    mock_pm = MagicMock()
    model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c1", "name": "arbitrate_stock", "args": {"stock_code": "000001"}, "type": "tool_call"}
                    ],
                ),
                AIMessage(content="单股评估完成。"),
            ]
        )
    )
    dispatcher = DispatcherAgent(
        model=model,
        tool_executor=DispatchToolExecutor(arbitrate_handler=fake_arbitrate),
        portfolio_manager=mock_pm,
    )
    resp = await dispatcher.chat_async("看看 000001")

    mock_pm.allocate.assert_not_called()
    assert resp.artifacts.portfolio_plan is None
    assert "【组合管理师配置方案】" not in resp.answer


@pytest.mark.asyncio
async def test_dispatcher_skips_pm_when_bound_without_arbitration():
    from fin_arbiter.records.context import bound_account_context

    binding = _make_sample_account_binding()
    mock_pm = MagicMock()
    model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[{"id": "c1", "name": "get_account_positions", "args": {}, "type": "tool_call"}],
                ),
                AIMessage(content="已读取持仓。"),
            ]
        )
    )
    dispatcher = DispatcherAgent(
        model=model,
        tool_executor=DispatchToolExecutor(),
        portfolio_manager=mock_pm,
    )
    with bound_account_context(binding):
        resp = await dispatcher.chat_async("查看我的持仓")

    mock_pm.allocate.assert_not_called()
    assert resp.artifacts.portfolio_plan is None


@pytest.mark.asyncio
async def test_dispatcher_runs_pm_mode_a_when_bound_with_arbitration(mock_arbitration_result):
    from fin_arbiter.records.context import bound_account_context
    from fin_arbiter.research.judgement.portfolio_manager import (
        PortfolioAllocationOrder,
        PortfolioAllocationPlan,
    )

    binding = _make_sample_account_binding()

    async def fake_arbitrate(*, stock_code: str, holding_context: StockHoldingContext, include_chart: bool):
        return mock_arbitration_result.model_copy(
            update={"stock_code": stock_code, "holding_context": holding_context},
            deep=True,
        )

    mock_engine = MagicMock()
    mock_engine.get_market_snapshot.return_value = MagicMock()
    mock_engine.evaluate_market_breadth.return_value = {
        "total_count": 5000,
        "decline_ratio": 0.25,
    }

    mock_pm = MagicMock()
    mock_pm.allocate.return_value = PortfolioAllocationPlan(
        market_regime_view="BULLISH",
        target_total_position_pct=38.6,
        allocation_rationale="结合存量持仓分配新仓位",
        orders=[
            PortfolioAllocationOrder(
                stock_code="000001",
                action="BUY",
                target_position_pct=20.0,
                priority=1,
                rationale="个股看多，分配 20% 目标仓位",
            )
        ],
    )

    model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "c1", "name": "arbitrate_stock", "args": {"stock_code": "000001"}, "type": "tool_call"}
                    ],
                ),
                AIMessage(content="完成评估。"),
            ]
        )
    )
    dispatcher = DispatcherAgent(
        model=model,
        tool_executor=DispatchToolExecutor(
            arbitrate_handler=fake_arbitrate,
            screener_engine=mock_engine,
        ),
        portfolio_manager=mock_pm,
    )
    with bound_account_context(binding):
        resp = await dispatcher.chat_async("看看 000001 能不能买")

    mock_pm.allocate.assert_called_once()
    call_kwargs = mock_pm.allocate.call_args.kwargs
    assert [v.stock_code for v in call_kwargs["verdicts"]] == ["000001"]
    assert call_kwargs["fixed_holdings_count"] == 2
    assert call_kwargs["fixed_position_pct"] == 18.6
    assert call_kwargs["market_regime"] == {"total_count": 5000, "decline_ratio": 0.25}
    assert resp.artifacts.portfolio_plan is not None
    assert "000001" in resp.artifacts.portfolio_buy_tranches
    assert "【组合管理师配置方案】" in resp.answer
    assert "限价挂单参考" in resp.answer


@pytest.mark.asyncio
async def test_dispatcher_runs_pm_before_reply_injects_context_and_overrides_position(
    mock_arbitration_result,
):
    from fin_arbiter.agent.schema import DispatchResponse
    from fin_arbiter.records.context import bound_account_context
    from fin_arbiter.research.judgement.portfolio_manager import (
        PortfolioAllocationOrder,
        PortfolioAllocationPlan,
    )

    binding = _make_sample_account_binding()
    seen_system_prompts: list[str] = []
    captured_regime: dict[str, object] = {}

    class _RecordingFakeModel(BindableFakeChatModel):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            if messages and getattr(messages[0], "type", None) == "system":
                seen_system_prompts.append(str(messages[0].content))
            return await super()._agenerate(messages, stop=stop, run_manager=run_manager, **kwargs)

    async def fake_arbitrate(
        *,
        stock_code: str,
        holding_context: StockHoldingContext,
        include_chart: bool,
        market_regime: dict | None = None,
    ):
        captured_regime["value"] = market_regime
        return mock_arbitration_result.model_copy(
            update={"stock_code": stock_code, "holding_context": holding_context},
            deep=True,
        )

    mock_engine = MagicMock()
    mock_engine.get_market_snapshot.return_value = MagicMock()
    mock_engine.evaluate_market_breadth.return_value = {
        "total_count": 5000,
        "decline_ratio": 0.62,
    }

    mock_pm = MagicMock()
    mock_pm.allocate.return_value = PortfolioAllocationPlan(
        market_regime_view="BEARISH",
        target_total_position_pct=18.6,
        allocation_rationale="大盘防守期暂缓新增建仓",
        orders=[
            PortfolioAllocationOrder(
                stock_code="000001",
                action="SKIP",
                target_position_pct=0.0,
                priority=1,
                rationale="组合防守暂缓买入",
            )
        ],
    )

    model = _RecordingFakeModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "c1",
                            "name": "arbitrate_stock",
                            "args": {"stock_code": "000001"},
                            "type": "tool_call",
                        }
                    ],
                ),
                AIMessage(content="按组合管理师方案暂缓建仓。"),
            ]
        )
    )
    dispatcher = DispatcherAgent(
        model=model,
        tool_executor=DispatchToolExecutor(
            arbitrate_handler=fake_arbitrate,
            screener_engine=mock_engine,
        ),
        portfolio_manager=mock_pm,
    )
    with bound_account_context(binding):
        resp = await dispatcher.chat_async("看看 000001 能不能买")

    # 1. 工作台已将大盘状态传入 arbitrate_stock
    assert captured_regime["value"] == {"total_count": 5000, "decline_ratio": 0.62}
    # 2. PM 在回复 LLM 生成正文前运行，并将最终配置方案注入第二次模型调用的系统提示
    assert len(seen_system_prompts) == 2
    assert "组合管理师（PM）最终配置方案" not in seen_system_prompts[0]
    assert "组合管理师（PM）最终配置方案" in seen_system_prompts[1]
    assert "组合防守暂缓买入" in seen_system_prompts[1]
    # 3. 回写至裁决建议仓位与 pm_action，并可经 DispatchResponse 完整反序列化
    rep = resp.artifacts.arbitration_reports[0]
    assert rep.decision.recommended_position_pct == 0.0
    assert rep.decision.pm_action == "SKIP"
    assert "PM组合配权:SKIP 0.00%" in rep.decision.position_sizing_rationale
    rehydrated = DispatchResponse.model_validate(resp.model_dump(mode="json"))
    assert rehydrated.artifacts.arbitration_reports[0].decision.recommended_position_pct == 0.0
    assert rehydrated.artifacts.arbitration_reports[0].decision.pm_action == "SKIP"


def test_hold_reduced_by_pm_runs_sellable_shares_check():
    import uuid
    from decimal import Decimal

    from fin_arbiter.records.advice import check_execution_constraints
    from fin_arbiter.records.schema import AccountPositionsSnapshot, AccountValuationPosition
    from fin_arbiter.research.judgement.schema import (
        ExecutionCheckStatus,
        FinalArbitrationDecision,
        RatingAction,
    )

    snapshot = AccountPositionsSnapshot(
        account_id=uuid.uuid4(),
        account_name="测试账户",
        mode="SIMULATION",
        account_version=1,
        cash=Decimal(0),
        total_market_value=Decimal(100000),
        total_equity=Decimal(100000),
        valuation_complete=True,
        positions=[
            AccountValuationPosition(
                stock_code="002142",
                quantity=2000,
                sellable_shares=0,
                average_cost=Decimal(50),
                remaining_total_cost=Decimal(100000),
                current_price=Decimal(50),
                market_value=Decimal(100000),
                unrealized_pnl=Decimal(0),
                unrealized_pnl_pct=Decimal(0),
                position_pct=Decimal(100),
            )
        ],
    )
    holding = StockHoldingContext(
        stock_code="002142",
        is_holding=True,
        cost_price=50.0,
        holding_shares=2000,
        current_position_pct=100.0,
        source="ACCOUNT",
        sellable_shares=0,
    )
    decision = FinalArbitrationDecision(
        stock_code="002142",
        current_price=50.0,
        rating=RatingAction.HOLD,
        confidence_score=70,
        recommended_position_pct=50.0,
        pm_action="REDUCE",
        executive_summary="单股维持持有，PM 要求降至 50%",
    )
    chk = check_execution_constraints(decision=decision, holding_context=holding, snapshot=snapshot)
    assert chk.status == ExecutionCheckStatus.BLOCKED
    assert chk.required_reduction_shares is not None and chk.required_reduction_shares > 0
