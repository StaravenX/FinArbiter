"""研究服务权威结果渲染与批量选股并发评估测试。"""

import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
from langchain_core.messages import AIMessage

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import DispatchResponse
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.research.judgement.schema import FinalArbitrationDecision
from fin_arbiter.research.screener.pipeline import AdaptiveScreenerPipeline
from fin_arbiter.research.screener.schema import ScreenerStrategy, ScreeningCandidate
from tests.agent.conftest import BindableFakeChatModel


def _call_args(name: str, code: str | None) -> dict[str, Any]:
    if name == "filter_stocks":
        return {"query": "筛选涨幅大于0的股票"}
    if name == "run_analysts":
        return {"stock_code": code or "000001"}
    if name == "resolve_stock_code":
        return {"keyword": code or "茅台"}
    return {"stock_code": code or "600519"}


def _make_mock_executor(handler) -> MagicMock:
    executor = MagicMock(spec=DispatchToolExecutor)

    async def _safe_tool_call(tool_name: str, fn, **kwargs):
        return await fn(**kwargs)

    executor._safe_tool_call = AsyncMock(side_effect=_safe_tool_call)
    for tool_name in (
        "resolve_stock_code",
        "filter_stocks",
        "run_analysts",
        "arbitrate_stock",
        "web_search",
        "run_python_analysis",
    ):

        async def _invoke(_name: str = tool_name, **kwargs):
            return await handler(_name, kwargs)

        setattr(executor, tool_name, AsyncMock(side_effect=_invoke))
    return executor


async def _run_rounds(
    rounds: list[list[tuple[str, str | None, str, Any]]],
    *,
    stream: bool = False,
    max_steps: int = 3,
    prose: str = "先买入10%，以后再加至20%，建仓价999元。",
    query: str = "请分析",
) -> DispatchResponse:
    tool_queues: dict[str, list[tuple[str, Any]]] = {}
    tool_by_code: dict[tuple[str, str], list[tuple[str, Any]]] = {}
    ai_messages: list[AIMessage] = []
    for round_idx, steps in enumerate(rounds):
        tool_calls = []
        for idx, (name, code, summary, data) in enumerate(steps):
            args = _call_args(name, code)
            tool_calls.append(
                {
                    "name": name,
                    "args": args,
                    "id": f"call_{name}_{round_idx}_{idx}",
                    "type": "tool_call",
                }
            )
            if code is not None:
                tool_by_code.setdefault((name, code), []).append((summary, data))
            else:
                tool_queues.setdefault(name, []).append((summary, data))
        ai_messages.append(AIMessage(content="", tool_calls=tool_calls))
    ai_messages.append(AIMessage(content=prose))

    async def _mock_execute(name: str, arguments: dict[str, Any]):
        code_arg = arguments.get("stock_code") or arguments.get("keyword")
        if code_arg and (name, str(code_arg)) in tool_by_code and tool_by_code[(name, str(code_arg))]:
            return tool_by_code[(name, str(code_arg))].pop(0)
        q = tool_queues.get(name, [])
        if q:
            return q.pop(0)
        return "执行完成", None

    executor = _make_mock_executor(_mock_execute)
    tools = DispatchToolExecutor.create_tools(executor)
    model = BindableFakeChatModel(messages=iter(ai_messages))

    dispatcher = DispatcherAgent(model=model, tool_executor=executor, tools=tools)
    if stream:
        events = [event async for event in dispatcher.stream_chat(query, max_steps=max_steps)]
        return DispatchResponse.model_validate(
            next(event.data for event in events if event.event == "complete")
        )
    return await dispatcher.chat_async(query, max_steps=max_steps)


async def _run_scenario(
    steps: list[tuple[str, str | None, str, Any]],
    *,
    stream: bool = False,
    max_steps: int = 2,
    prose: str = "先买入10%，以后再加至20%，建仓价999元。",
    query: str = "请分析",
) -> DispatchResponse:
    return await _run_rounds(
        [steps],
        stream=stream,
        max_steps=max_steps,
        prose=prose,
        query=query,
    )


def _as_watch(report):
    result = report.model_copy(deep=True)
    result.decision = FinalArbitrationDecision.model_validate(
        {
            **result.decision.model_dump(),
            "rating": "WATCH",
            "recommended_position_pct": 0,
            "entry_price_low": None,
            "entry_price_high": None,
            "position_sizing_rationale": "观望等待更优价格区间。",
            "executive_summary": "裁定WATCH，暂不建仓。",
            "review_conditions": ["回落至支撑位且量能确认"],
        }
    )
    return result


def _as_hold(report):
    result = report.model_copy(deep=True)
    result.decision = FinalArbitrationDecision.model_validate(
        {
            **result.decision.model_dump(),
            "rating": "HOLD",
            "recommended_position_pct": 15.0,
            "entry_price_low": None,
            "entry_price_high": None,
            "exit_price_low": None,
            "exit_price_high": None,
            "executive_summary": "裁定HOLD，继续持有观察。",
        }
    )
    return result


def _as_reduce(report):
    result = report.model_copy(deep=True)
    result.decision = FinalArbitrationDecision.model_validate(
        {
            **result.decision.model_dump(),
            "rating": "REDUCE",
            "recommended_position_pct": 10.0,
            "entry_price_low": None,
            "entry_price_high": None,
            "exit_price_low": 1720.0,
            "exit_price_high": 1760.0,
            "executive_summary": "裁定REDUCE，逢反抽减仓。",
        }
    )
    return result


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_recommendation_evaluates_candidates_and_reports_failures(
    mock_arbitration_result, stream
):
    candidate = ScreeningCandidate(
        stock_code="600519",
        stock_name="样本",
        pe_ttm=8.0,
        matched_factors={"pe_basis": "STATIC", "source": "sina", "snapshot_trade_date": "2026-10-16"},
    )
    failed = ScreeningCandidate(stock_code="000001", stock_name="样本二")
    response = await _run_rounds(
        [
            [("filter_stocks", None, "初筛完成", [candidate, failed])],
            [
                ("arbitrate_stock", "600519", "评估成功", mock_arbitration_result),
                ("arbitrate_stock", "000001", "评估失败", None),
            ],
        ],
        query="帮我选一些适合的股票",
        stream=stream,
    )
    assert len(response.artifacts.arbitration_reports) == 1
    assert response.artifacts.failed_arbitrations[0].arguments["stock_code"] == "000001"
    assert "静态" in response.answer or "STATIC" in response.answer


@pytest.mark.asyncio
async def test_candidate_results_respect_three_worker_limit(mock_arbitration_result):
    codes = ["000001", "000002", "000003", "000004", "000005"]
    candidates = [ScreeningCandidate(stock_code=code, stock_name=code) for code in codes]
    active = 0
    maximum = 0

    async def arbitrate_handler(*, stock_code: str, holding_context, include_chart: bool):
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        try:
            await asyncio.sleep(0.02)
            return mock_arbitration_result.model_copy(update={"stock_code": stock_code}, deep=True)
        finally:
            active -= 1

    mock_pipeline = MagicMock()
    mock_pipeline.run.return_value = candidates
    executor = DispatchToolExecutor(
        screener_pipeline=mock_pipeline,
        arbitrate_handler=arbitrate_handler,
        max_arbitrate_concurrency=3,
    )
    model = BindableFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "arbitrate_stock",
                            "args": {"stock_code": code},
                            "id": f"arb_{code}",
                            "type": "tool_call",
                        }
                        for code in codes
                    ],
                ),
                AIMessage(content="全部评估完成"),
            ]
        )
    )
    dispatcher = DispatcherAgent(model=model, tool_executor=executor)
    response = await dispatcher.chat_async("帮我评估这几只股票")

    assert len(response.artifacts.arbitration_reports) == 5
    assert maximum == 3


@pytest.mark.asyncio
async def test_filter_only_does_not_force_evaluate_even_for_recommendation_phrase():
    candidate = ScreeningCandidate(stock_code="600519", stock_name="样本")
    response = await _run_scenario(
        [("filter_stocks", None, "初筛完成", [candidate])],
        query="帮我找一些低估值股票看看",
    )
    assert len(response.artifacts.screening_candidates) == 1
    assert response.artifacts.arbitration_reports == []


@pytest.mark.asyncio
async def test_recommendation_evaluates_all_candidates_and_explains_no_buy(mock_arbitration_result):
    codes = ["600519", "000001", "000002", "000003"]
    candidates = [ScreeningCandidate(stock_code=c, stock_name=c) for c in codes]
    reports = [
        _as_watch(mock_arbitration_result.model_copy(update={"stock_code": code}, deep=True))
        for code in codes
    ]
    response = await _run_rounds(
        [
            [("filter_stocks", None, "初筛完成", candidates)],
            [("arbitrate_stock", code, "评估完成", report) for code, report in zip(codes, reports)],
        ],
        query="帮我选一些适合的股票",
    )
    assert len(response.artifacts.arbitration_reports) == 4
    assert "没有获得买入评级" in response.answer
    assert "000003" in response.answer
    assert len([r for r in response.tool_records if r.tool_name == "arbitrate_stock"]) == 4


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_steps", [1, 2])
@pytest.mark.parametrize("rating_mode", ["BUY", "WATCH", "HOLD", "REDUCE"])
async def test_all_terminal_paths_use_decision_and_dates(
    mock_arbitration_result, stream, max_steps, rating_mode
):
    if rating_mode == "WATCH":
        report = _as_watch(mock_arbitration_result)
    elif rating_mode == "HOLD":
        report = _as_hold(mock_arbitration_result)
    elif rating_mode == "REDUCE":
        report = _as_reduce(mock_arbitration_result)
    else:
        report = mock_arbitration_result

    report.bundle.technical_fact.trade_date = "2026-10-21"
    report.bundle.sentiment_fact.trade_date = "2026-10-20"
    report.bundle.news_fact.as_of_date = "2026-10-19"
    report.bundle.fundamental_fact.report_period = "2026-06-30"
    response = await _run_scenario(
        [("arbitrate_stock", "600519", "综合评估完成", report)],
        stream=stream,
        max_steps=max_steps,
    )
    answer = response.answer
    assert report.decision.rating.value in answer
    assert report.decision.executive_summary in answer
    assert "999" not in answer
    assert "以后再加至" not in answer
    assert "1680" in answer
    for dt in ("2026-10-21", "2026-10-20", "2026-10-19", "2026-06-30"):
        assert dt in answer
    if rating_mode == "WATCH":
        assert "建议仓位:" not in answer
        assert "回落至支撑位且量能确认" in answer
    elif rating_mode == "HOLD":
        assert "维持现有仓位 (15.0%)" in answer
        assert "减仓区间:" not in answer
        assert "1635" in answer
        assert "1750" in answer
    elif rating_mode == "REDUCE":
        assert "减仓区间:" in answer
        assert "1720" in answer
    else:
        assert all(value in answer for value in ("1635", "1750", "1660", "1675", "20"))
    assert response.artifacts.arbitration_reports[0].decision == report.decision


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_steps", [1, 2])
async def test_all_failed_arbitration_cannot_display_invented_buy(stream, max_steps):
    response = await _run_scenario(
        [("arbitrate_stock", "600519", "无法评估结果：模型输出校验失败", None)],
        stream=stream,
        max_steps=max_steps,
    )
    assert "600519" in response.answer
    assert "失败" in response.answer
    assert "999" not in response.answer
    assert "20%" not in response.answer
    assert not response.artifacts.arbitration_reports


@pytest.mark.asyncio
async def test_multiple_stocks_and_mixed_failure_are_retained(mock_arbitration_result):
    watch = _as_watch(mock_arbitration_result)
    buy = mock_arbitration_result.model_copy(deep=True)
    buy.stock_code = buy.bundle.stock_code = buy.decision.stock_code = "000001"
    response = await _run_scenario(
        [
            ("arbitrate_stock", "600519", "综合评估完成", watch),
            ("arbitrate_stock", "000001", "综合评估完成", buy),
            ("arbitrate_stock", "300750", "数据失败，无法形成评估结果", None),
        ]
    )
    for code in ("600519", "000001", "300750"):
        assert code in response.answer
    assert "WATCH" in response.answer
    assert "BUY" in response.answer
    assert "失败" in response.answer
    assert "999" not in response.answer


@pytest.mark.asyncio
async def test_mixed_screening_and_analyst_outputs_retained(mock_arbitration_result):
    candidate = ScreeningCandidate(stock_code="000002", stock_name="候选甲", current_price=12)
    response = await _run_scenario(
        [
            ("arbitrate_stock", "600519", "综合评估完成", _as_watch(mock_arbitration_result)),
            ("filter_stocks", None, "筛选完成", [candidate]),
            (
                "run_analysts",
                "000001",
                "分析完成",
                mock_arbitration_result.bundle.model_copy(update={"stock_code": "000001"}),
            ),
        ]
    )
    assert "000002" in response.answer
    assert "候选甲" in response.answer
    assert "000001" in response.answer
    assert "技术" in response.answer
    assert "999" not in response.answer


@pytest.mark.asyncio
async def test_repeated_stock_shows_latest_success_without_conflicting_failure(
    mock_arbitration_result,
):
    watch = _as_watch(mock_arbitration_result)
    watch.bundle.technical_fact.trade_date = "2026-10-21"
    watch.bundle.sentiment_fact.trade_date = "2026-10-21"
    watch.bundle.news_fact.as_of_date = "2026-10-21"
    response = await _run_rounds(
        [
            [("arbitrate_stock", "600519", "首次评估结果", mock_arbitration_result)],
            [("arbitrate_stock", "600519", "重新评估结果", watch)],
            [("arbitrate_stock", "sh600519", "另一次尝试失败", None)],
        ]
    )
    assert "裁定 BUY 评级" not in response.answer
    assert response.answer.count("【600519 评估结论】") == 1
    assert "WATCH" in response.answer
    assert "已完成的评估结果见上文" in response.answer
    assert "2026-10-21" in response.answer
    assert "2026-10-16" not in response.answer
    assert len(response.artifacts.arbitration_reports) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("max_steps", [1, 2])
async def test_no_arbitration_preserves_model_reply(mock_analyst_bundle, stream, max_steps):
    response = await _run_scenario(
        [("run_analysts", "600519", "分析完成", mock_analyst_bundle)],
        stream=stream,
        max_steps=max_steps,
        prose="用户请求的基本面说明。",
    )
    assert response.answer.endswith("用户请求的基本面说明。")
    assert "2026-10-16" in response.answer


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_screening_coverage_gap_overrides_misleading_model_answer(stream):
    """存在未复筛覆盖度缺口时，以确定性选股工具文本为准，覆盖模型误导陈述。"""
    engine = MagicMock()
    engine.get_market_snapshot.return_value = pd.DataFrame([{"stock_code": "000001"}])
    engine.evaluate_market_breadth.return_value = {"decline_ratio": 0.1}
    engine.trend_pool_limit = 5
    engine.filter_with_stats.return_value = {
        "matched_count": 0,
        "market_breadth": {"decline_ratio": 0.1},
        "factor_quantiles": {},
        "candidates": [],
        "snapshot_metadata": {
            "source": "sina",
            "trade_dates": ["2026-10-21"],
            "pe_basis": "STATIC",
        },
        "trend_diagnostics": {
            "enabled": True,
            "coarse_matched_count": 5,
            "reviewed_count": 3,
            "rejected_count": 3,
            "unavailable_count": 0,
            "unreviewed_count": 2,
            "is_partial_pool": True,
            "rejected_reasons": {"000001": "处于下跌通道"},
            "unavailable_reasons": {},
        },
    }
    planner = MagicMock()
    planner.compile_strategy.return_value = ScreenerStrategy(
        strategy_name="趋势筛选",
        trend_filter=True,
    )
    pipeline = AdaptiveScreenerPipeline(engine=engine, planner=planner)
    executor = DispatchToolExecutor(screener_engine=engine, screener_pipeline=pipeline)

    ai_call = AIMessage(
        content="",
        tool_calls=[
            {
                "name": "filter_stocks",
                "args": {"query": "帮我找趋势向上的股票", "trend_filter": True},
                "id": "call_filter_coverage_gap",
                "type": "tool_call",
            }
        ],
    )
    misleading_answer = "全市场5000+只A股经全面排查无一符合条件，当前市场完全没有任何标的可以关注。"
    model = BindableFakeChatModel(messages=iter([ai_call, AIMessage(content=misleading_answer)]))

    dispatcher = DispatcherAgent(model=model, tool_executor=executor)
    if stream:
        events = [
            event async for event in dispatcher.stream_chat("帮我找趋势向上的股票", max_steps=2)
        ]
        response = DispatchResponse.model_validate(
            next(event.data for event in events if event.event == "complete")
        )
    else:
        response = await dispatcher.chat_async("帮我找趋势向上的股票", max_steps=2)

    answer = response.answer
    assert misleading_answer not in answer
    assert "【选股初筛完成】命中数量: 0 只" in answer
    assert "行情数据源: sina" in answer
    assert "行情日期: 2026-10-21" in answer
    assert "静态市盈率" in answer
    assert "未复筛 2 只" in answer
    assert "局部候选池结果" in answer
    assert "趋势复筛数据覆盖度不足" in answer
    assert response.artifacts.screening_candidates == []
    assert len(response.artifacts.screening_summaries) == 1
