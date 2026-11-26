"""投资研究主控智能体。

基于 LangChain 原生工具编排实现意图研判、并发选股评估与权威结果渲染。
"""

import asyncio
import inspect
import json
import logging
import re
import time
from collections.abc import AsyncGenerator, Callable
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import before_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError

from fin_arbiter.agent.schema import (
    DispatchArtifacts,
    DispatchCheckpointState,
    DispatchResponse,
    DispatchStreamEvent,
    ScreenerFailureResult,
    ToolCallRecord,
)
from fin_arbiter.agent.tools import DispatchToolExecutor, format_bundle_data_dates
from fin_arbiter.core.execution import (
    ExecutionControlSignal,
    check_execution_active,
    get_current_execution_context,
)
from fin_arbiter.core.llm import get_chat_model
from fin_arbiter.records.advice import check_aggregate_cash_constraints
from fin_arbiter.records.context import get_current_account_binding
from fin_arbiter.records.schema import AccountPositionsSnapshot
from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.judgement.schema import ArbitrationResult
from fin_arbiter.research.screener.schema import ScreeningCandidate, ScreeningResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是投资研究助手。
你可自由调用 5 个原子工具，根据用户的自然语言意图自主规划调度与组合顺序：
1. `resolve_stock_code`: 在全市场行情表中按股票名称或代码片段查询 6 位代码。
2. `filter_stocks`: 执行自适应选股初筛（策略解析、本地多因子初筛与动态调参收敛）。
3. `run_analysts`: 对单只股票按需并发调用指定维度分析师（`fundamental`/`technical`/`sentiment`/`news`），仅做事实采掘与解读。
4. `get_account_positions`: 读取当前服务端绑定的可信投资组合账户可用资金、持仓明细与账本版本。
5. `arbitrate_stock`: 单只股票综合评估（四维分析 -> 多空辩论 -> 风险与价格区间测算）。

【调度准则】：
- 持仓与账户事实：
  * 若用户询问“我的持仓”、“账户资金”、“当前组合怎么样”，优先调用 `get_account_positions` 获取真实账本与估值快照；
  * `arbitrate_stock` 在已绑定账户时会自动采用可信账户持仓事实。
- 标的识别与查询：
  * 若用户给出股票代码，以该代码为准直接调用下游工具；
  * 用户提供中文名称时先调用 `resolve_stock_code` 核对代码；名称有歧义或匹配多只股票时先向用户确认；
  * 若查询无结果或给定代码查不出有效数据，直接告知用户未查询到对应标的。
- 事实解读需求：
  * 若用户询问单只股票的客观分析解读（非买卖决策建议），调用 `run_analysts`；
  * 用户明确只问特定维度（如“基本面怎么样”、“技术走势如何”）时，通过 `dimensions` 仅传入对应维度列表以节省耗时；仅在需要全面解读时省略 `dimensions`。
- 深度决策与推荐编排：
  * 用户询问单只股票“能不能买/卖”或涉及持仓成本分析时，直接调用 `arbitrate_stock`；
  * 用户仅要求“初筛/筛选”候选名单时，只调用 `filter_stocks` 即可；
  * 用户明确要求“推荐股票/帮我挑能买的标的”时，先调用 `filter_stocks` 获取候选池，再针对候选标的并发调用 `arbitrate_stock` 完成深度评估。
- 选股参数控制：
  * 传入用户原始自然语言诉求 `query` 调用 `filter_stocks`；
  * 用户明确要求趋势向上或排除下跌通道时传 `trend_filter=True`，纯估值筛选或超跌抄底传 `trend_filter=False` 或缺省；
  * 用户明确禁止放宽筛选条件时传 `allow_relaxation=False`；
  * 工具失败或缺少指定因子、行业时，如实说明原因并保留用户约束，不擅自篡改筛选条件。
- 数据日期：展示行情日、资金日、资讯基准日与财报期，缺失项标为未知或未获取。
"""


def _format_value(number: float | None) -> str:
    return str(number) if number is not None else "未提供"


def _format_interval(low: float | None, high: float | None) -> str:
    if low is None and high is None:
        return "未提供"
    return f"[{_format_value(low)}, {_format_value(high)}] 元"


def _format_arbitration_report(
    report: ArbitrationResult,
    candidate: ScreeningCandidate | None = None,
) -> str:
    """格式化单只标的的权威综合评估结论。"""
    decision = report.decision
    rating = decision.rating.value
    lines = [
        f"【{report.stock_code} 评估结论】",
        f"评估评级: {rating}",
        f"当前基准价格: {decision.current_price} 元",
    ]
    if rating == "HOLD":
        pos_label = (
            f"维持现有仓位 ({decision.recommended_position_pct}%)"
            if decision.recommended_position_pct is not None
            else "维持现有持仓"
        )
        lines.extend(
            [
                f"建议仓位: {pos_label}",
                f"建议持仓周期: {decision.holding_horizon}",
            ]
        )
    elif rating not in {"WATCH", "HIGH_RISK_AVOID"}:
        lines.extend(
            [
                f"建议仓位: {decision.recommended_position_pct}%",
                f"建议持仓周期: {decision.holding_horizon}",
            ]
        )
    lines.extend(
        [
            f"多空倾向: {report.debate_record.memo.dominant_side}",
            f"评估摘要: {decision.executive_summary}",
        ]
    )

    if rating in {"BUY", "STRONG_BUY"}:
        lines.extend(
            [
                f"建仓区间: {_format_interval(decision.entry_price_low, decision.entry_price_high)}",
                (
                    f"建仓参考价: {_format_value(decision.entry_reference_price)}"
                    f"（{decision.entry_reference_basis or '未知'}）"
                ),
                (
                    f"止损参考价: {_format_value(decision.stop_loss_price)}；"
                    f"目标价: {_format_value(decision.target_profit_price)}"
                ),
                f"预期盈亏比: {_format_value(decision.risk_reward_ratio)}",
            ]
        )
    elif rating == "REDUCE":
        lines.extend(
            [
                f"减仓区间: {_format_interval(decision.exit_price_low, decision.exit_price_high)}",
                (
                    f"止损参考价: {_format_value(decision.stop_loss_price)}；"
                    f"目标价: {_format_value(decision.target_profit_price)}"
                ),
            ]
        )
    elif rating == "HOLD":
        lines.append(
            f"止损参考价: {_format_value(decision.stop_loss_price)}；"
            f"目标价: {_format_value(decision.target_profit_price)}"
        )
        if decision.review_conditions:
            lines.append("重新评估条件: " + "；".join(decision.review_conditions))
    elif decision.review_conditions:
        lines.append("重新评估条件: " + "；".join(decision.review_conditions))

    if report.execution_check is not None:
        chk = report.execution_check
        detail_parts = [f"执行约束校验: {chk.status}"]
        if chk.account_version_at_check is not None:
            detail_parts.append(f"账户版本 {chk.account_version_at_check}")
        if chk.reasons:
            detail_parts.append("; ".join(chk.reasons))
        lines.append(" | ".join(detail_parts))

    if candidate is not None:
        metadata = candidate.matched_factors
        fact = report.bundle.fundamental_fact
        cand_pe = candidate.pe_ttm if candidate.pe_ttm is not None else "未获取"
        fact_pe = fact.pe_ttm if fact is not None and fact.pe_ttm is not None else "未获取"
        pe_src = fact.pe_ttm_source if fact is not None and fact.pe_ttm_source else "未知"
        pe_dt = fact.pe_ttm_date if fact is not None and fact.pe_ttm_date else "未知"
        lines.append(
            f"估值口径: 初筛市盈率 {cand_pe}"
            f"（{metadata.get('pe_basis') or '口径未知'}，"
            f"来源 {metadata.get('source') or '未知'}，日期 {metadata.get('snapshot_trade_date') or '未知'}）；"
            f"PE(TTM) {fact_pe}"
            f"（来源 {pe_src}，日期 {pe_dt}）。"
        )
    return "\n".join(lines)


def _format_failed_arbitration(
    record: ToolCallRecord,
    succeeded_reports: dict[str, ArbitrationResult],
) -> str:
    """格式化未成功的综合评估记录。"""
    code = record.arguments.get("stock_code") or "未知标的"
    try:
        clean_code = normalize_stock_code(str(code))
    except ValueError:
        clean_code = str(code)
    detail = (
        "该标的另一次综合评估未形成有效评估结果，已完成的评估结果见上文。"
        if clean_code in succeeded_reports
        else f"未形成有效评估结论。原因: {record.output_summary or '研究失败'}"
    )
    return f"【{code} 综合评估失败】{detail}"


def _format_analyst_bundle(bundle: AnalystReportsBundle) -> str:
    """格式化四维分析师客观解读摘要。"""
    lines = [f"【{bundle.stock_code} 分析师解读】"]
    for label, report in (
        ("技术面", bundle.technical_report),
        ("基本面", bundle.fundamental_report),
        ("资金情绪", bundle.sentiment_report),
        ("消息舆情", bundle.news_report),
    ):
        if report is not None:
            lines.append(f"{label}: {report.summary}")
    return "\n".join(lines)


def _format_account_positions(ap: AccountPositionsSnapshot) -> str:
    """格式化绑定账户的可信资金与持仓估值快照。"""
    lines = [
        f"【可信投资组合账户事实: {ap.account_name}】",
        f"账户模式: {ap.mode}，账本版本: {ap.account_version}，可用现金: {ap.cash} 元",
    ]
    if ap.total_equity is not None:
        lines.append(f"账户总权益: {ap.total_equity} 元，持仓总市值: {ap.total_market_value or 0} 元")
    else:
        lines.append("账户总权益: 未知（部分持仓标的缺失行情或有效日期，无法完整估值）")

    if ap.positions:
        lines.append("持仓明细:")
        for p in ap.positions:
            items = [
                f"- {p.stock_code}: 持仓 {p.quantity} 股，成本 {p.average_cost} 元",
                f"现价 {p.current_price} 元" if p.current_price is not None else "现价 未知",
                f"浮动盈亏 {p.unrealized_pnl_pct}%" if p.unrealized_pnl_pct is not None else "浮动盈亏 未知",
                f"仓位占比 {p.position_pct}%" if p.position_pct is not None else "仓位占比 未知",
                f"保守可卖 {p.sellable_shares} 股",
                f"行情日期: {p.trade_date or '未知'}，来源: {p.quote_source or '未知'}",
            ]
            lines.append("，".join(items))
    else:
        lines.append("当前无存量持仓（零持仓）")
    return "\n".join(lines)


def _apply_account_final_checks(artifacts: DispatchArtifacts) -> None:
    """在生成终稿前补齐账户快照并对多标的增配执行合并现金校验。"""
    binding = get_current_account_binding()
    if binding is None:
        return
    if artifacts.account_positions is None:
        artifacts.account_positions = binding.snapshot
    if artifacts.arbitration_reports:
        check_aggregate_cash_constraints(artifacts.arbitration_reports, binding.cash)


def _record_tool_artifact(
    tc_name: str,
    text_summary: str,
    artifact_obj: Any,
    record: ToolCallRecord,
    artifacts: DispatchArtifacts,
) -> ScreenerFailureResult | None:
    """将工具返回的 artifact 写入结构化产物集合。"""
    if isinstance(artifact_obj, ScreenerFailureResult):
        artifacts.screener_failure = artifact_obj
        return artifact_obj
    if tc_name == "resolve_stock_code" and isinstance(artifact_obj, list):
        artifacts.resolved_stocks.extend(artifact_obj)
    elif tc_name == "filter_stocks":
        if isinstance(artifact_obj, ScreeningResult):
            artifacts.screening_candidates = artifact_obj.candidates
            if artifact_obj.summary and artifact_obj.summary not in artifacts.screening_summaries:
                artifacts.screening_summaries.append(artifact_obj.summary)
        elif isinstance(artifact_obj, list):
            artifacts.screening_candidates = artifact_obj
            if text_summary and text_summary not in artifacts.screening_summaries:
                artifacts.screening_summaries.append(text_summary)
    elif tc_name == "get_account_positions" and isinstance(artifact_obj, AccountPositionsSnapshot):
        artifacts.account_positions = artifact_obj
    elif tc_name == "run_analysts" and artifact_obj is not None:
        artifacts.analyst_bundles.append(artifact_obj)
    elif tc_name == "arbitrate_stock":
        if artifact_obj is not None:
            artifacts.arbitration_reports.append(artifact_obj)
        else:
            artifacts.failed_arbitrations.append(record)
    return None


@before_model
def _execution_control_guard(state: Any, runtime: Any) -> None:
    """每次调度模型调用前校验执行激活状态并预占预算。"""
    ctx = get_current_execution_context()
    if ctx is not None:
        ctx.reserve_model_call(retrying=False)


async def _emit_checkpoint(
    saver: Callable[..., Any] | None,
    *,
    step: int,
    phase: str,
    messages: list[dict[str, Any]],
    artifacts: DispatchArtifacts,
    tool_records: list[ToolCallRecord],
    pending_tools: list[dict[str, Any]] | None = None,
    completed_tool_results: dict[str, Any] | None = None,
) -> None:
    """统一异步触发同步或异步检查点保存回调。"""
    if saver is None:
        return
    state = DispatchCheckpointState(
        step=step,
        phase=phase,
        messages=[dict(m) for m in messages],
        artifacts=artifacts.model_copy(deep=True),
        tool_records=list(tool_records),
        pending_tools=list(pending_tools) if pending_tools is not None else None,
        completed_tool_results=dict(completed_tool_results or {}),
    )
    if inspect.iscoroutinefunction(saver):
        await saver(state)
        return
    res = await asyncio.to_thread(saver, state)
    if inspect.isawaitable(res):
        await res


def _parse_tool_args(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            return parsed if isinstance(parsed, dict) else {}
        except ValueError:
            return {}
    return {}


def _aimessage_to_dict(ai_msg: Any) -> dict[str, Any]:
    tcs = getattr(ai_msg, "tool_calls", None) or []
    msg_dict: dict[str, Any] = {
        "role": "assistant",
        "content": getattr(ai_msg, "content", None) or "",
    }
    if tcs:
        msg_dict["tool_calls"] = [
            {
                "id": tc["id"],
                "type": "function",
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                },
            }
            for tc in tcs
        ]
    return msg_dict


def _ensure_resume_messages(
    messages: list[dict[str, Any]],
    pending_tools: list[dict[str, Any]],
    completed_tool_results: dict[str, Any],
) -> None:
    """补全断点前模型发出的 tool_calls 声明与已完成工具的 tool 消息，避免重复追加。"""
    declared_ids = {
        tc.get("id")
        for m in messages
        if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list)
        for tc in m["tool_calls"]
        if isinstance(tc, dict) and tc.get("id")
    }
    missing_declared = [
        item for item in pending_tools if item.get("id") and item["id"] not in declared_ids
    ]
    if missing_declared:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": item["id"],
                        "type": "function",
                        "function": {
                            "name": item["name"],
                            "arguments": (
                                item["arguments"]
                                if isinstance(item.get("arguments"), str)
                                else json.dumps(item.get("arguments") or {}, ensure_ascii=False)
                            ),
                        },
                    }
                    for item in missing_declared
                ],
            }
        )

    existing_tool_ids = {
        m.get("tool_call_id") for m in messages if m.get("role") == "tool" and m.get("tool_call_id")
    }
    for item in pending_tools:
        tc_id = item["id"]
        if tc_id in completed_tool_results and tc_id not in existing_tool_ids:
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": item["name"],
                    "content": str(completed_tool_results[tc_id].get("summary", "")),
                }
            )


class DispatcherAgent:
    """FinArbiter 投资研究调度智能体。"""

    def __init__(
        self,
        model: BaseChatModel | str | None = None,
        model_name: str | None = None,
        tool_executor: DispatchToolExecutor | None = None,
        tools: list[BaseTool] | None = None,
    ) -> None:
        self.executor = tool_executor or DispatchToolExecutor()
        self.tools = tools or self.executor.create_tools()

        if isinstance(model, BaseChatModel):
            self.model: BaseChatModel = model
        else:
            name = (model if isinstance(model, str) else None) or model_name
            self.model = get_chat_model(model_name=name, max_tokens=4096)

        self.agent = create_agent(
            model=self.model,
            tools=self.tools,
            system_prompt=SYSTEM_PROMPT,
            middleware=[_execution_control_guard],
        )

    @staticmethod
    def _with_data_dates(answer: str, artifacts: DispatchArtifacts) -> str:
        """从结构化底稿提取去重日期信息置于回答顶部。"""
        bundles = [*artifacts.analyst_bundles, *(r.bundle for r in artifacts.arbitration_reports)]
        blocks = dict.fromkeys(
            block for bundle in bundles if (block := format_bundle_data_dates(bundle))
        )
        return "\n\n".join([*blocks, answer]) if blocks else answer

    @classmethod
    def _finalize_answer(
        cls,
        answer: str,
        artifacts: DispatchArtifacts,
        max_steps: int = 5,
    ) -> str:
        """将结构化工具产出渲染为权威终稿，覆盖模型自由发挥。"""
        if (
            not artifacts.arbitration_reports
            and not artifacts.failed_arbitrations
            and artifacts.screener_failure is None
            and not artifacts.screening_summaries
            and not artifacts.screening_candidates
            and artifacts.account_positions is None
        ):
            final_text = answer
            if artifacts.exhausted:
                notice = (
                    f"【调度超限】已达到最大工具调用步数限制（max_steps={max_steps}），执行已中止。"
                )
                if notice not in final_text:
                    final_text = f"{notice}\n\n{final_text}" if final_text else notice
            return cls._with_data_dates(final_text, artifacts)

        reports = {r.stock_code: r for r in artifacts.arbitration_reports}
        candidate_map = {c.stock_code: c for c in artifacts.screening_candidates}
        candidate_order = {c.stock_code: idx for idx, c in enumerate(artifacts.screening_candidates)}

        def _report_sort_key(report: ArbitrationResult) -> tuple[int, int]:
            rating = report.decision.rating.value
            group = 0 if rating in {"BUY", "STRONG_BUY"} else 1 if rating == "WATCH" else 2
            return group, candidate_order.get(report.stock_code, len(candidate_order))

        blocks: list[str] = []
        if artifacts.account_positions is not None:
            blocks.append(_format_account_positions(artifacts.account_positions))

        if artifacts.screening_candidates:
            blocks.append(
                f"最终候选 {len(artifacts.screening_candidates)} 只，已完成 {len(reports)} 只。"
            )
            if reports and not any(
                r.decision.rating.value in {"BUY", "STRONG_BUY"} for r in reports.values()
            ):
                blocks.append("已完成评估的候选中没有获得买入评级的标的。")

        for report in sorted(reports.values(), key=_report_sort_key):
            blocks.append(_format_arbitration_report(report, candidate_map.get(report.stock_code)))

        for record in artifacts.failed_arbitrations:
            blocks.append(_format_failed_arbitration(record, reports))

        if not artifacts.screening_candidates or not reports:
            blocks.extend(dict.fromkeys(artifacts.screening_summaries))

        if artifacts.screening_candidates:
            rendered_summaries = "".join(artifacts.screening_summaries)
            missing_in_summary = not all(
                c.stock_code in rendered_summaries for c in artifacts.screening_candidates
            )
            if missing_in_summary:
                blocks.append(
                    "【初筛候选】\n"
                    + "\n".join(
                        f"{c.stock_name}({c.stock_code}) 现价: {c.current_price} 元"
                        for c in artifacts.screening_candidates
                    )
                )

        if artifacts.screener_failure is not None:
            blocks.append(artifacts.screener_failure.summary)

        for bundle in artifacts.analyst_bundles:
            blocks.append(_format_analyst_bundle(bundle))

        if artifacts.exhausted:
            notice = (
                f"【调度超限】已达到最大工具调用步数限制（max_steps={max_steps}），执行已中止。"
            )
            if not any(notice in block for block in blocks):
                blocks.append(notice)

        displayed = artifacts.model_copy(update={"arbitration_reports": list(reports.values())})
        return cls._with_data_dates("\n\n".join(blocks), displayed)

    async def chat_async(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
        max_steps: int = 5,
    ) -> DispatchResponse:
        """执行端到端自主决策流程并返回完整结构化响应。"""
        last_response: DispatchResponse | None = None
        async for event in self.stream_chat(
            user_query=user_query,
            history=history,
            max_steps=max_steps,
        ):
            if event.event == "complete" and event.data:
                last_response = DispatchResponse.model_validate(event.data)

        if last_response is not None:
            return last_response
        raise RuntimeError("研究服务未生成有效响应")

    @staticmethod
    def _record_tool_execution(
        *,
        tc_id: str,
        tc_name: str,
        fargs: dict[str, Any],
        text_summary: str,
        artifact_obj: Any,
        elapsed: float,
        artifacts: DispatchArtifacts,
        tool_records: list[ToolCallRecord],
        messages: list[dict[str, Any]],
        completed_results: dict[str, Any],
    ) -> bool:
        """统一记录工具执行轨迹、消息与结构化产物，返回是否发生选股阻塞失败。"""
        record = ToolCallRecord(
            tool_call_id=tc_id,
            tool_name=tc_name,
            arguments=fargs,
            output_summary=text_summary[:300],
            elapsed=elapsed,
        )
        tool_records.append(record)
        failure = _record_tool_artifact(tc_name, text_summary, artifact_obj, record, artifacts)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc_id,
                "name": tc_name,
                "content": text_summary,
            }
        )
        completed_results[tc_id] = {
            "summary": text_summary,
            "elapsed": elapsed,
        }
        return failure is not None

    async def _invoke_pending_tool(
        self,
        item: dict[str, Any],
        tool_map: dict[str, BaseTool],
    ) -> tuple[dict[str, Any], str, Any, float]:
        """按名称执行单条中断遗留的工具调用。"""
        check_execution_active()
        tc_name = item["name"]
        tc_id = item["id"]
        parsed_args = _parse_tool_args(item.get("arguments", "{}"))
        start = time.perf_counter()
        tool_obj = tool_map.get(tc_name)
        if tool_obj is None:
            return item, f"工具 {tc_name} 不存在", None, 0.0
        tool_msg = await tool_obj.ainvoke(
            {"name": tc_name, "args": parsed_args, "id": tc_id, "type": "tool_call"}
        )
        elapsed = round(time.perf_counter() - start, 2)
        return item, str(getattr(tool_msg, "content", "")), getattr(tool_msg, "artifact", None), elapsed

    async def _resume_pending_tools(
        self,
        *,
        step: int,
        messages: list[dict[str, Any]],
        artifacts: DispatchArtifacts,
        tool_records: list[ToolCallRecord],
        pending_tools: list[dict[str, Any]],
        completed_tool_results: dict[str, Any],
        tool_map: dict[str, BaseTool],
        checkpoint_saver: Callable[..., Any] | None,
    ) -> AsyncGenerator[DispatchStreamEvent]:
        """补跑断点时未完成的同批工具调用并提交 round_done 检查点。"""
        _ensure_resume_messages(messages, pending_tools, completed_tool_results)
        unfinished = [item for item in pending_tools if item["id"] not in completed_tool_results]

        if unfinished:
            for item in unfinished:
                yield DispatchStreamEvent(
                    event="tool_start",
                    stage="工具恢复调用",
                    message=f"恢复调用工具: {item['name']}",
                    data={"tool_name": item["name"], "arguments": _parse_tool_args(item.get("arguments", "{}"))},
                )

            tasks = [
                asyncio.create_task(self._invoke_pending_tool(item, tool_map))
                for item in unfinished
            ]
            try:
                for fut in asyncio.as_completed(tasks):
                    call_item, text_summary, artifact_obj, elapsed = await fut
                    tc_id = call_item["id"]
                    fname = call_item["name"]
                    self._record_tool_execution(
                        tc_id=tc_id,
                        tc_name=fname,
                        fargs=_parse_tool_args(call_item.get("arguments", "{}")),
                        text_summary=text_summary,
                        artifact_obj=artifact_obj,
                        elapsed=elapsed,
                        artifacts=artifacts,
                        tool_records=tool_records,
                        messages=messages,
                        completed_results=completed_tool_results,
                    )
                    await _emit_checkpoint(
                        checkpoint_saver,
                        step=step,
                        phase="tool_done",
                        messages=messages,
                        artifacts=artifacts,
                        tool_records=tool_records,
                        pending_tools=pending_tools,
                        completed_tool_results=completed_tool_results,
                    )
                    yield DispatchStreamEvent(
                        event="tool_done",
                        stage="工具执行完毕",
                        message=f"工具 {fname} 执行完成 (耗时 {elapsed}s)",
                        data={"tool_name": fname, "summary": text_summary},
                    )
            finally:
                remaining = [t for t in tasks if not t.done()]
                for t in remaining:
                    t.cancel()
                if remaining:
                    await asyncio.gather(*remaining, return_exceptions=True)

        await _emit_checkpoint(
            checkpoint_saver,
            step=step + 1,
            phase="round_done",
            messages=messages,
            artifacts=artifacts,
            tool_records=tool_records,
        )

    async def stream_chat(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
        max_steps: int = 5,
        resume_state: DispatchCheckpointState | None = None,
        checkpoint_saver: Callable[..., Any] | None = None,
    ) -> AsyncGenerator[DispatchStreamEvent]:
        """流式执行研究服务并推送思考、工具执行、检查点与终稿事件。"""
        t_start = time.perf_counter()
        check_execution_active()

        if resume_state is None:
            yield DispatchStreamEvent(
                event="think",
                stage="意图研判",
                message=f"正在分析问题: '{user_query}'...",
            )
            messages: list[dict[str, Any]] = [*(history or []), {"role": "user", "content": user_query}]
            tool_records: list[ToolCallRecord] = []
            artifacts = DispatchArtifacts()
            start_step = 0
        else:
            messages = [dict(m) for m in resume_state.messages]
            artifacts = resume_state.artifacts.model_copy(deep=True)
            tool_records = list(resume_state.tool_records)
            start_step = resume_state.step

        tool_call_meta: dict[str, tuple[float, str, dict[str, Any]]] = {}
        screener_failed = artifacts.screener_failure is not None

        if resume_state is not None and resume_state.pending_tools:
            tool_map = {t.name: t for t in self.tools}
            async for ev in self._resume_pending_tools(
                step=start_step,
                messages=messages,
                artifacts=artifacts,
                tool_records=tool_records,
                pending_tools=list(resume_state.pending_tools),
                completed_tool_results=dict(resume_state.completed_tool_results or {}),
                tool_map=tool_map,
                checkpoint_saver=checkpoint_saver,
            ):
                yield ev
            screener_failed = artifacts.screener_failure is not None
            start_step += 1

        tool_rounds = start_step
        current_pending_tools: list[dict[str, Any]] = []
        current_completed_results: dict[str, Any] = {}
        final_answer_text = ""

        if not screener_failed:
            remaining_steps = max(max_steps - start_step, 1)
            try:
                async for chunk in self.agent.astream(
                    {"messages": messages},
                    stream_mode="updates",
                    config={"recursion_limit": max(2 * remaining_steps + 5, 10)},
                ):
                    for node, update in chunk.items():
                        if node == "model":
                            check_execution_active()
                            msgs = update.get("messages", [])
                            if not msgs:
                                continue
                            ai_msg = msgs[-1]
                            tcs = getattr(ai_msg, "tool_calls", None)
                            if not tcs:
                                final_answer_text = ai_msg.content or ""
                                continue

                            if tool_rounds >= max_steps:
                                artifacts.exhausted = True
                                break

                            planned_step = tool_rounds
                            tool_rounds += 1
                            current_pending_tools = [
                                {
                                    "id": tc["id"],
                                    "name": tc["name"],
                                    "arguments": json.dumps(tc.get("args") or {}, ensure_ascii=False),
                                }
                                for tc in tcs
                            ]
                            current_completed_results = {}
                            messages.append(_aimessage_to_dict(ai_msg))
                            await _emit_checkpoint(
                                checkpoint_saver,
                                step=planned_step,
                                phase="tool_planned",
                                messages=messages,
                                artifacts=artifacts,
                                tool_records=tool_records,
                                pending_tools=current_pending_tools,
                            )
                            for tc in tcs:
                                tc_id = tc["id"]
                                tc_name = tc["name"]
                                tc_args = tc.get("args") or {}
                                tool_call_meta[tc_id] = (time.perf_counter(), tc_name, tc_args)
                                yield DispatchStreamEvent(
                                    event="tool_start",
                                    stage="工具调用",
                                    message=f"正在调用工具: {tc_name}",
                                    data={"tool_name": tc_name, "arguments": tc_args},
                                )

                        elif node == "tools":
                            check_execution_active()
                            for tool_msg in update.get("messages", []):
                                tc_id = getattr(tool_msg, "tool_call_id", "")
                                t0, cached_name, fargs = tool_call_meta.get(
                                    tc_id, (time.perf_counter(), "", {})
                                )
                                tc_name = getattr(tool_msg, "name", None) or cached_name
                                elapsed = round(time.perf_counter() - t0, 2)
                                text_summary = str(getattr(tool_msg, "content", ""))
                                artifact_obj = getattr(tool_msg, "artifact", None)

                                if self._record_tool_execution(
                                    tc_id=tc_id,
                                    tc_name=tc_name,
                                    fargs=fargs,
                                    text_summary=text_summary,
                                    artifact_obj=artifact_obj,
                                    elapsed=elapsed,
                                    artifacts=artifacts,
                                    tool_records=tool_records,
                                    messages=messages,
                                    completed_results=current_completed_results,
                                ):
                                    screener_failed = True

                                await _emit_checkpoint(
                                    checkpoint_saver,
                                    step=tool_rounds - 1,
                                    phase="tool_done",
                                    messages=messages,
                                    artifacts=artifacts,
                                    tool_records=tool_records,
                                    pending_tools=current_pending_tools,
                                    completed_tool_results=current_completed_results,
                                )
                                yield DispatchStreamEvent(
                                    event="tool_done",
                                    stage="工具执行完毕",
                                    message=f"工具 {tc_name} 执行完成 (耗时 {elapsed}s)",
                                    data={"tool_name": tc_name, "summary": text_summary},
                                )

                            if len(current_completed_results) >= len(current_pending_tools):
                                await _emit_checkpoint(
                                    checkpoint_saver,
                                    step=tool_rounds,
                                    phase="round_done",
                                    messages=messages,
                                    artifacts=artifacts,
                                    tool_records=tool_records,
                                )

                    if artifacts.exhausted or screener_failed:
                        break

            except (asyncio.CancelledError, ExecutionControlSignal):
                raise
            except GraphRecursionError:
                artifacts.exhausted = True

        cleaned_text = re.sub(
            r"<｜[^>]+｜>.*?(?:</｜[^>]+｜>|$)", "", final_answer_text, flags=re.DOTALL
        ).strip() or "投研分析完成。"
        _apply_account_final_checks(artifacts)
        answer = self._finalize_answer(cleaned_text, artifacts, max_steps=max_steps)

        yield DispatchStreamEvent(
            event="complete",
            stage="评估总结",
            message="分析完成",
            data=DispatchResponse(
                query=user_query,
                answer=answer,
                tool_records=tool_records,
                artifacts=artifacts,
                total_elapsed=round(time.perf_counter() - t_start, 2),
            ).model_dump(),
        )
