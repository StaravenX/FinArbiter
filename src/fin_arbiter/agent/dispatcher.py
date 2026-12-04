"""投资研究主控智能体。

基于 LangChain 原生工具编排实现意图研判、并发选股评估与权威结果渲染。
"""

import asyncio
import logging
import re
import time
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import before_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphRecursionError

from fin_arbiter.agent.schema import (
    CodeBlock,
    DispatchArtifacts,
    DispatchResponse,
    DispatchStreamEvent,
    ScreenerFailureResult,
    ThinkingStep,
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
from fin_arbiter.research.data.web_search import WebSearchResult
from fin_arbiter.research.judgement.schema import ArbitrationResult
from fin_arbiter.research.sandbox import PythonAnalysisResult
from fin_arbiter.research.screener.schema import ScreeningCandidate, ScreeningResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """你是投资研究助手。
你可自由调用 7 个原子工具，根据用户的自然语言意图自主规划调度与组合顺序：
1. `resolve_stock_code`: 在全市场行情表中按股票名称或代码片段查询 6 位代码。
2. `filter_stocks`: 执行自适应选股初筛（策略解析、本地多因子初筛与动态调参收敛）。
3. `run_analysts`: 对单只股票按需并发调用指定维度分析师（`fundamental`/`technical`/`sentiment`/`news`），仅做事实采掘与解读。
4. `get_account_positions`: 读取当前服务端绑定的可信投资组合账户可用资金、持仓明细与账本版本。
5. `arbitrate_stock`: 单只股票综合评估（四维分析 -> 多空辩论 -> 风险与价格区间测算），支持通过 `supplementary_facts` 传入联网或沙箱计算补充事实。
6. `web_search`: 联网检索产业链动态（订单、产能、上下游需求）与异动突发事件客观事实，自动剔除网文观点并支持时间窗过滤。
7. `run_python_analysis`: 在断网隔离 Docker 沙箱中执行 Python 精确二次数值计算（区间回撤、分位统计、相关性、财报拆算等）与自定义图表绘制。

【调度准则】：
- 持仓与账户事实：
  * 若用户询问“我的持仓”、“账户资金”、“当前组合怎么样”，优先调用 `get_account_positions` 获取真实账本与估值快照；
  * `arbitrate_stock` 在已绑定账户时会自动采用可信账户持仓事实。
- 标的识别与查询：
  * 若用户给出股票代码，以该代码为准直接调用下游工具；
  * 用户提供中文名称时先调用 `resolve_stock_code` 核对代码；名称有歧义或匹配多只股票时先向用户确认；
  * 若查询无结果或给定代码查不出有效数据，直接告知用户未查询到对应标的。
- 事实解读、联网追查与精确计算：
  * 若用户询问单只股票的客观分析解读（非买卖决策建议），调用 `run_analysts`；
  * 用户明确只问特定维度（如“基本面怎么样”、“技术走势如何”）时，通过 `dimensions` 仅传入对应维度列表以节省耗时；仅在需要全面解读时省略 `dimensions`；
  * 常规个股新闻、官方公告、券商研报与排雷事件已由分析师内置获取；仅当需要追查产业链上下游动态（订单、产能、批价、竞争格局）或特定异动诱因时，才按需调用 `web_search`；
  * 当需要精确二次数值计算时，调用 `run_python_analysis` 交由沙箱计算，严禁心算估算；如需将沙箱计算结论作为裁决依据，**应优先在调用 `arbitrate_stock` 之前执行沙箱计算**并填入 `supplementary_facts`；若在 `arbitrate_stock` 之后补跑沙箱并发现足以改变交易计划的重大风险冲突，必须携带新量化事实重新调用一次 `arbitrate_stock(supplementary_facts=...)` 刷新权威裁决；该工具严禁用于历史策略回测或外部联网请求；
  * 进入综合评估时，可将 `web_search` 与 `run_python_analysis` 产出的客观事实摘要合并填入 `arbitrate_stock` 的 `supplementary_facts` 参数；二者均不可替代固定量化行情、财报与账本数据。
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
- 思考透明：每次调用工具前，先用 1~2 句简明说明当前判断与下一步计划（不编造未获取的数据），再发起工具调用。
"""

_THINK_TAG_RE = re.compile(r"<think>(.*?)(?:</think>|$)", re.IGNORECASE | re.DOTALL)
_INTERNAL_TOKEN_RE = re.compile(r"<｜[^>]+｜>.*?(?:</｜[^>]+｜>|$)", re.DOTALL)


def _extract_thinking_and_text(ai_msg: Any) -> tuple[str, str]:
    """拆解模型响应中的推理文本与对外可见正文。"""
    thinking_parts: list[str] = []
    extra = getattr(ai_msg, "additional_kwargs", None)
    if isinstance(extra, dict):
        for key in ("reasoning_content", "reasoning"):
            val = extra.get(key)
            if isinstance(val, str) and val.strip():
                thinking_parts.append(val.strip())

    raw_content = getattr(ai_msg, "content", "")
    text_parts: list[str] = []
    if isinstance(raw_content, str):
        if raw_content:
            text_parts.append(raw_content)
    elif isinstance(raw_content, list):
        for item in raw_content:
            if isinstance(item, str):
                if item:
                    text_parts.append(item)
            elif isinstance(item, dict):
                block_type = str(item.get("type") or "").lower()
                if block_type in {"thinking", "reasoning"}:
                    block_val = item.get("thinking") or item.get("reasoning") or item.get("text")
                    if isinstance(block_val, str) and block_val.strip():
                        thinking_parts.append(block_val.strip())
                elif isinstance(item.get("text"), str):
                    text_parts.append(item["text"])

    combined_text = "\n".join(text_parts)
    for match in _THINK_TAG_RE.finditer(combined_text):
        snippet = match.group(1).strip()
        if snippet:
            thinking_parts.append(snippet)

    visible = _THINK_TAG_RE.sub("", combined_text)
    visible = _INTERNAL_TOKEN_RE.sub("", visible).strip()
    reasoning = "\n".join(dict.fromkeys(thinking_parts))
    return reasoning, visible


def _build_python_code_blocks(tool_calls: list[dict[str, Any]]) -> list[CodeBlock]:
    """从本轮工具调用中提取沙箱待执行的 Python 脚本。"""
    blocks: list[CodeBlock] = []
    for tc in tool_calls:
        if tc.get("name") != "run_python_analysis":
            continue
        args = tc.get("args") or {}
        code = str(args.get("code") or "")
        if code.strip():
            blocks.append(
                CodeBlock(
                    title=str(args.get("title") or "量化计算分析"),
                    language="python",
                    code=code,
                )
            )
    return blocks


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
    elif tc_name == "web_search" and isinstance(artifact_obj, WebSearchResult):
        artifacts.web_search_results.append(artifact_obj)
    elif tc_name == "run_python_analysis" and isinstance(artifact_obj, PythonAnalysisResult):
        artifacts.analysis_results.append(artifact_obj)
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


class DispatcherAgent:
    """FinArbiter 投资研究调度智能体。"""

    def __init__(
        self,
        model: BaseChatModel | str | None = None,
        model_name: str | None = None,
        tool_executor: DispatchToolExecutor | None = None,
        tools: list[BaseTool] | None = None,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
    ) -> None:
        self.executor = tool_executor or DispatchToolExecutor()
        self.tools = tools or self.executor.create_tools()
        self.checkpointer = checkpointer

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
            checkpointer=self.checkpointer,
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

        fact_lines = [
            f"- [{item.event_date}][{item.category}] {item.fact}（来源: {item.source}）"
            for ws in artifacts.web_search_results
            for item in ws.facts
        ]
        if fact_lines:
            blocks.append("【联网补充事实】\n" + "\n".join(dict.fromkeys(fact_lines)))

        if artifacts.analysis_results:
            analysis_lines = []
            for item in artifacts.analysis_results:
                chart_desc = (
                    "；图表: " + ", ".join(c.path for c in item.charts) if item.charts else ""
                )
                output_snippet = ""
                if item.structured_output is not None:
                    output_snippet = f"；结果: {item.structured_output}"
                elif item.stdout.strip():
                    output_snippet = f"；输出: {item.stdout.strip().splitlines()[0][:120]}"
                analysis_lines.append(
                    f"- [{item.status}] {item.title}{output_snippet}{chart_desc}"
                )
            blocks.append("【量化计算与图表】\n" + "\n".join(analysis_lines))

        if artifacts.exhausted:
            notice = (
                f"【调度超限】已达到最大工具调用步数限制（max_steps={max_steps}），执行已中止。"
            )
            if not any(notice in block for block in blocks):
                blocks.append(notice)

        displayed = artifacts.model_copy(update={"arbitration_reports": list(reports.values())})
        return cls._with_data_dates("\n\n".join(blocks), displayed)

    async def _repair_dangling_tool_calls(self, config: dict[str, Any]) -> list[Any]:
        """检查会话最新快照中是否存在因中断遗留的未闭合 tool_calls，并自动补全 ToolMessage。"""
        state = await self.agent.aget_state(config)
        existing_messages = list((state.values or {}).get("messages") or [])
        if not existing_messages:
            return []

        last_ai_idx = -1
        for idx in range(len(existing_messages) - 1, -1, -1):
            if isinstance(existing_messages[idx], AIMessage):
                last_ai_idx = idx
                break
        if last_ai_idx < 0:
            return existing_messages

        last_ai = existing_messages[last_ai_idx]
        tool_calls = getattr(last_ai, "tool_calls", None) or []
        if not tool_calls:
            return existing_messages

        answered_ids = {
            m.tool_call_id
            for m in existing_messages[last_ai_idx + 1 :]
            if isinstance(m, ToolMessage)
        }
        repair_messages = [
            ToolMessage(
                content="上次执行被中断，该工具调用未完成。",
                tool_call_id=tc["id"],
                name=tc.get("name", ""),
            )
            for tc in tool_calls
            if tc.get("id") and tc["id"] not in answered_ids
        ]
        if repair_messages:
            await self.agent.aupdate_state(
                config,
                {"messages": repair_messages},
                as_node="tools",
            )
            existing_messages.extend(repair_messages)
        return existing_messages

    async def chat_async(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
        max_steps: int = 5,
        thread_id: str | None = None,
    ) -> DispatchResponse:
        """执行端到端自主决策流程并返回完整结构化响应。"""
        last_response: DispatchResponse | None = None
        async for event in self.stream_chat(
            user_query=user_query,
            history=history,
            max_steps=max_steps,
            thread_id=thread_id,
        ):
            if event.event == "complete" and event.data:
                last_response = DispatchResponse.model_validate(event.data)

        if last_response is not None:
            return last_response
        raise RuntimeError("研究服务未生成有效响应")

    async def stream_chat(
        self,
        user_query: str,
        history: list[dict[str, Any]] | None = None,
        max_steps: int = 5,
        thread_id: str | None = None,
    ) -> AsyncGenerator[DispatchStreamEvent]:
        """流式执行研究服务并推送思考、工具执行与最终总结事件。"""
        t_start = time.perf_counter()
        check_execution_active()

        yield DispatchStreamEvent(
            event="think",
            stage="意图研判",
            message=f"正在分析问题: '{user_query}'...",
        )

        run_config: dict[str, Any] = {"recursion_limit": max(2 * max_steps + 5, 10)}
        has_saved_thread = False
        if self.checkpointer is not None:
            effective_thread_id = thread_id or str(uuid.uuid4())
            run_config["configurable"] = {"thread_id": effective_thread_id}
            if thread_id is not None:
                existing_messages = await self._repair_dangling_tool_calls(run_config)
                has_saved_thread = bool(existing_messages)

        messages: list[dict[str, Any]] = (
            [{"role": "user", "content": user_query}]
            if has_saved_thread
            else [*(history or []), {"role": "user", "content": user_query}]
        )
        tool_records: list[ToolCallRecord] = []
        thinking_steps: list[ThinkingStep] = []
        artifacts = DispatchArtifacts()
        tool_call_meta: dict[str, tuple[float, str, dict[str, Any]]] = {}

        tool_rounds = 0
        screener_failed = False
        final_answer_text = ""

        try:
            async for chunk in self.agent.astream(
                {"messages": messages},
                stream_mode="updates",
                config=run_config,
            ):
                for node, update in chunk.items():
                    if node == "model":
                        check_execution_active()
                        msgs = update.get("messages", [])
                        if not msgs:
                            continue
                        ai_msg = msgs[-1]
                        tcs = getattr(ai_msg, "tool_calls", None)
                        reasoning_text, visible_text = _extract_thinking_and_text(ai_msg)
                        if not tcs:
                            if reasoning_text:
                                step = ThinkingStep(
                                    round=tool_rounds + 1,
                                    stage="综合推理",
                                    content="",
                                    reasoning=reasoning_text,
                                )
                                thinking_steps.append(step)
                                yield DispatchStreamEvent(
                                    event="think",
                                    stage="综合推理",
                                    message="已完成综合推理，正在汇总结论...",
                                    data=step.model_dump(mode="json"),
                                )
                            final_answer_text = visible_text
                            continue

                        if tool_rounds >= max_steps:
                            artifacts.exhausted = True
                            break

                        plan_text = visible_text
                        code_blocks = _build_python_code_blocks(tcs)
                        if plan_text or reasoning_text or code_blocks:
                            planned_tools = [tc["name"] for tc in tcs]
                            step = ThinkingStep(
                                round=tool_rounds + 1,
                                stage="推理规划",
                                content=plan_text,
                                reasoning=reasoning_text,
                                planned_tools=planned_tools,
                                code_blocks=code_blocks,
                            )
                            thinking_steps.append(step)
                            if plan_text:
                                think_message = plan_text
                            elif code_blocks:
                                think_message = (
                                    f"准备执行沙箱代码: {', '.join(cb.title for cb in code_blocks)}"
                                )
                            else:
                                think_message = f"准备调用工具: {', '.join(planned_tools)}"
                            yield DispatchStreamEvent(
                                event="think",
                                stage="推理规划",
                                message=think_message,
                                data=step.model_dump(mode="json"),
                            )

                        tool_rounds += 1
                        for tc in tcs:
                            tc_id = tc["id"]
                            tc_name = tc["name"]
                            tc_args = tc.get("args") or {}
                            tool_call_meta[tc_id] = (time.perf_counter(), tc_name, tc_args)
                            tool_start_data: dict[str, Any] = {
                                "tool_name": tc_name,
                                "arguments": tc_args,
                            }
                            tool_start_msg = f"正在调用工具: {tc_name}"
                            if tc_name == "run_python_analysis" and tc_args.get("code"):
                                code_title = str(tc_args.get("title") or "量化计算分析")
                                tool_start_data["card"] = {
                                    "type": "python_analysis_code",
                                    "title": code_title,
                                    "stock_codes": tc_args.get("stock_codes") or [],
                                    "code": str(tc_args["code"]),
                                }
                                tool_start_msg = f"正在调用沙箱计算: {code_title}"
                            yield DispatchStreamEvent(
                                event="tool_start",
                                stage="工具调用",
                                message=tool_start_msg,
                                data=tool_start_data,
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

                            record = ToolCallRecord(
                                tool_call_id=tc_id,
                                tool_name=tc_name,
                                arguments=fargs,
                                output_summary=text_summary[:300],
                                elapsed=elapsed,
                            )
                            tool_records.append(record)
                            if (
                                _record_tool_artifact(
                                    tc_name, text_summary, artifact_obj, record, artifacts
                                )
                                is not None
                            ):
                                screener_failed = True

                            tool_done_data: dict[str, Any] = {
                                "tool_name": tc_name,
                                "summary": text_summary,
                            }
                            if tc_name == "web_search" and isinstance(artifact_obj, WebSearchResult):
                                tool_done_data["card"] = {
                                    "type": "web_search_facts",
                                    "query": artifact_obj.query,
                                    "provider": artifact_obj.provider,
                                    "start_date": artifact_obj.start_date,
                                    "end_date": artifact_obj.end_date,
                                    "facts": [f.model_dump(mode="json") for f in artifact_obj.facts],
                                    "limitations": list(artifact_obj.limitations),
                                }
                            elif tc_name == "run_python_analysis" and isinstance(
                                artifact_obj, PythonAnalysisResult
                            ):
                                tool_done_data["card"] = {
                                    "type": "python_analysis",
                                    "title": artifact_obj.title,
                                    "code": artifact_obj.code or str(fargs.get("code") or ""),
                                    "status": artifact_obj.status,
                                    "stdout": artifact_obj.stdout,
                                    "structured_output": artifact_obj.structured_output,
                                    "charts": [
                                        c.model_dump(mode="json") for c in artifact_obj.charts
                                    ],
                                    "staged_files": list(artifact_obj.staged_files),
                                    "warnings": list(artifact_obj.warnings),
                                }

                            yield DispatchStreamEvent(
                                event="tool_done",
                                stage="工具执行完毕",
                                message=f"工具 {tc_name} 执行完成 (耗时 {elapsed}s)",
                                data=tool_done_data,
                            )

                if artifacts.exhausted or screener_failed:
                    break

        except (asyncio.CancelledError, ExecutionControlSignal):
            raise
        except GraphRecursionError:
            artifacts.exhausted = True

        cleaned_text = _INTERNAL_TOKEN_RE.sub("", final_answer_text).strip() or "投研分析完成。"
        _apply_account_final_checks(artifacts)
        answer = self._finalize_answer(cleaned_text, artifacts, max_steps=max_steps)

        yield DispatchStreamEvent(
            event="complete",
            stage="评估总结",
            message="分析完成",
            data=DispatchResponse(
                query=user_query,
                answer=answer,
                thinking_steps=thinking_steps,
                tool_records=tool_records,
                artifacts=artifacts,
                total_elapsed=round(time.perf_counter() - t_start, 2),
            ).model_dump(),
        )
