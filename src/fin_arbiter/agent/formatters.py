"""研究服务权威结果、账户快照与数据日期格式化模块。"""

from __future__ import annotations

from typing import Any

from fin_arbiter.agent.schema import DispatchArtifacts, ToolCallRecord
from fin_arbiter.core.config import settings
from fin_arbiter.records.schema import AccountPositionsSnapshot
from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.judgement.portfolio_manager import PortfolioAllocationPlan
from fin_arbiter.research.judgement.schema import ArbitrationResult
from fin_arbiter.research.screener.schema import ScreeningCandidate


def format_bundle_data_dates(bundle: AnalystReportsBundle | None) -> str:
    """提取四维分析师事实的数据日期，缺失字段标注为未获取。"""
    if bundle is None:
        return ""
    sources = (
        ("技术面行情截至", bundle.technical_fact, "trade_date"),
        ("资金面数据截至", bundle.sentiment_fact, "trade_date"),
        ("资讯统计基准日", bundle.news_fact, "as_of_date"),
        ("基本面财报期", bundle.fundamental_fact, "report_period"),
    )
    lines = []
    for label, fact, field in sources:
        if fact is not None:
            value = getattr(fact, field, None)
            text = value.strip() if isinstance(value, str) and value.strip() else "未获取"
            lines.append(f"{label}: {text}")
    if not lines:
        return ""
    return f"【数据日期 ({bundle.stock_code})】\n" + "\n".join(lines)


def format_account_positions(
    ap: AccountPositionsSnapshot,
    *,
    title_prefix: str = "可信投资组合账户事实",
    include_market_value: bool = False,
) -> str:
    """格式化绑定账户的可信资金与持仓估值快照。"""
    lines = [
        f"【{title_prefix}: {ap.account_name}】",
        f"账户模式: {ap.mode}，账本版本: {ap.account_version}，可用现金: {ap.cash} 元",
    ]
    if ap.total_equity is not None:
        lines.append(f"账户总权益: {ap.total_equity} 元，持仓总市值: {ap.total_market_value or 0} 元")
    else:
        lines.append("账户总权益: 未知（部分持仓标的缺失行情或有效日期，无法完整估值）")

    if ap.positions:
        lines.append("持仓明细:" if not include_market_value else "当前持仓明细:")
        for p in ap.positions:
            if include_market_value:
                items = [f"- {p.stock_code}: 持仓 {p.quantity} 股，加权成本 {p.average_cost} 元"]
                items.append(
                    f"现价 {p.current_price} 元，市值 {p.market_value} 元"
                    if p.current_price is not None
                    else "现价与市值未知"
                )
                items.append(
                    f"浮动盈亏 {p.unrealized_pnl_pct}%"
                    if p.unrealized_pnl_pct is not None
                    else "浮动盈亏未知"
                )
                items.append(
                    f"仓位占比 {p.position_pct}%"
                    if p.position_pct is not None
                    else "仓位占比未知"
                )
                items.append(
                    f"保守可卖 {p.sellable_shares} 股，行情日期: {p.trade_date or '未知'}，"
                    f"来源: {p.quote_source or '未知'}"
                )
            else:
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
        lines.append("当前无存量持仓（零持仓）" if not include_market_value else "当前无存量股票持仓（零持仓）")
    return "\n".join(lines)


def format_execution_check_line(report: ArbitrationResult) -> str | None:
    """将账户执行校验结果格式化为面向用户的自然中文摘要。"""
    chk = report.execution_check
    if chk is None:
        return None
    hc = report.holding_context
    is_unbound = (hc is not None and getattr(hc, "source", None) != "ACCOUNT") or (
        str(chk.status) != "PASSED"
        and bool(chk.reasons)
        and all(r.strip() == "模拟分析" or "未提供可信账户快照" in r for r in chk.reasons)
    )
    if is_unbound:
        return "账户校验: 未关联持仓账户（本次为独立个股研判，未校验账户可用资金与持仓）"

    label = "资金与仓位校验通过" if str(chk.status) == "PASSED" else "资金或仓位受限"
    detail_parts = [f"账户校验: {label}"]
    if chk.account_version_at_check is not None:
        detail_parts.append(f"账户版本 v{chk.account_version_at_check}")
    if chk.reasons:
        detail_parts.append("; ".join(chk.reasons))
    return " | ".join(detail_parts)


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

    if check_line := format_execution_check_line(report):
        lines.append(check_line)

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


def _format_portfolio_plan(
    plan: PortfolioAllocationPlan,
    buy_tranches: dict[str, list[dict[str, Any]]],
) -> str:
    """格式化组合管理师输出的总仓位、各标的目标仓位与分批挂单参考。"""
    lines = [
        "【组合管理师配置方案】",
        f"市场环境判断: {plan.market_regime_view} | 目标股票总仓位: {plan.target_total_position_pct:.2f}%",
    ]
    if plan.allocation_rationale.strip():
        lines.append(f"配置理由: {plan.allocation_rationale.strip()}")
    for order in sorted(plan.orders, key=lambda o: (o.priority, o.stock_code)):
        rationale_str = f" | {order.rationale}" if order.rationale else ""
        lines.append(
            f"- {order.stock_code}: {order.action} | 目标仓位 {order.target_position_pct:.2f}%{rationale_str}"
        )
        tranches = buy_tranches.get(order.stock_code) or []
        if tranches:
            parts: list[str] = []
            for tr in tranches:
                parts.append(
                    f"目标 {float(tr.get('target_position_pct') or 0.0):.2f}%"
                    f" / 限价上限 {_format_value(tr.get('entry_price_high'))}"
                    f" / 止损 {_format_value(tr.get('stop_loss_price'))}"
                    f" / 目标价 {_format_value(tr.get('target_profit_price'))}"
                )
            lines.append("  限价挂单参考: " + "；".join(parts))
    return "\n".join(lines)


def _with_data_dates(answer: str, artifacts: DispatchArtifacts) -> str:
    """从结构化底稿提取去重日期信息置于回答顶部。"""
    bundles = [*artifacts.analyst_bundles, *(r.bundle for r in artifacts.arbitration_reports)]
    blocks = dict.fromkeys(
        block for bundle in bundles if (block := format_bundle_data_dates(bundle))
    )
    return "\n\n".join([*blocks, answer]) if blocks else answer


def render_final_answer(
    answer: str,
    artifacts: DispatchArtifacts,
    *,
    max_steps: int | None = None,
) -> str:
    """将结构化工具产出渲染为权威终稿，覆盖模型自由发挥。"""
    resolved_steps = settings.max_dispatch_steps if max_steps is None else max_steps
    if (
        not artifacts.arbitration_reports
        and not artifacts.failed_arbitrations
        and artifacts.screener_failure is None
        and not artifacts.screening_summaries
        and not artifacts.screening_candidates
        and artifacts.account_positions is None
        and artifacts.portfolio_plan is None
    ):
        final_text = answer
        if artifacts.exhausted:
            notice = (
                f"【调度超限】已达到最大工具调用步数限制（max_steps={resolved_steps}），执行已中止。"
            )
            if notice not in final_text:
                final_text = f"{notice}\n\n{final_text}" if final_text else notice
        return _with_data_dates(final_text, artifacts)

    reports = {r.stock_code: r for r in artifacts.arbitration_reports}
    candidate_map = {c.stock_code: c for c in artifacts.screening_candidates}
    candidate_order = {c.stock_code: idx for idx, c in enumerate(artifacts.screening_candidates)}

    def _report_sort_key(report: ArbitrationResult) -> tuple[int, int]:
        rating = report.decision.rating.value
        group = 0 if rating in {"BUY", "STRONG_BUY"} else 1 if rating == "WATCH" else 2
        return group, candidate_order.get(report.stock_code, len(candidate_order))

    blocks: list[str] = []
    if artifacts.account_positions is not None:
        blocks.append(format_account_positions(artifacts.account_positions))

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

    if artifacts.portfolio_plan is not None:
        blocks.append(
            _format_portfolio_plan(artifacts.portfolio_plan, artifacts.portfolio_buy_tranches)
        )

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
            f"【调度超限】已达到最大工具调用步数限制（max_steps={resolved_steps}），执行已中止。"
        )
        if not any(notice in block for block in blocks):
            blocks.append(notice)

    displayed = artifacts.model_copy(update={"arbitration_reports": list(reports.values())})
    return _with_data_dates("\n\n".join(blocks), displayed)
