"""可追溯反思证据目录构建与结构化复盘生成模块。"""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from fin_arbiter.core.config import settings
from fin_arbiter.core.llm import generate_structured_output, get_chat_model
from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.schema import (
    ActualExecutionResult,
    AdviceEvaluationResult,
    JudgmentVerdict,
    SettlementTrigger,
    StructuredReflectionAnalysis,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive, ResearchArchive


class EvidenceValidationError(ValueError):
    """复盘证据时序边界、编号白名单或结果一致性校验失败。"""


class ReflectionGenerationError(RuntimeError):
    """复盘大模型调用或结构化校验失败。"""


class EvidenceItem(BaseModel):
    """服务端编号的只读证据条目。"""

    id: str = Field(description="服务端编号，如 ORIG_01 / SUBS_01")
    category: str = Field(description="ORIGINAL 或 SUBSEQUENT")
    source: str
    timestamp: datetime | None = None
    title: str
    content: str


REFLECTION_SYSTEM_PROMPT = (
    "你是一名投资决策复盘分析人员。基于提供的服务端编号证据目录完成客观可追溯复盘。\n"
    "【核心规则】\n"
    "1. 结果与决策过程分开评价：盈利不代表当时推理无瑕疵，亏损不代表违背风控纪律。\n"
    "2. original_evidence_ids 仅引用 ORIG_ 开头的原始证据；subsequent_evidence_ids 仅引用 SUBS_ 开头的后续证据；严禁捏造不存在的编号。\n"
    "3. outcome_evaluation.outcome_type 须与程序模拟结算判定一致，不得篡改盈亏方向。\n"
    "4. 若目录中存在 INVALIDATION_TRIGGERS 或 REVIEW_CONDITIONS，须在 judgment_reviews 中逐条对照 SUBS_ 证据核验是否触发或兑现。\n"
    "5. 结合标的常态 ATR% 与同期沪深 300 涨跌剥离系统性 Beta：若观察期内仅有常规价格涨跌、无新公告/财报/资金异动或明确过程误差可验证，或基本面/事件未被证伪且波动与市场或风格切换一致，归因 MARKET_CHANCE 或 UNVERIFIABLE，reusable_lessons 可输出空列表 []。\n"
    "6. 若结算判定为 MISSED_OPPORTUNITY（踏空），核查原始研报遗漏的关键催化信号或过度放大的短期顾虑。\n"
    "7. 若 MISSING_DIMENSIONS 提示某维度事实缺失，或仅有价格涨跌而缺乏基本面/公告/事件验证，对应论断判为 UNVERIFIABLE 并写入 evidence_limitations。\n"
    "8. 严格区分 reusable_lessons 与 evidence_limitations：reusable_lessons 中 lesson_type=\"TRADING_RULE\" 仅记录事前可用于未来多空辩论与终审的跨标的交易、节奏、止损或赔率纪律，单条控制在 100 字以内，并写明适用条件与失效条件；复盘方法、结算口径、数据缺失或脱敏限制统一归入 evidence_limitations（若写入 reusable_lessons 则标注 lesson_type=\"PROCESS_OR_DATA_NOTE\"）。\n"
    "9. 输出保持精炼：judgment_reviews 1–3 条、causal_hypotheses 1–2 条、reusable_lessons 0–2 条、evidence_limitations 0–2 条，单条陈述控制在 100 字以内。"
)


class EvidenceCatalog:
    """服务端编制的原始判断与后续事实验证目录。"""

    def __init__(
        self,
        items: list[EvidenceItem],
        advice_outcome: str | None = None,
        simulated_return_pct: Decimal | None = None,
        missing_dimensions: list[str] | None = None,
    ) -> None:
        self.items = items
        self.advice_outcome = advice_outcome
        self.simulated_return_pct = simulated_return_pct
        self.missing_dimensions = list(missing_dimensions or [])
        self._by_id = {it.id: it for it in items}

    def get_by_category(self, category: str) -> list[EvidenceItem]:
        return [it for it in self.items if it.category == category]

    def format_for_prompt(self) -> str:
        lines = ["<EVIDENCE_CATALOG>"]
        for it in self.items:
            cat = "原始裁决论据" if it.category == "ORIGINAL" else "后续观察事实"
            ts = f" | 时点: {it.timestamp.isoformat()}" if it.timestamp else ""
            lines.append(f"[{it.id}] ({cat} | 来源: {it.source}{ts})")
            lines.append(f"标题: {it.title}")
            lines.append(f"内容: {it.content}\n")
        if self.missing_dimensions:
            lines.append("<MISSING_DIMENSIONS>")
            for dim in self.missing_dimensions:
                lines.append(f"- {dim}")
            lines.append("</MISSING_DIMENSIONS>")
        lines.append("</EVIDENCE_CATALOG>")
        return "\n".join(lines)


def _extract_original_items(
    rep_payload: dict[str, Any],
    stock_code: str,
    rating: str,
    dates: dict[str, Any],
    completed_at: datetime,
) -> list[EvidenceItem]:
    items: list[EvidenceItem] = []
    idx = 1

    def add(source: str, title: str, content: str) -> None:
        nonlocal idx
        items.append(
            EvidenceItem(
                id=f"ORIG_{idx:02d}",
                category="ORIGINAL",
                source=source,
                timestamp=completed_at,
                title=title,
                content=content,
            )
        )
        idx += 1

    add(
        "DECISION_ARCHIVE",
        "原始裁决结论与基准日",
        f"标的代码: {stock_code}，初始评级: {rating}，基准交易日: {dates.get('trade_date') or '未知'}。",
    )

    dec_section = rep_payload.get("decision")
    bundle = rep_payload.get("bundle")
    tech_fact = bundle.get("technical_fact") if isinstance(bundle, dict) else None
    if isinstance(dec_section, dict):
        atr_val = tech_fact.get("atr_14") if isinstance(tech_fact, dict) else None
        parts = [
            f"决议摘要: {dec_section['executive_summary']}"
            if dec_section.get("executive_summary")
            else None,
            f"持仓周期: {dec_section['holding_horizon']}"
            if dec_section.get("holding_horizon")
            else None,
            f"仓位逻辑: {dec_section['position_sizing_rationale']}"
            if dec_section.get("position_sizing_rationale")
            else None,
            f"建议仓位: {dec_section['recommended_position_pct']}%"
            if dec_section.get("recommended_position_pct") is not None
            else None,
            f"入场区间: [{dec_section.get('entry_price_low')}, {dec_section.get('entry_price_high')}]"
            if dec_section.get("entry_price_low") is not None
            else None,
            f"止损参考: {dec_section['stop_loss_price']}"
            if dec_section.get("stop_loss_price") is not None
            else None,
            f"目标参考: {dec_section['target_profit_price']}"
            if dec_section.get("target_profit_price") is not None
            else None,
            f"当时ATR14: {atr_val}" if atr_val is not None else None,
        ]
        cleaned = [p for p in parts if p]
        if cleaned:
            add("DECISION_RATIONALE", "裁决计划与摘要", "；".join(cleaned))

        review_conds = dec_section.get("review_conditions") or []
        if review_conds:
            add(
                "REVIEW_CONDITIONS",
                "预设复核与重评条件",
                "；".join(map(str, review_conds)),
            )

    debate = rep_payload.get("debate_record")
    if isinstance(debate, dict):
        memo = debate.get("memo")
        if isinstance(memo, dict):
            memo_parts = [
                f"主导方: {memo['dominant_side']}" if memo.get("dominant_side") else None,
                f"结论: {memo['debate_verdict']}" if memo.get("debate_verdict") else None,
                "多方论据: " + "；".join(map(str, memo["bullish_arguments"]))
                if memo.get("bullish_arguments")
                else None,
                "空方风险: " + "；".join(map(str, memo["bearish_arguments"]))
                if memo.get("bearish_arguments")
                else None,
                "双方共识风险: " + "；".join(map(str, memo["consensus_risk_factors"]))
                if memo.get("consensus_risk_factors")
                else None,
                "核心博弈焦点: " + "；".join(map(str, memo["key_disagreements"]))
                if memo.get("key_disagreements")
                else None,
            ]
            cleaned = [p for p in memo_parts if p]
            if cleaned:
                add("DEBATE_MEMO", "多空辩论备忘录", "；".join(cleaned))

            inv_triggers = memo.get("invalidation_triggers") or []
            if inv_triggers:
                add(
                    "INVALIDATION_TRIGGERS",
                    "核心逻辑证伪触发条件",
                    "；".join(map(str, inv_triggers)),
                )

    if isinstance(bundle, dict):
        for role_key, label, report_key in (
            ("TECHNICAL", "技术面", "technical_report"),
            ("FUNDAMENTAL", "基本面", "fundamental_report"),
            ("SENTIMENT", "资金情绪", "sentiment_report"),
            ("NEWS", "消息宏观", "news_report"),
        ):
            report_obj = bundle.get(report_key)
            if isinstance(report_obj, dict) and report_obj.get("summary"):
                add(f"ANALYST_{role_key}", f"{label}分析师研报", str(report_obj["summary"]))

    return items


def build_evidence_catalog(
    memory: AgentMemory,
    decision: DecisionArchive,
    research: ResearchArchive,
    now: datetime | None = None,
) -> EvidenceCatalog:
    """校验时序边界并构建不可伪造的原始与后续证据目录。"""
    current_time = ensure_utc(now) or datetime.now(UTC)
    if memory.status != "SETTLED":
        raise EvidenceValidationError(f"当前记忆状态为 {memory.status}，仅已结算(SETTLED)记录允许复盘")

    due_utc = ensure_utc(memory.due_at)
    avail_utc = ensure_utc(memory.available_at)
    if due_utc is None or due_utc > current_time:
        raise EvidenceValidationError("观察期尚未到期，不允许提前复盘")
    if avail_utc is None or avail_utc > current_time:
        raise EvidenceValidationError("结算证据尚未到达可用时点，不允许提前复盘")

    completed_at = ensure_utc(research.completed_at) or research.completed_at
    items = _extract_original_items(
        decision.report_payload or {},
        decision.stock_code,
        decision.rating,
        decision.dates or {},
        completed_at,
    )

    advice_res = memory.advice_result or {}
    actual_res = memory.actual_result or {}
    sim_ret = advice_res.get("simulated_return_pct")
    outcome = advice_res.get("outcome", "UNKNOWN")
    subs_idx = 1

    items.append(
        EvidenceItem(
            id=f"SUBS_{subs_idx:02d}",
            category="SUBSEQUENT",
            source="SETTLEMENT_ADVICE",
            timestamp=ensure_utc(memory.settled_at),
            title="建议侧模拟结算表现",
            content=(
                f"模拟收益率: {sim_ret if sim_ret is not None else '无'}%，"
                f"最大回撤: {advice_res.get('max_drawdown_pct', '无')}%，"
                f"结果判定: {outcome}。{advice_res.get('narrative', '')}"
            ),
        )
    )
    subs_idx += 1

    if actual_res.get("has_linked_trades") or actual_res.get("status") not in (None, "NOT_EXECUTED"):
        items.append(
            EvidenceItem(
                id=f"SUBS_{subs_idx:02d}",
                category="SUBSEQUENT",
                source="SETTLEMENT_ACTUAL",
                timestamp=ensure_utc(memory.settled_at),
                title="实际执行侧账本结果",
                content=(
                    f"执行状态: {actual_res.get('status', 'NOT_EXECUTED')}，"
                    f"成交股数: {actual_res.get('executed_quantity', 0)}，"
                    f"归因盈亏: {actual_res.get('attributed_pnl', '不可测')}。"
                    f"{actual_res.get('narrative', '')}"
                ),
            )
        )
        subs_idx += 1

    snapshot = memory.evidence_snapshot or {}
    bars = [b for b in (snapshot.get("observation_bars") or []) if str(b.get("trade_date") or "")[:10]]
    bars.sort(key=lambda b: str(b["trade_date"])[:10])
    if len(bars) <= 7:
        for b in bars:
            trade_d = str(b["trade_date"])[:10]
            items.append(
                EvidenceItem(
                    id=f"SUBS_{subs_idx:02d}",
                    category="SUBSEQUENT",
                    source="OBSERVATION_BAR",
                    title=f"观察期行情 ({trade_d})",
                    content=(
                        f"开盘 {b.get('open_price')}，收盘 {b.get('close_price')}，"
                        f"最高 {b.get('high_price')}，最低 {b.get('low_price')}"
                    ),
                )
            )
            subs_idx += 1
    else:
        high_bar = max(bars, key=lambda b: Decimal(str(b.get("high_price") or b.get("close_price") or 0)))
        low_bar = min(bars, key=lambda b: Decimal(str(b.get("low_price") or b.get("close_price") or 0)))
        items.append(
            EvidenceItem(
                id=f"SUBS_{subs_idx:02d}",
                category="SUBSEQUENT",
                source="OBSERVATION_BAR_SUMMARY",
                title=f"观察期行情区间摘要 ({str(bars[0]['trade_date'])[:10]} ~ {str(bars[-1]['trade_date'])[:10]})",
                content=(
                    f"共 {len(bars)} 个交易日；首日开盘 {bars[0].get('open_price')}，"
                    f"末日收盘 {bars[-1].get('close_price')}；"
                    f"最高 {high_bar.get('high_price')} ({str(high_bar['trade_date'])[:10]})，"
                    f"最低 {low_bar.get('low_price')} ({str(low_bar['trade_date'])[:10]})。"
                ),
            )
        )
        subs_idx += 1

    missing_dims: list[str] = []
    pack = snapshot.get("subsequent_pack")
    if isinstance(pack, dict):
        win_label = f"{pack.get('window_start', '?')} ~ {pack.get('window_end', '?')}"
        if pack.get("market_summary"):
            items.append(
                EvidenceItem(
                    id=f"SUBS_{subs_idx:02d}",
                    category="SUBSEQUENT",
                    source="SUBSEQUENT_MARKET",
                    title=f"观察期大盘基准与波动对照 ({win_label})",
                    content=str(pack["market_summary"]),
                )
            )
            subs_idx += 1
        if pack.get("fund_flow_summary"):
            items.append(
                EvidenceItem(
                    id=f"SUBS_{subs_idx:02d}",
                    category="SUBSEQUENT",
                    source="SUBSEQUENT_FUND_FLOW",
                    title=f"观察期主力资金流向 ({win_label})",
                    content=str(pack["fund_flow_summary"]),
                )
            )
            subs_idx += 1
        notices = pack.get("notices") or []
        if notices:
            notice_lines = [
                f"[{n.get('date', '未知')}][{n.get('category', '公告')}] {n.get('title', '')}"
                for n in notices
            ]
            items.append(
                EvidenceItem(
                    id=f"SUBS_{subs_idx:02d}",
                    category="SUBSEQUENT",
                    source="SUBSEQUENT_NOTICES",
                    title=f"观察期新披露公告与财报 ({win_label})",
                    content="；".join(notice_lines),
                )
            )
            subs_idx += 1
        web_facts = pack.get("web_facts") or []
        if web_facts:
            web_lines = [
                f"[{w.get('event_date', '未知')}][{w.get('category', 'OTHER')}] {w.get('fact', '')}（{w.get('source', '')}）"
                for w in web_facts
            ]
            items.append(
                EvidenceItem(
                    id=f"SUBS_{subs_idx:02d}",
                    category="SUBSEQUENT",
                    source="SUBSEQUENT_WEB_EVENTS",
                    title=f"观察期 PIT 联网突发事件 ({win_label})",
                    content="；".join(web_lines),
                )
            )
            subs_idx += 1
        missing_dims = [str(d) for d in (pack.get("unavailable_dimensions") or []) if d]

    sim_dec = Decimal(str(sim_ret)) if sim_ret is not None else None
    return EvidenceCatalog(
        items=items,
        advice_outcome=outcome,
        simulated_return_pct=sim_dec,
        missing_dimensions=missing_dims,
    )


def validate_reflection_analysis(
    analysis: StructuredReflectionAnalysis,
    catalog: EvidenceCatalog,
) -> None:
    """校验复盘输出的时序边界、证据编号白名单与结果一致性。"""
    all_ids = {it.id for it in catalog.items}
    orig_ids = {it.id for it in catalog.get_by_category("ORIGINAL")}
    subs_ids = {it.id for it in catalog.get_by_category("SUBSEQUENT")}

    if catalog.advice_outcome:
        expected = catalog.advice_outcome.upper()
        actual = analysis.outcome_evaluation.outcome_type.upper()
        conflicts = {
            "PROFIT": {"LOSS", "BREAK_EVEN", "WATCH_OBSERVED", "MISSED_OPPORTUNITY", "UNEXECUTED"},
            "LOSS": {"PROFIT", "BREAK_EVEN", "WATCH_OBSERVED", "MISSED_OPPORTUNITY", "UNEXECUTED"},
            "BREAK_EVEN": {"PROFIT", "LOSS", "WATCH_OBSERVED", "MISSED_OPPORTUNITY", "UNEXECUTED"},
            "WATCH_OBSERVED": {"PROFIT", "LOSS", "BREAK_EVEN", "MISSED_OPPORTUNITY"},
            "MISSED_OPPORTUNITY": {"PROFIT", "LOSS", "BREAK_EVEN", "WATCH_OBSERVED", "UNEXECUTED"},
            "UNEXECUTED": {"PROFIT", "LOSS", "BREAK_EVEN", "MISSED_OPPORTUNITY"},
        }
        if actual in conflicts.get(expected, set()):
            raise EvidenceValidationError(
                f"复盘结果类型 ({actual}) 与程序结算结果 ({expected}) 相矛盾"
            )

    if not analysis.judgment_reviews:
        raise EvidenceValidationError("复盘必须包含至少一条原判断复核")

    for idx, rev in enumerate(analysis.judgment_reviews, start=1):
        for eid in rev.original_evidence_ids:
            if eid not in all_ids:
                raise EvidenceValidationError(f"第 {idx} 项引用的原始证据不存在: {eid}")
            if eid not in orig_ids:
                raise EvidenceValidationError(f"时序倒错: {eid} 为后续事实，不能作为原判断依据")
        for eid in rev.subsequent_evidence_ids:
            if eid not in all_ids:
                raise EvidenceValidationError(f"第 {idx} 项引用的后续证据不存在: {eid}")
            if eid not in subs_ids:
                raise EvidenceValidationError(f"时序倒错: {eid} 为原始裁决依据，不能作为后续事实验证")
        if rev.verdict in (JudgmentVerdict.FULFILLED, JudgmentVerdict.FALSIFIED) and (
            not rev.original_evidence_ids or not rev.subsequent_evidence_ids
        ):
            raise EvidenceValidationError(
                f"判定为 {rev.verdict.value} 时必须同时引用原始与后续证据"
            )

    cited_sets = [
        analysis.process_evaluation.evidence_ids,
        *(c.evidence_ids for c in analysis.causal_hypotheses),
        *(lesson.evidence_ids for lesson in analysis.reusable_lessons),
    ]
    for group in cited_sets:
        for eid in group:
            if eid not in all_ids:
                raise EvidenceValidationError(f"引用的证据编号不存在: {eid}")


def build_fact_reflection_summary(
    *,
    stock_code: str,
    industry: str,
    strategy: str,
    rating: str,
    observation_days: int,
    advice_result: AdviceEvaluationResult,
    actual_result: ActualExecutionResult,
) -> tuple[str, list[str]]:
    """根据程序结算结果生成客观事实型记忆摘要（FACT_ONLY）。"""
    ret_str = (
        f"{advice_result.simulated_return_pct:.2f}%"
        if advice_result.simulated_return_pct is not None
        else "未知"
    )
    dd_str = (
        f"{advice_result.max_drawdown_pct:.2f}%"
        if advice_result.max_drawdown_pct is not None
        else "未知"
    )
    attr_str = (
        f"{actual_result.attributed_pnl:.2f} 元"
        if actual_result.attributed_pnl is not None
        else "不可测"
    )
    lines = [
        f"标的: {stock_code} | 行业: {industry} | 策略: {strategy} | 初始评级: {rating} | 观察 {observation_days} 个交易日。",
        f"建议侧结算: {advice_result.outcome.value}，模拟收益率 {ret_str}，最大回撤 {dd_str}。",
        f"实际执行侧: {actual_result.status.value}，成交 {actual_result.executed_quantity} 股，归因盈亏 {attr_str}。",
    ]
    metric_parts = [
        f"标的涨跌 {advice_result.stock_return_pct:.2f}%"
        if advice_result.stock_return_pct is not None
        else None,
        f"沪深300 {advice_result.benchmark_return_pct:.2f}%"
        if advice_result.benchmark_return_pct is not None
        else None,
        f"相对超额 {advice_result.excess_return_pct:.2f}%"
        if advice_result.excess_return_pct is not None
        else None,
        f"波动倍数 {advice_result.volatility_multiple:.2f}x ATR"
        if advice_result.volatility_multiple is not None
        else None,
    ]
    if any(metric_parts):
        lines.append("基准对照: " + "，".join(p for p in metric_parts if p) + "。")
    if advice_result.settlement_trigger != SettlementTrigger.MATURITY:
        lines.append(
            f"提前结算触发: {advice_result.settlement_trigger.value}"
            + (f" (截止日 {advice_result.effective_end_date})" if advice_result.effective_end_date else "")
        )
    if advice_result.needs_deep_reflection and advice_result.reflection_gate_reasons:
        lines.append("深度复盘候选: " + "；".join(advice_result.reflection_gate_reasons) + "。")
    summary = "\n".join(lines)
    limitations = [
        "本条为程序结算客观事实摘要，尚未执行大模型深度归因分析",
        "单样本历史观察结果仅作上下文参考，不构成因果规律",
    ]
    return summary, limitations


def generate_structured_reflection(
    *,
    catalog: EvidenceCatalog,
    stock_code: str,
    rating: str,
    observation_days: int,
    model_name: str | None = None,
    model: BaseChatModel | ChatOpenAI | None = None,
) -> tuple[StructuredReflectionAnalysis, str, str]:
    """调用大模型基于证据目录生成结构化可追溯复盘，并返回总结文本与模型名。"""
    resolved_model_name = model_name or settings.deep_model or settings.quick_model
    llm = model or get_chat_model(model_name=resolved_model_name, temperature=0.2)
    advice_outcome = catalog.advice_outcome or "UNKNOWN"
    ret_str = (
        f"{catalog.simulated_return_pct:.2f}%"
        if catalog.simulated_return_pct is not None
        else "无收益率数据"
    )

    orig_ids = [it.id for it in catalog.get_by_category("ORIGINAL")]
    subs_ids = [it.id for it in catalog.get_by_category("SUBSEQUENT")]
    id_contract = (
        f"可用原始证据编号: {', '.join(orig_ids) or '无'}\n"
        f"可用后续证据编号: {', '.join(subs_ids) or '无'}\n"
        "judgment_reviews 须至少包含 1 条，且判定为 FULFILLED 或 FALSIFIED 时"
        "须同时填写 original_evidence_ids 与 subsequent_evidence_ids。\n\n"
    )
    user_prompt = (
        f"标的: {stock_code}，初始评级: {rating}，观察交易日: {observation_days} 天。\n"
        f"建议侧结算判定: {advice_outcome}，模拟收益率: {ret_str}。\n\n"
        f"{id_contract}"
        f"{catalog.format_for_prompt()}"
    )

    current_prompt = user_prompt
    analysis: StructuredReflectionAnalysis | None = None
    last_val_err: EvidenceValidationError | None = None
    for attempt in range(2):
        try:
            analysis = generate_structured_output(
                system_prompt=REFLECTION_SYSTEM_PROMPT,
                user_prompt=current_prompt,
                response_model=StructuredReflectionAnalysis,
                model_name=resolved_model_name,
                model=llm,
            )
        except Exception as exc:
            raise ReflectionGenerationError(f"模型复盘生成失败: {exc}") from exc

        try:
            validate_reflection_analysis(analysis, catalog)
            last_val_err = None
            break
        except EvidenceValidationError as exc:
            last_val_err = exc
            if attempt == 0:
                current_prompt = (
                    f"{user_prompt}\n\n"
                    f"【上一次输出未通过证据边界校验】: {exc}\n"
                    f"请严格从可用原始证据编号（{', '.join(orig_ids) or '无'}）与"
                    f"可用后续证据编号（{', '.join(subs_ids) or '无'}）中引用编号并补齐必填项后重新输出。"
                )

    if last_val_err is not None or analysis is None:
        raise ReflectionGenerationError(f"复盘结果未通过证据边界校验: {last_val_err}")

    if catalog.advice_outcome:
        analysis.outcome_evaluation.outcome_type = catalog.advice_outcome

    lines = [
        f"【模型深度复盘】标的: {stock_code} | 初始评级: {rating} | 观察 {observation_days} 天。",
        f"结果判定: {advice_outcome} (模拟收益 {ret_str}) - {analysis.outcome_evaluation.narrative}",
        f"过程质量: {analysis.process_evaluation.process_quality.value} - {analysis.process_evaluation.narrative}",
    ]
    for rev in analysis.judgment_reviews:
        lines.append(f"- [{rev.verdict.value}] {rev.statement} -> {rev.reasoning}")
    for lesson in analysis.reusable_lessons:
        lines.append(f"- 经验: {lesson.lesson}")

    return analysis, "\n".join(lines), resolved_model_name
