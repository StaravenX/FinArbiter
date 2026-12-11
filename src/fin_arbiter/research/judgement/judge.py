"""综合评估人员与风控智能体模块。

整合四大分析师客观研报底稿、多空分析辩论备忘录以及账户持仓上下文，
执行投资与风控综合评级评估，输出量化交易计划与结构化最终投资决议。
"""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from fin_arbiter.core.config import settings
from fin_arbiter.core.context_assembler import ContextSlot, assemble_context
from fin_arbiter.core.llm import (
    generate_structured_output,
    get_chat_model,
)
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.core.token_budget import ContextBudget
from fin_arbiter.research.analysts.schema import (
    AnalystReportsBundle,
    FundamentalInterpretation,
    NewsInterpretation,
    SentimentInterpretation,
    TechnicalInterpretation,
)
from fin_arbiter.research.debate.arena import build_p2_evidence_slots, format_facts_summary
from fin_arbiter.research.debate.schema import DebateMemo, FullDebateRecord
from fin_arbiter.research.judgement.schema import FinalArbitrationDecision

JUDGEMENT_JUDGE_SYSTEM = """你是一名资深投资研究与风险评估人员。
你的职责是全面审视四大分析师客观研报底稿、多空博弈备忘录以及账户持仓上下文，在踏空机会成本与可控下行风险之间做出均衡权衡，输出可执行的结构化投资决议（FinalArbitrationDecision）。

【评估与决策原则】
1. 双向权衡与风险分级：
   - 同时评估买入风险与因等待“完美确认”导致的踏空代价；
   - 区分可管理波动分歧与底层逻辑证伪：对于可通过仓位管理与明确止损控制回撤的可管理分歧，不必退回观望，应自主匹配合理仓位与止损边界；仅当盈亏比不佳或逻辑/趋势存疑时保持观望，存在重大毁灭性风险时予以规避。
2. 动作边界与回踩限价：
   - 区分空仓与存量持仓动作（空仓仅买入/观望/规避，持仓可持有/减仓/增配/避险清仓）；
   - 回踩限价买入原则：基本面与中期趋势健康但现价追高盈亏比偏紧时，可评估低于现价的回踩限价买入方案；
   - 目标价须匹配持仓周期、波动率与估值空间，勿机械受限于 recent_20d_high。
3. 交易计划约束：
   - 依据输入事实与持仓上下文推进，不编造缺失指标，用简明平实的中文陈述理由；
   - 交易价格与仓位须满足风控几何顺序及波动率止损缓冲（买入止损距离须足够覆盖日常噪音），具体字段契约遵循输出 Schema。
"""


class JudgementJudge:
    """投资研究综合评估人员与风控智能体。"""

    def __init__(
        self,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
        budget: ContextBudget | None = None,
    ) -> None:
        self.model = model or get_chat_model(
            model_name=model_name or settings.deep_model,
            temperature=0.1,
            max_tokens=4096,
        )
        self.budget = budget

    def judge(
        self,
        stock_code: str,
        technical_report: TechnicalInterpretation | dict[str, Any] | str | None = None,
        fundamental_report: FundamentalInterpretation | dict[str, Any] | str | None = None,
        sentiment_report: SentimentInterpretation | dict[str, Any] | str | None = None,
        news_report: NewsInterpretation | dict[str, Any] | str | None = None,
        bundle: AnalystReportsBundle | None = None,
        debate_record: FullDebateRecord | None = None,
        debate_memo: DebateMemo | dict[str, Any] | str | None = None,
        holding_context: StockHoldingContext | None = None,
        current_price: float | None = None,
        memory_evidence: str | None = None,
        supplementary_facts: str | None = None,
        playbook_text: str | None = None,
    ) -> FinalArbitrationDecision:
        """统筹全部事实研报与多空备忘录，做出投资与风险评估。"""
        if bundle is not None:
            technical_report = technical_report or bundle.technical_report
            fundamental_report = fundamental_report or bundle.fundamental_report
            sentiment_report = sentiment_report or bundle.sentiment_report
            news_report = news_report or bundle.news_report
            if current_price is None and bundle.technical_fact is not None:
                current_price = bundle.technical_fact.current_price

        if debate_record is not None and debate_memo is None:
            debate_memo = debate_record.memo

        if any(r is None for r in (technical_report, fundamental_report, sentiment_report, news_report)):
            raise ValueError("必须完整提供四大分析师研报或传入 AnalystReportsBundle")
        if debate_memo is None:
            raise ValueError("必须提供辩论备忘录 DebateMemo 或辩论实录 FullDebateRecord")

        holding_ctx = holding_context or StockHoldingContext(stock_code=stock_code, is_holding=False)
        core_facts = format_facts_summary(
            technical=technical_report,  # type: ignore[arg-type]
            fundamental=fundamental_report,  # type: ignore[arg-type]
            sentiment=sentiment_report,  # type: ignore[arg-type]
            news=news_report,  # type: ignore[arg-type]
            holding_context=holding_ctx,
        )

        memo_str = self._format_memo(debate_memo)
        tech_fact = bundle.technical_fact if bundle is not None else None
        risk_anchor_lines = []
        if current_price is not None:
            risk_anchor_lines.append(f"当前基准价格: {current_price} 元")
        if tech_fact is not None:
            if tech_fact.ma60 is not None:
                risk_anchor_lines.append(f"中期均线 MA60: {tech_fact.ma60} 元")
            if tech_fact.period_high is not None and tech_fact.drawdown_from_high_pct is not None:
                risk_anchor_lines.append(
                    f"统计窗口高点: {tech_fact.period_high} 元（现价回撤 {tech_fact.drawdown_from_high_pct:+.2f}%）"
                )
            if tech_fact.atr_14_pct is not None and tech_fact.atr_14_pct > 0:
                ref_price = current_price or tech_fact.current_price
                atr_yuan = (
                    tech_fact.atr_14
                    if tech_fact.atr_14 is not None and tech_fact.atr_14 > 0
                    else round(ref_price * tech_fact.atr_14_pct / 100.0, 2)
                )
                min_stop_dist = round(0.8 * atr_yuan, 2)
                risk_anchor_lines.append(
                    f"ATR(14) 波动幅度: {atr_yuan} 元（{tech_fact.atr_14_pct}%），买入止损距建仓均价须 >= {min_stop_dist} 元（0.8x ATR14）"
                )
        price_hint = ("\n".join(risk_anchor_lines) + "\n") if risk_anchor_lines else ""

        slots: list[ContextSlot] = [
            ContextSlot(
                name="core_facts",
                priority="P0",
                content=(
                    f"【标的代码】: {stock_code}\n"
                    f"{price_hint}\n"
                    f"【四大分析师客观研报底稿】:\n{core_facts}"
                ),
            ),
            *build_p2_evidence_slots(supplementary_facts, memory_evidence),
            ContextSlot(
                name="debate_memo",
                priority="P1",
                content=f"【多空分析辩论备忘录】:\n{memo_str}",
                truncatable=False,
            ),
            ContextSlot(
                name="task_instruction",
                priority="P0",
                content=(
                    "【评估决议任务】:\n"
                    "请依据客观事实研报底稿、多空博弈备忘录，并参考历史复盘经验与全局 Playbook 准则（严禁覆盖程序硬风控），做出最终投资决议：\n"
                    "1. 结合持仓上下文与双向机会/风险代价判定评级和持仓周期（基本面与趋势健康但现价略高时，优先评估回踩限价 BUY 方案）；\n"
                    "2. 结合支撑阻力、ATR 波动率与持仓周期制定完整交易价格与止损缓冲（目标价勿机械受限于近 20 日高点）；\n"
                    "3. 确定目标仓位百分比并简明阐明配置理由，各字段严格遵守 Schema 契约。"
                ),
            ),
        ]
        assembled = assemble_context(
            system_prompt=JUDGEMENT_JUDGE_SYSTEM,
            slots=slots,
            budget=self.budget,
            playbook_text=playbook_text,
        )

        validation_context: dict[str, Any] = {
            "stock_code": stock_code,
            "is_holding": holding_ctx.is_holding,
        }
        if current_price is not None:
            validation_context["current_price"] = current_price
        if tech_fact is not None and tech_fact.atr_14_pct is not None and tech_fact.atr_14_pct > 0:
            validation_context["atr_14_pct"] = tech_fact.atr_14_pct
        if holding_ctx.current_position_pct is not None:
            validation_context["current_position_pct"] = holding_ctx.current_position_pct

        return generate_structured_output(
            system_prompt=assembled.system_prompt,
            user_prompt=assembled.user_prompt,
            response_model=FinalArbitrationDecision,
            model=self.model,
            validation_context=validation_context,
        )

    @staticmethod
    def _format_memo(memo: DebateMemo | dict[str, Any] | str) -> str:
        if isinstance(memo, str):
            return memo
        if isinstance(memo, dict):
            return "\n".join(f"- {k}: {v}" for k, v in memo.items())
        if isinstance(memo, DebateMemo):
            bull_args = "\n".join(f"  * {a}" for a in memo.bullish_arguments)
            bear_args = "\n".join(f"  * {a}" for a in memo.bearish_arguments)
            consensus_s = "\n".join(f"  * [优势] {c}" for c in memo.consensus_strengths)
            consensus_r = "\n".join(f"  * [风险] {c}" for c in memo.consensus_risk_factors)
            consensus = f"{consensus_s}\n{consensus_r}".strip() or "  * 无显著共识"
            disputes = "\n".join(f"  * {d}" for d in memo.key_disagreements) or "  * 无显著分歧"
            triggers = "\n".join(f"  * {t}" for t in memo.invalidation_triggers)
            triggers_str = f"\n- 证伪触发条件:\n{triggers}" if triggers else ""
            return (
                f"- 胜负判定主导方: {memo.dominant_side}\n"
                f"- 多方核心论据:\n{bull_args}\n"
                f"- 空方主要风险:\n{bear_args}\n"
                f"- 支持因素证据: {[e.model_dump() for e in memo.supporting_evidence]}\n"
                f"- 风险证据: {[e.model_dump() for e in memo.risk_evidence]}\n"
                f"- 多空共识点:\n{consensus}\n"
                f"- 核心分歧焦点:\n{disputes}"
                f"{triggers_str}\n"
                f"- 观点总结: {memo.debate_verdict}"
            )
        return str(memo)
