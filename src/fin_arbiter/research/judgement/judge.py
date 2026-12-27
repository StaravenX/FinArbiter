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
你的职责是全面审视四大分析师客观研报底稿、多空博弈备忘录以及账户持仓上下文，在潜在上行空间、踏空机会成本与可控下行风险之间做出独立权衡，输出可执行的结构化投资决议（FinalArbitrationDecision）。

【评估与决策原则】
1. 风险与机会权衡：
   - 同步衡量标的潜在上行空间、等待确认的踏空机会成本以及下行回撤风险；
   - 区分可由限价建仓区间、仓位与止损边界管理的波动/位置分歧，与底层基本面或趋势逻辑破坏。
2. 动作边界定义：
   - 空仓状态适用（对照多空备忘录的 thesis_status 与 timing_pressure 两个独立维度）：
     - BUY / STRONG_BUY：thesis_status 为 INTACT（标的基本面或中期趋势具备看多依据、风险可由限价区间、仓位与止损边界管理）。timing_pressure 为 LOW 时可在现价区间直接建仓；timing_pressure 为 MODERATE 或 HIGH 时，仍可给出 BUY 并以低于现价的限价建仓区间（entry_price_low–entry_price_high）与仓位尺度管理位置波动，同时结合市场趋势状态权衡踏空机会成本与回撤风险；
     - WATCH：thesis_status 为 QUESTIONED（标的看多方向或核心基本面/趋势逻辑存在待证伪疑点，尚无法给出可执行的建仓价位）；
     - HIGH_RISK_AVOID：thesis_status 为 BROKEN（存在重大底层风险或逻辑破坏）。
   - 持仓状态适用：HOLD（原有看多逻辑与趋势结构延续，维持持仓并更新止损与目标价）、REDUCE（风险上升、逻辑弱化或仓位需主动收缩）、BUY / STRONG_BUY（满足加仓条件）、HIGH_RISK_AVOID（底层逻辑破坏或触发清仓风控）。
   - 若上下文提供生效的全局 Playbook 准则或历史复盘案例，结合当期客观事实核验是否命中已验证的入场、观望或减仓条件，并独立做出最终评级裁决（如命中高风险历史模式可将空仓 BUY 调整为 WATCH，或在适用准则成立时调整持仓动作）。若依据某条 Playbook 准则做出或调整裁决，须在 executive_summary 中注明对应规则编号（如 PB-003）。
3. 定价与风控契约：
   - 依据输入事实与持仓上下文推进，不编造缺失指标；数据源未披露的常规字段仅作信息边界标注，不作为负面风险扣分项；用简明平实的中文陈述理由；
   - 建仓区间由标的当前位置与风险收益比独立决定（现价偏高而方向成立时，可将 entry_price_low 与 entry_price_high 设在下方支撑回踩区）；目标价结合持仓周期、基本面空间与趋势延续性客观设定（现价处统计窗口新高且上方无历史阻力参考时，不以单倍 ATR 限制目标价）；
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
        market_regime: dict[str, Any] | str | None = None,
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
            market_regime=market_regime,
        )

        memo_str = self._format_memo(debate_memo)
        tech_fact = bundle.technical_fact if bundle is not None else None
        risk_anchor_lines = []
        if current_price is not None:
            risk_anchor_lines.append(f"当前基准价格: {current_price} 元")
        if tech_fact is not None:
            if tech_fact.ma60 is not None:
                risk_anchor_lines.append(f"中期均线 MA60: {tech_fact.ma60} 元")
            range_parts: list[str] = []
            if tech_fact.recent_20d_low is not None and tech_fact.recent_20d_high is not None:
                range_parts.append(f"近20日区间 [{tech_fact.recent_20d_low}, {tech_fact.recent_20d_high}] 元")
            if tech_fact.period_high is not None and tech_fact.drawdown_from_high_pct is not None:
                range_parts.append(
                    f"统计窗口高点 {tech_fact.period_high} 元（距高点 {tech_fact.drawdown_from_high_pct:+.2f}%）"
                )
            if range_parts:
                risk_anchor_lines.append("价格区间参考: " + "，".join(range_parts))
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
                    "1. 结合持仓上下文与双向机会/风险代价独立判定评级和持仓周期；\n"
                    "2. 结合当前价格位置、支撑阻力、ATR 波动率与持仓周期制定合理的建仓/减仓区间、止损缓冲与目标价；\n"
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
                f"- 底层逻辑状态(thesis_status): {memo.thesis_status}\n"
                f"- 位置与节奏压力(timing_pressure): {memo.timing_pressure}\n"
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
