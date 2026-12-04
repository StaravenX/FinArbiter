"""综合评估人员与风控智能体模块。

整合四大分析师客观研报底稿、多空分析辩论备忘录以及账户持仓上下文，
执行投资与风控综合评级评估，输出量化交易计划与结构化最终投资决议。
"""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from fin_arbiter.core.config import settings
from fin_arbiter.core.llm import (
    generate_structured_output,
    get_chat_model,
)
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.research.analysts.schema import (
    AnalystReportsBundle,
    FundamentalInterpretation,
    NewsInterpretation,
    SentimentInterpretation,
    TechnicalInterpretation,
)
from fin_arbiter.research.debate.arena import format_facts_summary
from fin_arbiter.research.debate.schema import DebateMemo, FullDebateRecord
from fin_arbiter.research.judgement.schema import FinalArbitrationDecision

JUDGEMENT_JUDGE_SYSTEM = """你是一名资深投资研究与风险评估人员。
你的职责是全面审视四大分析师客观研报底稿、多空博弈备忘录以及账户持仓上下文，
在机会成本与可控风险之间做出均衡权衡，输出具备执行力与量化计划的最终投资评估决议（FinalArbitrationDecision）。

【评估与决策原则】
1. 决策定位、机会成本与风险分级：
   - 核心决策是对比“在当前价格执行买入”与“等待观望”的双向代价：
     * 机会成本（踏空的代价）：市场极少出现全维度零瑕疵的买点。当核心催化、估值修复或右侧结构已现时，因畏惧波动或等待“完美确认”而习惯性裁定 WATCH，导致错失后续上涨，与买错产生亏损同样属于决策失误。
     * 风险分级（承压的代价）：必须区分“可管理风险”与“应规避风险”。短线分歧、常规估值争议或回踩波动属于可管理风险，可通过轻仓试错（如 5%~15%）、分批建仓与明确止损价把单笔最大回撤锁在可控区间内，不应仅因存在常规分歧就退回 WATCH；仅当盈亏比明显不利、下方缺乏止损承接或底层逻辑已被证伪时，风险才构成否决或减仓理由。
   - 投资不是消除一切亏损可能，而是在胜率、赔率与回撤边界清晰时承担合理风险。
2. 投资评级准则（区分空仓与持仓场景）：
   - 空仓标的（is_holding=False）：可选 STRONG_BUY、BUY、WATCH、HIGH_RISK_AVOID。
     * 核心做多驱动成立、止损边界清晰且预期盈亏比占优时，即使存在次要瑕疵或阶段性分歧，也应果断裁定 BUY（或 STRONG_BUY）并匹配相应仓位；
     * 回踩限价买入原则：当标的基本面与中期趋势健康（多空倾向为 BULL_DOMINANT，或因短线乖离/估值分位节奏分歧形成 BALANCED），核心矛盾仅在于“现价追高盈亏比偏紧、但回踩至关键均线或支撑区后盈亏比优良”时，优先裁定 BUY（可配轻仓试仓或分批 entry_tranches），并同时填写完整的回踩建仓区间（entry_price_low <= entry_price_high < current_price）、stop_loss_price 与 target_profit_price（四项均须为正数且不可为 null），利用限价单等待盘中回踩介入；
     * 仅当底层逻辑存疑、趋势破位，或即便回踩至支撑区盈亏比仍明显不利、等待更优确认的收益显著高于踏空代价时，裁定 WATCH（空仓观望）；
     * 存在重大财务造假、监管立案或极端流动性枯竭等毁灭性风险时，裁定 HIGH_RISK_AVOID。
   - 存量持仓标的（is_holding=True）：可选 HOLD、REDUCE、BUY、STRONG_BUY、HIGH_RISK_AVOID。
     * 逻辑未破坏且走势健康时裁定 HOLD；逻辑破坏或破位下行时裁定 REDUCE 并给出完整减仓区间（exit_price_low <= exit_price_high）；需要无条件市价紧急避险清仓时裁定 HIGH_RISK_AVOID。
3. 交易计划与风控价格量化准则：
   - 现价（current_price）必须准确提取自底稿；
   - 买入评级（BUY / STRONG_BUY）必须满足：stop_loss_price < entry_price_low <= entry_price_high < target_profit_price，且 recommended_position_pct > 0；止损参考价至建仓参考价的距离须不少于 0.8 * ATR14，严禁使用极窄伪紧止损虚增纸面盈亏比，若放宽止损后盈亏比失衡则改判 WATCH；无论是否填写 entry_tranches，均须同时提供 entry_price_low、entry_price_high、stop_loss_price、target_profit_price 四个正数（若为单一回踩限价，entry_price_low 与 entry_price_high 可填相同数值）；建议仓位按确定性与敞口灵活配置，支持小比例试仓（如 5%~15%）或通过 entry_tranches 分批消化波动，不设重仓下限；
   - 目标价与周期匹配原则：target_profit_price 须与 holding_horizon（SHORT_TERM / MEDIUM_TERM / LONG_TERM）、标的 ATR 波动率及基本面估值修复空间相匹配；切勿机械将 recent_20d_high（近 20 日高点）当作绝对上涨天花板——对上升通道或临近前高的标的，recent_20d_high 仅为短期换手阻力位，中长线目标价应参考突破扩展阻力位、ATR 波段空间或基本面合理估值区间测算；
   - 区间与止损执行口径：次日开盘位于 (stop_loss_price, entry_price_high] 内会直接介入（跌穿 stop_loss_price 将拦截买入），高开超过 entry_price_high 则挂限价等待盘中回踩至 entry_price_high；请结合标的前期波动率设定合理的 entry_price_high 与 stop_loss_price；
   - 减仓评级（REDUCE）必须同时给出 exit_price_low 与 exit_price_high（次日开盘达到或高于 exit_price_low 即执行减仓，低于时等待盘中反抽至 exit_price_low 卖出）及减仓后的目标总仓位 recommended_position_pct；
   - 持有评级（HOLD）表示维持现有持仓不变：若持仓上下文已知 current_position_pct，则 recommended_position_pct 填写当前持仓占比，若未知总仓位占比则填 null（严禁填 0.0，0% 会被误解为清仓）；同时务必将持仓防守止损位填入 stop_loss_price、止盈观察位填入 target_profit_price，建仓与减仓区间留空；
   - 观望或规避评级（WATCH / HIGH_RISK_AVOID）：recommended_position_pct 强制为 0.0，建仓区间为空，在 review_conditions 列出重新评估条件。
4. 表达要求：保持简明平实的中文，依据输入数据推演，不编造缺失指标。
"""


class JudgementJudge:
    """投资研究综合评估人员与风控智能体。"""

    def __init__(
        self,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.model = model or get_chat_model(
            model_name=model_name or settings.deep_model,
            temperature=0.1,
            max_tokens=4096,
        )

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
        facts_summary = format_facts_summary(
            technical=technical_report,  # type: ignore[arg-type]
            fundamental=fundamental_report,  # type: ignore[arg-type]
            sentiment=sentiment_report,  # type: ignore[arg-type]
            news=news_report,  # type: ignore[arg-type]
            holding_context=holding_ctx,
            supplementary_facts=supplementary_facts,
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
        memory_hint = (
            f"\n\n{memory_evidence}"
            if memory_evidence and memory_evidence.strip()
            else ""
        )
        user_prompt = (
            f"【标的代码】: {stock_code}\n"
            f"{price_hint}\n"
            f"【四大分析师客观研报底稿】:\n{facts_summary}\n\n"
            f"【多空分析辩论备忘录】:\n{memo_str}"
            f"{memory_hint}\n\n"
            "【评估决议任务】:\n"
            "请依据客观事实研报底稿与多空博弈备忘录，做出最终投资决议：\n"
            "1. 结合持仓上下文，对比当前介入收益、等待观望的踏空机会成本与可量化止损下的风险边界，判定投资评级与建议持仓周期；基本面与趋势健康但现价略偏高时，可优先评估低于现价的回踩限价 BUY 方案；\n"
            "2. 基于底稿关键支撑、阻力与波动率制定量化交易价格：买入评级必须同时填写 entry_price_low、entry_price_high、stop_loss_price、target_profit_price 四个非空正数，满足 止损价 < 建仓下沿 <= 建仓上沿 < 目标价（其中 止损价 用于防御大幅低开接飞刀，建仓上沿 为最高买入限价；即使填写 entry_tranches 或单一限价，也不得省略建仓上下沿），止损距建仓均价不少于 0.8 倍 ATR14，目标价须匹配持仓周期与扩展阻力/估值空间，勿机械受限于近 20 日高点；减仓评级须给出完整的 减仓下沿 <= 减仓上沿；HOLD 须将持仓防守止损位填入 stop_loss_price、止盈观察位填入 target_profit_price；\n"
            "3. 确定目标总仓位百分比并阐明理由：HOLD 已知当前仓位占比时填原占比、未知时填 null（勿填 0）；WATCH 与 HIGH_RISK_AVOID 仓位为 0 且不设建仓区间。"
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
            system_prompt=JUDGEMENT_JUDGE_SYSTEM,
            user_prompt=user_prompt,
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
