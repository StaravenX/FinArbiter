"""综合评估人员与风控智能体模块。

整合四大分析师客观研报底稿、多空分析辩论备忘录以及账户持仓上下文，
执行风控一票否决与投资评级评估结果，输出量化交易计划与结构化最终投资决议。
"""

from typing import Any

from openai import OpenAI

from fin_arbiter.core.config import settings
from fin_arbiter.core.llm import generate_structured_output, get_llm_client
from fin_arbiter.analysts.schema import (
    AnalystReportsBundle,
    FundamentalInterpretation,
    NewsInterpretation,
    SentimentInterpretation,
    TechnicalInterpretation,
)
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.debate.schema import DebateMemo, FullDebateRecord
from fin_arbiter.judgement.schema import FinalArbitrationDecision
from fin_arbiter.debate.arena import format_facts_summary

JUDGEMENT_JUDGE_SYSTEM = """你是一名资深投资研究投资研究与风险评估人员。
你的职责是全面审视四大分析师客观研报底稿、多空分析辩论备忘录以及账户持仓上下文，
遵循最高标准风控原则与多目标效用函数，做出最终具备可执行力、量化交易计划的投资评估结果（FinalArbitrationDecision）。

【评估与风险控制要求】
1. 风控一票否决权（Veto Gate）：
   - 优先审查标的是否触发毁灭性风险：财务造假/重大非标审计警示、监管立案调查/退市风险、极端流动性枯竭或不可逆政策黑天鹅。
   - 一旦触发一票否决：强制设置 is_vetoed=True，评级必须为 HIGH_RISK_AVOID，recommended_position_pct 强制归零，清空建仓价格区间。
2. 投资评级准则（区分空仓与持仓场景）：
   - 空仓标的（is_holding=False）：
     * 若空方占优（dominant_side=BEAR_DOMINANT）或盈亏比不佳：评级为 WATCH 或 HIGH_RISK_AVOID，仓位为 0%；
     * 若多方占优（dominant_side=BULL_DOMINANT）且赔率结构健康：评级为 BUY（稳健买入）或 STRONG_BUY（强烈买入），给出精确建仓区间与仓位；
     * 若势均力敌（dominant_side=BALANCED）：通常裁定为 WATCH，保持观察。
   - 存量持仓标的（is_holding=True）：
     * 若空方占优、主跌破位或亏损扩大：评级为 REDUCE（减持/止损）；
     * 若多方占优且趋势健康：评级为 HOLD（持股观望），动态上移防守止损线锁定利润。
3. 交易计划与风控价格量化准则：
   - 最新价格（current_price）：必须准确提取自底稿中的现价。
   - 建仓区间（entry_price_low / entry_price_high）：仅在 BUY / STRONG_BUY 时提供，通常在当前支撑位附近或微幅回踩位（low <= high）。
   - 止损防守价（stop_loss_price）：结合关键支撑（key_supports）、破位线（breakdown_level）与 ATR 波动率确定。
   - 目标止盈价（target_profit_price）：结合上方阻力（key_resistances）与估值修复目标测算。
   - 预期盈亏比（risk_reward_ratio）：严格按照 (目标止盈价 - 建仓均价) / (建仓均价 - 止损价) 计算；盈亏比通常需大于 1.5 方支持建仓。
   - 建议仓位（recommended_position_pct）：
     * STRONG_BUY: 20%~30%
     * BUY: 10%~20%
     * WATCH / HIGH_RISK_AVOID: 0.0%
4. 语言风格：权威、审慎、客观严谨，表达清晰，突出结论与依据。
"""


class JudgementJudge:
    """投资研究综合评估人员与风控智能体。"""

    def __init__(
        self,
        client: OpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.client = client or get_llm_client()
        self.model_name = model_name or settings.quick_model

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
    ) -> FinalArbitrationDecision:
        """统筹全部事实研报与多空备忘录，做出投资与风险评估。"""
        if bundle is not None:
            technical_report = technical_report or bundle.technical_report
            fundamental_report = fundamental_report or bundle.fundamental_report
            sentiment_report = sentiment_report or bundle.sentiment_report
            news_report = news_report or bundle.news_report
            if current_price is None:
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
        )

        memo_str = self._format_memo(debate_memo)
        price_hint = f"当前基准价格: {current_price} 元\n" if current_price is not None else ""

        user_prompt = (
            f"【标的代码】: {stock_code}\n"
            f"{price_hint}\n"
            f"【四大分析师客观研报底稿】:\n{facts_summary}\n\n"
            f"【多空分析辩论备忘录】:\n{memo_str}\n\n"
            "【评估结论任务】:\n"
            "请依据上述客观事实与多空博弈备忘录，给出综合评估：\n"
            "1. 审查是否触发风控一票否决；\n"
            "2. 结合持仓上下文判定最终投资评级与建议持仓周期；\n"
            "3. 制定精细的交易价格区间、止损价（结合支撑位与ATR）、目标价与预期盈亏比；\n"
            "4. 裁定建议配置仓位百分比并阐明理由，输出综合评估摘要。"
        )

        decision = generate_structured_output(
            system_prompt=JUDGEMENT_JUDGE_SYSTEM,
            user_prompt=user_prompt,
            response_model=FinalArbitrationDecision,
            model_name=self.model_name,
            client=self.client,
        )

        # 兜底确保 stock_code 与 current_price 一致
        if current_price is not None and decision.current_price <= 0:
            decision.current_price = current_price
        if not decision.stock_code:
            decision.stock_code = stock_code

        return decision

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
                f"- 多空共识点:\n{consensus}\n"
                f"- 核心分歧焦点:\n{disputes}"
                f"{triggers_str}\n"
                f"- 观点总结: {memo.debate_verdict}"
            )
        return str(memo)


def judge_investment_decision(
    stock_code: str,
    bundle: AnalystReportsBundle | None = None,
    debate_record: FullDebateRecord | None = None,
    debate_memo: DebateMemo | None = None,
    holding_context: StockHoldingContext | None = None,
    client: OpenAI | None = None,
    model_name: str | None = None,
    current_price: float | None = None,
) -> FinalArbitrationDecision:
    """投资评估结果便捷函数。"""
    judge = JudgementJudge(client=client, model_name=model_name)
    return judge.judge(
        stock_code=stock_code,
        bundle=bundle,
        debate_record=debate_record,
        debate_memo=debate_memo,
        holding_context=holding_context,
        current_price=current_price,
    )
