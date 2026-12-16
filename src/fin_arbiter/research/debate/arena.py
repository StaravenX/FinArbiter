"""多空分析模块。

实现多方研究员与空方研究员的两轮多空分析，
基于四大分析师客观研报事实暴露风险盲区与预期差，产出结构化多空博弈备忘录。
"""

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from fin_arbiter.core.config import settings
from fin_arbiter.core.context_assembler import ContextSlot, assemble_context
from fin_arbiter.core.execution import emit_tool_progress
from fin_arbiter.core.llm import (
    chat_completion,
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
from fin_arbiter.research.debate.schema import (
    DebateMemo,
    DebateRound,
    FullDebateRecord,
)

BULL_RESEARCHER_SYSTEM = """你是一名资深买方多头策略首席研究员。
你的核心职责是基于给定的客观研报事实底稿，深度挖掘标的向上重估的投资动能与确定性逻辑。

【工作准则】
1. 论据基于分析师提供的技术、财务、资金和资讯事实。
2. 重视催化剂的确定性与向上弹性空间，阐明为什么市场当前可能低估了该标的。
3. 聚焦支持因素和证伪条件；交易评级、价格与仓位由综合评估环节给出。
4. 保持逻辑严密、专业客观，条理清晰。
"""

BEAR_RESEARCHER_SYSTEM = """你是一名风险研究员。
你的核心职责是检查多方假设，识别底稿支持的下行风险。

【工作准则】
1. 财务、估值和技术测算以事实底稿中的当期数据为准。
2. 严厉审查基本面风险（如应收账款与存货异动、现金流承压、估值透支）、技术面高位出货或主跌浪特征（放量滞涨、顶背离、破位下行）、资金流向分歧与政策监管风险。
3. 证据要求：第一轮列出主要风险，第二轮依据第一轮和事实底稿分析多方回应。
4. 聚焦风险、对方论据和压力情景；交易评级、价格与仓位由综合评估环节给出。
5. 依据事实客观评估风险。
"""

DEBATE_SYNTHESIS_SYSTEM = """你是一名客观中立的投资研究汇总人员。
你的职责是全面审视多头研究员与空头研究员的两轮交锋实录与客观研报底稿，
提炼总结出公正、客观、结构化的《多空博弈备忘录》（DebateMemo）。

【证据核验要求】
1. 证据核验与底稿溯源：多空双方的所有核心论据必须严格基于客观研报底稿（基本面、技术面、资金情绪、政策消息）。
2. 证据核验：依据第一轮观点和事实底稿评价多方回应。
3. 数据基准校对：所有承压测算必须以底稿当期数据为基准，脱离底稿篡改基础财务数据的测算视为无效论据。

【胜负倾向判定准绳（dominant_side）】
综合双方证据和多项指标判定倾向。
dominant_side 必须综合基本面（盈利质量/估值赔率）、技术面（趋势形态/量价承接）、资金情绪面（主力动向/筹码分歧）与政策消息面（宏观产业/外部环境）四大维度的客观事实，以“主导标的当前定价的核心矛盾归属”为最终判定标准：

- BULL_DOMINANT（多方占优）：
  多方论述的做多驱动力（如基本面高确定性增长/深厚护城河、极佳估值安全边际、强劲政策催化或量价资金共振）构成了标的当前定价的主要驱动力；且面对空方指出的风险，多方能够以底稿确凿事实有力化解，空方提及的风险多属于已被市场充分计价的次要隐患或已被事实推翻的过度悲观假设。

- BEAR_DOMINANT（空方占优）：
  适用于标的发生实质性底层逻辑动摇的情形——如盈利质量/现金流/治理出现实质恶化、估值已脱离业绩支撑形成泡沫，或技术面关键支撑有效破位、主力持续派发导致做多假设被推翻；多方的防守未能给出有效底稿依据化解上述主要风险，当前做多盈亏比明显恶化。

- BALANCED（力量平衡）：
  多空双方各自抓住了标的在不同维度上的实质性核心事实、力量旗鼓相当，或主要分歧属于战术买点与节奏分歧而非底层逻辑破产。
"""


def format_facts_summary(
    technical: TechnicalInterpretation | dict[str, Any] | str,
    fundamental: FundamentalInterpretation | dict[str, Any] | str,
    sentiment: SentimentInterpretation | dict[str, Any] | str,
    news: NewsInterpretation | dict[str, Any] | str,
    holding_context: StockHoldingContext | None = None,
) -> str:
    """整合四大分析师客观研报底稿与持仓上下文。"""

    def _to_text(obj: Any, name: str) -> str:
        if isinstance(obj, BaseModel):
            data = obj.model_dump()
            lines = [f"=== {name}客观研报 ==="]
            for k, v in data.items():
                if isinstance(v, list):
                    lines.append(f"- {k}: {', '.join(str(item) for item in v)}")
                else:
                    lines.append(f"- {k}: {v}")
            return "\n".join(lines)
        if isinstance(obj, dict):
            lines = [f"=== {name}客观研报 ==="]
            for k, v in obj.items():
                if isinstance(v, list):
                    lines.append(f"- {k}: {', '.join(str(item) for item in v)}")
                else:
                    lines.append(f"- {k}: {v}")
            return "\n".join(lines)
        return f"=== {name}客观研报 ===\n{obj}"

    tech_text = _to_text(technical, "技术面量化")
    fund_text = _to_text(fundamental, "基本面与财报")
    sent_text = _to_text(sentiment, "资金与情绪")
    news_text = _to_text(news, "消息与宏观政策")

    holding_text = ""
    if holding_context:
        pnl_str = (
            f"{holding_context.unrealized_pnl_pct:.2f}%"
            if holding_context.unrealized_pnl_pct is not None
            else "未知"
        )
        lines = [
            "=== 账户持仓上下文 ===",
            f"- 标的代码: {holding_context.stock_code}",
            f"- 标的简称: {holding_context.stock_name or '未知'}",
            f"- 是否为现有持仓: {'是' if holding_context.is_holding else '否 (空仓候选)'}",
            f"- 持仓成本均价: {holding_context.cost_price} 元",
            f"- 当前持仓股数: {holding_context.holding_shares} 股",
            f"- 浮动盈亏比例: {pnl_str}",
        ]
        if holding_context.current_position_pct is not None:
            lines.append(f"- 当前仓位占比: {holding_context.current_position_pct:.2f}%")
        if holding_context.sellable_shares is not None:
            lines.append(f"- 保守可卖股数: {holding_context.sellable_shares} 股")
        holding_text = "\n".join(lines) + "\n"

    return f"{holding_text}\n{tech_text}\n\n{fund_text}\n\n{sent_text}\n\n{news_text}".strip()


def build_p2_evidence_slots(
    supplementary_facts: str | None = None,
    memory_evidence: str | None = None,
) -> list[ContextSlot]:
    """构建辩论与终审共用的 P2 辅助证据槽位列表。"""
    slots: list[ContextSlot] = []
    if supplementary_facts and supplementary_facts.strip():
        slots.append(
            ContextSlot(
                name="supplementary_facts",
                priority="P2",
                content=f"=== 跨工具与联网补充客观事实 ===\n{supplementary_facts.strip()}",
                truncatable=True,
            )
        )
    if memory_evidence and memory_evidence.strip():
        slots.append(
            ContextSlot(
                name="rag_memories",
                priority="P2",
                content=(
                    "=== 历史复盘案例参考（不可覆盖当期硬数据与程序风控）===\n"
                    f"{memory_evidence.strip()}"
                ),
                truncatable=True,
            )
        )
    return slots


def _assemble_debate_prompts(
    *,
    base_system: str,
    stock_code: str,
    facts_summary: str,
    task_instruction: str,
    debate_history: str | None = None,
    supplementary_facts: str | None = None,
    memory_evidence: str | None = None,
    playbook_text: str | None = None,
    budget: ContextBudget | None = None,
    reserved_tokens: int = 0,
    history_truncatable: bool = True,
) -> tuple[str, str]:
    """按 P0→P2→P1→指令 的物理顺序与 P0→P1→P2 预算顺序组装辩论阶段 Prompt。"""
    slots: list[ContextSlot] = [
        ContextSlot(
            name="core_facts",
            priority="P0",
            content=f"【标的代码】: {stock_code}\n\n【客观事实底稿】:\n{facts_summary}",
        ),
        *build_p2_evidence_slots(supplementary_facts, memory_evidence),
    ]
    if debate_history and debate_history.strip():
        slots.append(
            ContextSlot(
                name="debate_history",
                priority="P1",
                content=debate_history.strip(),
                truncatable=history_truncatable,
            )
        )
    slots.append(
        ContextSlot(
            name="task_instruction",
            priority="P0",
            content=task_instruction,
        )
    )
    assembled = assemble_context(
        system_prompt=base_system,
        slots=slots,
        budget=budget,
        playbook_text=playbook_text,
        reserved_tokens=reserved_tokens,
    )
    return assembled.system_prompt, assembled.user_prompt


class BullResearcher:
    """多头研究员。负责发掘做多动力、向上弹性并进行回应。"""

    def __init__(
        self,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
        budget: ContextBudget | None = None,
    ) -> None:
        self.model = model or get_chat_model(
            model_name=model_name or settings.quick_model,
            temperature=0.3,
            max_tokens=4096,
        )
        self.budget = budget

    def present_argument(
        self,
        stock_code: str,
        facts_summary: str,
        *,
        supplementary_facts: str | None = None,
        memory_evidence: str | None = None,
        playbook_text: str | None = None,
    ) -> str:
        """第一轮立论：系统阐述做多核心逻辑与重估催化剂。"""
        task_instruction = (
            "【第一轮多头发言要求】:\n"
            "请基于事实底稿，全面阐述本标的的做多逻辑。按以下维度结构化陈述:\n"
            "1. 核心增长逻辑与行业景气度重估\n"
            "2. 技术突破形态与量能健康度\n"
            "3. 主力资金与市场情绪认可度\n"
            "4. 近期确定性催化剂与预期向上弹性\n"
            "【讨论范围】聚焦支持因素，交易决策由综合评估环节给出。\n"
            "（字数控制在 400~600 字，重点突出，切中要害）"
        )
        system_prompt, user_prompt = _assemble_debate_prompts(
            base_system=BULL_RESEARCHER_SYSTEM,
            stock_code=stock_code,
            facts_summary=facts_summary,
            task_instruction=task_instruction,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
            budget=self.budget,
        )
        return chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=self.model,
            temperature=0.3,
        )

    def rebut_and_defend(
        self,
        stock_code: str,
        facts_summary: str,
        round1_bull: str,
        round1_bear: str,
        *,
        supplementary_facts: str | None = None,
        memory_evidence: str | None = None,
        playbook_text: str | None = None,
    ) -> str:
        """第二轮答辩：针对空方的质询进行防守，并给出核心逻辑证伪边界。"""
        debate_history = (
            f"【第一轮你的做多陈述】:\n{round1_bull}\n\n"
            f"【空头第一轮观点】:\n{round1_bear}"
        )
        task_instruction = (
            "【第二轮多头回应要求】:\n"
            "逐项回应空方指出的下行风险：\n"
            "1. 说明空方列举的哪些风险已经被市场充分预期（Priced In），为何不足以颠覆整体向好趋势\n"
            "2. 针对技术与资金面瑕疵进行合理解释（如洗盘震荡与换手承接力）\n"
            "3. 诚实给出本做多逻辑的核心证伪边界（即在何种具体情况发生时必须承认逻辑被破坏）\n"
            "【讨论范围】围绕事实和证伪条件展开，交易决策由综合评估环节给出。\n"
            "（字数控制在 350~500 字，条理清晰）"
        )
        system_prompt, user_prompt = _assemble_debate_prompts(
            base_system=BULL_RESEARCHER_SYSTEM,
            stock_code=stock_code,
            facts_summary=facts_summary,
            debate_history=debate_history,
            task_instruction=task_instruction,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
            budget=self.budget,
        )
        return chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=self.model,
            temperature=0.3,
        )


class BearResearcher:
    """空头研究员。负责质询多方假设、分析风险并进行压力测试。"""

    def __init__(
        self,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
        budget: ContextBudget | None = None,
    ) -> None:
        self.model = model or get_chat_model(
            model_name=model_name or settings.quick_model,
            temperature=0.3,
            max_tokens=4096,
        )
        self.budget = budget

    def cross_examine(
        self,
        stock_code: str,
        facts_summary: str,
        round1_bull: str,
        *,
        supplementary_facts: str | None = None,
        memory_evidence: str | None = None,
        playbook_text: str | None = None,
    ) -> str:
        """第一轮分析：检查多方观点，说明主要风险。"""
        debate_history = f"【多方第一轮观点】:\n{round1_bull}"
        task_instruction = (
            "【第一轮空头质询与反驳要求】:\n"
            "请针对多头的陈述分析可能的风险和不同观点：\n"
            "1. 拆解多方论据中经不起推敲的乐观假设（如估值泡沫、成长性不可持续）\n"
            "2. 指出技术面与资金面的高位派发、顶背离或破位等滞涨隐患\n"
            "3. 揭示公告、政策或基本面暗藏的排雷点与下行下坠风险\n"
            "4. 指出当前盈亏比不对称的风险\n"
            "【分析要求】\n"
            "- 一辩全面列出观点原则：第一轮列出底稿支持的主要风险，第二轮针对已有观点回应。\n"
            "- 论据使用事实底稿提供的数据与事件。\n"
            "- 聚焦风险分析，交易决策由综合评估环节给出。\n"
            "（字数控制在 400~600 字，表达清晰，突出重点）"
        )
        system_prompt, user_prompt = _assemble_debate_prompts(
            base_system=BEAR_RESEARCHER_SYSTEM,
            stock_code=stock_code,
            facts_summary=facts_summary,
            debate_history=debate_history,
            task_instruction=task_instruction,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
            budget=self.budget,
        )
        return chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=self.model,
            temperature=0.3,
        )

    def final_pushback(
        self,
        stock_code: str,
        facts_summary: str,
        round1_bull: str,
        round1_bear: str,
        round2_bull: str,
        *,
        supplementary_facts: str | None = None,
        memory_evidence: str | None = None,
        playbook_text: str | None = None,
    ) -> str:
        """第二轮终局质询：针对多头的防守进行最终施压与下行空间定性。"""
        debate_history = (
            f"【多方第一轮观点】:\n{round1_bull}\n\n"
            f"【空头一辩已列出观点要点（辩论范围界限）】:\n{round1_bear}\n\n"
            f"【多头第二轮最新回应】:\n{round2_bull}"
        )
        task_instruction = (
            "【第二轮空头终局质询任务】:\n"
            "请针对多头的第二轮最新防守分析多方回应并评估下行情景：\n"
            "1. 检查论证：直击多头第二轮答辩中自相矛盾之处（如避重就轻美化缩量阴跌、把预期未落空美化为免费期权）\n"
            "2. 压力情景测算：以事实底稿中的当期财务、估值和价格数据为基准。\n"
            "3. 证据范围：依据第一轮观点和事实底稿分析多方回应\n"
            "4. 最终定性：从风险收益比视角区分核心风险属于“底层逻辑受损（基本面恶化/趋势破位）”还是“短期节奏与买点偏贵（回踩后可改善）”，客观界定下行敞口\n"
            "【表达要求】直接阐述压力测算与风险依据，控制在 350—450 字；交易决策由综合评估环节给出。"
        )
        system_prompt, user_prompt = _assemble_debate_prompts(
            base_system=BEAR_RESEARCHER_SYSTEM,
            stock_code=stock_code,
            facts_summary=facts_summary,
            debate_history=debate_history,
            task_instruction=task_instruction,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
            budget=self.budget,
        )
        return chat_completion(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=self.model,
            temperature=0.3,
        )


class DebateArena:
    """多空分析。汇总双方的两轮观点。"""

    def __init__(
        self,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
        budget: ContextBudget | None = None,
    ) -> None:
        self.model = model or get_chat_model(
            model_name=model_name or settings.deep_model,
            temperature=0.2,
            max_tokens=4096,
        )
        self.budget = budget
        self.bull_researcher = BullResearcher(model=self.model, budget=budget)
        self.bear_researcher = BearResearcher(model=self.model, budget=budget)

    def conduct_debate(
        self,
        stock_code: str,
        technical_report: TechnicalInterpretation | dict[str, Any] | str | None = None,
        fundamental_report: FundamentalInterpretation | dict[str, Any] | str | None = None,
        sentiment_report: SentimentInterpretation | dict[str, Any] | str | None = None,
        news_report: NewsInterpretation | dict[str, Any] | str | None = None,
        bundle: AnalystReportsBundle | None = None,
        holding_context: StockHoldingContext | None = None,
        supplementary_facts: str | None = None,
        memory_evidence: str | None = None,
        playbook_text: str | None = None,
    ) -> FullDebateRecord:
        """执行两轮标准多空分析流水线，并生成结构化备忘录。"""
        if bundle is not None:
            technical_report = technical_report or bundle.technical_report
            fundamental_report = fundamental_report or bundle.fundamental_report
            sentiment_report = sentiment_report or bundle.sentiment_report
            news_report = news_report or bundle.news_report

        if any(r is None for r in (technical_report, fundamental_report, sentiment_report, news_report)):
            raise ValueError("必须完整提供四大分析师研报或传入 AnalystReportsBundle")

        core_facts = format_facts_summary(
            technical=technical_report,  # type: ignore[arg-type]
            fundamental=fundamental_report,  # type: ignore[arg-type]
            sentiment=sentiment_report,  # type: ignore[arg-type]
            news=news_report,  # type: ignore[arg-type]
            holding_context=holding_context,
        )

        # 第一轮分析：多头立论与空头质询
        round1_bull = self.bull_researcher.present_argument(
            stock_code=stock_code,
            facts_summary=core_facts,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
        )
        round1_bear = self.bear_researcher.cross_examine(
            stock_code=stock_code,
            facts_summary=core_facts,
            round1_bull=round1_bull,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
        )
        round1 = DebateRound(
            round_num=1,
            bull_statement=round1_bull,
            bear_statement=round1_bear,
        )
        emit_tool_progress(
            sub_stage="debate_round",
            stage="多空分析",
            message="第 1 轮多空立论与质询完成",
            data={"stock_code": stock_code, "round": 1},
        )

        # 第二轮分析：多头答辩与空头施压
        round2_bull = self.bull_researcher.rebut_and_defend(
            stock_code=stock_code,
            facts_summary=core_facts,
            round1_bull=round1_bull,
            round1_bear=round1_bear,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
        )
        round2_bear = self.bear_researcher.final_pushback(
            stock_code=stock_code,
            facts_summary=core_facts,
            round1_bull=round1_bull,
            round1_bear=round1_bear,
            round2_bull=round2_bull,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
        )
        round2 = DebateRound(
            round_num=2,
            bull_statement=round2_bull,
            bear_statement=round2_bear,
        )
        emit_tool_progress(
            sub_stage="debate_round",
            stage="多空分析",
            message="第 2 轮多空答辩完成，正在提炼多空备忘录...",
            data={"stock_code": stock_code, "round": 2},
        )

        # 提炼结构化多空博弈备忘录
        memo = self.synthesize_memo(
            stock_code=stock_code,
            facts_summary=core_facts,
            rounds=[round1, round2],
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
        )

        return FullDebateRecord(
            stock_code=stock_code,
            rounds=[round1, round2],
            memo=memo,
        )

    def synthesize_memo(
        self,
        stock_code: str,
        facts_summary: str,
        rounds: list[DebateRound],
        *,
        supplementary_facts: str | None = None,
        memory_evidence: str | None = None,
        playbook_text: str | None = None,
    ) -> DebateMemo:
        """将两轮辩论实录综合提炼为结构化 DebateMemo。"""
        rounds_transcript_lines = []
        for r in rounds:
            rounds_transcript_lines.append(
                f"=== 第 {r.round_num} 轮分析 ===\n"
                f"【多头方】:\n{r.bull_statement}\n\n"
                f"【空头方】:\n{r.bear_statement}\n"
            )
        transcript = "【两轮多空分析记录】:\n" + "\n".join(rounds_transcript_lines)
        task_instruction = (
            "请根据客观事实底稿与上述两轮分析记录，客观提炼总结出结构化的《多空博弈备忘录》（DebateMemo）。\n"
            "必须输出纯 JSON 对象，字段要求如下:\n"
            f"1. stock_code: 字符串，固定取值为 '{stock_code}'\n"
            "2. bullish_arguments: 字符串列表，多方核心做多论据 (最多2条短句，每条50字以内)\n"
            "3. bearish_arguments: 字符串列表，空方核心风险论据 (最多2条短句，每条50字以内)\n"
            "4. consensus_strengths: 字符串列表，双方公认的核心优势 (最多2条短句)\n"
            "5. consensus_risk_factors: 字符串列表，双方公认的核心风险 (最多2条短句)\n"
            "6. key_disagreements: 字符串列表，多空博弈核心焦点 (最多2条短句)\n"
            "7. dominant_side: 字符串，从 'BULL_DOMINANT'、'BEAR_DOMINANT'、'BALANCED' 中三选一\n"
            "8. invalidation_triggers: 字符串列表，多头核心逻辑证伪条件 (最多2条短句)\n"
            "9. debate_verdict: 字符串，多空观点总结 (60字以内短评)\n"
            "【输出要求】每项列表最多2条，输出完整合法的 JSON。"
        )
        system_prompt, user_prompt = _assemble_debate_prompts(
            base_system=DEBATE_SYNTHESIS_SYSTEM,
            stock_code=stock_code,
            facts_summary=facts_summary,
            debate_history=transcript,
            task_instruction=task_instruction,
            supplementary_facts=supplementary_facts,
            memory_evidence=memory_evidence,
            playbook_text=playbook_text,
            budget=self.budget,
            reserved_tokens=4096,
        )

        return generate_structured_output(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=DebateMemo,
            model=self.model,
            temperature=0.2,
            max_tokens=8192,
        )
