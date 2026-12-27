"""多空分析模块。

实现多方研究员与空方研究员的两轮多空分析，
基于四大分析师客观研报事实暴露风险盲区与预期差，产出结构化多空博弈备忘录。
"""

import contextvars
from concurrent.futures import ThreadPoolExecutor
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

BULL_RESEARCHER_SYSTEM = """你是一名资深买方多头策略研究员。
你的核心职责是基于给定的客观研报事实底稿，系统阐述标的的看多逻辑与向上驱动因素。

【工作准则】
1. 论据严格基于分析师提供的技术、财务、资金和资讯事实。
2. 聚焦底稿支撑的核心看多驱动（盈利质量、业绩成长、估值水平、行业景气、趋势量价或资金催化等），客观评估上行空间来源。
3. 明确陈述支持因素与核心逻辑证伪条件；交易评级、价格与仓位由综合评估环节给出。
4. 若上下文提供全局交易准则（Playbook）或历史复盘案例，结合当期事实引用适用的准则编号（如 PB-xxx）与同类历史结果支撑看多或反驳论点。
5. 保持逻辑严密、专业客观，条理清晰。
"""

BEAR_RESEARCHER_SYSTEM = """你是一名风险研究员。
你的核心职责是基于给定的客观研报事实底稿，识别标的的下行风险与压力情景，并在第二轮核验多方一辩假设。

【工作准则】
1. 财务、估值和技术测算以事实底稿中的当期数据为准。
2. 基于底稿客观审查标的在基本面质量、估值与业绩匹配度、技术结构与量价、资金流向及政策事件维度的潜在风险。
3. 证据要求：第一轮基于底稿独立列出主要风险，第二轮依据第一轮观点与事实底稿回应多方陈述。
4. 聚焦风险证据、压力情景与看空证伪边界；交易评级、价格与仓位由综合评估环节给出。
5. 若上下文提供全局交易准则（Playbook）或历史复盘案例，对照当期事实核查是否命中历史上出现亏损的风险模式并引用对应准则编号（如 PB-xxx）。
6. 依据事实客观评估风险；数据源未披露的常规字段（如缺失指标）仅作信息边界标注，不作为负面风险扣分项。
"""

DEBATE_SYNTHESIS_SYSTEM = """你是一名客观中立的投资研究汇总人员。
你的职责是全面审视多头研究员与空头研究员的两轮交锋实录与客观研报底稿，
提炼总结出公正、客观、结构化的《多空博弈备忘录》（DebateMemo）。

【证据核验要求】
1. 证据核验与底稿溯源：多空双方的所有核心论据必须严格基于客观研报底稿（基本面、技术面、资金情绪、政策消息）。
2. 证据核验：依据第一轮观点和事实底稿评价多方回应。
3. 数据基准校对：所有测算必须以底稿当期数据为基准，脱离底稿篡改基础财务数据的测算视为无效论据。
4. 历史经验校验：若上下文提供全局 Playbook 准则与历史复盘案例，在判定 thesis_status、timing_pressure 与 dominant_side 时一并核验当期事实是否命中已验证的准则条件（并在 debate_verdict 中标明所引用的 PB-xxx 编号）。

【双维解耦定义】
1. 底层逻辑与趋势状态（thesis_status）：
   - INTACT（完好）：盈利/景气/现金流底座或中期均线趋势结构未遭实质破坏。
   - QUESTIONED（存在疑点）：基本面盈利纯度/现金流、核心催化或趋势支撑存在待验证的关键疑点。
   - BROKEN（破坏）：重大负面事件、财务明显恶化或关键中期支撑有效破位。
2. 位置与节奏压力（timing_pressure）：
   - 独立衡量历史估值分位、MA20乖离、RSI超买或短线资金波动等交易位置压力，划分为 LOW / MODERATE / HIGH。

【胜负倾向判定准绳（dominant_side）】
平等审视多空两轮论据的事实支撑度，不因发言先后顺序对末尾一方额外加权。
综合基本面（盈利质量/成长性/估值匹配度）、技术面（趋势形态/量价结构）、资金情绪面（主力动向/筹码结构）与政策消息面（宏观产业/事件催化）四大维度的客观事实，以“主导标的当前定价的核心矛盾归属”为判定标准：

- BULL_DOMINANT（多方占优）：
  多方阐述的核心看多驱动力（无论来自盈利成长、估值水平、景气催化或趋势资金共振）均有底稿确凿事实支撑且 thesis_status 为 INTACT；空方指出的高估值分位、均线乖离或短端资金波动等位置属性归入 timing_pressure，不要求多方否定此类客观位置属性。

- BEAR_DOMINANT（空方占优）：
  空方指出的底层风险（如盈利质量或现金流恶化、估值与业绩明显脱节、趋势关键支撑破位、主力持续派发或重大负面事件）有底稿确凿事实支撑且实质动摇核心看多逻辑（thesis_status 为 QUESTIONED 或 BROKEN），多方未能以底稿事实有效化解。

- BALANCED（力量平衡）：
  多空双方在各自维度均掌握实质性底稿事实，双方核心论点力量相当、尚无一方占据主导。
"""


def format_market_regime_brief(market_regime: dict[str, Any] | str | None) -> str:
    """将多周期市场状态简报格式化为紧凑文本（未传入时返回空串）。"""
    if not market_regime:
        return ""
    if isinstance(market_regime, str):
        return market_regime.strip()
    from fin_arbiter.research.screener.planner import ScreenerPlannerAgent

    return ScreenerPlannerAgent._format_market_breadth_prompt(market_regime).strip()


def format_facts_summary(
    technical: TechnicalInterpretation | dict[str, Any] | str,
    fundamental: FundamentalInterpretation | dict[str, Any] | str,
    sentiment: SentimentInterpretation | dict[str, Any] | str,
    news: NewsInterpretation | dict[str, Any] | str,
    holding_context: StockHoldingContext | None = None,
    market_regime: dict[str, Any] | str | None = None,
) -> str:
    """整合四大分析师客观研报底稿、持仓上下文与可选市场趋势简报。"""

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
        if holding_context.account_holdings_count is not None:
            lines.append(f"- 账户当前持仓只数: {holding_context.account_holdings_count} 只")
        if holding_context.account_total_position_pct is not None:
            lines.append(f"- 账户股票总仓位: {holding_context.account_total_position_pct:.2f}%")
        if holding_context.account_cash_pct is not None:
            lines.append(f"- 账户可用现金占比: {holding_context.account_cash_pct:.2f}%")
        holding_text = "\n".join(lines) + "\n"

    regime_text = format_market_regime_brief(market_regime)
    prefix = "\n\n".join(part for part in (regime_text, holding_text.strip()) if part)
    body = f"{tech_text}\n\n{fund_text}\n\n{sent_text}\n\n{news_text}"
    return f"{prefix}\n\n{body}".strip() if prefix else body.strip()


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
            "请基于事实底稿，系统阐述本标的的看多逻辑。按以下维度结构化陈述（仅展开底稿有事实支撑的维度）:\n"
            "1. 基本面盈利质量、成长性与估值匹配逻辑\n"
            "2. 技术趋势形态与量价结构\n"
            "3. 资金流向与市场情绪特征\n"
            "4. 催化剂与潜在上行驱动来源\n"
            "【讨论范围】聚焦支持因素与证伪条件，交易决策由综合评估环节给出。\n"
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
            "1. 依据底稿事实评估空方所提风险的实质影响程度与市场计价状态；\n"
            "2. 结合底稿数据回应技术形态、量价与资金面分歧；\n"
            "3. 明确列出本看多逻辑的核心证伪边界（在何种具体事实或价位条件下原有看多逻辑失效）。\n"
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
        )
        self.budget = budget

    def cross_examine(
        self,
        stock_code: str,
        facts_summary: str,
        *,
        supplementary_facts: str | None = None,
        memory_evidence: str | None = None,
        playbook_text: str | None = None,
    ) -> str:
        """第一轮独立立论：基于底稿独立识别主要风险。"""
        task_instruction = (
            "【第一轮空头风险立论要求】:\n"
            "请基于事实底稿，独立阐述本标的的主要下行风险。按以下维度结构化陈述（仅展开底稿有事实支撑的维度）:\n"
            "1. 基本面盈利持续性、成长假设与估值匹配度上的薄弱环节\n"
            "2. 技术形态、乖离波动、量价配合与资金流向中的潜在风险特征\n"
            "3. 公告、政策或基本面事实底稿中存在的实质性风险点\n"
            "4. 主要下行情景及关键支撑失效时的下行幅度\n"
            "【分析要求】\n"
            "- 一辩全面列出观点原则：第一轮基于底稿独立列出主要风险，第二轮针对已有观点回应。\n"
            "- 论据使用事实底稿提供的数据与事件。\n"
            "- 聚焦风险分析，交易决策由综合评估环节给出。\n"
            "（字数控制在 400~600 字，表达清晰，突出重点）"
        )
        system_prompt, user_prompt = _assemble_debate_prompts(
            base_system=BEAR_RESEARCHER_SYSTEM,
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

    def final_pushback(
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
        """第二轮交叉回应：针对多方第一轮陈述进行核验与下行定性。"""
        debate_history = (
            f"【第一轮多方陈述】:\n{round1_bull}\n\n"
            f"【第一轮你的风险陈述（辩论范围界限）】:\n{round1_bear}"
        )
        task_instruction = (
            "【第二轮空头交叉回应任务】:\n"
            "请针对多方第一轮陈述开展核验并评估下行情景：\n"
            "1. 核验论证：指出多方一辩中与底稿数据不符或假设偏乐观之处；\n"
            "2. 压力情景测算：以事实底稿中的当期财务、估值和价格数据为基准；\n"
            "3. 证据范围：依据第一轮观点和事实底稿回应多方陈述；\n"
            "4. 风险定性与看空边界：客观界定下行敞口属于基本面/趋势实质受损还是短期波动分歧，并诚实说明在何种具体信号出现时本看空担忧将被证伪或出清。\n"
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
            model_name=model_name or settings.quick_model,
            temperature=0.2,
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
        market_regime: dict[str, Any] | str | None = None,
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
            market_regime=market_regime,
        )

        # 第一轮分析：多空并发独立立论
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_bull1 = pool.submit(
                contextvars.copy_context().run,
                self.bull_researcher.present_argument,
                stock_code=stock_code,
                facts_summary=core_facts,
                supplementary_facts=supplementary_facts,
                memory_evidence=memory_evidence,
                playbook_text=playbook_text,
            )
            f_bear1 = pool.submit(
                contextvars.copy_context().run,
                self.bear_researcher.cross_examine,
                stock_code=stock_code,
                facts_summary=core_facts,
                supplementary_facts=supplementary_facts,
                memory_evidence=memory_evidence,
                playbook_text=playbook_text,
            )
            round1_bull = f_bull1.result()
            round1_bear = f_bear1.result()
        round1 = DebateRound(
            round_num=1,
            bull_statement=round1_bull,
            bear_statement=round1_bear,
        )
        emit_tool_progress(
            sub_stage="debate_round",
            stage="多空分析",
            message="第 1 轮多空独立立论完成",
            data={"stock_code": stock_code, "round": 1},
        )

        # 第二轮分析：多空并发交叉回应对方一辩
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_bull2 = pool.submit(
                contextvars.copy_context().run,
                self.bull_researcher.rebut_and_defend,
                stock_code=stock_code,
                facts_summary=core_facts,
                round1_bull=round1_bull,
                round1_bear=round1_bear,
                supplementary_facts=supplementary_facts,
                memory_evidence=memory_evidence,
                playbook_text=playbook_text,
            )
            f_bear2 = pool.submit(
                contextvars.copy_context().run,
                self.bear_researcher.final_pushback,
                stock_code=stock_code,
                facts_summary=core_facts,
                round1_bull=round1_bull,
                round1_bear=round1_bear,
                supplementary_facts=supplementary_facts,
                memory_evidence=memory_evidence,
                playbook_text=playbook_text,
            )
            round2_bull = f_bull2.result()
            round2_bear = f_bear2.result()
        round2 = DebateRound(
            round_num=2,
            bull_statement=round2_bull,
            bear_statement=round2_bear,
        )
        emit_tool_progress(
            sub_stage="debate_round",
            stage="多空分析",
            message="第 2 轮多空交叉回应完成，正在提炼多空备忘录...",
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
            "8. thesis_status: 字符串，从 'INTACT'、'QUESTIONED'、'BROKEN' 中三选一（底层盈利与中期趋势状态）\n"
            "9. timing_pressure: 字符串，从 'LOW'、'MODERATE'、'HIGH' 中三选一（估值分位、乖离与短线节奏压力）\n"
            "10. invalidation_triggers: 字符串列表，多头核心逻辑证伪条件 (最多2条短句)\n"
            "11. debate_verdict: 字符串，多空观点总结 (60字以内短评)\n"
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
        )
