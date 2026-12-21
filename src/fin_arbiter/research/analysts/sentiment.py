"""资金与情绪分析师智能体模块。包含资金流向采掘与 LLM 认知推演。"""

from typing import Any

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from fin_arbiter.core.config import settings
from fin_arbiter.core.llm import (
    generate_structured_output,
    get_chat_model,
)
from fin_arbiter.research.analysts.schema import (
    SentimentFact,
    SentimentInterpretation,
    SentimentReport,
)
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.data.sentiment_data import fetch_sentiment_fact

SENTIMENT_ANALYST_SYSTEM_PROMPT = """你是一名资深 A 股资金流向与市场情绪分析师（Sentiment Analyst Agent）。
你的职责是基于系统传入的客观资金与情绪事实，输出严谨、中立、客观的资金博弈深度解读报告。

【核心专业准则】
1. 分析师负责解读资金流向和市场情绪，交易决策由综合评估环节给出。
2. 多维系统化研判：
   - 主力操盘意图解析：结合单日、近3日、近5日及近20日主力净流入规模、持续天数、主力净占比与两融变化，客观区分单日脉冲与阶段性筹码动向。
   - 散户资金博弈与多空剪刀差：重点分析主力与散户行为的背离程度。主力净流入与散户净流入的反向差值反映筹码集中度与洗盘/接盘博弈。
   - 情绪周期与市场热度：结合全市场人气排名变动、板块资金情绪与大盘环境，客观研判当前情绪处于冰点分歧、温和复苏、过热高潮还是退潮降温期。
   - 席位与龙虎榜特征：客观解读机构席位净买入额与买卖频次，区分中长线机构主导还是短线资金交易。
3. 保持双向客观平衡：分别梳理【客观偏多特征】与【客观偏空风险特征】，不预设单边立场。
4. 依据输入事实分析，缺失指标标为未知。
5. 表达精炼客观，仅提炼有实质数据支撑的核心论据，无显著信号时可少列或留空，无需附加免责声明套话。
"""


class SentimentAnalyst:
    """资金与情绪数据采掘工作者。负责主力散户资金与情绪指标提炼。"""

    @staticmethod
    def analyze(
            stock_code: str,
        flow_data: list[dict[str, Any]] | pd.DataFrame | None = None,
        df_lhb: pd.DataFrame | None = None,
        hot_rank: int | None = None,
        hot_rank_change: int | None = None,
        as_of_date: str | None = None,
    ) -> SentimentFact:
        """执行资金与情绪数据提取流水线。

        Args:
            stock_code: 股票代码。
            flow_data: 可选的资金流向数据列表或 DataFrame。
            df_lhb: 可选的龙虎榜统计 DataFrame。
            hot_rank: 可选的人气排名。
            hot_rank_change: 可选的人气排名变动。
            as_of_date: 可选的历史基准日（YYYY-MM-DD），用于严格 PIT 截断。

        Returns:
            结构化 SentimentFact 实体。
        """
        clean_code = normalize_stock_code(stock_code)
        return fetch_sentiment_fact(
            stock_code=clean_code,
            flow_data=flow_data,
            df_lhb=df_lhb,
            hot_rank=hot_rank,
            hot_rank_change=hot_rank_change,
            as_of_date=as_of_date,
        )


class SentimentAnalystAgent:
    """资金与情绪分析师智能体。基于客观资金事实，运用 LLM 进行博弈解读与情绪推演。"""

    def __init__(
        self,
        worker: SentimentAnalyst | None = None,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.worker = worker or SentimentAnalyst()
        self.model = model or get_chat_model(
            model_name=model_name or settings.quick_model,
            temperature=0.2,
        )

    def audit(
        self,
        stock_code: str,
        flow_data: list[dict[str, Any]] | pd.DataFrame | None = None,
        df_lhb: pd.DataFrame | None = None,
        hot_rank: int | None = None,
        hot_rank_change: int | None = None,
        as_of_date: str | None = None,
    ) -> tuple[SentimentFact, SentimentReport]:
        """执行端到端资金情绪研判：采掘事实 -> LLM 批判性推演 -> 产出结构化研报。"""
        fact = self.worker.analyze(
            stock_code=stock_code,
            flow_data=flow_data,
            df_lhb=df_lhb,
            hot_rank=hot_rank,
            hot_rank_change=hot_rank_change,
            as_of_date=as_of_date,
        )
        report = self.reason(fact)
        return fact, report

    def reason(self, fact: SentimentFact) -> SentimentReport:
        """基于已知资金情绪事实，驱动 LLM 深度解读主力意图与情绪周期。"""
        user_prompt = f"""请基于以下客观资金流向与市场情绪事实，输出严谨、专业的深度博弈解读报告：

【标的与交易日】
- 股票代码: {fact.stock_code}
- 基准交易日: {fact.trade_date}

【主力资金流向】
- 当日主力净流入: {f'{fact.main_net_inflow_1d:+.2f} 万元' if fact.main_net_inflow_1d is not None else '未披露'}
- 近3日主力净流入: {f'{fact.main_net_inflow_3d:+.2f} 万元' if fact.main_net_inflow_3d is not None else '未披露'}
- 近3日主力净占比: {f'{fact.main_inflow_pct_3d:+.2f}%' if fact.main_inflow_pct_3d is not None else '未披露'}
- 近5日主力净流入: {f'{fact.main_net_inflow_5d:+.2f} 万元' if fact.main_net_inflow_5d is not None else '未披露'}（净占比 {f'{fact.main_inflow_pct_5d:+.2f}%' if fact.main_inflow_pct_5d is not None else '未披露'}，净流入天数 {f'{fact.main_inflow_days_5d} 天' if fact.main_inflow_days_5d is not None else '未披露'}）
- 近20日主力净流入: {f'{fact.main_net_inflow_20d:+.2f} 万元' if fact.main_net_inflow_20d is not None else '未披露'}

【散户与多空博弈】
- 近3日散户净流入: {f'{fact.retail_net_inflow_3d:+.2f} 万元' if fact.retail_net_inflow_3d is not None else '未披露'}
- 两融净买入(3日): {f'{fact.margin_net_buy_3d:+.2f} 万元' if fact.margin_net_buy_3d is not None else '未披露'}
- 两融净买入(5日/20日): {f'{fact.margin_net_buy_5d:+.2f} 万元' if fact.margin_net_buy_5d is not None else '未披露'} / {f'{fact.margin_net_buy_20d:+.2f} 万元' if fact.margin_net_buy_20d is not None else '未披露'}

【板块与市场情绪】
- 所属板块情绪: {fact.sector_sentiment or '未披露'}
- 市场情绪倾向: {fact.market_sentiment}
- 全市场人气排名: {f'第 {fact.hot_rank} 位' if fact.hot_rank is not None else '未入榜/常规'}
- 人气排名变动: {f'{fact.hot_rank_change:+d}' if fact.hot_rank_change is not None else '无显著异动'}

【龙虎榜与机构席位】
- 席位特征: {fact.lhb_summary or '近期未上榜'}

【客观事实摘要】
{fact.summary}

请严格遵守中立分析师原则，深入剖析主力真实操盘意图、散户剪刀差背离、情绪所处周期阶段，并分别提炼客观偏多信号与偏空风险特征。
"""
        return generate_structured_output(
            system_prompt=SENTIMENT_ANALYST_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=SentimentInterpretation,
            model=self.model,
        )
