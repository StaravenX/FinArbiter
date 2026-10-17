"""资金与情绪分析师智能体模块。包含资金流向采掘与 LLM 认知推演。"""

from typing import Any

import pandas as pd
from openai import OpenAI

from fin_arbiter.core.llm import chat_completion, generate_structured_output
from fin_arbiter.analysts.schema import (
    SentimentFact,
    SentimentInterpretation,
    SentimentReport,
)
from fin_arbiter.tools.market_data import normalize_stock_code
from fin_arbiter.tools.sentiment_data import fetch_sentiment_fact

SENTIMENT_ANALYST_SYSTEM_PROMPT = """你是一名资深 A 股资金流向与市场情绪分析师（Sentiment Analyst Agent）。
你的职责是基于系统传入的客观资金与情绪事实，输出严谨、中立、客观的资金博弈深度解读报告。

【核心专业准则】
1. 分析师负责解读资金流向和市场情绪，交易决策由综合评估环节给出。
2. 多维系统化研判：
   - 主力操盘意图解析：结合单日与近3日主力净流入规模、主力净占比与流向趋势，客观透视主力是在低位吸筹、对倒拉高、还是逢高减持出货。
   - 散户资金博弈与多空剪刀差：重点分析主力与散户行为的背离程度。主力净流入与散户净流入的反向差值反映筹码集中度与洗盘/接盘博弈。
   - 情绪周期与市场热度：结合全市场人气排名变动、板块资金情绪与大盘环境，客观研判当前情绪处于冰点分歧、温和复苏、过热高潮还是退潮降温期。
   - 席位与龙虎榜特征：客观解读机构席位净买入额与买卖频次，区分中长线机构主导还是短线资金交易。
3. 保持双向客观平衡：必须同时归纳梳理【客观偏多特征】（供多方研究员辩论参考）与【客观偏空风险特征】（供空方研究员分析风险），不预设单边立场。
4. 依据输入事实分析，缺失指标标为未知。
5. 专注纯粹逻辑推演：聚焦于数据事实与硬核博弈逻辑，无需在正文附加冗长的免责声明套话。
6. 表达与篇幅控制：言简意赅、直击要害。每个分析维度用 2-3 句精炼专业术语客观总结核心逻辑（每字段控制在 80-150 字以内），多空信号列表各提炼 2-4 条核心论据（每条 1 句话），确保结构清晰完整。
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
    ) -> SentimentFact:
        """执行资金与情绪数据提取流水线。

        Args:
            stock_code: 股票代码。
            flow_data: 可选的资金流向数据列表或 DataFrame。
            df_lhb: 可选的龙虎榜统计 DataFrame。
            hot_rank: 可选的人气排名。
            hot_rank_change: 可选的人气排名变动。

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
        )


class SentimentAnalystAgent:
    """资金与情绪分析师智能体。基于客观资金事实，运用 LLM 进行博弈解读与情绪推演。"""

    def __init__(
        self,
        worker: SentimentAnalyst | None = None,
        client: OpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.worker = worker or SentimentAnalyst()
        self.client = client
        self.model_name = model_name

    def audit(
        self,
        stock_code: str,
        flow_data: list[dict[str, Any]] | pd.DataFrame | None = None,
        df_lhb: pd.DataFrame | None = None,
        hot_rank: int | None = None,
        hot_rank_change: int | None = None,
    ) -> tuple[SentimentFact, SentimentReport]:
        """执行端到端资金情绪研判：采掘事实 -> LLM 批判性推演 -> 产出结构化研报。"""
        fact = self.worker.analyze(
            stock_code=stock_code,
            flow_data=flow_data,
            df_lhb=df_lhb,
            hot_rank=hot_rank,
            hot_rank_change=hot_rank_change,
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

【散户与多空博弈】
- 近3日散户净流入: {f'{fact.retail_net_inflow_3d:+.2f} 万元' if fact.retail_net_inflow_3d is not None else '未披露'}
- 两融净买入(3日): {f'{fact.margin_net_buy_3d:+.2f} 万元' if fact.margin_net_buy_3d is not None else '未披露'}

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
            model_name=self.model_name,
            client=self.client,
        )

    def consult(
        self,
        fact: SentimentFact,
        query: str,
    ) -> str:
        """单维度定向资金情绪咨询：结合已有的客观事实快照，回答用户针对性博弈提问。"""
        user_prompt = (
            f"【标的客观资金与情绪事实】\n"
            f"标的: {fact.stock_code}，基准交易日: {fact.trade_date}\n"
            f"主力流向: 当日净流入={fact.main_net_inflow_1d}万元, 近3日累计净流入={fact.main_net_inflow_3d}万元, 近3日主力净占比={fact.main_inflow_pct_3d}%\n"
            f"散户与博弈: 近3日散户净流入={fact.retail_net_inflow_3d}万元, 两融3日净买入={fact.margin_net_buy_3d}万元\n"
            f"市场与板块: 市场情绪倾向={fact.market_sentiment}, 板块情绪={fact.sector_sentiment}\n"
            f"热度与席位: 全市场人气排名={fact.hot_rank}, 排名变动={fact.hot_rank_change}, 龙虎榜特征={fact.lhb_summary}\n"
            f"事实概括: {fact.summary}\n\n"
            f"【用户定向咨询提问】\n"
            f"{query}\n\n"
            "请以专业资金与情绪分析师的身份给出客观、严谨、深度的博弈解读。结合上述量化数据解答用户疑问，基于提供的数据客观回答，交易决策由综合评估环节给出。"
        )

        consult_system = "你是一名资深 A 股资金与情绪分析顾问。基于客观量化事实，直接、精炼回答用户提问。依据提供的事实客观回答，交易决策由综合评估环节给出。"

        return chat_completion(
            system_prompt=consult_system,
            user_prompt=user_prompt,
            model_name=self.model_name,
            client=self.client,
        )


def analyze_sentiment(
    stock_code: str,
    flow_data: list[dict[str, Any]] | pd.DataFrame | None = None,
    df_lhb: pd.DataFrame | None = None,
    hot_rank: int | None = None,
    hot_rank_change: int | None = None,
) -> SentimentFact:
    """资金与情绪分析独立入口函数。"""
    analyst = SentimentAnalyst()
    return analyst.analyze(
        stock_code=stock_code,
        flow_data=flow_data,
        df_lhb=df_lhb,
        hot_rank=hot_rank,
        hot_rank_change=hot_rank_change,
    )
