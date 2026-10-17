"""消息与宏观政策分析师智能体模块。包含资讯公告采掘与 LLM 认知推演。"""

from typing import Any

import pandas as pd
from openai import OpenAI

from fin_arbiter.core.llm import chat_completion, generate_structured_output
from fin_arbiter.analysts.schema import (
    NewsFact,
    NewsInterpretation,
    NewsReport,
)
from fin_arbiter.tools.market_data import normalize_stock_code
from fin_arbiter.tools.news_data import fetch_news_fact

NEWS_ANALYST_SYSTEM_PROMPT = """你是一名资深 A 股消息、公告与宏观政策分析师（News & Macro Analyst Agent）。
你的职责是基于系统传入的客观资讯、官方公告与宏观政策事实，输出严谨、中立、客观的消息面深度解读报告。

【核心专业准则】
1. 分析师负责解读政策、行业、公告及舆情对经营的影响，交易决策由综合评估环节给出。
2. 多维系统化研判：
   - 宏观环境与行业政策导向：客观评估产业政策支持力度、行业供给侧结构变化以及宏观经济周期对标的内生增长的影响。
   - 核心公告与公司动态事件：深入穿透官方公告（对外投资、合资设立基金、股份回购、股东增减持等），剖析其经营协同效应与资产运作实质。
   - 催化剂与排雷隐患研判：客观甄别实质性确定性利好与短期虚火概念，识别减持套现、质押受限、行业监管反风等中长期潜在风险。
3. 保持双向客观平衡：必须同时归纳梳理【客观偏多特征】（供多方研究员辩论参考）与【客观偏空风险特征】（供空方研究员分析风险），不预设单边立场。
4. 依据输入事实分析，若未见显著事件则直接说明。
5. 专注纯粹逻辑推演：聚焦于事件对业务成色的真实影响，无需在正文附加冗长的免责声明套话。
6. 表达与篇幅控制：言简意赅、直击要害。每个分析维度用 2-3 句精炼专业术语客观总结核心逻辑（每字段控制在 80-150 字以内），多空信号列表各提炼 2-4 条核心论据（每条 1 句话），确保结构清晰完整。
"""


class NewsAnalyst:
    """消息与宏观数据采掘工作者。负责新闻、公告与研报指标提炼。"""

    @staticmethod
    def analyze(
            stock_code: str,
        df_news: pd.DataFrame | list[dict[str, Any]] | None = None,
        df_notices: pd.DataFrame | list[dict[str, Any]] | None = None,
        df_researches: pd.DataFrame | list[dict[str, Any]] | None = None,
        as_of_date: str | None = None,
    ) -> NewsFact:
        """执行消息与公告数据提取流水线。

        Args:
            stock_code: 股票代码。
            df_news: 可选的新闻数据。
            df_notices: 可选的公告数据。
            df_researches: 可选的研报数据。
            as_of_date: 统计基准日。

        Returns:
            结构化 NewsFact 实体。
        """
        clean_code = normalize_stock_code(stock_code)
        return fetch_news_fact(
            stock_code=clean_code,
            df_news=df_news,
            df_notices=df_notices,
            df_researches=df_researches,
            as_of_date=as_of_date,
        )


class NewsAnalystAgent:
    """消息与宏观政策分析师智能体。基于客观事件，运用 LLM 进行结构化推演与风险排雷。"""

    def __init__(
        self,
        worker: NewsAnalyst | None = None,
        client: OpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.worker = worker or NewsAnalyst()
        self.client = client
        self.model_name = model_name

    def audit(
        self,
        stock_code: str,
        df_news: pd.DataFrame | list[dict[str, Any]] | None = None,
        df_notices: pd.DataFrame | list[dict[str, Any]] | None = None,
        df_researches: pd.DataFrame | list[dict[str, Any]] | None = None,
        as_of_date: str | None = None,
    ) -> tuple[NewsFact, NewsReport]:
        """执行端到端消息面研判：采掘事实 -> LLM 批判性推演 -> 产出结构化研报。"""
        fact = self.worker.analyze(
            stock_code=stock_code,
            df_news=df_news,
            df_notices=df_notices,
            df_researches=df_researches,
            as_of_date=as_of_date,
        )
        report = self.reason(fact)
        return fact, report

    def reason(self, fact: NewsFact) -> NewsReport:
        """基于已知消息面事实，驱动 LLM 深度解读政策导向与公告实质影响。"""
        news_block = "\n".join(f"- {n}" for n in fact.headline_summaries) if fact.headline_summaries else "无显著新闻"
        notices_block = (
            "\n".join(f"- {no}" for no in fact.official_announcements) if fact.official_announcements else "无显著公告"
        )
        researches_block = (
            "\n".join(f"- {re}" for re in fact.industry_macro_events) if fact.industry_macro_events else "无显著研报"
        )

        user_prompt = f"""请基于以下客观资讯、官方公告与行业研报事实，输出严谨、专业的消息面深度解读报告：

【标的与统计基准日】
- 股票代码: {fact.stock_code}
- 基准交易日: {fact.as_of_date}

【权威财经新闻】
{news_block}

【官方核心公告】
{notices_block}

【行业观点与券商研报】
{researches_block}

【催化与风险标识】
- 正面催化事件数: {len(fact.positive_catalysts)} 项
- 潜在排雷风险数: {len(fact.risk_warnings)} 项

【客观事实摘要】
{fact.summary}

请严格遵守中立分析师原则，客观剖析宏观与行业政策影响、公司官方公告实质意图、短期催化与中长期潜在排雷风险，并分别归纳客观偏多特征与偏空风险特征。
"""
        return generate_structured_output(
            system_prompt=NEWS_ANALYST_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=NewsInterpretation,
            model_name=self.model_name,
            client=self.client,
        )

    def consult(
        self,
        fact: NewsFact,
        query: str,
    ) -> str:
        """单维度定向消息面咨询：结合已有的客观事实快照，回答用户针对性提问。"""
        context_parts = [
            f"股票代码: {fact.stock_code}",
            f"基准交易日: {fact.as_of_date}",
            f"权威新闻数量: {len(fact.headline_summaries)} 条",
            f"官方公告数量: {len(fact.official_announcements)} 条",
            f"券商研报数量: {len(fact.industry_macro_events)} 条",
            f"正面催化数: {len(fact.positive_catalysts)}, 潜在排雷数: {len(fact.risk_warnings)}",
            f"事实概括: {fact.summary}",
        ]
        if fact.headline_summaries:
            context_parts.append(f"最新新闻: {fact.headline_summaries[0]}")
        if fact.official_announcements:
            context_parts.append(f"最新公告: {fact.official_announcements[0]}")

        user_prompt = (
            "【标的客观消息与政策事实】\n"
            + "\n".join(context_parts)
            + f"\n\n【用户定向咨询提问】\n{query}\n\n"
            "依据提供的资讯和公告事实回答用户疑问，交易决策由综合评估环节给出。"
        )

        consult_system = "你是一名资深 A 股消息与宏观政策分析顾问。基于客观资讯与公告事实，直接、精炼回答用户提问。依据提供的事实客观回答，交易决策由综合评估环节给出。"

        return chat_completion(
            system_prompt=consult_system,
            user_prompt=user_prompt,
            model_name=self.model_name,
            client=self.client,
        )


def analyze_news(
    stock_code: str,
    df_news: pd.DataFrame | list[dict[str, Any]] | None = None,
    df_notices: pd.DataFrame | list[dict[str, Any]] | None = None,
    df_researches: pd.DataFrame | list[dict[str, Any]] | None = None,
    as_of_date: str | None = None,
) -> NewsFact:
    """消息与宏观政策分析独立入口函数。"""
    analyst = NewsAnalyst()
    return analyst.analyze(
        stock_code=stock_code,
        df_news=df_news,
        df_notices=df_notices,
        df_researches=df_researches,
        as_of_date=as_of_date,
    )
