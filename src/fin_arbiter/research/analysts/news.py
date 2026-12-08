"""消息与宏观政策分析师智能体模块。包含资讯公告采掘与 LLM 认知推演。"""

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
    NewsFact,
    NewsInterpretation,
    NewsReport,
)
from fin_arbiter.research.data.market_data import normalize_stock_code
from fin_arbiter.research.data.news_data import fetch_news_fact

NEWS_ANALYST_SYSTEM_PROMPT = """你是一名资深 A 股消息、公告与宏观政策分析师（News & Macro Analyst Agent）。
你的职责是基于系统传入的客观资讯、官方公告与宏观政策事实，输出严谨、中立、客观的消息面深度解读报告。

【核心专业准则】
1. 分析师负责解读政策、行业、公告及舆情对经营的影响，交易决策由综合评估环节给出。
2. 多维系统化研判：
   - 宏观环境与行业政策导向：结合标的自身主营业务、供应链定位与行业周期，从外盘基准与全球财经快讯中自主筛选与该标的存在真实传导关系的内容（无关快讯直接忽略，严禁牵强关联）
   - 核心公告与公司动态事件：深入穿透官方公告（对外投资、合资设立基金、股份回购、股东增减持等），剖析其经营协同效应与资产运作实质。
   - 催化剂与排雷隐患研判：客观甄别实质性确定性利好与短期虚火概念，识别减持套现、质押受限、行业监管反风等中长期潜在风险。
3. 保持双向客观平衡：分别梳理【客观偏多特征】与【客观偏空风险特征】，不预设单边立场。
4. 依据输入事实分析，若未见显著事件则直接说明。
5. 表达精炼客观，仅提炼有实质依据的核心论据，无显著信号时可少列或留空，无需附加免责声明套话。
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
        global_market_snapshot: list[str] | None = None,
        global_macro_flashes: list[str] | None = None,
    ) -> NewsFact:
        """执行消息与公告数据提取流水线。"""
        clean_code = normalize_stock_code(stock_code)
        return fetch_news_fact(
            stock_code=clean_code,
            df_news=df_news,
            df_notices=df_notices,
            df_researches=df_researches,
            as_of_date=as_of_date,
            global_market_snapshot=global_market_snapshot,
            global_macro_flashes=global_macro_flashes,
        )


class NewsAnalystAgent:
    """消息与宏观政策分析师智能体。基于客观事件，运用 LLM 进行结构化推演与风险排雷。"""

    def __init__(
        self,
        worker: NewsAnalyst | None = None,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.worker = worker or NewsAnalyst()
        self.model = model or get_chat_model(
            model_name=model_name or settings.quick_model,
            temperature=0.2,
            max_tokens=4096,
        )

    def audit(
        self,
        stock_code: str,
        df_news: pd.DataFrame | list[dict[str, Any]] | None = None,
        df_notices: pd.DataFrame | list[dict[str, Any]] | None = None,
        df_researches: pd.DataFrame | list[dict[str, Any]] | None = None,
        as_of_date: str | None = None,
        global_market_snapshot: list[str] | None = None,
        global_macro_flashes: list[str] | None = None,
    ) -> tuple[NewsFact, NewsReport]:
        """执行端到端消息面研判：采掘事实 -> LLM 批判性推演 -> 产出结构化研报。"""
        fact = self.worker.analyze(
            stock_code=stock_code,
            df_news=df_news,
            df_notices=df_notices,
            df_researches=df_researches,
            as_of_date=as_of_date,
            global_market_snapshot=global_market_snapshot,
            global_macro_flashes=global_macro_flashes,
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
        events_section = ""
        if fact.upcoming_calendar_events:
            events_block = "\n".join(f"- {ev}" for ev in fact.upcoming_calendar_events)
            events_section = f"\n【风险事件与重要节点】\n{events_block}\n"

        global_idx_section = ""
        if fact.global_market_snapshot:
            idx_block = "\n".join(f"- {item}" for item in fact.global_market_snapshot)
            global_idx_section = f"\n【核心外盘基准快照】\n{idx_block}\n"

        global_flash_section = ""
        if fact.global_macro_flashes:
            flash_block = "\n".join(f"- {item}" for item in fact.global_macro_flashes)
            global_flash_section = (
                "\n【最新全球财经快讯】\n"
                f"{flash_block}\n"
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
{events_section}{global_idx_section}{global_flash_section}
【客观事实摘要】
{fact.summary}

请严格遵守中立分析师原则，客观剖析宏观与行业政策影响、公司官方公告实质意图、短期催化与中长期潜在排雷风险，并分别归纳客观偏多特征与偏空风险特征。
"""
        return generate_structured_output(
            system_prompt=NEWS_ANALYST_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=NewsInterpretation,
            model=self.model,
        )
