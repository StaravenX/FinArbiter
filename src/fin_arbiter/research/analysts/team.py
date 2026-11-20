"""投研分析师团队并发调度模块。

协调技术面、基本面、资金情绪、消息面四大分析师并发执行，缩短初审证据采掘与研报推演总耗时。
"""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from fin_arbiter.research.analysts.fundamental import FundamentalAnalystAgent
from fin_arbiter.research.analysts.news import NewsAnalystAgent
from fin_arbiter.research.analysts.schema import AnalystReportsBundle
from fin_arbiter.research.analysts.sentiment import SentimentAnalystAgent
from fin_arbiter.research.analysts.technical import TechnicalAnalystAgent


class AnalystTeam:
    """四大分析师并发团队调度器。"""

    def __init__(
        self,
        technical_agent: TechnicalAnalystAgent | None = None,
        fundamental_agent: FundamentalAnalystAgent | None = None,
        sentiment_agent: SentimentAnalystAgent | None = None,
        news_agent: NewsAnalystAgent | None = None,
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.technical_agent = technical_agent or TechnicalAnalystAgent(model=model, model_name=model_name)
        self.fundamental_agent = fundamental_agent or FundamentalAnalystAgent(model=model, model_name=model_name)
        self.sentiment_agent = sentiment_agent or SentimentAnalystAgent(model=model, model_name=model_name)
        self.news_agent = news_agent or NewsAnalystAgent(model=model, model_name=model_name)

    @staticmethod
    def _run_agent(
        agent: Any,
        stock_code: str,
        kwargs: dict[str, Any] | None = None,
    ) -> tuple[Any, Any, float]:
        """执行单个分析师审计并统计耗时。"""
        start_t = time.perf_counter()
        fact, report = agent.audit(stock_code=stock_code, **(kwargs or {}))
        return fact, report, round(time.perf_counter() - start_t, 2)

    def run_parallel(
        self,
        stock_code: str,
        technical_kwargs: dict[str, Any] | None = None,
        fundamental_kwargs: dict[str, Any] | None = None,
        sentiment_kwargs: dict[str, Any] | None = None,
        news_kwargs: dict[str, Any] | None = None,
    ) -> AnalystReportsBundle:
        """使用线程池并发执行四大分析师审计。"""
        t_start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as executor:
            fut_tech = executor.submit(self._run_agent, self.technical_agent, stock_code, technical_kwargs)
            fut_fund = executor.submit(self._run_agent, self.fundamental_agent, stock_code, fundamental_kwargs)
            fut_sent = executor.submit(self._run_agent, self.sentiment_agent, stock_code, sentiment_kwargs)
            fut_news = executor.submit(self._run_agent, self.news_agent, stock_code, news_kwargs)

            tech_fact, tech_report, tech_t = fut_tech.result()
            fund_fact, fund_report, fund_t = fut_fund.result()
            sent_fact, sent_report, sent_t = fut_sent.result()
            news_fact, news_report, news_t = fut_news.result()

        return AnalystReportsBundle(
            stock_code=stock_code,
            technical_fact=tech_fact,
            technical_report=tech_report,
            fundamental_fact=fund_fact,
            fundamental_report=fund_report,
            sentiment_fact=sent_fact,
            sentiment_report=sent_report,
            news_fact=news_fact,
            news_report=news_report,
            elapsed_times={
                "technical": tech_t,
                "fundamental": fund_t,
                "sentiment": sent_t,
                "news": news_t,
            },
            total_elapsed=round(time.perf_counter() - t_start, 2),
        )

    async def run_async(
        self,
        stock_code: str,
        technical_kwargs: dict[str, Any] | None = None,
        fundamental_kwargs: dict[str, Any] | None = None,
        sentiment_kwargs: dict[str, Any] | None = None,
        news_kwargs: dict[str, Any] | None = None,
    ) -> AnalystReportsBundle:
        """异步并发执行四大分析师审计。"""
        return await asyncio.to_thread(
            self.run_parallel,
            stock_code=stock_code,
            technical_kwargs=technical_kwargs,
            fundamental_kwargs=fundamental_kwargs,
            sentiment_kwargs=sentiment_kwargs,
            news_kwargs=news_kwargs,
        )
