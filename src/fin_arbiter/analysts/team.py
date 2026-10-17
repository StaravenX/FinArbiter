"""投研分析师团队并发调度模块。

协调技术面、基本面、资金情绪、消息面四大分析师以多线程或异步协程并发执行，
缩短初审证据采掘与研报推演总耗时。
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import time
from typing import Any

from openai import OpenAI

from fin_arbiter.analysts.fundamental import FundamentalAnalystAgent
from fin_arbiter.analysts.news import NewsAnalystAgent
from fin_arbiter.analysts.sentiment import SentimentAnalystAgent
from fin_arbiter.analysts.technical import TechnicalAnalystAgent
from fin_arbiter.analysts.schema import (
    AnalystReportsBundle,
    FundamentalFact,
    FundamentalInterpretation,
    NewsFact,
    NewsInterpretation,
    SentimentFact,
    SentimentInterpretation,
    TechnicalFact,
    TechnicalInterpretation,
)


class AnalystTeam:
    """四大分析师并发团队调度器。"""

    def __init__(
        self,
        technical_agent: TechnicalAnalystAgent | None = None,
        fundamental_agent: FundamentalAnalystAgent | None = None,
        sentiment_agent: SentimentAnalystAgent | None = None,
        news_agent: NewsAnalystAgent | None = None,
        client: OpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.technical_agent = technical_agent or TechnicalAnalystAgent(client=client, model_name=model_name)
        self.fundamental_agent = fundamental_agent or FundamentalAnalystAgent(client=client, model_name=model_name)
        self.sentiment_agent = sentiment_agent or SentimentAnalystAgent(client=client, model_name=model_name)
        self.news_agent = news_agent or NewsAnalystAgent(client=client, model_name=model_name)

    def _run_technical(
        self,
        stock_code: str,
        kwargs: dict[str, Any],
    ) -> tuple[TechnicalFact, TechnicalInterpretation, float]:
        start_t = time.perf_counter()
        fact, report = self.technical_agent.audit(stock_code=stock_code, **kwargs)
        elapsed = time.perf_counter() - start_t
        return fact, report, elapsed

    def _run_fundamental(
        self,
        stock_code: str,
        kwargs: dict[str, Any],
    ) -> tuple[FundamentalFact, FundamentalInterpretation, float]:
        start_t = time.perf_counter()
        fact, report = self.fundamental_agent.audit(stock_code=stock_code, **kwargs)
        elapsed = time.perf_counter() - start_t
        return fact, report, elapsed

    def _run_sentiment(
        self,
        stock_code: str,
        kwargs: dict[str, Any],
    ) -> tuple[SentimentFact, SentimentInterpretation, float]:
        start_t = time.perf_counter()
        fact, report = self.sentiment_agent.audit(stock_code=stock_code, **kwargs)
        elapsed = time.perf_counter() - start_t
        return fact, report, elapsed

    def _run_news(
        self,
        stock_code: str,
        kwargs: dict[str, Any],
    ) -> tuple[NewsFact, NewsInterpretation, float]:
        start_t = time.perf_counter()
        fact, report = self.news_agent.audit(stock_code=stock_code, **kwargs)
        elapsed = time.perf_counter() - start_t
        return fact, report, elapsed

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
        tech_k = technical_kwargs or {}
        fund_k = fundamental_kwargs or {}
        sent_k = sentiment_kwargs or {}
        news_k = news_kwargs or {}

        with ThreadPoolExecutor(max_workers=4) as executor:
            fut_tech = executor.submit(self._run_technical, stock_code, tech_k)
            fut_fund = executor.submit(self._run_fundamental, stock_code, fund_k)
            fut_sent = executor.submit(self._run_sentiment, stock_code, sent_k)
            fut_news = executor.submit(self._run_news, stock_code, news_k)

            tech_fact, tech_report, tech_t = fut_tech.result()
            fund_fact, fund_report, fund_t = fut_fund.result()
            sent_fact, sent_report, sent_t = fut_sent.result()
            news_fact, news_report, news_t = fut_news.result()

        total_elapsed = round(time.perf_counter() - t_start, 2)
        elapsed_times = {
            "technical": round(tech_t, 2),
            "fundamental": round(fund_t, 2),
            "sentiment": round(sent_t, 2),
            "news": round(news_t, 2),
        }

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
            elapsed_times=elapsed_times,
            total_elapsed=total_elapsed,
        )

    async def run_async(
        self,
        stock_code: str,
        technical_kwargs: dict[str, Any] | None = None,
        fundamental_kwargs: dict[str, Any] | None = None,
        sentiment_kwargs: dict[str, Any] | None = None,
        news_kwargs: dict[str, Any] | None = None,
    ) -> AnalystReportsBundle:
        """使用 asyncio.gather 协程并发执行四大分析师审计。"""
        t_start = time.perf_counter()
        tech_k = technical_kwargs or {}
        fund_k = fundamental_kwargs or {}
        sent_k = sentiment_kwargs or {}
        news_k = news_kwargs or {}

        res_tech, res_fund, res_sent, res_news = await asyncio.gather(
            asyncio.to_thread(self._run_technical, stock_code, tech_k),
            asyncio.to_thread(self._run_fundamental, stock_code, fund_k),
            asyncio.to_thread(self._run_sentiment, stock_code, sent_k),
            asyncio.to_thread(self._run_news, stock_code, news_k),
        )

        tech_fact, tech_report, tech_t = res_tech
        fund_fact, fund_report, fund_t = res_fund
        sent_fact, sent_report, sent_t = res_sent
        news_fact, news_report, news_t = res_news

        total_elapsed = round(time.perf_counter() - t_start, 2)
        elapsed_times = {
            "technical": round(tech_t, 2),
            "fundamental": round(fund_t, 2),
            "sentiment": round(sent_t, 2),
            "news": round(news_t, 2),
        }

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
            elapsed_times=elapsed_times,
            total_elapsed=total_elapsed,
        )


def run_analysts_parallel(
    stock_code: str,
    client: OpenAI | None = None,
    model_name: str | None = None,
    technical_kwargs: dict[str, Any] | None = None,
    fundamental_kwargs: dict[str, Any] | None = None,
    sentiment_kwargs: dict[str, Any] | None = None,
    news_kwargs: dict[str, Any] | None = None,
) -> AnalystReportsBundle:
    """多线程并发执行四大分析师审计的快捷函数。"""
    team = AnalystTeam(client=client, model_name=model_name)
    return team.run_parallel(
        stock_code=stock_code,
        technical_kwargs=technical_kwargs,
        fundamental_kwargs=fundamental_kwargs,
        sentiment_kwargs=sentiment_kwargs,
        news_kwargs=news_kwargs,
    )


async def run_analysts_async(
    stock_code: str,
    client: OpenAI | None = None,
    model_name: str | None = None,
    technical_kwargs: dict[str, Any] | None = None,
    fundamental_kwargs: dict[str, Any] | None = None,
    sentiment_kwargs: dict[str, Any] | None = None,
    news_kwargs: dict[str, Any] | None = None,
) -> AnalystReportsBundle:
    """异步协程并发执行四大分析师审计的快捷函数。"""
    team = AnalystTeam(client=client, model_name=model_name)
    return await team.run_async(
        stock_code=stock_code,
        technical_kwargs=technical_kwargs,
        fundamental_kwargs=fundamental_kwargs,
        sentiment_kwargs=sentiment_kwargs,
        news_kwargs=news_kwargs,
    )
