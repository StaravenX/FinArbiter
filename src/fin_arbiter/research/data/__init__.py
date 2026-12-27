"""行情获取与指标量化工具库。"""
from fin_arbiter.research.data.akshare_fallback import (
    AkShareFallbackClient,
    akshare_fallback_client,
)
from fin_arbiter.research.data.chart import generate_candlestick_chart
from fin_arbiter.research.data.financial_data import fetch_fundamental_fact
from fin_arbiter.research.data.ftshare import FtShareClient, ftshare_client
from fin_arbiter.research.data.hithink import HithinkClient, hithink_client
from fin_arbiter.research.data.indicators import calculate_technical_indicators
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    normalize_stock_code,
    to_market_symbol,
)
from fin_arbiter.research.data.news_data import (
    fetch_news_fact,
    fetch_stock_news,
    fetch_stock_notices,
)
from fin_arbiter.research.data.sentiment_data import (
    fetch_lhb_statistic,
    fetch_sentiment_fact,
    fetch_stock_fund_flow,
    fetch_stock_hot_rank,
)
from fin_arbiter.research.data.web_search import (
    ExtractedWebFact,
    RawSearchHit,
    WebSearchResult,
    WebSearchUnavailableError,
    format_web_search_summary,
    run_web_fact_search,
)

__all__ = [
    "AkShareFallbackClient",
    "ExtractedWebFact",
    "FtShareClient",
    "HithinkClient",
    "RawSearchHit",
    "WebSearchResult",
    "WebSearchUnavailableError",
    "akshare_fallback_client",
    "calculate_technical_indicators",
    "fetch_daily_kline",
    "fetch_fundamental_fact",
    "fetch_lhb_statistic",
    "fetch_news_fact",
    "fetch_sentiment_fact",
    "fetch_stock_fund_flow",
    "fetch_stock_hot_rank",
    "fetch_stock_news",
    "fetch_stock_notices",
    "format_web_search_summary",
    "ftshare_client",
    "generate_candlestick_chart",
    "hithink_client",
    "normalize_stock_code",
    "run_web_fact_search",
    "to_market_symbol",
]


