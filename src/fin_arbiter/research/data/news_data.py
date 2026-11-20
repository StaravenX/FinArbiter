"""消息与宏观政策数据采掘工具。对接权威新闻、官方公告与研报观点。"""

import logging
from datetime import datetime, timedelta
from typing import Any

import akshare as ak
import pandas as pd

from fin_arbiter.research.analysts.schema import NewsFact
from fin_arbiter.research.data.market_data import normalize_stock_code

logger = logging.getLogger(__name__)

CATALYST_POSITIVE_KEYWORDS = [
    "增持",
    "买入",
    "中标",
    "合作",
    "获批",
    "突破",
    "回购",
    "分红",
    "增长",
    "设立",
    "投资",
    "复苏",
    "扩产",
]

RISK_NEGATIVE_KEYWORDS = [
    "减持",
    "质押",
    "立案",
    "违规",
    "处罚",
    "问询",
    "亏损",
    "诉讼",
    "警示",
    "下调",
    "解禁",
    "担保",
]


def fetch_stock_news(stock_code: str, max_items: int = 5) -> list[dict[str, Any]]:
    """获取标的权威财经新闻列表。

    Args:
        stock_code: 股票代码。
        max_items: 最多保留的新闻条数。

    Returns:
        包含标题、来源、发布时间的新闻字典列表。
    """
    clean_code = normalize_stock_code(stock_code)
    try:
        df_news = ak.stock_news_em(symbol=clean_code)
        if df_news is None or df_news.empty:
            return []
        items: list[dict[str, Any]] = []
        for _, row in df_news.head(max_items).iterrows():
            items.append(
                {
                    "title": str(row.get("新闻标题", "")),
                    "source": str(row.get("文章来源", "")),
                    "date": str(row.get("发布时间", ""))[:16],
                }
            )
        return items
    except Exception as exc:
        logger.debug("获取股票 %s 新闻异常: %s", clean_code, exc)
        return []


def fetch_stock_notices(
    stock_code: str,
    max_items: int = 5,
    days: int = 60,
) -> list[dict[str, Any]]:
    """获取标的近期官方公告列表。

    Args:
        stock_code: 股票代码。
        max_items: 最多保留的公告条数。
        days: 回溯天数。

    Returns:
        包含标题、类型、日期的公告字典列表。
    """
    clean_code = normalize_stock_code(stock_code)
    begin_date = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    try:
        df_notices = ak.stock_individual_notice_report(
            security=clean_code,
            begin_date=begin_date,
        )
        if df_notices is None or df_notices.empty:
            return []
        items: list[dict[str, Any]] = []
        for _, row in df_notices.head(max_items).iterrows():
            items.append(
                {
                    "title": str(row.get("公告标题", "")),
                    "category": str(row.get("公告类型", "")),
                    "date": str(row.get("公告日期", "")),
                }
            )
        return items
    except Exception as exc:
        logger.debug("获取股票 %s 公告异常: %s", clean_code, exc)
        return []


def fetch_stock_researches(
    stock_code: str,
    max_items: int = 3,
) -> list[dict[str, Any]]:
    """获取标的券商机构研报观点。

    Args:
        stock_code: 股票代码。
        max_items: 最多保留的研报条数。

    Returns:
        包含机构、报告名称、评级、日期的字典列表。
    """
    clean_code = normalize_stock_code(stock_code)
    try:
        df_research = ak.stock_research_report_em(symbol=clean_code)
        if df_research is None or df_research.empty:
            return []
        items: list[dict[str, Any]] = []
        for _, row in df_research.head(max_items).iterrows():
            items.append(
                {
                    "title": str(row.get("报告名称", "")),
                    "org": str(row.get("机构", "")),
                    "rating": str(row.get("东财评级", "")),
                    "date": str(row.get("日期", "")),
                }
            )
        return items
    except Exception as exc:
        logger.debug("获取股票 %s 研报异常: %s", clean_code, exc)
        return []


def fetch_news_fact(
    stock_code: str,
    df_news: pd.DataFrame | list[dict[str, Any]] | None = None,
    df_notices: pd.DataFrame | list[dict[str, Any]] | None = None,
    df_researches: pd.DataFrame | list[dict[str, Any]] | None = None,
    as_of_date: str | None = None,
) -> NewsFact:
    """提取消息、公告与行业宏观客观事实。

    Args:
        stock_code: 股票代码。
        df_news: 可选的新闻数据(DataFrame 或字典列表)。
        df_notices: 可选的公告数据(DataFrame 或字典列表)。
        df_researches: 可选的研报数据(DataFrame 或字典列表)。
        as_of_date: 统计基准日(YYYY-MM-DD)。

    Returns:
        结构化 NewsFact 实体。
    """
    clean_code = normalize_stock_code(stock_code)
    current_date = as_of_date or datetime.now().strftime("%Y-%m-%d")

    # 1. 新闻数据清洗
    headline_summaries: list[str] = []
    if df_news is not None:
        if isinstance(df_news, pd.DataFrame):
            for _, r in df_news.head(5).iterrows():
                headline_summaries.append(
                    f"[{r.get('文章来源', '资讯')} {str(r.get('发布时间', ''))[:10]}] {r.get('新闻标题', '')}"
                )
        else:
            for item in df_news[:5]:
                headline_summaries.append(
                    f"[{item.get('source', '资讯')} {item.get('date', '')[:10]}] {item.get('title', '')}"
                )
    else:
        raw_news = fetch_stock_news(clean_code, max_items=5)
        for n in raw_news:
            headline_summaries.append(f"[{n['source']} {n['date'][:10]}] {n['title']}")

    # 2. 公告数据清洗
    official_announcements: list[str] = []
    if df_notices is not None:
        if isinstance(df_notices, pd.DataFrame):
            for _, r in df_notices.head(5).iterrows():
                official_announcements.append(
                    f"[{r.get('公告类型', '公告')} {r.get('公告日期', '')}] {r.get('公告标题', '')}"
                )
        else:
            for item in df_notices[:5]:
                official_announcements.append(
                    f"[{item.get('category', '公告')} {item.get('date', '')}] {item.get('title', '')}"
                )
    else:
        raw_notices = fetch_stock_notices(clean_code, max_items=5)
        for no in raw_notices:
            official_announcements.append(f"[{no['category']} {no['date']}] {no['title']}")

    # 3. 研报与行业宏观观点清洗
    industry_macro_events: list[str] = []
    if df_researches is not None:
        if isinstance(df_researches, pd.DataFrame):
            for _, r in df_researches.head(3).iterrows():
                industry_macro_events.append(
                    f"[{r.get('机构', '机构')} {r.get('日期', '')}] 评级:{r.get('东财评级', '未评级')} 观点:{r.get('报告名称', '')}"
                )
        else:
            for item in df_researches[:3]:
                industry_macro_events.append(
                    f"[{item.get('org', '机构')} {item.get('date', '')}] 评级:{item.get('rating', '未评级')} 观点:{item.get('title', '')}"
                )
    else:
        raw_researches = fetch_stock_researches(clean_code, max_items=3)
        for re_item in raw_researches:
            industry_macro_events.append(
                f"[{re_item['org']} {re_item['date']}] 评级:{re_item['rating']} 观点:{re_item['title']}"
            )

    # 4. 关键催化与风险事件识别
    positive_catalysts: list[str] = []
    risk_warnings: list[str] = []

    all_texts = headline_summaries + official_announcements + industry_macro_events
    for text in all_texts:
        if any(kw in text for kw in CATALYST_POSITIVE_KEYWORDS):
            positive_catalysts.append(text)
        if any(kw in text for kw in RISK_NEGATIVE_KEYWORDS):
            risk_warnings.append(text)

    has_positive = len(positive_catalysts) > 0
    has_risk = len(risk_warnings) > 0

    # 5. 客观事实摘要合成
    summary_parts = [
        f"标的 {clean_code} 截至基准日 {current_date}：",
        f"抓取核心新闻 {len(headline_summaries)} 条，官方公告 {len(official_announcements)} 条，机构研报 {len(industry_macro_events)} 篇；",
        f"正面催化事件 {len(positive_catalysts)} 项，潜在排雷警示 {len(risk_warnings)} 项；",
        f"主要事件: {headline_summaries[0] if headline_summaries else '近期暂无高权重资讯'}；",
        f"最新公告: {official_announcements[0] if official_announcements else '近期暂无重大公告'}。",
    ]
    summary = "".join(summary_parts)

    return NewsFact(
        stock_code=clean_code,
        as_of_date=current_date,
        headline_summaries=headline_summaries,
        official_announcements=official_announcements,
        industry_macro_events=industry_macro_events,
        positive_catalysts=positive_catalysts,
        risk_warnings=risk_warnings,
        upcoming_calendar_events=[],
        has_positive_catalyst=has_positive,
        has_risk_warning=has_risk,
        summary=summary,
    )
