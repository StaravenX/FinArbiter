"""四路分析师跨会话分时段持久化缓存单元测试。"""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock
from zoneinfo import ZoneInfo

from fin_arbiter.research.analysts.cache import PersistentAnalystCache, compute_cache_expiry_ts
from fin_arbiter.research.analysts.schema import (
    FundamentalFact,
    FundamentalInterpretation,
    NewsFact,
    NewsInterpretation,
    SentimentFact,
    SentimentInterpretation,
    TechnicalFact,
    TechnicalInterpretation,
)
from fin_arbiter.research.analysts.team import AnalystTeam

_SH_TZ = ZoneInfo("Asia/Shanghai")


def _sample_tech() -> tuple[TechnicalFact, TechnicalInterpretation]:
    fact = TechnicalFact(
        stock_code="002142",
        trade_date="2026-12-31",
        current_price=36.0,
        pct_change_1d=0.5,
        ma5=35.8,
        ma20=35.3,
        ma_trend="多头排列",
        rsi_14=57.0,
        macd_signal="金叉",
        summary="技术面偏强",
    )
    rep = TechnicalInterpretation(
        stock_code="002142",
        trade_date="2026-12-31",
        trend_state="多头排列",
        volume_price_analysis="温和放量",
        bullish_signals=["均线多头"],
        bearish_signals=[],
        summary="趋势结构稳健",
    )
    return fact, rep


def _sample_fund() -> tuple[FundamentalFact, FundamentalInterpretation]:
    fact = FundamentalFact(stock_code="002142", report_period="2026Q3", summary="业绩稳健")
    rep = FundamentalInterpretation(
        stock_code="002142",
        report_period="2026Q3",
        valuation_assessment="低估",
        profitability_analysis="ROE 稳健",
        growth_and_cash_flow="增长稳定",
        solvency_and_debt="充足",
        fundamental_strengths=["资产质量稳健"],
        fundamental_risks=[],
        summary="基本面扎实",
    )
    return fact, rep


def _sample_sent() -> tuple[SentimentFact, SentimentInterpretation]:
    fact = SentimentFact(stock_code="002142", trade_date="2026-12-31", summary="资金平稳")
    rep = SentimentInterpretation(
        stock_code="002142",
        trade_date="2026-12-31",
        main_force_intent="温和流入",
        retail_divergence="无明显背离",
        market_heat_cycle="温和复苏",
        bullish_signals=["主力净流入"],
        bearish_signals=[],
        summary="情绪中性偏暖",
    )
    return fact, rep


def _sample_news() -> tuple[NewsFact, NewsInterpretation]:
    fact = NewsFact(stock_code="002142", as_of_date="2026-12-31", summary="无重大利空")
    rep = NewsInterpretation(
        stock_code="002142",
        as_of_date="2026-12-31",
        macro_policy_impact="中性",
        company_announcement_impact="无重大公告",
        catalysts_and_risks="平稳",
        bullish_signals=[],
        bearish_signals=[],
        summary="消息面平稳",
    )
    return fact, rep


def test_expiry_policy_intraday_vs_off_hours() -> None:
    # 2026-07-01 周三盘中 10:00
    intraday = datetime(2026, 7, 1, 10, 0, tzinfo=_SH_TZ)
    assert compute_cache_expiry_ts("technical", intraday) == (intraday + timedelta(minutes=20)).timestamp()
    assert compute_cache_expiry_ts("sentiment", intraday) == (intraday + timedelta(minutes=20)).timestamp()
    assert compute_cache_expiry_ts("news", intraday) == (intraday + timedelta(minutes=20)).timestamp()
    assert compute_cache_expiry_ts("fundamental", intraday) == (intraday + timedelta(hours=4)).timestamp()

    # 2026-07-01 周三盘后 16:00 -> technical/fundamental/sentiment 有效至次日 09:25，news 3 小时
    after_close = datetime(2026, 7, 1, 16, 0, tzinfo=_SH_TZ)
    next_open = datetime(2026, 7, 2, 9, 25, tzinfo=_SH_TZ)
    assert compute_cache_expiry_ts("technical", after_close) == next_open.timestamp()
    assert compute_cache_expiry_ts("fundamental", after_close) == next_open.timestamp()
    assert compute_cache_expiry_ts("sentiment", after_close) == next_open.timestamp()
    assert compute_cache_expiry_ts("news", after_close) == (after_close + timedelta(hours=3)).timestamp()


def test_persistent_cache_cross_instance_model_isolation_and_purge(tmp_path: Path) -> None:
    clock = [datetime(2026, 7, 1, 16, 0, tzinfo=_SH_TZ)]
    cache1 = PersistentAnalystCache(cache_dir=tmp_path, now_fn=lambda: clock[0])
    fact, rep = _sample_tech()
    cache1.put("002142", "technical", fact, rep, model_name="model-a")

    # 模拟重启 / 新实例：从磁盘恢复命中
    cache2 = PersistentAnalystCache(cache_dir=tmp_path, now_fn=lambda: clock[0])
    hit = cache2.get("002142", "technical", model_name="model-a")
    assert hit is not None
    assert hit[0].current_price == 36.0
    assert hit[1].trend_state == "多头排列"

    # 切换模型不串缓存
    assert cache2.get("002142", "technical", model_name="model-b") is None

    # 跨到次日 09:30 开盘后自动失效并清理磁盘文件
    clock[0] = datetime(2026, 7, 2, 9, 30, tzinfo=_SH_TZ)
    assert cache2.purge_expired() == 1
    assert list(tmp_path.glob("*.json")) == []
    assert cache2.get("002142", "technical", model_name="model-a") is None


def test_analyst_team_uses_persistent_cache_and_respects_force_refresh_and_as_of_date(
    tmp_path: Path,
) -> None:
    now = datetime(2026, 7, 1, 17, 0, tzinfo=_SH_TZ)
    pcache = PersistentAnalystCache(cache_dir=tmp_path, now_fn=lambda: now)

    tech = MagicMock()
    tech.audit.return_value = _sample_tech()
    fund = MagicMock()
    fund.audit.return_value = _sample_fund()
    sent = MagicMock()
    sent.audit.return_value = _sample_sent()
    news = MagicMock()
    news.audit.return_value = _sample_news()

    team = AnalystTeam(
        technical_agent=tech,
        fundamental_agent=fund,
        sentiment_agent=sent,
        news_agent=news,
        model_name="deepseek-v4",
        persistent_cache=pcache,
        use_persistent_cache=True,
    )

    # 首次执行：全部调用 1 次并写入持久化缓存
    b1 = team.run_parallel("002142")
    assert b1.technical_fact is not None
    assert tech.audit.call_count == 1
    assert fund.audit.call_count == 1

    # 无会话缓存的新请求再次分析同标的：全部命中跨会话持久化缓存，不再调用任何分析师
    b2 = team.run_parallel("002142")
    assert b2.elapsed_times == {"technical": 0.0, "fundamental": 0.0, "sentiment": 0.0, "news": 0.0}
    assert tech.audit.call_count == 1

    # force_refresh=True 强制重跑
    team.run_parallel("002142", force_refresh=True)
    assert tech.audit.call_count == 2

    # 历史回测 as_of_date 绕过实盘缓存
    team.run_parallel("002142", as_of_date="2026-06-01")
    assert tech.audit.call_count == 3
