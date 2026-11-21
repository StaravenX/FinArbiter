"""四大分析师并发调度团队单元测试。"""

import time
from unittest.mock import MagicMock

import pytest

from fin_arbiter.core.schema import (
    DebateMemo,
    FundamentalFact,
    FundamentalInterpretation,
    NewsFact,
    NewsInterpretation,
    SentimentFact,
    SentimentInterpretation,
    TechnicalFact,
    TechnicalInterpretation,
)
from fin_arbiter.research.analysts.team import (
    AnalystReportsBundle,
    AnalystTeam,
)
from fin_arbiter.research.debate.arena import DebateArena
from fin_arbiter.research.judgement.judge import JudgementJudge


@pytest.fixture
def mock_facts_and_reports():
    tech_fact = TechnicalFact(
        stock_code="300750",
        trade_date="2026-10-16",
        current_price=277.0,
        pct_change_1d=-1.5,
        pct_change_5d=-3.0,
        pct_change_20d=-5.0,
        ma5=280.0,
        ma10=285.0,
        ma20=290.0,
        ma60=295.0,
        bias_ma20=-4.48,
        ma_trend="全空头排列",
        turnover_rate=1.2,
        vol_ratio_5d=0.8,
        volume_price_pattern="缩量阴跌",
        rsi_14=42.0,
        macd_signal="零轴下方死叉",
        bollinger_status="下轨运行",
        recent_20d_low=272.0,
        recent_20d_high=290.0,
        atr_14_pct=2.5,
        summary="技术面空头排列",
    )
    tech_rep = TechnicalInterpretation(
        stock_code="300750",
        trade_date="2026-10-16",
        trend_state="空头排列",
        volume_price_analysis="缩量阴跌",
        bullish_signals=["超跌反弹预期"],
        bearish_signals=["破位风险"],
        key_supports=[272.0],
        key_resistances=[290.0],
        breakdown_level=270.0,
        summary="技术面承压",
    )

    fund_fact = FundamentalFact(
        stock_code="300750",
        industry="电池",
        report_period="2026Q3",
        market_cap_bn=12000.0,
        pe_ttm=15.08,
        pb=3.5,
        roe_ttm=22.5,
        summary="基本面龙头地位稳固",
    )
    fund_rep = FundamentalInterpretation(
        stock_code="300750",
        report_period="2026Q3",
        valuation_assessment="PE估值处于合理偏低分位",
        profitability_analysis="ROE处于健康水平",
        growth_and_cash_flow="主业现金流充沛",
        solvency_and_debt="负债结构安全",
        fundamental_strengths=["行业市占率第一"],
        fundamental_risks=["毛利承压"],
        summary="基本面质地优秀但增速放缓",
    )

    sent_fact = SentimentFact(
        stock_code="300750",
        trade_date="2026-10-16",
        main_net_inflow_1d=-25000.0,
        summary="主力资金净流出",
    )
    sent_rep = SentimentInterpretation(
        stock_code="300750",
        trade_date="2026-10-16",
        main_force_intent="主力减仓派发",
        retail_divergence="散户承接意愿降低",
        market_heat_cycle="热度退潮",
        bullish_signals=["抛压阶段性衰竭"],
        bearish_signals=["机构持续净卖出"],
        summary="资金面偏空",
    )

    news_fact = NewsFact(
        stock_code="300750",
        as_of_date="2026-10-16",
        headline_summaries=["行业竞争加剧"],
        summary="行业消息中性偏弱",
    )
    news_rep = NewsInterpretation(
        stock_code="300750",
        as_of_date="2026-10-16",
        macro_policy_impact="政策环境平稳",
        company_announcement_impact="近期无重大负面公告",
        catalysts_and_risks="短期缺乏显著催化剂",
        bullish_signals=["出海业务推进"],
        bearish_signals=["海外贸易壁垒预期"],
        summary="消息面偏向谨慎",
    )

    return (tech_fact, tech_rep), (fund_fact, fund_rep), (sent_fact, sent_rep), (news_fact, news_rep)


def test_analyst_team_parallel_mock(mock_facts_and_reports):
    (t_fact, t_rep), (f_fact, f_rep), (s_fact, s_rep), (n_fact, n_rep) = mock_facts_and_reports

    mock_tech = MagicMock()
    mock_tech.audit.return_value = (t_fact, t_rep)

    mock_fund = MagicMock()
    mock_fund.audit.return_value = (f_fact, f_rep)

    mock_sent = MagicMock()
    mock_sent.audit.return_value = (s_fact, s_rep)

    mock_news = MagicMock()
    mock_news.audit.return_value = (n_fact, n_rep)

    team = AnalystTeam(
        technical_agent=mock_tech,
        fundamental_agent=mock_fund,
        sentiment_agent=mock_sent,
        news_agent=mock_news,
    )

    bundle = team.run_parallel(stock_code="300750")

    assert isinstance(bundle, AnalystReportsBundle)
    assert bundle.stock_code == "300750"
    assert bundle.technical_fact.current_price == 277.0
    assert bundle.fundamental_fact.pe_ttm == 15.08
    assert bundle.sentiment_fact.main_net_inflow_1d == -25000.0
    assert bundle.news_fact.headline_summaries == ["行业竞争加剧"]
    assert "technical" in bundle.elapsed_times
    assert "fundamental" in bundle.elapsed_times
    assert "sentiment" in bundle.elapsed_times
    assert "news" in bundle.elapsed_times

    mock_tech.audit.assert_called_once_with(stock_code="300750")
    mock_fund.audit.assert_called_once_with(stock_code="300750")
    mock_sent.audit.assert_called_once_with(stock_code="300750")
    mock_news.audit.assert_called_once_with(stock_code="300750")


@pytest.mark.asyncio
async def test_analyst_team_async_mock(mock_facts_and_reports):
    (t_fact, t_rep), (f_fact, f_rep), (s_fact, s_rep), (n_fact, n_rep) = mock_facts_and_reports

    mock_tech = MagicMock()
    mock_tech.audit.return_value = (t_fact, t_rep)
    mock_fund = MagicMock()
    mock_fund.audit.return_value = (f_fact, f_rep)
    mock_sent = MagicMock()
    mock_sent.audit.return_value = (s_fact, s_rep)
    mock_news = MagicMock()
    mock_news.audit.return_value = (n_fact, n_rep)

    team = AnalystTeam(
        technical_agent=mock_tech,
        fundamental_agent=mock_fund,
        sentiment_agent=mock_sent,
        news_agent=mock_news,
    )

    bundle = await team.run_async(stock_code="300750")

    assert isinstance(bundle, AnalystReportsBundle)
    assert bundle.stock_code == "300750"
    assert bundle.technical_report.summary == "技术面承压"
    assert bundle.fundamental_report.summary == "基本面质地优秀但增速放缓"


def test_analyst_team_concurrency_speedup(mock_facts_and_reports):
    (t_fact, t_rep), (f_fact, f_rep), (s_fact, s_rep), (n_fact, n_rep) = mock_facts_and_reports

    def slow_audit(ret_val):
        def _fn(*args, **kwargs):
            time.sleep(0.08)
            return ret_val
        return _fn

    mock_tech = MagicMock()
    mock_tech.audit.side_effect = slow_audit((t_fact, t_rep))

    mock_fund = MagicMock()
    mock_fund.audit.side_effect = slow_audit((f_fact, f_rep))

    mock_sent = MagicMock()
    mock_sent.audit.side_effect = slow_audit((s_fact, s_rep))

    mock_news = MagicMock()
    mock_news.audit.side_effect = slow_audit((n_fact, n_rep))

    team = AnalystTeam(
        technical_agent=mock_tech,
        fundamental_agent=mock_fund,
        sentiment_agent=mock_sent,
        news_agent=mock_news,
    )

    start = time.perf_counter()
    bundle = team.run_parallel(stock_code="300750")
    total_time = time.perf_counter() - start

    # 4 个任务各耗时 0.08 秒，若串行需 0.32 秒；并发情况下总耗时应显著小于 0.22 秒
    assert total_time < 0.22
    assert bundle.total_elapsed < 0.22


def test_debate_arena_accepts_bundle(mock_facts_and_reports):
    (t_fact, t_rep), (f_fact, f_rep), (s_fact, s_rep), (n_fact, n_rep) = mock_facts_and_reports

    bundle = AnalystReportsBundle(
        stock_code="300750",
        technical_fact=t_fact,
        technical_report=t_rep,
        fundamental_fact=f_fact,
        fundamental_report=f_rep,
        sentiment_fact=s_fact,
        sentiment_report=s_rep,
        news_fact=n_fact,
        news_report=n_rep,
    )

    arena = DebateArena()
    arena.bull_researcher = MagicMock()
    arena.bull_researcher.present_argument.return_value = "多头一辩"
    arena.bull_researcher.rebut_and_defend.return_value = "多头二辩"

    arena.bear_researcher = MagicMock()
    arena.bear_researcher.cross_examine.return_value = "空头一辩"
    arena.bear_researcher.final_pushback.return_value = "空头二辩"

    mock_memo = DebateMemo(
        stock_code="300750",
        bullish_arguments=["基本面稳固"],
        bearish_arguments=["短期破位风险"],
        consensus_strengths=["龙头地位毋庸置疑"],
        key_disagreements=["下行空间是否见底"],
        dominant_side="BEAR_DOMINANT",
        debate_verdict="空方质询占优，短线防守优先",
    )
    arena.synthesize_memo = MagicMock(return_value=mock_memo)

    debate_record = arena.conduct_debate(stock_code="300750", bundle=bundle)
    assert len(debate_record.rounds) == 2
    assert debate_record.rounds[0].bull_statement == "多头一辩"
    assert debate_record.rounds[1].bear_statement == "空头二辩"
    assert debate_record.memo.dominant_side == "BEAR_DOMINANT"


def test_analyst_team_on_demand_single_dimension(mock_facts_and_reports):
    _, (f_fact, f_rep), _, _ = mock_facts_and_reports

    mock_tech = MagicMock()
    mock_fund = MagicMock()
    mock_fund.audit.return_value = (f_fact, f_rep)
    mock_sent = MagicMock()
    mock_news = MagicMock()

    team = AnalystTeam(
        technical_agent=mock_tech,
        fundamental_agent=mock_fund,
        sentiment_agent=mock_sent,
        news_agent=mock_news,
    )

    bundle = team.run_parallel(stock_code="300750", dimensions=["fundamental"])

    assert bundle.fundamental_fact == f_fact
    assert bundle.fundamental_report == f_rep
    assert bundle.technical_fact is None
    assert bundle.technical_report is None
    assert bundle.sentiment_fact is None
    assert bundle.sentiment_report is None
    assert bundle.news_fact is None
    assert bundle.news_report is None
    assert list(bundle.elapsed_times) == ["fundamental"]
    mock_fund.audit.assert_called_once_with(stock_code="300750")
    mock_tech.audit.assert_not_called()
    mock_sent.audit.assert_not_called()
    mock_news.audit.assert_not_called()


@pytest.mark.asyncio
async def test_analyst_team_async_partial_dimensions(mock_facts_and_reports):
    (t_fact, t_rep), (f_fact, f_rep), _, _ = mock_facts_and_reports

    mock_tech = MagicMock()
    mock_tech.audit.return_value = (t_fact, t_rep)
    mock_fund = MagicMock()
    mock_fund.audit.return_value = (f_fact, f_rep)
    mock_sent = MagicMock()
    mock_news = MagicMock()

    team = AnalystTeam(
        technical_agent=mock_tech,
        fundamental_agent=mock_fund,
        sentiment_agent=mock_sent,
        news_agent=mock_news,
    )

    bundle = await team.run_async(
        stock_code="300750",
        dimensions=["fundamental", "technical", "fundamental"],
    )

    assert bundle.fundamental_report == f_rep
    assert bundle.technical_report == t_rep
    assert bundle.sentiment_report is None
    assert bundle.news_report is None
    assert list(bundle.elapsed_times) == ["fundamental", "technical"]
    mock_fund.audit.assert_called_once_with(stock_code="300750")
    mock_tech.audit.assert_called_once_with(stock_code="300750")
    mock_sent.audit.assert_not_called()
    mock_news.audit.assert_not_called()


def test_analyst_team_rejects_invalid_or_empty_dimensions():
    team = AnalystTeam(
        technical_agent=MagicMock(),
        fundamental_agent=MagicMock(),
        sentiment_agent=MagicMock(),
        news_agent=MagicMock(),
    )

    with pytest.raises(ValueError, match="分析师维度列表无效"):
        team.run_parallel(stock_code="300750", dimensions=[])

    with pytest.raises(ValueError, match="分析师维度列表无效"):
        team.run_parallel(stock_code="300750", dimensions=["macro"])  # type: ignore[list-item]


def test_partial_bundle_rejected_by_debate_and_judge(mock_facts_and_reports):
    _, (f_fact, f_rep), _, _ = mock_facts_and_reports
    partial = AnalystReportsBundle(
        stock_code="300750",
        fundamental_fact=f_fact,
        fundamental_report=f_rep,
    )

    arena = DebateArena()
    with pytest.raises(ValueError, match="四大分析师"):
        arena.conduct_debate(stock_code="300750", bundle=partial)

    judge = JudgementJudge()
    memo = DebateMemo(
        stock_code="300750",
        bullish_arguments=["基本面稳固"],
        bearish_arguments=["估值承压"],
        dominant_side="BALANCED",
        debate_verdict="多空均衡",
    )
    with pytest.raises(ValueError, match="四大分析师"):
        judge.judge(stock_code="300750", bundle=partial, debate_memo=memo)
