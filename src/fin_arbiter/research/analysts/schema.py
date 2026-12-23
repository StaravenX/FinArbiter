"""分析师事实与解读领域模型定义。"""

from typing import Literal

from pydantic import BaseModel, Field

AnalystDimension = Literal["technical", "fundamental", "sentiment", "news"]
ALL_ANALYST_DIMENSIONS: tuple[AnalystDimension, ...] = (
    "technical",
    "fundamental",
    "sentiment",
    "news",
)


class FundamentalFact(BaseModel):
    """基本面客观事实提炼。涵盖基础信息、估值分位、成长性与资产质量。"""

    stock_code: str = Field(description="股票代码与名称")
    industry: str | None = Field(default=None, description="所属细分行业")
    report_period: str | None = Field(default=None, description="最新财报期，如 '2026Q3'")
    market_cap_bn: float | None = Field(default=None, description="总市值(亿元)")

    pe_ttm: float | None = Field(default=None, description="市盈率TTM")
    pe_ttm_source: str | None = None
    pe_ttm_date: str | None = None
    pe_percentile_5y: float | None = Field(default=None, description="近5年PE分位数(%)")
    pb: float | None = Field(default=None, description="市净率PB")
    pb_percentile_5y: float | None = Field(default=None, description="近5年PB分位数(%)")
    ps_ttm: float | None = Field(default=None, description="市销率TTM(成长股或亏损股参考)")
    dividend_yield: float | None = Field(default=None, description="近1年股息率(%)")

    roe: float | None = Field(default=None, description="净资产收益率ROE(%)")
    roe_ttm: float | None = Field(default=None, description="净资产收益率ROE TTM(%)")
    asset_turnover: float | None = Field(default=None, description="总资产周转率TTM(次/年)")
    equity_multiplier: float | None = Field(default=None, description="权益乘数(杠杆倍数)")
    gross_margin: float | None = Field(default=None, description="销售毛利率(%)")
    gross_margin_diff_yoy: float | None = Field(default=None, description="毛利率同比变动点位")
    net_margin: float | None = Field(default=None, description="销售净利率(%)")

    total_revenue_bn: float | None = Field(default=None, description="营业总收入(亿元)")
    revenue_growth_yoy: float | None = Field(default=None, description="营收同比增速(%)")
    net_profit_growth_yoy: float | None = Field(default=None, description="归母净利润同比增速(%)")
    deducted_np_growth_yoy: float | None = Field(default=None, description="扣非净利润同比增速(%)")
    latest_q_deducted_np_yoy: float | None = Field(default=None, description="单季扣非净利润同比增速(%)")

    debt_to_assets: float | None = Field(default=None, description="资产负债率(%)")
    current_ratio: float | None = Field(default=None, description="流动比率(短期偿债能力)")
    interest_bearing_debt_ratio: float | None = Field(default=None, description="有息负债率(%)")
    operating_cash_flow_bn: float | None = Field(default=None, description="经营现金流净额(亿元)")
    cash_to_profit_ratio: float | None = Field(default=None, description="净现比(经营现金流/净利润)")

    rd_expense_ratio: float | None = Field(default=None, description="研发费用占营收比(%)")
    industry_pe_median: float | None = Field(default=None, description="所属行业市盈率中位数")
    earnings_preview: str | None = Field(default=None, description="最新业绩预告或业绩快报摘要")
    consensus_summary: str | None = Field(default=None, description="机构一致预期与目标价/盈利预测摘要")
    governance_and_business: str | None = Field(default=None, description="股东户数变动与主营业务经营补充")
    summary: str = Field(description="客观财务事实与排雷提炼")


class FundamentalInterpretation(BaseModel):
    """基本面分析师深度解读与排雷报告。提供客观分析，交易决策由综合评估环节给出。"""

    stock_code: str = Field(description="股票代码与名称")
    report_period: str = Field(description="参考财报期")
    valuation_assessment: str = Field(description="估值水平客观评估(结合历史分位与行业特性)")
    profitability_analysis: str = Field(description="盈利能力与杜邦拆解分析(ROE驱动力剖析)")
    growth_and_cash_flow: str = Field(description="主业成长性与现金流成色(含净现比健康度)")
    solvency_and_debt: str = Field(description="偿债能力与负债结构评估")
    fundamental_strengths: list[str] = Field(description="基本面核心优势亮点列表(供多头辩论参考)")
    fundamental_risks: list[str] = Field(description="基本面瑕疵与财务风险分析风险点列表(供空头辩论分析风险)")
    summary: str = Field(default="", description="基本面综合客观研判与质地定性总结")


FundamentalReport = FundamentalInterpretation


class TechnicalFact(BaseModel):
    """技术面量化分析师客观事实。提炼自 K 线均线、量价动量与摆动指标。"""

    stock_code: str = Field(description="股票代码")
    trade_date: str = Field(description="交易日(YYYY-MM-DD)")
    current_price: float = Field(description="最新收盘价")

    pct_change_1d: float = Field(description="当日涨跌幅(%)")
    pct_change_5d: float | None = Field(default=None, description="近5日涨跌幅(%)")
    pct_change_20d: float | None = Field(default=None, description="近20日涨跌幅(%)")

    ma5: float = Field(description="5日均线")
    ma10: float | None = Field(default=None, description="10日均线")
    ma20: float = Field(description="20日均线")
    ma60: float | None = Field(default=None, description="60日均线")
    bias_ma20: float | None = Field(default=None, description="MA20乖离率(%)")
    ma_trend: str = Field(description="均线排列形态")

    turnover_rate: float | None = Field(default=None, description="当日换手率(%)")
    turnover_rate_5d_avg: float | None = Field(default=None, description="近5日平均换手率(%)")
    vol_ratio_5d: float | None = Field(default=None, description="5日量比")
    weekly_volume_ratio: float | None = Field(default=None, description="近5日成交量相对前5日成交量比值")
    weekly_kline_summary: str | None = Field(default=None, description="近1周及近4周周K线聚合形态摘要")
    volume_price_pattern: str | None = Field(default=None, description="量价配合特征")

    rsi_14: float = Field(description="14日RSI")
    macd_signal: str = Field(description="MACD信号")
    bollinger_status: str | None = Field(default=None, description="布林带位置与开口状态")

    recent_20d_low: float | None = Field(default=None, description="近20日最低价")
    recent_20d_high: float | None = Field(default=None, description="近20日最高价")
    period_high: float | None = Field(default=None, description="统计窗口内最高价")
    drawdown_from_high_pct: float | None = Field(default=None, description="现价距窗口高点回撤百分比(%)")
    atr_14: float | None = Field(default=None, description="14日ATR绝对值(元)")
    atr_14_pct: float | None = Field(default=None, description="14日ATR占现价百分比(%)")

    chart_path: str | None = Field(default=None, description="K线图本地路径")
    summary: str = Field(description="客观量化技术形态总结")


class TechnicalInterpretation(BaseModel):
    """技术面分析师形态深度解读报告。提供客观分析，交易决策由综合评估环节给出。"""

    stock_code: str = Field(description="股票代码")
    trade_date: str = Field(description="基准交易日")
    trend_state: str = Field(description="客观趋势形态定位(如: 下跌后修复性反弹/震荡筑底/多头排列)")
    volume_price_analysis: str = Field(description="量价配合与量能健康度客观剖析")
    bullish_signals: list[str] = Field(description="客观偏多特征列表(供多方辩论参考)")
    bearish_signals: list[str] = Field(description="客观偏空特征列表(供空方辩论参考)")
    key_supports: list[float] = Field(default_factory=list, description="关键客观支撑价位列表")
    key_resistances: list[float] = Field(default_factory=list, description="关键客观历史阻力价位列表（上方无历史阻力参考时留空）")
    breakdown_level: float | None = Field(default=None, description="形态破位关键警戒线")
    summary: str = Field(default="", description="技术面形态与量化特征专业解读详述")


TechnicalReport = TechnicalInterpretation


class SentimentFact(BaseModel):
    """情绪分析师客观事实。提炼自主力散户资金、两融龙虎榜与情绪温度。"""

    stock_code: str = Field(description="股票代码")
    trade_date: str = Field(description="交易日(YYYY-MM-DD)")

    main_net_inflow_1d: float | None = Field(default=None, description="当日主力净流入(万元)")
    main_net_inflow_3d: float | None = Field(default=None, description="近3日主力净流入(万元)")
    main_inflow_pct_3d: float | None = Field(default=None, description="近3日主力净流入占成交额比例(%)")
    retail_net_inflow_3d: float | None = Field(default=None, description="近3日散户净流入(万元)")
    main_net_inflow_5d: float | None = Field(default=None, description="近5日主力净流入(万元)")
    main_inflow_pct_5d: float | None = Field(default=None, description="近5日主力净流入占成交额均值比例(%)")
    main_inflow_days_5d: int | None = Field(default=None, description="近5日主力净流入天数(0-5)")
    main_net_inflow_20d: float | None = Field(default=None, description="近20日主力净流入(万元)")

    margin_net_buy_3d: float | None = Field(default=None, description="近3日融资净买入(万元)")
    margin_net_buy_5d: float | None = Field(default=None, description="近5日融资净买入(万元)")
    margin_net_buy_20d: float | None = Field(default=None, description="近20日融资净买入(万元)")
    lhb_summary: str | None = Field(default=None, description="近期龙虎榜席位特征")

    hot_rank: int | None = Field(default=None, description="全市场人气排名")
    hot_rank_change: int | None = Field(default=None, description="人气排名较昨日变动")
    sector_sentiment: str | None = Field(default=None, description="所属板块资金与情绪状态")
    market_sentiment: str = Field(default="NEUTRAL", description="大盘整体情绪状态")

    summary: str = Field(description="客观资金与情绪动向总结")


class SentimentInterpretation(BaseModel):
    """资金与情绪分析师深度解读报告。提供客观分析，交易决策由综合评估环节给出。"""

    stock_code: str = Field(description="股票代码")
    trade_date: str = Field(description="基准交易日")
    main_force_intent: str = Field(description="主力资金流向特征与操盘意图解析(含大单/超大单动向及建仓/减持倾向)")
    retail_divergence: str = Field(description="散户资金博弈与多空剪刀差研判(主力与散户行为是否背离)")
    market_heat_cycle: str = Field(description="情绪周期与市场热度定位(结合人气排名、板块情绪与联动效应)")
    bullish_signals: list[str] = Field(description="客观偏多特征列表(供多方辩论参考)")
    bearish_signals: list[str] = Field(description="客观偏空风险特征列表(供空方辩论分析风险)")
    summary: str = Field(default="", description="资金博弈与情绪面综合客观解读详述")


SentimentReport = SentimentInterpretation


class NewsFact(BaseModel):
    """新闻宏观分析师客观事实。提炼自权威新闻、行业政策、公告与未来事件。"""

    stock_code: str = Field(description="股票代码")
    as_of_date: str = Field(description="统计基准日(YYYY-MM-DD)")

    headline_summaries: list[str] = Field(default_factory=list, description="近期核心新闻摘要")
    official_announcements: list[str] = Field(default_factory=list, description="近期官方公告摘要")
    industry_macro_events: list[str] = Field(default_factory=list, description="行业与宏观政策事件")
    upcoming_calendar_events: list[str] = Field(default_factory=list, description="未来待发生重大事件节点")
    global_market_snapshot: list[str] = Field(
        default_factory=list, description="核心外盘基准指数最新涨跌快照"
    )
    global_macro_flashes: list[str] = Field(
        default_factory=list, description="7×24 全球财经最新快讯流"
    )
    summary: str = Field(description="客观消息面与政策总结")


class NewsInterpretation(BaseModel):
    """消息与宏观政策分析师深度解读报告。提供客观分析，交易决策由综合评估环节给出。"""

    stock_code: str = Field(description="股票代码")
    as_of_date: str = Field(description="基准交易日")
    macro_policy_impact: str = Field(description="宏观环境与行业政策导向影响评估(产业支持、周期定位等)")
    company_announcement_impact: str = Field(description="公司核心公告与动态事件实质影响剖析(经营协同、资产运作等)")
    catalysts_and_risks: str = Field(description="短期催化剂落地与中长期潜在排雷隐患剖析")
    bullish_signals: list[str] = Field(description="客观偏多特征列表(供多方辩论参考)")
    bearish_signals: list[str] = Field(description="客观偏空风险特征列表(供空方辩论分析风险)")
    summary: str = Field(default="", description="消息面与宏观政策综合客观研判详述")


NewsReport = NewsInterpretation


class AnalystReportsBundle(BaseModel):
    """分析师事实与研报聚合体。支持全量四席或按需局部维度采掘。"""

    stock_code: str = Field(description="股票代码")
    technical_fact: TechnicalFact | None = Field(default=None, description="技术面量化事实")
    technical_report: TechnicalInterpretation | None = Field(default=None, description="技术面解读报告")
    fundamental_fact: FundamentalFact | None = Field(default=None, description="基本面财务事实")
    fundamental_report: FundamentalInterpretation | None = Field(default=None, description="基本面解读报告")
    sentiment_fact: SentimentFact | None = Field(default=None, description="资金情绪事实")
    sentiment_report: SentimentInterpretation | None = Field(default=None, description="资金情绪解读报告")
    news_fact: NewsFact | None = Field(default=None, description="消息舆情事实")
    news_report: NewsInterpretation | None = Field(default=None, description="消息舆情解读报告")
    elapsed_times: dict[str, float] = Field(default_factory=dict, description="各分析师执行耗时(秒)")
    total_elapsed: float = Field(default=0.0, description="并发执行总耗时(秒)")
