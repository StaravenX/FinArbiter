"""核心数据契约与数据模型定义。"""

from datetime import datetime
from enum import Enum
from typing import Self

from pydantic import BaseModel, Field, model_validator
from pydantic.json_schema import SkipJsonSchema


class RatingAction(str, Enum):
    """投资评级与交易动作枚举。"""

    STRONG_BUY = "STRONG_BUY"  # 强烈买入
    BUY = "BUY"  # 买入
    WATCH = "WATCH"  # 空仓观望
    HOLD = "HOLD"  # 持股观望
    REDUCE = "REDUCE"  # 减持
    HIGH_RISK_AVOID = "HIGH_RISK_AVOID"  # 风险规避


class FundamentalFact(BaseModel):
    """基本面客观事实提炼。涵盖基础信息、估值分位、成长性与资产质量。"""

    # 基础与行业信息
    stock_code: str = Field(description="股票代码与名称")
    industry: str | None = Field(default=None, description="所属细分行业")
    report_period: str | None = Field(default=None, description="最新财报期，如 '2026Q3'")
    market_cap_bn: float | None = Field(default=None, description="总市值(亿元)")

    # 估值与分红
    pe_ttm: float | None = Field(default=None, description="市盈率TTM")
    pe_percentile_5y: float | None = Field(default=None, description="近5年PE分位数(%)")
    pb: float | None = Field(default=None, description="市净率PB")
    pb_percentile_5y: float | None = Field(default=None, description="近5年PB分位数(%)")
    ps_ttm: float | None = Field(default=None, description="市销率TTM(成长股或亏损股参考)")
    dividend_yield: float | None = Field(default=None, description="近1年股息率(%)")

    # 盈利能力与杜邦拆解
    roe: float | None = Field(default=None, description="净资产收益率ROE(%)")
    roe_ttm: float | None = Field(default=None, description="净资产收益率ROE TTM(%)")
    asset_turnover: float | None = Field(default=None, description="总资产周转率TTM(次/年)")
    equity_multiplier: float | None = Field(default=None, description="权益乘数(杠杆倍数)")
    gross_margin: float | None = Field(default=None, description="销售毛利率(%)")
    gross_margin_diff_yoy: float | None = Field(default=None, description="毛利率同比变动点位")
    net_margin: float | None = Field(default=None, description="销售净利率(%)")

    # 成长性
    total_revenue_bn: float | None = Field(default=None, description="营业总收入(亿元)")
    revenue_growth_yoy: float | None = Field(default=None, description="营收同比增速(%)")
    net_profit_growth_yoy: float | None = Field(default=None, description="归母净利润同比增速(%)")
    deducted_np_growth_yoy: float | None = Field(default=None, description="扣非净利润同比增速(%)")
    latest_q_deducted_np_yoy: float | None = Field(default=None, description="单季扣非净利润同比增速(%)")

    # 偿债与现金流
    debt_to_assets: float | None = Field(default=None, description="资产负债率(%)")
    current_ratio: float | None = Field(default=None, description="流动比率(短期偿债能力)")
    interest_bearing_debt_ratio: float | None = Field(default=None, description="有息负债率(%)")
    operating_cash_flow_bn: float | None = Field(default=None, description="经营现金流净额(亿元)")
    cash_to_profit_ratio: float | None = Field(default=None, description="净现比(经营现金流/净利润)")

    # 研发与总结
    rd_expense_ratio: float | None = Field(default=None, description="研发费用占营收比(%)")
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

    # 基础行情
    stock_code: str = Field(description="股票代码")
    trade_date: str = Field(description="交易日(YYYY-MM-DD)")
    current_price: float = Field(description="最新收盘价")

    # 涨跌动量
    pct_change_1d: float = Field(description="当日涨跌幅(%)")
    pct_change_5d: float | None = Field(default=None, description="近5日涨跌幅(%)")
    pct_change_20d: float | None = Field(default=None, description="近20日涨跌幅(%)")

    # 均线系统
    ma5: float = Field(description="5日均线")
    ma10: float | None = Field(default=None, description="10日均线")
    ma20: float = Field(description="20日均线")
    ma60: float | None = Field(default=None, description="60日均线")
    bias_ma20: float | None = Field(default=None, description="MA20乖离率(%)")
    ma_trend: str = Field(description="均线排列形态")

    # 量价配合
    turnover_rate: float | None = Field(default=None, description="当日换手率(%)")
    vol_ratio_5d: float | None = Field(default=None, description="5日量比")
    volume_price_pattern: str | None = Field(default=None, description="量价配合特征")

    # 技术指标
    rsi_14: float = Field(description="14日RSI")
    macd_signal: str = Field(description="MACD信号")
    bollinger_status: str | None = Field(default=None, description="布林带位置与开口状态")

    # 价格区间与波动
    recent_20d_low: float | None = Field(default=None, description="近20日最低价")
    recent_20d_high: float | None = Field(default=None, description="近20日最高价")
    atr_14_pct: float | None = Field(default=None, description="14日ATR占现价百分比(%)")

    @property
    def support_price(self) -> float | None:
        return self.recent_20d_low

    @property
    def resistance_price(self) -> float | None:
        return self.recent_20d_high

    # 图表与总结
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
    key_resistances: list[float] = Field(default_factory=list, description="关键客观阻力价位列表")
    breakdown_level: float | None = Field(default=None, description="形态破位关键警戒线")
    summary: str = Field(default="", description="技术面形态与量化特征专业解读详述")


# 类型别名
TechnicalReport = TechnicalInterpretation


class SentimentFact(BaseModel):
    """情绪分析师客观事实。提炼自主力散户资金、两融龙虎榜与情绪温度。"""

    stock_code: str = Field(description="股票代码")
    trade_date: str = Field(description="交易日(YYYY-MM-DD)")

    # 资金流向
    main_net_inflow_1d: float | None = Field(default=None, description="当日主力净流入(万元)")
    main_net_inflow_3d: float | None = Field(default=None, description="近3日主力净流入(万元)")
    main_inflow_pct_3d: float | None = Field(default=None, description="近3日主力净流入占成交额比例(%)")
    retail_net_inflow_3d: float | None = Field(default=None, description="近3日散户净流入(万元)")

    # 杠杆与席位
    margin_net_buy_3d: float | None = Field(default=None, description="近3日融资净买入(万元)")
    lhb_summary: str | None = Field(default=None, description="近期龙虎榜席位特征")

    # 情绪指标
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


# 类型别名
SentimentReport = SentimentInterpretation


class NewsFact(BaseModel):
    """新闻宏观分析师客观事实。提炼自权威新闻、行业政策、公告与未来事件。"""

    stock_code: str = Field(description="股票代码")
    as_of_date: str = Field(description="统计基准日(YYYY-MM-DD)")

    # 资讯与公告
    headline_summaries: list[str] = Field(default_factory=list, description="近期核心新闻摘要")
    official_announcements: list[str] = Field(default_factory=list, description="近期官方公告摘要")
    industry_macro_events: list[str] = Field(default_factory=list, description="行业与宏观政策事件")

    # 催化与排雷
    positive_catalysts: list[str] = Field(default_factory=list, description="正面利好事件")
    risk_warnings: list[str] = Field(default_factory=list, description="负面警示事件")
    upcoming_calendar_events: list[str] = Field(default_factory=list, description="未来待发生重大事件节点")

    # 标志位与总结
    has_positive_catalyst: bool = Field(default=False, description="是否存在重大正面利好")
    has_risk_warning: bool = Field(default=False, description="是否存在重大风险警示")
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


# 类型别名
NewsReport = NewsInterpretation


class DebateMemo(BaseModel):
    """多空分析备忘录。记录多空观点、共识、分歧焦点与胜负倾向。"""

    stock_code: str = Field(description="股票代码")
    bullish_arguments: list[str] = Field(description="多方核心看多论据")
    bearish_arguments: list[str] = Field(description="空方风险分析")
    consensus_strengths: list[str] = Field(default_factory=list, description="双方公认的核心优势")
    consensus_risk_factors: list[str] = Field(default_factory=list, description="双方公认的核心风险点")
    key_disagreements: list[str] = Field(default_factory=list, description="多空双方核心博弈焦点")
    dominant_side: str = Field(description="论据更占优的一方: BULL_DOMINANT / BEAR_DOMINANT / BALANCED")
    invalidation_triggers: list[str] = Field(default_factory=list, description="核心逻辑证伪条件")
    debate_verdict: str = Field(description="辩论总结与胜负判定")


class DebateRound(BaseModel):
    """单轮多空对话记录。"""

    round_num: int = Field(description="辩论轮次")
    bull_statement: str = Field(description="多方立论或答辩")
    bear_statement: str = Field(description="空方分析风险或反驳")


class FullDebateRecord(BaseModel):
    """多空分析记录。包含全轮次交锋与结构化备忘录。"""

    stock_code: str = Field(description="股票代码")
    rounds: list[DebateRound] = Field(default_factory=list, description="多轮交锋对话列表")
    memo: DebateMemo = Field(description="结构化辩论备忘录")


class StockHoldingContext(BaseModel):
    """个股持仓与账户上下文。"""

    stock_code: str = Field(description="股票代码")
    stock_name: str | None = Field(default=None, description="股票名称")
    is_holding: bool = Field(default=False, description="是否为存量持仓标的")
    cost_price: float = Field(default=0.0, description="持仓成本均价")
    holding_shares: int = Field(default=0, description="持仓股数")
    unrealized_pnl_pct: float = Field(default=0.0, description="当前浮动盈亏百分比")


class FinalArbitrationDecision(BaseModel):
    """投资评估结果与风控评估结果。包含评级、交易区间、盈亏比与风控止损。"""

    stock_code: str = Field(description="股票代码")
    current_price: float = Field(description="当前最新价")

    # 风控一票否决
    is_vetoed: bool = Field(default=False, description="是否触发风控一票否决")
    veto_reason: str | None = Field(default=None, description="触发一票否决的具体原因")

    # 评级与周期
    rating: RatingAction = Field(description="最终投资评级")
    holding_horizon: str = Field(
        default="MEDIUM_TERM", description="建议持仓周期: SHORT_TERM / MEDIUM_TERM / LONG_TERM"
    )
    confidence_score: int = Field(default=50, ge=0, le=100, description="决议置信度评分(0-100)")

    # 交易价格计划
    entry_price_low: float | None = Field(default=None, description="建议建仓区间下沿")
    entry_price_high: float | None = Field(default=None, description="建议建仓区间上沿")
    target_profit_price: float | None = Field(default=None, description="目标止盈价")
    exit_price_low: float | None = Field(default=None, description="建议减仓区间下沿")
    exit_price_high: float | None = Field(default=None, description="建议减仓区间上沿")
    stop_loss_price: float | None = Field(default=None, description="防守止损价")
    risk_reward_ratio: float | None = Field(default=None, description="预期盈亏比")

    # 仓位与执行摘要
    recommended_position_pct: float = Field(
        default=0.0, ge=0.0, le=100.0, description="建议仓位百分比(0-100)"
    )
    position_sizing_rationale: str = Field(default="", description="仓位配置与执行说明")
    executive_summary: str = Field(description="最终投资决议摘要")

    timestamp: SkipJsonSchema[datetime] = Field(default_factory=datetime.now)

    @model_validator(mode="after")
    def enforce_risk_and_price_consistency(self) -> Self:
        # 1. 如果触发一票否决或高危规避，强制清零建议仓位与建仓区间
        if self.is_vetoed or self.rating == RatingAction.HIGH_RISK_AVOID:
            self.rating = RatingAction.HIGH_RISK_AVOID
            self.recommended_position_pct = 0.0
            self.entry_price_low = None
            self.entry_price_high = None

        # 保证价格区间满足 low <= high
        if (
            self.entry_price_low is not None
            and self.entry_price_high is not None
            and self.entry_price_low > self.entry_price_high
        ):
            self.entry_price_low, self.entry_price_high = (
                self.entry_price_high,
                self.entry_price_low,
            )
        if (
            self.exit_price_low is not None
            and self.exit_price_high is not None
            and self.exit_price_low > self.exit_price_high
        ):
            self.exit_price_low, self.exit_price_high = (
                self.exit_price_high,
                self.exit_price_low,
            )
        return self


class AnalystReportsBundle(BaseModel):
    """四大分析师事实与研报聚合体。包含初审全景底稿与各分析师耗时统计。"""

    stock_code: str = Field(description="股票代码")
    technical_fact: TechnicalFact = Field(description="技术面量化事实")
    technical_report: TechnicalInterpretation = Field(description="技术面解读报告")
    fundamental_fact: FundamentalFact = Field(description="基本面财务事实")
    fundamental_report: FundamentalInterpretation = Field(description="基本面解读报告")
    sentiment_fact: SentimentFact = Field(description="资金情绪事实")
    sentiment_report: SentimentInterpretation = Field(description="资金情绪解读报告")
    news_fact: NewsFact = Field(description="消息舆情事实")
    news_report: NewsInterpretation = Field(description="消息舆情解读报告")
    elapsed_times: dict[str, float] = Field(default_factory=dict, description="各分析师执行耗时(秒)")
    total_elapsed: float = Field(default=0.0, description="并发执行总耗时(秒)")


class ArbitrationResult(BaseModel):
    """投资研究全流程综合评估结果。涵盖初审事实底稿、多空分析辩论实录与综合评估结果。"""

    stock_code: str = Field(description="股票代码")
    bundle: AnalystReportsBundle = Field(description="四维分析师研报聚合底稿")
    debate_record: FullDebateRecord = Field(description="多空分析实录与备忘录")
    decision: FinalArbitrationDecision = Field(description="投资与风险评估结果")
    holding_context: StockHoldingContext = Field(description="标的账户持仓上下文")
    stage_elapsed: dict[str, float] = Field(default_factory=dict, description="各审级阶段耗时(秒)")
    total_elapsed: float = Field(default=0.0, description="全流程执行总耗时(秒)")