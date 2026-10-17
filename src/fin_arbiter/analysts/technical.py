"""技术面分析师与智能体模块。包含数据指标采掘与 LLM 认知推演。"""

from pathlib import Path

import pandas as pd
from openai import OpenAI

from fin_arbiter.core.llm import chat_completion, generate_structured_output
from fin_arbiter.analysts.schema import (
    TechnicalFact,
    TechnicalInterpretation,
    TechnicalReport,
)
from fin_arbiter.tools.chart import generate_candlestick_chart
from fin_arbiter.tools.indicators import calculate_technical_indicators
from fin_arbiter.tools.market_data import fetch_daily_kline, normalize_stock_code

TECHNICAL_ANALYST_SYSTEM_PROMPT = """你是一名资深 A 股量化与技术面分析师（Technical Analyst Agent）。
你的职责是基于系统传入的客观量化事实，输出严谨、中立、专业的形态与量价深度解读。

【核心专业准则】
1. 分析师负责解读数据和技术形态，交易决策由综合评估环节给出。
2. 多维系统化研判：
   - 趋势与均线层级：从短、中、长期多周期评估均线排列与偏离乖离率，客观区分短期波动脉冲与中长期趋势变化。
   - 量价与动量配合：结合成交量、量比与换手率验证价格波动的真实有效性，识别放量突破、缩量盘整或量价背离等特征。
   - 震荡与波动结构：结合 RSI、MACD 评估动能强弱与超买超卖；结合布林带与 ATR 评估波动率所处周期（收敛蓄势或发散扩张）。
   - 关键价位防守：客观定位近期波段支撑阻力位与形态破位警戒线。
3. 保持双向客观平衡：必须同时归纳梳理【客观偏多特征】（供多方研究员辩论参考）与【客观偏空风险特征】（供空方研究员分析风险），不预设单边立场。
4. 专注纯粹逻辑推演：聚焦于数据事实与硬核技术逻辑，无需在正文附加冗长的免责声明套话。
5. 表达与篇幅控制：言简意赅、直击要害。每个分析维度用 2-3 句精炼专业术语客观总结核心逻辑（每字段控制在 80-150 字以内），多空信号列表各提炼 2-4 条核心论据（每条 1 句话），确保结构清晰完整。
"""


class TechnicalAnalyst:
    """技术面数据采掘工作者。负责行情清洗、指标量化与K线图表生成。"""

    def __init__(self, chart_dir: str | Path = "charts") -> None:
        self.chart_dir = Path(chart_dir)

    def analyze(
        self,
        stock_code: str,
        days: int = 180,
        df: pd.DataFrame | None = None,
        generate_chart: bool = False,
    ) -> TechnicalFact:
        """执行技术面研判流水线。

        Args:
            stock_code: 股票代码（支持 600519 或 600519.SH）。
            days: 获取的历史日K线天数，默认 180 天。
            df: 可选的预取/模拟 DataFrame。若为 None 则通过网络接口获取。
            generate_chart: 是否生成并保存K线走势图，默认 False。

        Returns:
            结构化 TechnicalFact 实体。
        """
        clean_code = normalize_stock_code(stock_code)

        if df is None:
            kline_df = fetch_daily_kline(clean_code, days=days)
        else:
            kline_df = df.copy()

        chart_path: str | None = None
        if generate_chart:
            chart_path = generate_candlestick_chart(
                df=kline_df,
                stock_code=clean_code,
                output_dir=self.chart_dir,
            )

        return calculate_technical_indicators(
            df=kline_df,
            stock_code=clean_code,
            chart_path=chart_path,
        )


class TechnicalAnalystAgent:
    """技术面分析师智能体。基于客观量化事实，运用 LLM 进行结构化技术面研判与多空推演。"""

    def __init__(
        self,
        worker: TechnicalAnalyst | None = None,
        client: OpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.worker = worker or TechnicalAnalyst()
        self.client = client
        self.model_name = model_name

    def audit(
        self,
        stock_code: str,
        days: int = 180,
        df: pd.DataFrame | None = None,
        generate_chart: bool = False,
    ) -> tuple[TechnicalFact, TechnicalReport]:
        """执行端到端技术研判：采掘事实 -> LLM 批判性推演 -> 产出结构化研报。"""
        fact = self.worker.analyze(
            stock_code=stock_code,
            days=days,
            df=df,
            generate_chart=generate_chart,
        )
        report = self.reason(fact)
        return fact, report

    def reason(self, fact: TechnicalFact) -> TechnicalInterpretation:
        """基于 TechnicalFact 事实实体，调用 LLM 推演生成客观技术形态解读报告。"""
        user_prompt = (
            f"标的代码: {fact.stock_code}\n"
            f"交易日期: {fact.trade_date}\n"
            f"最新收盘价: {fact.current_price} 元\n"
            f"涨跌幅: 1日 {fact.pct_change_1d:+g}%, 5日 {fact.pct_change_5d}%, 20日 {fact.pct_change_20d}%\n"
            f"均线系统: MA5={fact.ma5}, MA10={fact.ma10}, MA20={fact.ma20}, MA60={fact.ma60}, 偏离MA20乖离率={fact.bias_ma20}%\n"
            f"均线形态定性: {fact.ma_trend}\n"
            f"成交量配合: 5日量比={fact.vol_ratio_5d}, 换手率={fact.turnover_rate}%, 量价特征={fact.volume_price_pattern}\n"
            f"震荡与动量指标: RSI-14={fact.rsi_14}, MACD信号={fact.macd_signal}, 布林带状态={fact.bollinger_status}\n"
            f"价格区间与波动: 近20日价格区间=[{fact.recent_20d_low}, {fact.recent_20d_high}]元, ATR波动率={fact.atr_14_pct}%\n"
            f"客观总结: {fact.summary}\n\n"
            "依据技术事实分析均线、量价和近20日波动，给出支撑位、阻力位与破位线；交易决策由综合评估环节给出。"
        )

        return generate_structured_output(
            system_prompt=TECHNICAL_ANALYST_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=TechnicalInterpretation,
            model_name=self.model_name,
            client=self.client,
        )

    def consult(self, fact: TechnicalFact, query: str) -> str:
        """单维度定向咨询：结合已有的客观事实快照，回答用户针对性技术面提问。"""
        user_prompt = (
            f"【标的客观技术事实】\n"
            f"标的代码: {fact.stock_code}，最新价: {fact.current_price} 元，形态: {fact.ma_trend}\n"
            f"涨跌幅: 1日 {fact.pct_change_1d:+g}%, 5日 {fact.pct_change_5d}%, 20日 {fact.pct_change_20d}%\n"
            f"均线系统: MA5={fact.ma5}, MA10={fact.ma10}, MA20={fact.ma20}, MA60={fact.ma60}, 偏离MA20乖离率={fact.bias_ma20}%\n"
            f"量能与换手: 5日量比={fact.vol_ratio_5d}, 换手率={fact.turnover_rate}%, 量价特征: {fact.volume_price_pattern}\n"
            f"通道与波动率: 布林带状态={fact.bollinger_status}, 14日ATR波动率={fact.atr_14_pct}%\n"
            f"动量指标: RSI(14)={fact.rsi_14}, MACD={fact.macd_signal}\n"
            f"价格区间: 近20日价格区间=[{fact.recent_20d_low}, {fact.recent_20d_high}]元\n"
            f"客观特征概括: {fact.summary}\n\n"
            f"【用户定向咨询提问】\n"
            f"{query}\n\n"
            "请以专业技术面分析师的身份给出客观、严谨、深度的形态解读。结合上述量化数据，从趋势位置、量价配合、动量状态与关键防守线等维度解答用户疑问，保持客观中立，不提供买卖交易建议。"
        )

        consult_system = "你是一名资深 A 股量化与技术面分析顾问。基于客观量化事实，直接、精炼回答用户提问。恪守客观中立，不提供主观交易建议。"

        return chat_completion(
            system_prompt=consult_system,
            user_prompt=user_prompt,
            model_name=self.model_name,
            client=self.client,
        )


def analyze_technical(
    stock_code: str,
    days: int = 180,
    df: pd.DataFrame | None = None,
    generate_chart: bool = False,
    chart_dir: str | Path = "charts",
) -> TechnicalFact:
    """技术面分析独立入口函数。"""
    analyst = TechnicalAnalyst(chart_dir=chart_dir)
    return analyst.analyze(
        stock_code=stock_code,
        days=days,
        df=df,
        generate_chart=generate_chart,
    )
