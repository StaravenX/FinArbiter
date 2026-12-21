"""技术面分析师与智能体模块。包含数据指标采掘与 LLM 认知推演。"""

from pathlib import Path

import pandas as pd
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_openai import ChatOpenAI

from fin_arbiter.core.config import settings
from fin_arbiter.core.llm import (
    generate_structured_output,
    get_chat_model,
)
from fin_arbiter.research.analysts.schema import (
    TechnicalFact,
    TechnicalInterpretation,
    TechnicalReport,
)
from fin_arbiter.research.data.chart import generate_candlestick_chart
from fin_arbiter.research.data.indicators import calculate_technical_indicators
from fin_arbiter.research.data.market_data import fetch_daily_kline, normalize_stock_code

TECHNICAL_ANALYST_SYSTEM_PROMPT = """你是一名资深 A 股量化与技术面分析师（Technical Analyst Agent）。
你的职责是基于系统传入的客观量化事实，输出严谨、中立、专业的形态与量价深度解读。

【核心专业准则】
1. 分析师负责解读数据和技术形态，交易决策由综合评估环节给出。
2. 多维系统化研判：
   - 趋势与均线层级：从短、中、长期多周期评估均线排列与偏离乖离率，客观区分短期波动脉冲与中长期趋势变化。
   - 量价与动量配合：结合成交量、量比与换手率验证价格波动的真实有效性，识别放量突破、缩量盘整或量价背离等特征。
   - 震荡与波动结构：结合 RSI、MACD 评估动量强弱与指标所处区间；结合布林带与 ATR 评估波动率水平与扩张/收敛状态。
   - 关键价位定位：结合均线与近期历史波段高低点，客观定位支撑位、破位警戒线与上方历史阻力位；若现价处统计窗口新高且上方无历史阻力参考，直接注明无上方历史阻力，不以 ATR 外推替代历史阻力。
3. 保持双向客观平衡：分别梳理【客观偏多特征】与【客观偏空风险特征】，不预设单边立场。
4. 表达精炼客观，仅提炼有实质数据支撑的核心论据，无显著信号时可少列或留空，无需附加免责声明套话。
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
        as_of_date: str | None = None,
    ) -> TechnicalFact:
        """执行技术面研判流水线。

        Args:
            stock_code: 股票代码（支持 600519 或 600519.SH）。
            days: 获取的历史日K线天数，默认 180 天。
            df: 可选的预取/模拟 DataFrame。若为 None 则通过网络接口获取。
            generate_chart: 是否生成并保存K线走势图，默认 False。
            as_of_date: 可选的历史基准日（YYYY-MM-DD），用于严格 PIT 截断。

        Returns:
            结构化 TechnicalFact 实体。
        """
        clean_code = normalize_stock_code(stock_code)

        if df is None:
            kline_df = fetch_daily_kline(clean_code, days=days, as_of_date=as_of_date)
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
        model: BaseChatModel | ChatOpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.worker = worker or TechnicalAnalyst()
        self.model = model or get_chat_model(
            model_name=model_name or settings.quick_model,
            temperature=0.1,
        )

    def audit(
        self,
        stock_code: str,
        days: int = 180,
        df: pd.DataFrame | None = None,
        generate_chart: bool = False,
        as_of_date: str | None = None,
    ) -> tuple[TechnicalFact, TechnicalReport]:
        """执行端到端技术研判：采掘事实 -> LLM 批判性推演 -> 产出结构化研报。"""
        fact = self.worker.analyze(
            stock_code=stock_code,
            days=days,
            df=df,
            generate_chart=generate_chart,
            as_of_date=as_of_date,
        )
        report = self.reason(fact)
        return fact, report

    def reason(self, fact: TechnicalFact) -> TechnicalInterpretation:
        """基于 TechnicalFact 事实实体，调用 LLM 推演生成客观技术形态解读报告。"""
        extra_risk_lines = []
        if fact.period_high is not None and fact.drawdown_from_high_pct is not None:
            extra_risk_lines.append(
                f"窗口高点与回撤: 统计窗口最高 {fact.period_high} 元，现价距高点回撤 {fact.drawdown_from_high_pct:+.2f}%"
            )
        if fact.atr_14 is not None:
            extra_risk_lines.append(
                f"波动幅度量化: ATR(14)={fact.atr_14} 元（约占现价 {fact.atr_14_pct}%）"
            )
        if fact.weekly_kline_summary:
            extra_risk_lines.append(f"周线聚合形态: {fact.weekly_kline_summary}")
        extra_block = "\n".join(extra_risk_lines)
        extra_section = f"\n{extra_block}" if extra_block else ""
        vol_extra_parts = []
        if fact.turnover_rate_5d_avg is not None:
            vol_extra_parts.append(f"近5日均换手={fact.turnover_rate_5d_avg}%")
        if fact.weekly_volume_ratio is not None:
            vol_extra_parts.append(f"周量比(近5日/前5日)={fact.weekly_volume_ratio}")
        vol_extra_str = (", " + ", ".join(vol_extra_parts)) if vol_extra_parts else ""
        user_prompt = (
            f"标的代码: {fact.stock_code}\n"
            f"交易日期: {fact.trade_date}\n"
            f"最新收盘价: {fact.current_price} 元\n"
            f"涨跌幅: 1日 {fact.pct_change_1d:+g}%, 5日 {fact.pct_change_5d}%, 20日 {fact.pct_change_20d}%\n"
            f"均线系统: MA5={fact.ma5}, MA10={fact.ma10}, MA20={fact.ma20}, MA60={fact.ma60}, 偏离MA20乖离率={fact.bias_ma20}%\n"
            f"均线形态定性: {fact.ma_trend}\n"
            f"成交量配合: 5日量比={fact.vol_ratio_5d}, 换手率={fact.turnover_rate}%{vol_extra_str}, 量价特征={fact.volume_price_pattern}\n"
            f"震荡与动量指标: RSI-14={fact.rsi_14}, MACD信号={fact.macd_signal}, 布林带状态={fact.bollinger_status}\n"
            f"价格区间与波动: 近20日价格区间=[{fact.recent_20d_low}, {fact.recent_20d_high}]元, ATR波动率={fact.atr_14_pct}%{extra_section}\n"
            f"客观总结: {fact.summary}\n\n"
            "依据技术事实分析均线、量价与波动结构，给出客观支撑位、阻力位与破位线；交易决策由综合评估环节给出。"
        )

        return generate_structured_output(
            system_prompt=TECHNICAL_ANALYST_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=TechnicalInterpretation,
            model=self.model,
        )
