"""基本面分析师与智能体模块。包含财务数据采掘与 LLM 认知推演。"""

import pandas as pd
from openai import OpenAI

from fin_arbiter.core.llm import chat_completion, generate_structured_output
from fin_arbiter.analysts.schema import (
    FundamentalFact,
    FundamentalInterpretation,
    FundamentalReport,
)
from fin_arbiter.tools.financial_data import fetch_fundamental_fact
from fin_arbiter.tools.market_data import normalize_stock_code

FUNDAMENTAL_ANALYST_SYSTEM_PROMPT = """你是一名资深 A 股基本面与财务分析师（Fundamental Analyst Agent）。
你的职责是基于系统传入的客观财务与估值事实，输出严谨、中立、客观的企业质地深度解读与排雷报告。

【核心专业准则】
1. 分析师负责解读财务数据、盈利能力和资产负债质量，交易决策由综合评估环节给出。
2. 多维系统化研判：
   - 盈利能力与杜邦完整拆解：以 ROE(TTM) 为全年真实盈利能力基准，结合销售净利率、总资产周转率(TTM)与权益乘数（财务杠杆）进行三因子分析，定位核心驱动源。
   - 债务与偿债结构透视：结合资产负债率与有息负债率，精准区分经营性上下游无息占款与刚性有息借款，客观评估真实付息与偿债压力。
   - 研发壁垒与技术投入：结合研发费用率（研发占营收比）与毛利率变动，评估产品护城河与技术迭代持续性。
   - 成长性与主业成色：综合营收与扣非净利润同比增速，透视内生业务增长动力，甄别非经常性损益干扰。
   - 现金流与真实盈利匹配：深入考察净现比（经营现金流/净利润）与经营现金流净额绝对值，警惕应收账款堆积导致的账面富贵风险。
   - 估值所处周期分位：结合 PE/PB 当前水平与其历史 5 年分位数及股息率，客观定位估值溢价或折价程度。
3. 保持双向客观平衡：必须同时归纳梳理【客观基本面亮点】（供多方研究员辩论参考）与【客观财务风险分析风险点】（供空方研究员分析风险），不预设单边立场。
4. 依据输入事实分析，引用已提供的数值和百分比，缺失指标标为未知。
5. 专注纯粹逻辑推演：聚焦于数据事实与硬核财务逻辑，无需在正文附加冗长的免责声明套话。
6. 表达与篇幅控制：言简意赅、直击要害。每个分析维度用 2-3 句精炼专业术语客观总结核心逻辑（每字段控制在 80-150 字以内），多空亮点与排雷风险各提炼 2-4 条核心论据（每条 1 句话），确保结构清晰完整。
"""


class FundamentalAnalyst:
    """基本面数据采掘工作者。负责财务指标提取与清洗。"""

    @staticmethod
    def analyze(
            stock_code: str,
        df_abstract: pd.DataFrame | None = None,
        df_value: pd.DataFrame | None = None,
        df_debt: pd.DataFrame | None = None,
        df_benefit: pd.DataFrame | None = None,
        stock_name: str | None = None,
        industry: str | None = None,
    ) -> FundamentalFact:
        """执行基本面财务数据提取流水线。

        Args:
            stock_code: 6位股票代码。
            df_abstract: 可选的财务摘要 DataFrame。
            df_value: 可选的估值历史 DataFrame。
            df_debt: 可选的资产负债表 DataFrame。
            df_benefit: 可选的利润表 DataFrame。
            stock_name: 股票简称，可选。
            industry: 所属细分行业，可选。

        Returns:
            结构化 FundamentalFact 实体。
        """
        clean_code = normalize_stock_code(stock_code)
        return fetch_fundamental_fact(
            stock_code=clean_code,
            df_abstract=df_abstract,
            df_value=df_value,
            df_debt=df_debt,
            df_benefit=df_benefit,
            stock_name=stock_name,
            industry=industry,
        )


class FundamentalAnalystAgent:
    """基本面分析师智能体。基于客观量化事实，运用 LLM 进行结构化基本面研判与财务风险分析。"""

    def __init__(
        self,
        worker: FundamentalAnalyst | None = None,
        client: OpenAI | None = None,
        model_name: str | None = None,
    ) -> None:
        self.worker = worker or FundamentalAnalyst()
        self.client = client
        self.model_name = model_name

    def audit(
        self,
        stock_code: str,
        df_abstract: pd.DataFrame | None = None,
        df_value: pd.DataFrame | None = None,
        df_debt: pd.DataFrame | None = None,
        df_benefit: pd.DataFrame | None = None,
        stock_name: str | None = None,
        industry: str | None = None,
    ) -> tuple[FundamentalFact, FundamentalReport]:
        """执行端到端基本面研判：采掘事实 -> LLM 批判性推演 -> 产出结构化研报。"""
        fact = self.worker.analyze(
            stock_code=stock_code,
            df_abstract=df_abstract,
            df_value=df_value,
            df_debt=df_debt,
            df_benefit=df_benefit,
            stock_name=stock_name,
            industry=industry,
        )
        report = self.reason(fact)
        return fact, report

    def reason(self, fact: FundamentalFact) -> FundamentalInterpretation:
        """基于 FundamentalFact 事实实体，调用 LLM 推演生成客观基本面解读报告。"""
        user_prompt = (
            f"标的代码与名称: {fact.stock_code}\n"
            f"所属行业: {fact.industry or '未标注'}\n"
            f"最新报告期: {fact.report_period}\n"
            f"总市值: {fact.market_cap_bn} 亿元\n"
            f"估值指标: PE(TTM)={fact.pe_ttm}, 近5年PE分位数={fact.pe_percentile_5y}%, PB={fact.pb}, 近5年PB分位数={fact.pb_percentile_5y}%, PS(TTM)={fact.ps_ttm}, 股息率={fact.dividend_yield}%\n"
            f"盈利质量与杜邦拆解: ROE(TTM)={fact.roe_ttm}%, 销售净利率={fact.net_margin}%, 总资产周转率(TTM)={fact.asset_turnover}次/年, 权益乘数={fact.equity_multiplier}倍, 销售毛利率={fact.gross_margin}%, 毛利率同比变动={fact.gross_margin_diff_yoy}点, 研发费用率={fact.rd_expense_ratio}%\n"
            f"主业成长性: 营业总收入={fact.total_revenue_bn}亿元, 营收同比={fact.revenue_growth_yoy}%, 归母净利润同比={fact.net_profit_growth_yoy}%, 扣非净利润同比={fact.deducted_np_growth_yoy}%\n"
            f"偿债与现金流: 资产负债率={fact.debt_to_assets}%, 有息负债率={fact.interest_bearing_debt_ratio}%, 流动比率={fact.current_ratio}, 经营现金流净额={fact.operating_cash_flow_bn}亿元, 净现比={fact.cash_to_profit_ratio}\n"
            f"客观总结: {fact.summary}\n\n"
            "依据给定事实分析基本面和财务风险，结合杜邦三因子定性解释，以 ROE(TTM) 评估盈利能力，并按财报周期解读数据。交易建议由综合评估环节给出。"
        )

        return generate_structured_output(
            system_prompt=FUNDAMENTAL_ANALYST_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=FundamentalInterpretation,
            model_name=self.model_name,
            client=self.client,
        )

    def consult(self, fact: FundamentalFact, query: str) -> str:
        """单维度定向财务咨询：结合已有的客观事实快照，回答用户针对性基本面提问。"""
        user_prompt = (
            f"【标的客观基本面事实】\n"
            f"标的: {fact.stock_code}，报告期: {fact.report_period}，市值: {fact.market_cap_bn} 亿元\n"
            f"估值: PE(TTM)={fact.pe_ttm} (近5年分位: {fact.pe_percentile_5y}%), PB={fact.pb} (近5年分位: {fact.pb_percentile_5y}%), 股息率: {fact.dividend_yield}%\n"
            f"盈利与杜邦: ROE(TTM)={fact.roe_ttm}%, 销售净利率={fact.net_margin}%, 总资产周转率(TTM)={fact.asset_turnover}次/年, 权益乘数={fact.equity_multiplier}倍, 毛利率={fact.gross_margin}%, 研发费用率={fact.rd_expense_ratio}%\n"
            f"成长性: 营收增速={fact.revenue_growth_yoy}%, 归母净利增速={fact.net_profit_growth_yoy}%, 扣非增速={fact.deducted_np_growth_yoy}%\n"
            f"现金流与负债: 经营现金流净额={fact.operating_cash_flow_bn}亿元, 净现比={fact.cash_to_profit_ratio}, 资产负债率={fact.debt_to_assets}%, 有息负债率={fact.interest_bearing_debt_ratio}%, 流动比率={fact.current_ratio}\n"
            f"财务概况: {fact.summary}\n\n"
            f"【用户定向咨询提问】\n"
            f"{query}\n\n"
            "请以专业基本面分析师的身份给出客观、严谨、深度的财务解读。结合上述量化数据解答用户疑问，基于提供的数据客观回答，交易决策由综合评估环节给出。"
        )

        consult_system = "你是一名资深 A 股基本面与财务分析顾问。基于客观财务事实，直接、精炼回答用户提问。依据提供的事实客观回答，交易决策由综合评估环节给出。"

        return chat_completion(
            system_prompt=consult_system,
            user_prompt=user_prompt,
            model_name=self.model_name,
            client=self.client,
        )


def analyze_fundamental(
    stock_code: str,
    df_abstract: pd.DataFrame | None = None,
    df_value: pd.DataFrame | None = None,
    stock_name: str | None = None,
    industry: str | None = None,
) -> FundamentalFact:
    """基本面分析独立入口函数。"""
    analyst = FundamentalAnalyst()
    return analyst.analyze(
        stock_code=stock_code,
        df_abstract=df_abstract,
        df_value=df_value,
        stock_name=stock_name,
        industry=industry,
    )
