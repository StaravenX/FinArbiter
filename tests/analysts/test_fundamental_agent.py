"""Tests for FundamentalAnalystAgent."""

from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage

from fin_arbiter.core.schema import FundamentalFact, FundamentalInterpretation
from fin_arbiter.research.analysts.fundamental import FundamentalAnalystAgent


@pytest.fixture
def sample_fundamental_fact() -> FundamentalFact:
    return FundamentalFact(
        stock_code="600519 贵州茅台",
        industry="白酒",
        report_period="2026-06-30",
        market_cap_bn=16500.0,
        pe_ttm=21.5,
        pe_percentile_5y=18.5,
        pb=7.8,
        pb_percentile_5y=22.0,
        ps_ttm=9.4,
        dividend_yield=2.8,
        roe=32.5,
        roe_ttm=36.28,
        asset_turnover=0.55,
        equity_multiplier=1.18,
        gross_margin=91.8,
        gross_margin_diff_yoy=0.5,
        net_margin=50.1,
        total_revenue_bn=895.0,
        revenue_growth_yoy=10.5,
        net_profit_growth_yoy=11.2,
        deducted_np_growth_yoy=10.8,
        latest_q_deducted_np_yoy=None,
        debt_to_assets=15.2,
        current_ratio=4.2,
        interest_bearing_debt_ratio=0.0,
        operating_cash_flow_bn=450.0,
        cash_to_profit_ratio=1.15,
        rd_expense_ratio=0.8,
        summary="ROE=32.5%，毛利率91.8%，扣非增速10.8%，PE=21.5处于近5年18.5%分位，净现比1.15现金流优异。",
    )


def test_fundamental_agent_reason_mock(sample_fundamental_fact):
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "FundamentalInterpretation",
                    "args": {
                        "stock_code": "600519 贵州茅台",
                        "report_period": "2026-06-30",
                        "valuation_assessment": "PE(TTM)为21.5倍，处于近5年18.5%历史估值分位数，安全边际较为充足。",
                        "profitability_analysis": "ROE高达32.5%，销售毛利率91.8%，杜邦分析显示主要由极高产品溢价与净利率驱动。",
                        "growth_and_cash_flow": "营收与扣非净利保持约11%稳健增长，净现比1.15表明盈利全部转化为真实经营现金流。",
                        "solvency_and_debt": "资产负债率仅15.2%，流动比率4.2，无有息负债，偿债风险极低。",
                        "fundamental_strengths": [
                            "高ROE与90%+毛利率构建坚固护城河",
                            "净现比1.15现金流极其充沛",
                            "历史估值处于20%以下相对低位",
                        ],
                        "fundamental_risks": ["高端白酒商务消费场景增速有所放缓", "存货周转天数较长"],
                        "summary": "标的企业质地极其优异，资产负债表与现金流高度健康，估值具备较高性价比。",
                    },
                    "id": "call_fund",
                    "type": "tool_call",
                }
            ],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured

    agent = FundamentalAnalystAgent(model=mock_model)
    report = agent.reason(sample_fundamental_fact)

    assert isinstance(report, FundamentalInterpretation)
    assert report.stock_code == "600519 贵州茅台"
    assert "21.5" in report.valuation_assessment
    assert len(report.fundamental_strengths) == 3
    assert len(report.fundamental_risks) == 2
    assert not hasattr(report, "trading_action")
