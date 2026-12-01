"""Tests for financial_data tools."""

import pandas as pd
import pytest

from fin_arbiter.core.schema import FundamentalFact
from fin_arbiter.research.data.financial_data import (
    _parse_amount_bn,
    _parse_percentage,
    fetch_fundamental_fact,
)


def _make_mock_financial_abstract() -> pd.DataFrame:
    """构造5个季度的模拟同花顺财务摘要。"""
    records = []
    periods = [
        "2025-06-30",
        "2025-09-30",
        "2025-12-31",
        "2026-03-31",
        "2026-06-30",
    ]
    for i, p in enumerate(periods):
        records.append(
            {
                "报告期": p,
                "净利润": f"{200 + i * 20}亿",
                "净利润同比增长率": f"{10 + i * 2}%",
                "扣非净利润": f"{195 + i * 20}亿",
                "扣非净利润同比增长率": f"{9 + i * 2}%",
                "营业总收入": f"{500 + i * 50}亿",
                "营业总收入同比增长率": f"{12 + i}%",
                "基本每股收益": "2.50",
                "每股净资产": "15.00",
                "每股资本公积金": "3.00",
                "每股未分配利润": "10.00",
                "每股经营现金流": "3.10",
                "销售净利率": "40.00%",
                "销售毛利率": f"{88 + i}%",
                "净资产收益率": f"{18 + i}%",
                "净资产收益率-摊薄": "17.5%",
                "营业周期": "120",
                "存货周转率": "0.5",
                "存货周转天数": "200",
                "应收账款周转天数": "15",
                "流动比率": "3.50",
                "速动比率": "2.80",
                "保守速动比率": "2.50",
                "产权比率": "0.20",
                "资产负债率": "16.50%",
            }
        )
    return pd.DataFrame(records)


def _make_mock_valuation() -> pd.DataFrame:
    """构造模拟东方财富估值历史。"""
    records = []
    dates = pd.date_range("2022-01-01", periods=100, freq="D").strftime("%Y-%m-%d").tolist()
    for i, d in enumerate(dates):
        records.append(
            {
                "数据日期": d,
                "当日收盘价": 100.0 + i,
                "当日涨跌幅": 1.0,
                "总市值": 120000000000.0 + i * 1e8,
                "流通市值": 120000000000.0,
                "总股本": 1000000000.0,
                "流通股本": 1000000000.0,
                "PE(TTM)": 20.0 + (i % 10),
                "PE(静)": 22.0,
                "市净率": 3.0 + (i % 5) * 0.2,
                "PEG值": 1.5,
                "市现率": 15.0,
                "市销率": 6.0,
            }
        )
    return pd.DataFrame(records)


def _make_mock_debt() -> pd.DataFrame:
    """构造模拟同花顺资产负债表（最新期位于第 0 行）。"""
    return pd.DataFrame([
        {
            "报告期": "2026-06-30",
            "*资产合计": "3000亿",
            "*负债合计": "450亿",
            "短期借款": "10亿",
            "长期借款": "20亿",
            "应付债券": "0亿",
            "一年内到期的非流动负债": "5亿",
        }
    ])


def _make_mock_benefit() -> pd.DataFrame:
    """构造模拟同花顺利润表（最新期位于第 0 行）。"""
    return pd.DataFrame([
        {
            "报告期": "2026-06-30",
            "研发费用": "35亿",
        }
    ])


def test_helper_parsers():
    assert _parse_amount_bn("120.50亿") == 120.50
    assert _parse_amount_bn("3.5万亿") == 35000.0
    assert _parse_amount_bn("5000万") == 0.5
    assert _parse_amount_bn(500000000) == 5.0
    assert _parse_amount_bn(None) is None
    assert _parse_amount_bn(False) is None

    assert _parse_percentage("15.6%") == 15.6
    assert _parse_percentage("15.6") == 15.6
    assert _parse_percentage(None) is None


def test_fetch_fundamental_fact_mock():
    df_abs = _make_mock_financial_abstract()
    df_val = _make_mock_valuation()
    df_debt = _make_mock_debt()
    df_benefit = _make_mock_benefit()

    fact = fetch_fundamental_fact(
        stock_code="600519",
        df_abstract=df_abs,
        df_value=df_val,
        df_debt=df_debt,
        df_benefit=df_benefit,
        stock_name="贵州茅台",
        industry="白酒",
    )

    assert isinstance(fact, FundamentalFact)
    assert "600519" in fact.stock_code
    assert fact.report_period == "2026-06-30"
    assert fact.pe_ttm_source == "传入数据"
    assert fact.pe_ttm_date == df_val.iloc[-1]["数据日期"]
    assert fact.roe == 22.0
    assert fact.gross_margin == 92.0
    assert fact.gross_margin_diff_yoy == 4.0
    assert fact.revenue_growth_yoy == 16.0
    assert fact.deducted_np_growth_yoy == 17.0
    assert fact.debt_to_assets == 16.5
    assert fact.cash_to_profit_ratio == round(3.10 / 2.50, 2)
    assert fact.market_cap_bn is not None
    assert fact.pe_ttm is not None
    assert fact.pe_percentile_5y is not None

    # 杜邦拆解与负债结构指标断言
    assert fact.roe_ttm == round(fact.pb / fact.pe_ttm * 100.0, 2)
    assert fact.equity_multiplier == round(1.0 / (1.0 - fact.debt_to_assets / 100.0), 2)
    assert fact.interest_bearing_debt_ratio == round((10.0 + 20.0 + 5.0) / 3000.0 * 100.0, 2)
    assert fact.rd_expense_ratio == round(35.0 / 700.0 * 100.0, 2)
    assert fact.asset_turnover is not None
    assert "ROE(TTM)=" in fact.summary
    assert "有息负债率=" in fact.summary
    assert "研发费用率=" in fact.summary
    assert "杜邦三因子:" in fact.summary


def test_fetch_fundamental_fact_empty_raises():
    with pytest.raises(ValueError, match="未检索到"):
        fetch_fundamental_fact(
            stock_code="600519",
            df_abstract=pd.DataFrame(),
            df_value=pd.DataFrame(),
        )


def test_fetch_fundamental_fact_merges_iwencai_enrichment(monkeypatch):
    """验证在线拉取路径下合并同花顺行业 PE 中位数、一致预期与股东主营信息。"""
    import fin_arbiter.research.data.financial_data as fin_mod

    monkeypatch.setattr(fin_mod.iwencai_client, "_explicit_api_key", "test-key")
    monkeypatch.setattr(
        fin_mod.iwencai_client,
        "fetch_fundamental_enrichment",
        lambda code: {
            "industry": "通信设备",
            "industry_pe_median": 38.52,
            "consensus_summary": "国盛证券(2026-11-20) 评级:维持买入",
            "governance_and_business": "股东总户数 237,107 户；主营产品: 高速光通信模块",
        },
    )
    monkeypatch.setattr(
        fin_mod.ak,
        "stock_financial_abstract_ths",
        lambda symbol, indicator="按报告期": _make_mock_financial_abstract(),
    )
    monkeypatch.setattr(fin_mod.ak, "stock_value_em", lambda symbol: _make_mock_valuation())
    monkeypatch.setattr(
        fin_mod.ak,
        "stock_financial_debt_ths",
        lambda symbol, indicator="按报告期": _make_mock_debt(),
    )
    monkeypatch.setattr(
        fin_mod.ak,
        "stock_financial_benefit_ths",
        lambda symbol, indicator="按报告期": _make_mock_benefit(),
    )
    monkeypatch.setattr(fin_mod, "_extract_dividend_yield", lambda code: 0.45)

    fact = fetch_fundamental_fact(stock_code="300308")

    assert fact.industry == "通信设备"
    assert fact.industry_pe_median == 38.52
    assert "国盛证券" in (fact.consensus_summary or "")
    assert "237,107 户" in (fact.governance_and_business or "")
    assert "行业PE中位数=38.52" in fact.summary
