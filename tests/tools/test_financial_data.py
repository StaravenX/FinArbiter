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


def test_fetch_fundamental_fact_from_ftshare_and_hithink(monkeypatch):
    """验证在线路径融合 FtShare 三大报表/5年估值/分红 与同花顺五类预计算指标。"""
    import fin_arbiter.research.data.financial_data as fin_mod

    monkeypatch.setattr(fin_mod.ftshare_client, "_explicit_api_key", "ft-key")
    monkeypatch.setattr(fin_mod.hithink_client, "_explicit_api_key", "ht-key")
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_financial_statements",
        lambda code, as_of_date=None: {
            "income": [
                {
                    "year": 2026,
                    "report_type": "q3",
                    "publish_date": "2026-10-30",
                    "t_revenue": "69547000000",
                    "cost": "37280000000",
                    "parcomp_n_profit": "22237000000",
                    "t_revenue_yoy": "178.14",
                    "parcomp_n_profit_yoy": "211.81",
                }
            ],
            "balance": [
                {
                    "year": 2026,
                    "report_type": "q3",
                    "publish_date": "2026-10-30",
                    "t_assets": "129754000000",
                    "asset_liability_ratio": "23.46",
                }
            ],
            "cashflow": [
                {
                    "year": 2026,
                    "report_type": "q3",
                    "publish_date": "2026-10-30",
                    "net_oper_cash_flow": "8008000000",
                }
            ],
        },
    )
    monkeypatch.setattr(
        fin_mod.hithink_client,
        "fetch_financial_indicators",
        lambda code, report: (
            {
                "index_weighted_avg_roe": 44.26,
                "index_deduct_weighted_avg_roe": 36.08,
                "sale_gross_margin": 46.39,
                "sale_net_interest_ratio": 34.65,
                "current_ratio": 4.23,
                "quick_ratio": 3.10,
                "assets_debt_ratio": 23.46,
                "total_assets_turnover_ratio": 0.79,
                "net_profit_cash_content": 36.01,
                "calculate_operating_income_yoy_growth_ratio": 178.13,
                "calculate_parent_holder_net_profit_yoy_growth_ratio": 211.81,
            }
            if report == "2026-3"
            else {"sale_gross_margin": 40.74}
        ),
    )
    monkeypatch.setattr(
        fin_mod.hithink_client,
        "fetch_income_statements",
        lambda code, period="quarterly", limit=8, as_of_date=None: [
            {
                "fiscal_year": 2026,
                "fiscal_period": "Q3",
                "operating_income": 69547057722.09,
                "research_and_development_expenses": 1862681590.25,
            }
        ],
    )
    val_history = [
        {"trade_date": f"2026-12-{i:02d}", "pe_ttm": 15.0 + i, "pb_mrq": 4.0 + i * 0.1, "ps_ttm": 6.4, "total_market_cap": 5298e8, "close_price": 452.0}
        for i in range(1, 13)
    ]
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_stock_valuation_history",
        lambda code, years=5, as_of_date=None: val_history,
    )
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_dividends",
        lambda code, as_of_date=None: [{"ann_date": "2026-09-28", "cash_dividend_ratio": "4.52"}],
    )

    fact = fetch_fundamental_fact(stock_code="300308", industry="通信设备", as_of_date="2026-12-18")

    assert fact.report_period == "2026-09-30"
    assert fact.industry == "通信设备"
    assert fact.roe == 44.26
    assert fact.gross_margin == 46.39
    assert fact.gross_margin_diff_yoy == 5.65
    assert fact.rd_expense_ratio == 2.68
    assert fact.current_ratio == 4.23
    assert fact.cash_to_profit_ratio == 0.36
    assert fact.pe_ttm == 27.0
    assert fact.pe_ttm_source == "FtShare"
    assert fact.pe_percentile_5y is not None
    assert fact.dividend_yield == 0.1
    assert "营收同比+178.13%" in fact.summary
    assert "同比+5.65pct" in fact.summary
    assert "研发费用率=2.68%" in fact.summary
    assert "扣非加权ROE=36.08%" in fact.summary
    assert "速动比率=3.1" in fact.summary


def test_fetch_fundamental_fact_enriches_preview_holders_and_industry_pe(monkeypatch):
    import fin_arbiter.research.data.financial_data as fin_mod

    monkeypatch.setattr(fin_mod.ftshare_client, "_explicit_api_key", "ft-key")
    monkeypatch.setattr(fin_mod.hithink_client, "_explicit_api_key", "")
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_financial_statements",
        lambda code, as_of_date=None: {
            "income": [{"year": 2025, "report_type": "annual", "publish_date": "2026-03-31", "t_revenue": "300e8", "cost": "180e8", "parcomp_n_profit": "100e8"}],
            "balance": [{"year": 2025, "report_type": "annual", "publish_date": "2026-03-31", "t_assets": "500e8", "asset_liability_ratio": "30.0"}],
            "cashflow": [{"year": 2025, "report_type": "annual", "publish_date": "2026-03-31", "net_oper_cash_flow": "105e8"}],
        },
    )
    monkeypatch.setattr(fin_mod.ftshare_client, "fetch_stock_valuation_history", lambda code, years=5, as_of_date=None: [])
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_performance_express",
        lambda code, as_of_date=None: [{"year": 2025, "report_type": "annual", "report_type_cn": "年报", "publish_date": "2026-02-28", "total_revenue_yoy": "60.2", "net_profit_yoy": "108.8", "roe": "36.0"}],
    )
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_performance_forecast",
        lambda code, as_of_date=None: [{"year": 2026, "report_type": "q1", "report_type_cn": "一季报", "publish_date": "2026-04-08", "forecast_subject": "归母净利润", "forecast_type": "预增", "forecast_value_min": "30e8", "forecast_value_max": "35e8", "yoy_change_min": "80", "yoy_change_max": "110"}],
    )
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_holder_nums",
        lambda code, as_of_date=None: [{"report_date": "2025-12-31", "publish_date": "2026-03-31", "holder_num": 150000, "holder_num_change_ratio": "-5.2", "ften_holder_ratio": "35.4"}],
    )
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_top_float_holders",
        lambda code, as_of_date=None: [{"publish_date": "2026-03-31", "fen_holders": [{"shareholder_name": "控股股东A", "share_ratio": "12.5", "change_type": "增持"}]}],
    )
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "get_cached_market_snapshot",
        lambda trade_date=None: pd.DataFrame(
            [
                {"stock_code": "300308", "industry": "通信设备", "pe_ttm": 50.0},
                {"stock_code": "300502", "industry": "通信设备", "pe_ttm": 40.0},
                {"stock_code": "002281", "industry": "通信设备", "pe_ttm": 30.0},
            ]
        ),
    )

    fact = fetch_fundamental_fact(stock_code="300308", as_of_date="2026-04-09")
    assert fact.industry == "通信设备"
    assert fact.industry_pe_median == 40.0
    assert fact.earnings_preview is not None and "业绩快报" in fact.earnings_preview and "业绩预告" in fact.earnings_preview
    assert fact.governance_and_business is not None and "股东户数150000" in fact.governance_and_business and "控股股东A" in fact.governance_and_business


def test_fetch_fundamental_fact_akshare_fallback_without_ftshare_key(monkeypatch):
    import fin_arbiter.research.data.financial_data as fin_mod

    monkeypatch.setattr(fin_mod.ftshare_client, "_explicit_api_key", "")
    monkeypatch.setattr(
        fin_mod.akshare_fallback_client,
        "fetch_fundamental_frames",
        lambda code, as_of_date=None: {
            "df_abstract": _make_mock_financial_abstract(),
            "df_value": _make_mock_valuation(),
            "df_debt": _make_mock_debt(),
            "df_benefit": _make_mock_benefit(),
        },
    )
    monkeypatch.setattr(
        fin_mod.akshare_fallback_client,
        "fetch_dividends",
        lambda code, as_of_date=None: [{"ann_date": "2026-06-01", "cash_dividend_ratio": 20.0}],
    )
    fact = fetch_fundamental_fact(stock_code="600519", industry="白酒")
    assert fact.report_period == "2026-06-30"
    assert fact.pe_ttm_source == "AkShare(东财)"
    assert fact.dividend_yield is not None and fact.dividend_yield > 0

    # AkShare 也返回空时抛出清晰异常
    monkeypatch.setattr(
        fin_mod.akshare_fallback_client,
        "fetch_fundamental_frames",
        lambda code, as_of_date=None: {"df_abstract": pd.DataFrame()},
    )
    with pytest.raises(RuntimeError, match="AkShare 降级返回为空"):
        fetch_fundamental_fact(stock_code="300308")


def test_build_earnings_preview_normalizes_negative_base_direction(monkeypatch):
    import fin_arbiter.research.data.financial_data as fin_mod

    monkeypatch.setattr(fin_mod.ftshare_client, "fetch_performance_express", lambda code, as_of_date=None: [])
    # 负基数扭亏但上游误标为“预减”（如 001309）
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_performance_forecast",
        lambda code, as_of_date=None: [
            {
                "year": 2026,
                "report_type": "q1",
                "report_type_cn": "一季报",
                "publish_date": "2026-04-01",
                "forecast_subject": "归母净利润",
                "forecast_type": "预减",
                "forecast_value_min": "3150000000",
                "forecast_value_max": "3650000000",
                "yoy_change_min": "4659.42",
                "yoy_change_max": "5383.14",
                "last_year_value": "-69087700",
            }
        ],
    )
    txt1 = fin_mod._build_earnings_preview("001309", "2026-04-01", "2025-12-31")
    assert txt1 is not None
    assert "扭亏" in txt1 and "预减" not in txt1
    assert "去年同期-0.69亿元" in txt1 and "同比+4659.4%~+5383.1%" in txt1

    # 负基数扭亏且同比填 0 占位（如 002647）
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_performance_forecast",
        lambda code, as_of_date=None: [
            {
                "year": 2025,
                "report_type": "annual",
                "report_type_cn": "年报",
                "publish_date": "2026-01-31",
                "forecast_subject": "归母净利润",
                "forecast_type": "预减",
                "forecast_value_min": "254000000",
                "forecast_value_max": "380000000",
                "yoy_change_min": "0",
                "yoy_change_max": "0",
                "last_year_value": "-832988300",
            }
        ],
    )
    txt2 = fin_mod._build_earnings_preview("002647", "2026-04-16", "2025-12-31")
    assert txt2 is not None
    assert "扭亏" in txt2 and "预减" not in txt2
    assert "去年同期-8.33亿元" in txt2 and "+0.0%" not in txt2

    # 负基数增亏但上游误标为“预增”
    monkeypatch.setattr(
        fin_mod.ftshare_client,
        "fetch_performance_forecast",
        lambda code, as_of_date=None: [
            {
                "year": 2025,
                "report_type": "annual",
                "report_type_cn": "年报",
                "publish_date": "2026-01-24",
                "forecast_subject": "归母净利润",
                "forecast_type": "预增",
                "forecast_value_min": "-1150000000",
                "forecast_value_max": "-770000000",
                "yoy_change_min": "0",
                "yoy_change_max": "0",
                "last_year_value": "-215339900",
            }
        ],
    )
    txt3 = fin_mod._build_earnings_preview("002647", "2026-04-16", "2025-12-31")
    assert txt3 is not None
    assert "增亏" in txt3 and "预增" not in txt3
    assert "去年同期-2.15亿元" in txt3 and "+0.0%" not in txt3
