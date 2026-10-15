"""基本面财务数据采掘与指标量化工具。"""

import re
from typing import Any

import akshare as ak
import numpy as np
import pandas as pd

from fin_arbiter.core.schema import FundamentalFact
from fin_arbiter.tools.market_data import normalize_stock_code


def _parse_amount_bn(val: Any) -> float | None:
    """将财报中的金额字符串统一转换为以亿元为单位的浮点数。"""
    if val is None or pd.isna(val) or val is False or val == "":
        return None
    s = str(val).strip().replace(",", "")
    try:
        if s.endswith("万亿"):
            return round(float(s[:-2]) * 10000.0, 2)
        if s.endswith("亿"):
            return round(float(s[:-1]), 2)
        if s.endswith("万"):
            return round(float(s[:-1]) / 10000.0, 4)
        num = float(s)
        # 若数值极大（如大于 1 亿），按元换算为亿元
        if abs(num) >= 1e8:
            return round(num / 1e8, 2)
        return round(num, 2)
    except (ValueError, TypeError):
        return None


def _parse_percentage(val: Any) -> float | None:
    """将百分比字符串或数值解析为浮点数（如 '15.2%' -> 15.2）。"""
    if val is None or pd.isna(val) or val is False or val == "":
        return None
    s = str(val).strip().replace(",", "")
    try:
        if s.endswith("%"):
            return round(float(s[:-1]), 2)
        return round(float(s), 2)
    except (ValueError, TypeError):
        return None


def _calculate_percentile(series: pd.Series, current_value: float) -> float | None:
    """计算当前数值在历史序列中的百分位(0-100)。"""
    valid = series.dropna()
    valid = valid[valid > 0]
    if len(valid) < 10:
        return None
    pct = (valid < current_value).mean() * 100.0
    return round(float(pct), 1)


def fetch_fundamental_fact(
    stock_code: str,
    df_abstract: pd.DataFrame | None = None,
    df_value: pd.DataFrame | None = None,
    df_debt: pd.DataFrame | None = None,
    df_benefit: pd.DataFrame | None = None,
    stock_name: str | None = None,
    industry: str | None = None,
) -> FundamentalFact:
    """获取标的基本面财务数据与估值指标，组装 FundamentalFact 实体。

    Args:
        stock_code: 6位股票代码。
        df_abstract: 可选的财务摘要 DataFrame (同花顺按报告期格式)。
        df_value: 可选的个股估值历史 DataFrame (东方财富格式)。
        df_debt: 可选的资产负债表 DataFrame (同花顺按报告期格式)。
        df_benefit: 可选的利润表 DataFrame (同花顺按报告期格式)。
        stock_name: 标的名称，可选。
        industry: 所属行业，可选。

    Returns:
        结构化 FundamentalFact 事实实体。
    """
    clean_code = normalize_stock_code(stock_code)
    display_name = f"{clean_code} {stock_name}" if stock_name else clean_code

    # 1. 获取核心财务摘要（同花顺）
    if df_abstract is None:
        try:
            raw_abstract = ak.stock_financial_abstract_ths(symbol=clean_code, indicator="按报告期")
        except Exception as exc:
            raise RuntimeError(f"获取股票 {clean_code} 财务摘要失败: {exc}") from exc
    else:
        raw_abstract = df_abstract.copy()

    if raw_abstract is None or raw_abstract.empty:
        raise ValueError(f"未检索到股票 {clean_code} 的财务摘要数据")

    # 取最新报告期（最后一行）与去年同期
    latest_row = raw_abstract.iloc[-1]
    prior_year_row = raw_abstract.iloc[-5] if len(raw_abstract) >= 5 else None

    report_period = str(latest_row.get("报告期", ""))

    # 盈利与毛利
    roe = _parse_percentage(latest_row.get("净资产收益率"))
    gross_margin = _parse_percentage(latest_row.get("销售毛利率"))
    net_margin = _parse_percentage(latest_row.get("销售净利率"))

    gross_margin_diff_yoy = None
    if prior_year_row is not None and gross_margin is not None:
        prior_gm = _parse_percentage(prior_year_row.get("销售毛利率"))
        if prior_gm is not None:
            gross_margin_diff_yoy = round(gross_margin - prior_gm, 2)

    # 营收与成长性
    total_revenue_bn = _parse_amount_bn(latest_row.get("营业总收入"))
    revenue_growth_yoy = _parse_percentage(latest_row.get("营业总收入同比增长率"))
    net_profit_growth_yoy = _parse_percentage(latest_row.get("净利润同比增长率"))
    deducted_np_growth_yoy = _parse_percentage(latest_row.get("扣非净利润同比增长率"))

    # 偿债与流动性
    debt_to_assets = _parse_percentage(latest_row.get("资产负债率"))
    current_ratio = _parse_percentage(latest_row.get("流动比率"))

    # 净现比测算（每股经营现金流 / 基本每股收益）
    cash_to_profit_ratio = None
    eps = _parse_percentage(latest_row.get("基本每股收益"))
    cfps = _parse_percentage(latest_row.get("每股经营现金流"))
    if eps is not None and cfps is not None and eps > 0:
        cash_to_profit_ratio = round(cfps / eps, 2)

    # 2. 获取历史估值与分位数（东方财富）
    market_cap_bn: float | None = None
    pe_ttm: float | None = None
    pe_ttm_date: str | None = None
    pe_ttm_source: str | None = None
    pe_percentile_5y: float | None = None
    pb: float | None = None
    pb_percentile_5y: float | None = None
    ps_ttm: float | None = None

    if df_value is None:
        try:
            raw_value = ak.stock_value_em(symbol=clean_code)
        except Exception:
            raw_value = None
    else:
        raw_value = df_value.copy()

    if raw_value is not None and not raw_value.empty:
        val_latest = raw_value.iloc[-1]
        raw_cap = val_latest.get("总市值")
        if raw_cap is not None and pd.notna(raw_cap):
            market_cap_bn = round(float(raw_cap) / 1e8, 2)

        raw_pe = val_latest.get("PE(TTM)")
        if raw_pe is not None and pd.notna(raw_pe):
            pe_ttm = round(float(raw_pe), 2)
            pe_ttm_source = "东方财富" if df_value is None else "传入数据"
            raw_date = val_latest.get("数据日期", val_latest.get("日期"))
            if raw_date is not None and pd.notna(raw_date):
                parsed_date = pd.to_datetime(raw_date, errors="coerce")
                if pd.notna(parsed_date):
                    pe_ttm_date = parsed_date.strftime("%Y-%m-%d")

        raw_pb = val_latest.get("市净率")
        if raw_pb is not None and pd.notna(raw_pb):
            pb = round(float(raw_pb), 2)

        raw_ps = val_latest.get("市销率")
        if raw_ps is not None and pd.notna(raw_ps):
            ps_ttm = round(float(raw_ps), 2)

        # 近 5 年分位数（约 1215 个交易日）
        recent_5y = raw_value.tail(1215)
        if pe_ttm is not None and "PE(TTM)" in recent_5y.columns:
            pe_series = pd.to_numeric(recent_5y["PE(TTM)"], errors="coerce")
            pe_percentile_5y = _calculate_percentile(pe_series, pe_ttm)

        if pb is not None and "市净率" in recent_5y.columns:
            pb_series = pd.to_numeric(recent_5y["市净率"], errors="coerce")
            pb_percentile_5y = _calculate_percentile(pb_series, pb)

    # 3. 经营现金流净额测算 (每股经营现金流 * 总股本)
    operating_cash_flow_bn: float | None = None
    if cfps is not None and raw_value is not None and not raw_value.empty:
        raw_shares = raw_value.iloc[-1].get("总股本")
        if raw_shares is not None and pd.notna(raw_shares):
            operating_cash_flow_bn = round(float(cfps) * float(raw_shares) / 1e8, 2)

    # 4. 获取资产负债表与有息负债率（同花顺，按报告期精确匹配）
    tot_assets_bn: float | None = None
    interest_bearing_debt_ratio: float | None = None
    if df_debt is None:
        try:
            raw_debt = ak.stock_financial_debt_ths(symbol=clean_code, indicator="按报告期")
        except Exception:
            raw_debt = None
    else:
        raw_debt = df_debt.copy()

    if raw_debt is not None and not raw_debt.empty:
        row_debt = None
        if "报告期" in raw_debt.columns:
            matches = raw_debt[raw_debt["报告期"].astype(str) == report_period]
            if not matches.empty:
                row_debt = matches.iloc[0]
        if row_debt is None:
            row_debt = raw_debt.iloc[0]

        tot_assets_val = _parse_amount_bn(row_debt.get("*资产合计") or row_debt.get("资产合计") or row_debt.get("资产总计"))
        if tot_assets_val and tot_assets_val > 0:
            tot_assets_bn = tot_assets_val
            short_loan = _parse_amount_bn(row_debt.get("短期借款")) or 0.0
            long_loan = _parse_amount_bn(row_debt.get("长期借款")) or 0.0
            bonds = _parse_amount_bn(row_debt.get("应付债券")) or 0.0
            non_cur = _parse_amount_bn(row_debt.get("一年内到期的非流动负债")) or 0.0
            tot_ib_debt = short_loan + long_loan + bonds + non_cur
            interest_bearing_debt_ratio = round(tot_ib_debt / tot_assets_bn * 100.0, 2)

    # 5. 获取利润表与研发费用率（同花顺，按报告期精确匹配）
    rd_expense_ratio: float | None = None
    if df_benefit is None:
        try:
            raw_benefit = ak.stock_financial_benefit_ths(symbol=clean_code, indicator="按报告期")
        except Exception:
            raw_benefit = None
    else:
        raw_benefit = df_benefit.copy()

    if raw_benefit is not None and not raw_benefit.empty:
        row_benefit = None
        if "报告期" in raw_benefit.columns:
            matches = raw_benefit[raw_benefit["报告期"].astype(str) == report_period]
            if not matches.empty:
                row_benefit = matches.iloc[0]
        if row_benefit is None:
            row_benefit = raw_benefit.iloc[0]

        rd_exp = _parse_amount_bn(row_benefit.get("研发费用"))
        if rd_exp and total_revenue_bn and total_revenue_bn > 0:
            rd_expense_ratio = round(rd_exp / total_revenue_bn * 100.0, 2)

    # 6. 计算 ROE(TTM)、总资产周转率(TTM) 与 权益乘数
    roe_ttm: float | None = None
    asset_turnover: float | None = None
    equity_multiplier: float | None = None

    if pe_ttm and pe_ttm > 0 and pb and pb > 0:
        roe_ttm = round(pb / pe_ttm * 100.0, 2)

    if debt_to_assets is not None and debt_to_assets < 100.0:
        equity_multiplier = round(1.0 / (1.0 - debt_to_assets / 100.0), 2)

    if tot_assets_bn and tot_assets_bn > 0:
        if market_cap_bn and ps_ttm and ps_ttm > 0:
            rev_ttm = market_cap_bn / ps_ttm
            asset_turnover = round(rev_ttm / tot_assets_bn, 2)
        elif total_revenue_bn:
            factor = 2.0 if "0630" in report_period.replace("-", "") else 1.0
            asset_turnover = round(total_revenue_bn * factor / tot_assets_bn, 2)

    # 7. 获取最新分红股息率（同花顺实施方案税前分红率）
    dividend_yield = _extract_dividend_yield(clean_code)

    # 8. 标注 ROE 报告期口径
    roe_suffix = _get_roe_period_suffix(report_period)

    # 9. 客观财务事实总结
    summary = _generate_fundamental_summary(
        stock_name=display_name,
        report_period=report_period,
        roe=roe,
        roe_ttm=roe_ttm,
        roe_suffix=roe_suffix,
        asset_turnover=asset_turnover,
        equity_multiplier=equity_multiplier,
        gross_margin=gross_margin,
        rd_expense_ratio=rd_expense_ratio,
        revenue_growth_yoy=revenue_growth_yoy,
        net_profit_growth_yoy=net_profit_growth_yoy,
        deducted_np_growth_yoy=deducted_np_growth_yoy,
        pe_ttm=pe_ttm,
        pe_percentile_5y=pe_percentile_5y,
        dividend_yield=dividend_yield,
        debt_to_assets=debt_to_assets,
        interest_bearing_debt_ratio=interest_bearing_debt_ratio,
        operating_cash_flow_bn=operating_cash_flow_bn,
        cash_to_profit_ratio=cash_to_profit_ratio,
    )

    return FundamentalFact(
        stock_code=display_name,
        pe_ttm_source=pe_ttm_source,
        pe_ttm_date=pe_ttm_date,
        industry=industry,
        report_period=report_period,
        market_cap_bn=market_cap_bn,
        pe_ttm=pe_ttm,
        pe_percentile_5y=pe_percentile_5y,
        pb=pb,
        pb_percentile_5y=pb_percentile_5y,
        ps_ttm=ps_ttm,
        dividend_yield=dividend_yield,
        roe=roe,
        roe_ttm=roe_ttm,
        asset_turnover=asset_turnover,
        equity_multiplier=equity_multiplier,
        gross_margin=gross_margin,
        gross_margin_diff_yoy=gross_margin_diff_yoy,
        net_margin=net_margin,
        total_revenue_bn=total_revenue_bn,
        revenue_growth_yoy=revenue_growth_yoy,
        net_profit_growth_yoy=net_profit_growth_yoy,
        deducted_np_growth_yoy=deducted_np_growth_yoy,
        latest_q_deducted_np_yoy=None,
        debt_to_assets=debt_to_assets,
        current_ratio=current_ratio,
        interest_bearing_debt_ratio=interest_bearing_debt_ratio,
        operating_cash_flow_bn=operating_cash_flow_bn,
        cash_to_profit_ratio=cash_to_profit_ratio,
        rd_expense_ratio=rd_expense_ratio,
        summary=summary,
    )


def _get_roe_period_suffix(report_period: str) -> str:
    """根据财报报告期界定 ROE 年化口径后缀。"""
    clean_p = report_period.replace("-", "")
    if clean_p.endswith("0331"):
        return "(一季报未年化)"
    if clean_p.endswith("0630"):
        return "(中报累计未年化)"
    if clean_p.endswith("0930"):
        return "(三季报累计未年化)"
    if clean_p.endswith("1231"):
        return "(年报口径)"
    return "(未年化)"


def _extract_dividend_yield(stock_code: str) -> float | None:
    """提取标的最近实施方案税前股息率。"""
    try:
        df_fh = ak.stock_fhps_detail_ths(symbol=stock_code)
        if df_fh is None or df_fh.empty:
            return None
        valid = df_fh[df_fh["方案进度"] == "实施方案"]
        if valid.empty:
            return None
        latest_ratio = valid.iloc[-1].get("税前分红率")
        return _parse_percentage(latest_ratio)
    except Exception:
        return None


def _generate_fundamental_summary(
    stock_name: str,
    report_period: str,
    roe: float | None,
    roe_ttm: float | None,
    roe_suffix: str,
    asset_turnover: float | None,
    equity_multiplier: float | None,
    gross_margin: float | None,
    rd_expense_ratio: float | None,
    revenue_growth_yoy: float | None,
    net_profit_growth_yoy: float | None,
    deducted_np_growth_yoy: float | None,
    pe_ttm: float | None,
    pe_percentile_5y: float | None,
    dividend_yield: float | None,
    debt_to_assets: float | None,
    interest_bearing_debt_ratio: float | None,
    operating_cash_flow_bn: float | None,
    cash_to_profit_ratio: float | None,
) -> str:
    """生成客观财务摘要与排雷结论。"""
    parts: list[str] = [f"标的: {stock_name}，报告期: {report_period}。"]

    # 盈利水平与杜邦拆解
    if roe_ttm is not None:
        parts.append(f"ROE(TTM)={roe_ttm}%")
    elif roe is not None:
        parts.append(f"ROE={roe}%{roe_suffix}")

    if asset_turnover is not None and equity_multiplier is not None:
        parts.append(f"杜邦三因子: 资产周转率={asset_turnover}次/年, 权益乘数={equity_multiplier}倍")
    elif asset_turnover is not None:
        parts.append(f"资产周转率={asset_turnover}次/年")
    if gross_margin is not None:
        parts.append(f"毛利率={gross_margin}%")
    if rd_expense_ratio is not None:
        parts.append(f"研发费用率={rd_expense_ratio}%")

    # 成长性（同时包含归母与扣非）
    growth_desc: list[str] = []
    if revenue_growth_yoy is not None:
        growth_desc.append(f"营收同比{revenue_growth_yoy:+g}%")
    if net_profit_growth_yoy is not None:
        growth_desc.append(f"归母净利同比{net_profit_growth_yoy:+g}%")
    if deducted_np_growth_yoy is not None:
        growth_desc.append(f"扣非净利同比{deducted_np_growth_yoy:+g}%")
    if growth_desc:
        parts.append(f"成长性: {', '.join(growth_desc)}。")

    # 估值与股息率
    if pe_ttm is not None:
        val_str = f"PE(TTM)={pe_ttm}"
        if pe_percentile_5y is not None:
            val_str += f"(近5年分位数{pe_percentile_5y}%)"
        if dividend_yield is not None:
            val_str += f"，股息率={dividend_yield}%"
        parts.append(f"估值: {val_str}。")

    # 现金流与资产质量
    if operating_cash_flow_bn is not None:
        parts.append(f"经营现金流净额={operating_cash_flow_bn}亿元")
    if cash_to_profit_ratio is not None:
        if cash_to_profit_ratio < 0.8:
            parts.append(f"净现比={cash_to_profit_ratio}(现金回款承压)")
        else:
            parts.append(f"净现比={cash_to_profit_ratio}(现金流健康)")

    if debt_to_assets is not None:
        debt_msg = f"资产负债率={debt_to_assets}%"
        if interest_bearing_debt_ratio is not None:
            debt_msg += f"(有息负债率={interest_bearing_debt_ratio}%)"
        if debt_to_assets > 70.0:
            debt_msg += "(偏高)"
        parts.append(debt_msg)

    return " ".join(parts)
