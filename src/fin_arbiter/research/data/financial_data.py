"""基本面财务数据采掘与指标量化工具。"""

from collections.abc import Callable
from typing import Any

import akshare as ak
import pandas as pd

from fin_arbiter.research.analysts.schema import FundamentalFact
from fin_arbiter.research.data.iwencai import iwencai_client
from fin_arbiter.research.data.market_data import normalize_stock_code

_ROE_PERIOD_SUFFIXES = {
    "0331": "(一季报未年化)",
    "0630": "(中报累计未年化)",
    "0930": "(三季报累计未年化)",
    "1231": "(年报口径)",
}


def _parse_amount_bn(val: Any) -> float | None:
    """将财报金额统一转换为亿元。"""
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
        return round(num / 1e8, 2) if abs(num) >= 1e8 else round(num, 2)
    except (ValueError, TypeError):
        return None


def _parse_percentage(val: Any) -> float | None:
    """将百分比字符串或数值解析为浮点数（如 '15.2%' -> 15.2）。"""
    if val is None or pd.isna(val) or val is False or val == "":
        return None
    s = str(val).strip().replace(",", "")
    try:
        return round(float(s.removesuffix("%")), 2)
    except (ValueError, TypeError):
        return None


def _calculate_percentile(series: pd.Series, current_value: float) -> float | None:
    """计算当前值在正数历史序列中的百分位（0-100）。"""
    valid = series.dropna()
    valid = valid[valid > 0]
    if len(valid) < 10:
        return None
    return round(float((valid < current_value).mean() * 100.0), 1)


def _load_optional_df(
    provided: pd.DataFrame | None,
    fetcher: Callable[[], pd.DataFrame],
) -> pd.DataFrame | None:
    if provided is not None:
        return provided.copy()
    try:
        return fetcher()
    except Exception:
        return None


def _match_period_row(df: pd.DataFrame | None, report_period: str) -> pd.Series | None:
    if df is None or df.empty:
        return None
    if "报告期" in df.columns:
        matches = df[df["报告期"].astype(str) == report_period]
        if not matches.empty:
            return matches.iloc[0]
    return df.iloc[0]


def _extract_valuation_metrics(
    raw_value: pd.DataFrame | None,
    source_label: str,
    cfps: float | None,
) -> dict[str, Any]:
    metrics: dict[str, Any] = {
        "market_cap_bn": None,
        "pe_ttm": None,
        "pe_ttm_date": None,
        "pe_ttm_source": None,
        "pe_percentile_5y": None,
        "pb": None,
        "pb_percentile_5y": None,
        "ps_ttm": None,
        "operating_cash_flow_bn": None,
    }
    if raw_value is None or raw_value.empty:
        return metrics

    latest = raw_value.iloc[-1]
    raw_cap = latest.get("总市值")
    if raw_cap is not None and pd.notna(raw_cap):
        metrics["market_cap_bn"] = round(float(raw_cap) / 1e8, 2)

    raw_pe = latest.get("PE(TTM)")
    if raw_pe is not None and pd.notna(raw_pe):
        pe_ttm = round(float(raw_pe), 2)
        metrics["pe_ttm"] = pe_ttm
        metrics["pe_ttm_source"] = source_label
        raw_date = latest.get("数据日期", latest.get("日期"))
        if raw_date is not None and pd.notna(raw_date):
            parsed = pd.to_datetime(raw_date, errors="coerce")
            if pd.notna(parsed):
                metrics["pe_ttm_date"] = parsed.strftime("%Y-%m-%d")

    raw_pb = latest.get("市净率")
    if raw_pb is not None and pd.notna(raw_pb):
        metrics["pb"] = round(float(raw_pb), 2)

    raw_ps = latest.get("市销率")
    if raw_ps is not None and pd.notna(raw_ps):
        metrics["ps_ttm"] = round(float(raw_ps), 2)

    recent_5y = raw_value.tail(1215)
    if metrics["pe_ttm"] is not None and "PE(TTM)" in recent_5y.columns:
        pe_series = pd.to_numeric(recent_5y["PE(TTM)"], errors="coerce")
        metrics["pe_percentile_5y"] = _calculate_percentile(pe_series, metrics["pe_ttm"])
    if metrics["pb"] is not None and "市净率" in recent_5y.columns:
        pb_series = pd.to_numeric(recent_5y["市净率"], errors="coerce")
        metrics["pb_percentile_5y"] = _calculate_percentile(pb_series, metrics["pb"])

    raw_shares = latest.get("总股本")
    if cfps is not None and raw_shares is not None and pd.notna(raw_shares):
        metrics["operating_cash_flow_bn"] = round(float(cfps) * float(raw_shares) / 1e8, 2)
    return metrics


def _extract_debt_metrics(
    raw_debt: pd.DataFrame | None,
    report_period: str,
) -> tuple[float | None, float | None]:
    row = _match_period_row(raw_debt, report_period)
    if row is None:
        return None, None
    tot_assets_bn = _parse_amount_bn(
        row.get("*资产合计") or row.get("资产合计") or row.get("资产总计")
    )
    if not tot_assets_bn or tot_assets_bn <= 0:
        return None, None
    ib_debt = sum(
        _parse_amount_bn(row.get(col)) or 0.0
        for col in ("短期借款", "长期借款", "应付债券", "一年内到期的非流动负债")
    )
    return tot_assets_bn, round(ib_debt / tot_assets_bn * 100.0, 2)


def _extract_rd_expense_ratio(
    raw_benefit: pd.DataFrame | None,
    report_period: str,
    total_revenue_bn: float | None,
) -> float | None:
    row = _match_period_row(raw_benefit, report_period)
    if row is None or not total_revenue_bn or total_revenue_bn <= 0:
        return None
    rd_exp = _parse_amount_bn(row.get("研发费用"))
    return round(rd_exp / total_revenue_bn * 100.0, 2) if rd_exp else None


def _extract_dividend_yield(stock_code: str) -> float | None:
    """提取标的最近实施方案税前股息率。"""
    try:
        df_fh = ak.stock_fhps_detail_ths(symbol=stock_code)
        if df_fh is None or df_fh.empty:
            return None
        valid = df_fh[df_fh["方案进度"] == "实施方案"]
        if valid.empty:
            return None
        return _parse_percentage(valid.iloc[-1].get("税前分红率"))
    except Exception:
        return None


def _get_roe_period_suffix(report_period: str) -> str:
    clean_p = report_period.replace("-", "")
    return _ROE_PERIOD_SUFFIXES.get(clean_p[-4:], "(未年化)")


def _build_fundamental_summary(fact: FundamentalFact) -> str:
    """基于结构化财务指标生成客观财务摘要。"""
    parts: list[str] = [f"标的: {fact.stock_code}，报告期: {fact.report_period}。"]

    if fact.roe_ttm is not None:
        parts.append(f"ROE(TTM)={fact.roe_ttm}%")
    elif fact.roe is not None:
        parts.append(f"ROE={fact.roe}%{_get_roe_period_suffix(fact.report_period or '')}")

    if fact.asset_turnover is not None and fact.equity_multiplier is not None:
        parts.append(f"杜邦三因子: 资产周转率={fact.asset_turnover}次/年, 权益乘数={fact.equity_multiplier}倍")
    elif fact.asset_turnover is not None:
        parts.append(f"资产周转率={fact.asset_turnover}次/年")

    if fact.gross_margin is not None:
        parts.append(f"毛利率={fact.gross_margin}%")
    if fact.rd_expense_ratio is not None:
        parts.append(f"研发费用率={fact.rd_expense_ratio}%")

    growth_desc = [
        desc
        for val, fmt in (
            (fact.revenue_growth_yoy, "营收同比{:+g}%"),
            (fact.net_profit_growth_yoy, "归母净利同比{:+g}%"),
            (fact.deducted_np_growth_yoy, "扣非净利同比{:+g}%"),
        )
        if val is not None and (desc := fmt.format(val))
    ]
    if growth_desc:
        parts.append(f"成长性: {', '.join(growth_desc)}。")

    if fact.pe_ttm is not None:
        val_str = f"PE(TTM)={fact.pe_ttm}"
        if fact.pe_percentile_5y is not None:
            val_str += f"(近5年分位数{fact.pe_percentile_5y}%)"
        if fact.dividend_yield is not None:
            val_str += f"，股息率={fact.dividend_yield}%"
        parts.append(f"估值: {val_str}。")

    if fact.operating_cash_flow_bn is not None:
        parts.append(f"经营现金流净额={fact.operating_cash_flow_bn}亿元")
    if fact.cash_to_profit_ratio is not None:
        label = "现金回款承压" if fact.cash_to_profit_ratio < 0.8 else "现金流健康"
        parts.append(f"净现比={fact.cash_to_profit_ratio}({label})")

    if fact.debt_to_assets is not None:
        debt_msg = f"资产负债率={fact.debt_to_assets}%"
        if fact.interest_bearing_debt_ratio is not None:
            debt_msg += f"(有息负债率={fact.interest_bearing_debt_ratio}%)"
        if fact.debt_to_assets > 70.0:
            debt_msg += "(偏高)"
        parts.append(debt_msg)

    if fact.industry_pe_median is not None:
        parts.append(f"行业PE中位数={fact.industry_pe_median}")
    if fact.consensus_summary:
        parts.append(f"机构预期: {fact.consensus_summary}。")
    if fact.governance_and_business:
        parts.append(f"股东与经营: {fact.governance_and_business}。")

    return " ".join(parts)


def fetch_fundamental_fact(
    stock_code: str,
    df_abstract: pd.DataFrame | None = None,
    df_value: pd.DataFrame | None = None,
    df_debt: pd.DataFrame | None = None,
    df_benefit: pd.DataFrame | None = None,
    stock_name: str | None = None,
    industry: str | None = None,
) -> FundamentalFact:
    """获取标的基本面财务与估值指标，组装 FundamentalFact 实体。"""
    clean_code = normalize_stock_code(stock_code)
    display_name = f"{clean_code} {stock_name}" if stock_name else clean_code

    if df_abstract is None:
        try:
            raw_abstract = ak.stock_financial_abstract_ths(symbol=clean_code, indicator="按报告期")
        except Exception as exc:
            raise RuntimeError(f"获取股票 {clean_code} 财务摘要失败: {exc}") from exc
    else:
        raw_abstract = df_abstract.copy()

    if raw_abstract is None or raw_abstract.empty:
        raise ValueError(f"未检索到股票 {clean_code} 的财务摘要数据")

    latest_row = raw_abstract.iloc[-1]
    prior_year_row = raw_abstract.iloc[-5] if len(raw_abstract) >= 5 else None
    report_period = str(latest_row.get("报告期", ""))

    roe = _parse_percentage(latest_row.get("净资产收益率"))
    gross_margin = _parse_percentage(latest_row.get("销售毛利率"))
    net_margin = _parse_percentage(latest_row.get("销售净利率"))
    gross_margin_diff_yoy = None
    if prior_year_row is not None and gross_margin is not None:
        prior_gm = _parse_percentage(prior_year_row.get("销售毛利率"))
        if prior_gm is not None:
            gross_margin_diff_yoy = round(gross_margin - prior_gm, 2)

    total_revenue_bn = _parse_amount_bn(latest_row.get("营业总收入"))
    revenue_growth_yoy = _parse_percentage(latest_row.get("营业总收入同比增长率"))
    net_profit_growth_yoy = _parse_percentage(latest_row.get("净利润同比增长率"))
    deducted_np_growth_yoy = _parse_percentage(latest_row.get("扣非净利润同比增长率"))
    debt_to_assets = _parse_percentage(latest_row.get("资产负债率"))
    current_ratio = _parse_percentage(latest_row.get("流动比率"))

    eps = _parse_percentage(latest_row.get("基本每股收益"))
    cfps = _parse_percentage(latest_row.get("每股经营现金流"))
    cash_to_profit_ratio = round(cfps / eps, 2) if (eps is not None and cfps is not None and eps > 0) else None

    raw_value = _load_optional_df(df_value, lambda: ak.stock_value_em(symbol=clean_code))
    val_metrics = _extract_valuation_metrics(
        raw_value,
        source_label="东方财富" if df_value is None else "传入数据",
        cfps=cfps,
    )

    raw_debt = _load_optional_df(df_debt, lambda: ak.stock_financial_debt_ths(symbol=clean_code, indicator="按报告期"))
    tot_assets_bn, interest_bearing_debt_ratio = _extract_debt_metrics(raw_debt, report_period)

    raw_benefit = _load_optional_df(
        df_benefit,
        lambda: ak.stock_financial_benefit_ths(symbol=clean_code, indicator="按报告期"),
    )
    rd_expense_ratio = _extract_rd_expense_ratio(raw_benefit, report_period, total_revenue_bn)

    pe_ttm, pb, ps_ttm = val_metrics["pe_ttm"], val_metrics["pb"], val_metrics["ps_ttm"]
    market_cap_bn = val_metrics["market_cap_bn"]
    roe_ttm = round(pb / pe_ttm * 100.0, 2) if (pe_ttm and pe_ttm > 0 and pb and pb > 0) else None
    equity_multiplier = (
        round(1.0 / (1.0 - debt_to_assets / 100.0), 2)
        if (debt_to_assets is not None and debt_to_assets < 100.0)
        else None
    )

    asset_turnover: float | None = None
    if tot_assets_bn and tot_assets_bn > 0:
        if market_cap_bn and ps_ttm and ps_ttm > 0:
            asset_turnover = round((market_cap_bn / ps_ttm) / tot_assets_bn, 2)
        elif total_revenue_bn:
            factor = 2.0 if "0630" in report_period.replace("-", "") else 1.0
            asset_turnover = round(total_revenue_bn * factor / tot_assets_bn, 2)

    iw_fund = (
        iwencai_client.fetch_fundamental_enrichment(clean_code)
        if (df_abstract is None and iwencai_client.is_enabled)
        else None
    )
    resolved_industry = industry or (iw_fund.get("industry") if iw_fund else None)

    fact = FundamentalFact(
        stock_code=display_name,
        pe_ttm_source=val_metrics["pe_ttm_source"],
        pe_ttm_date=val_metrics["pe_ttm_date"],
        industry=resolved_industry,
        report_period=report_period,
        market_cap_bn=market_cap_bn,
        pe_ttm=pe_ttm,
        pe_percentile_5y=val_metrics["pe_percentile_5y"],
        pb=pb,
        pb_percentile_5y=val_metrics["pb_percentile_5y"],
        ps_ttm=ps_ttm,
        dividend_yield=_extract_dividend_yield(clean_code),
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
        operating_cash_flow_bn=val_metrics["operating_cash_flow_bn"],
        cash_to_profit_ratio=cash_to_profit_ratio,
        rd_expense_ratio=rd_expense_ratio,
        industry_pe_median=iw_fund.get("industry_pe_median") if iw_fund else None,
        consensus_summary=iw_fund.get("consensus_summary") if iw_fund else None,
        governance_and_business=iw_fund.get("governance_and_business") if iw_fund else None,
        summary="",
    )
    fact.summary = _build_fundamental_summary(fact)
    return fact
