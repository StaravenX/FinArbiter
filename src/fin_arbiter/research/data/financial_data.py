"""基本面财务数据采掘与指标量化工具。"""

from __future__ import annotations

import contextvars
import logging
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from fin_arbiter.research.analysts.schema import FundamentalFact
from fin_arbiter.research.data.akshare_fallback import akshare_fallback_client
from fin_arbiter.research.data.ftshare import _normalize_date_str, _to_float, ftshare_client
from fin_arbiter.research.data.hithink import hithink_client
from fin_arbiter.research.data.market_data import (
    fetch_tencent_realtime_quote,
    is_etf_code,
    normalize_stock_code,
)

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")

_ROE_PERIOD_SUFFIXES = {
    "0331": "(一季报未年化)",
    "0630": "(中报累计未年化)",
    "0930": "(三季报累计未年化)",
    "1231": "(年报口径)",
}
_REPORT_TYPE_MAP = {
    "q1": ("03-31", "1"),
    "q2": ("06-30", "2"),
    "half": ("06-30", "2"),
    "q3": ("09-30", "3"),
    "q4": ("12-31", "4"),
    "annual": ("12-31", "4"),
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
        gm_str = f"毛利率={fact.gross_margin}%"
        if fact.gross_margin_diff_yoy is not None:
            gm_str += f"(同比{fact.gross_margin_diff_yoy:+.2f}pct)"
        parts.append(gm_str)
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
    if fact.earnings_preview:
        parts.append(f"业绩前瞻: {fact.earnings_preview}。")
    if fact.consensus_summary:
        parts.append(f"机构预期: {fact.consensus_summary}。")
    if fact.governance_and_business:
        parts.append(f"股东与经营: {fact.governance_and_business}。")

    return " ".join(parts)


def _compute_dividend_yield(
    clean_code: str,
    latest_price: float | None,
    as_of_date: str | None,
    *,
    divs: list[dict[str, Any]] | None = None,
) -> float | None:
    """按近一年内已公告的每股现金分红合计计算静态股息率（%）。"""
    if not latest_price or latest_price <= 0:
        return None
    if divs is None:
        try:
            divs = (
                ftshare_client.fetch_dividends(clean_code, as_of_date=as_of_date)
                if ftshare_client.is_enabled
                else akshare_fallback_client.fetch_dividends(clean_code, as_of_date=as_of_date)
            )
        except Exception as exc:
            logger.debug("获取 %s 分红记录失败: %s", clean_code, exc)
            return None
    if not divs:
        return None
    ref_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
    cutoff = (date.fromisoformat(ref_iso) - timedelta(days=366)).isoformat()
    cash_per_10 = 0.0
    for row in divs:
        ann = str(row.get("ann_date") or "")
        if ann and ann < cutoff:
            continue
        ratio = _to_float(row.get("cash_dividend_ratio"))
        if ratio is not None and ratio > 0:
            cash_per_10 += ratio
    if cash_per_10 <= 0:
        return None
    return round((cash_per_10 / 10.0) / latest_price * 100.0, 2)


def _build_earnings_preview(
    clean_code: str,
    as_of_date: str | None,
    report_period: str,
) -> str | None:
    """结合最新业绩快报与业绩预告生成简洁前瞻摘要（strict PIT）。"""
    ref_iso = _normalize_date_str(as_of_date) if as_of_date else datetime.now(_SHANGHAI_TZ).strftime("%Y-%m-%d")
    min_pub = (date.fromisoformat(ref_iso) - timedelta(days=180)).isoformat()
    parts: list[str] = []

    def _is_relevant(row: dict[str, Any]) -> bool:
        pub = str(row.get("publish_date") or "")
        if pub and pub < min_pub:
            return False
        yr = row.get("year")
        rt = str(row.get("report_type") or "").lower()
        suf, _ = _REPORT_TYPE_MAP.get(rt, ("12-31", "4"))
        return not (yr and report_period and f"{yr}-{suf}" < report_period)

    try:
        express_rows = ftshare_client.fetch_performance_express(clean_code, as_of_date=as_of_date)
        rel_exp = [r for r in express_rows if _is_relevant(r)]
        if rel_exp:
            row = rel_exp[-1]
            rlabel = f"{row.get('year')}{row.get('report_type_cn') or row.get('report_type') or ''}"
            seg = [f"[业绩快报 {row.get('publish_date') or ''} · {rlabel}]"]
            if (rev_yoy := _to_float(row.get("total_revenue_yoy"))) is not None:
                seg.append(f"营收同比{rev_yoy:+.2f}%")
            if (np_yoy := _to_float(row.get("net_profit_yoy"))) is not None:
                seg.append(f"归母净利同比{np_yoy:+.2f}%")
            if (roe_v := _to_float(row.get("roe"))) is not None:
                seg.append(f"ROE={roe_v:.2f}%")
            parts.append(" ".join(seg))
    except Exception as exc:
        logger.debug("获取 %s 业绩快报失败: %s", clean_code, exc)

    try:
        forecast_rows = ftshare_client.fetch_performance_forecast(clean_code, as_of_date=as_of_date)
        rel_fc = [r for r in forecast_rows if _is_relevant(r)]
        if rel_fc:
            row = rel_fc[-1]
            rlabel = f"{row.get('year')}{row.get('report_type_cn') or row.get('report_type') or ''}"
            ftype = str(row.get("forecast_type") or "").strip()
            subj = str(row.get("forecast_subject") or "净利润").strip()
            vmin = _to_float(row.get("forecast_value_min"))
            vmax = _to_float(row.get("forecast_value_max"))
            ymin = _to_float(row.get("yoy_change_min"))
            ymax = _to_float(row.get("yoy_change_max"))
            ly = _to_float(row.get("last_year_value"))
            if vmin is not None and vmax is not None and ly is not None:
                mid = (vmin + vmax) / 2.0
                if ly < 0 and vmin > 0:
                    ftype = "扭亏"
                elif ly < 0 and vmax < 0:
                    ftype = "减亏" if mid > ly else ("增亏" if mid < ly else "续亏")
                elif ly > 0 and vmax < 0:
                    ftype = "首亏"
                elif ly > 0 and vmin >= 0:
                    if mid > ly and ftype not in {"预增", "略增"}:
                        ftype = "预增"
                    elif mid < ly and ftype not in {"预减", "略减"}:
                        ftype = "预减"
            seg = [f"[业绩预告 {row.get('publish_date') or ''} · {rlabel}] {subj}{ftype}"]
            if vmin is not None and vmax is not None:
                seg.append(f"{vmin / 1e8:.2f}~{vmax / 1e8:.2f}亿元")
            is_placeholder_yoy = (
                ymin == 0.0
                and ymax == 0.0
                and ly is not None
                and vmin is not None
                and vmax is not None
                and abs((vmin + vmax) / 2.0 - ly) > 1e-6
            )
            detail_parts: list[str] = []
            if ly is not None and ly < 0:
                detail_parts.append(f"去年同期{ly / 1e8:.2f}亿元")
            if ymin is not None and ymax is not None and not is_placeholder_yoy:
                detail_parts.append(f"同比{ymin:+.1f}%~{ymax:+.1f}%")
            if detail_parts:
                seg.append(f"({'，'.join(detail_parts)})")
            parts.append(" ".join(seg))
    except Exception as exc:
        logger.debug("获取 %s 业绩预告失败: %s", clean_code, exc)

    return "；".join(parts) if parts else None


def _build_holder_governance_summary(
    clean_code: str,
    as_of_date: str | None,
) -> str | None:
    """结合股东人数与十大流通股东构建筹码集中度摘要（strict PIT）。"""
    parts: list[str] = []
    try:
        holder_rows = ftshare_client.fetch_holder_nums(clean_code, as_of_date=as_of_date)
        if holder_rows:
            latest = holder_rows[-1]
            hnum = latest.get("holder_num")
            chg = _to_float(latest.get("holder_num_change_ratio"))
            rep_d = latest.get("report_date") or latest.get("publish_date") or ""
            seg = f"截至{rep_d}股东户数{hnum}" if hnum is not None else ""
            if seg and chg is not None:
                seg += f"(较上期{chg:+.2f}%)"
            if (ften_r := _to_float(latest.get("ften_holder_ratio"))) is not None:
                seg = f"{seg}，前十大流通占比{ften_r:.2f}%" if seg else f"前十大流通占比{ften_r:.2f}%"
            if seg:
                parts.append(seg)
    except Exception as exc:
        logger.debug("获取 %s 股东人数失败: %s", clean_code, exc)

    try:
        ften_rows = ftshare_client.fetch_top_float_holders(clean_code, as_of_date=as_of_date)
        if ften_rows:
            latest = ften_rows[-1]
            holders = latest.get("fen_holders") or []
            if isinstance(holders, list) and holders:
                top_items: list[str] = []
                for h in holders[:3]:
                    if not isinstance(h, dict):
                        continue
                    hname = str(h.get("shareholder_name") or "").strip()
                    hratio = _to_float(h.get("share_ratio"))
                    htype = str(h.get("change_type") or "").strip()
                    if hname:
                        r_txt = f"{hratio:.2f}%" if hratio is not None else ""
                        t_txt = f"/{htype}" if htype else ""
                        top_items.append(f"{hname}({r_txt}{t_txt})")
                if top_items:
                    parts.append("前三大流通股东: " + "、".join(top_items))
    except Exception as exc:
        logger.debug("获取 %s 十大流通股东失败: %s", clean_code, exc)

    return "；".join(parts) if parts else None


def _lookup_industry_pe_from_cache(
    clean_code: str,
    industry: str | None,
    as_of_date: str | None,
) -> tuple[str | None, float | None]:
    """从本地缓存快照只读补齐行业名称与同行业正 PE 中位数（零网络请求）。"""
    resolved_ind = industry
    try:
        snap = ftshare_client.get_cached_market_snapshot(as_of_date)
    except Exception:
        return resolved_ind, None
    if snap is None or snap.empty or "stock_code" not in snap.columns:
        return resolved_ind, None
    if not resolved_ind and "industry" in snap.columns:
        match = snap[snap["stock_code"].astype(str) == clean_code]
        if not match.empty and pd.notna(match.iloc[0]["industry"]):
            cand = str(match.iloc[0]["industry"]).strip()
            resolved_ind = cand or None
    if not resolved_ind or "industry" not in snap.columns or "pe_ttm" not in snap.columns:
        return resolved_ind, None
    peers = snap[(snap["industry"].astype(str) == resolved_ind) & snap["pe_ttm"].notna()]
    pos_pe = pd.to_numeric(peers["pe_ttm"], errors="coerce")
    pos_pe = pos_pe[pos_pe > 0]
    if len(pos_pe) < 3:
        return resolved_ind, None
    return resolved_ind, round(float(pos_pe.median()), 2)


def _fetch_from_ftshare(
    clean_code: str,
    display_name: str,
    industry: str | None,
    as_of_date: str | None,
) -> FundamentalFact:
    """基于 FtShare 三大报表/5年估值/分红与同花顺五类指标构建 FundamentalFact。"""
    stmts = ftshare_client.fetch_financial_statements(clean_code, as_of_date=as_of_date)
    income_rows = stmts.get("income") or []
    balance_rows = stmts.get("balance") or []
    cashflow_rows = stmts.get("cashflow") or []
    if not income_rows and not balance_rows and not cashflow_rows:
        raise ValueError(f"未检索到股票 {clean_code} 的财务报表数据")

    inc = income_rows[-1] if income_rows else {}
    bal = balance_rows[-1] if balance_rows else {}
    cf = cashflow_rows[-1] if cashflow_rows else {}

    year = inc.get("year") or bal.get("year") or cf.get("year")
    rtype = str(inc.get("report_type") or bal.get("report_type") or cf.get("report_type") or "").lower()
    suffix_date, q_num = _REPORT_TYPE_MAP.get(rtype, ("12-31", "4"))
    report_period = f"{year}-{suffix_date}" if year else str(inc.get("publish_date") or "")
    hithink_report = f"{year}-{q_num}" if year else ""

    # 并发补充同花顺当期/去年同期五类财务指标与合并利润表（用于研发费用率与毛利率同比）
    ind_metrics: dict[str, float | None] = {}
    prior_ind_metrics: dict[str, float | None] = {}
    ht_incomes: list[dict[str, Any]] = []
    if hithink_report and hithink_client.is_enabled:
        prior_hithink_report = f"{int(year) - 1}-{q_num}" if year else ""
        with ThreadPoolExecutor(max_workers=3) as pool:
            f_cur = pool.submit(
                contextvars.copy_context().run,
                hithink_client.fetch_financial_indicators,
                clean_code,
                hithink_report,
            )
            f_prev = (
                pool.submit(
                    contextvars.copy_context().run,
                    hithink_client.fetch_financial_indicators,
                    clean_code,
                    prior_hithink_report,
                )
                if prior_hithink_report
                else None
            )
            f_inc = pool.submit(
                contextvars.copy_context().run,
                hithink_client.fetch_income_statements,
                clean_code,
                period="quarterly",
                limit=8,
                as_of_date=as_of_date,
            )
            ind_metrics = f_cur.result()
            prior_ind_metrics = f_prev.result() if f_prev is not None else {}
            ht_incomes = f_inc.result()

    rev_yuan = _to_float(inc.get("t_revenue"))
    cost_yuan = _to_float(inc.get("cost"))
    n_profit_yuan = _to_float(inc.get("parcomp_n_profit")) or _to_float(inc.get("n_profit"))
    ocf_yuan = _to_float(cf.get("net_oper_cash_flow"))
    t_assets_yuan = _to_float(bal.get("t_assets"))

    total_revenue_bn = round(rev_yuan / 1e8, 2) if rev_yuan is not None else None
    operating_cash_flow_bn = round(ocf_yuan / 1e8, 2) if ocf_yuan is not None else None

    revenue_growth_yoy = (
        round(v, 2)
        if (v := _to_float(ind_metrics.get("calculate_operating_income_yoy_growth_ratio"))) is not None
        else (round(v, 2) if (v := _to_float(inc.get("t_revenue_yoy"))) is not None else None)
    )
    net_profit_growth_yoy = (
        round(v, 2)
        if (v := _to_float(ind_metrics.get("calculate_parent_holder_net_profit_yoy_growth_ratio"))) is not None
        else (
            round(v, 2)
            if (v := _to_float(inc.get("parcomp_n_profit_yoy")) or _to_float(inc.get("n_profit_yoy"))) is not None
            else None
        )
    )

    gross_margin = (
        round(v, 2)
        if (v := _to_float(ind_metrics.get("sale_gross_margin"))) is not None
        else (
            round((rev_yuan - cost_yuan) / rev_yuan * 100.0, 2)
            if (rev_yuan and rev_yuan > 0 and cost_yuan is not None)
            else None
        )
    )
    gross_margin_diff_yoy: float | None = None
    if gross_margin is not None:
        prior_gm = _to_float(prior_ind_metrics.get("sale_gross_margin"))
        if prior_gm is None and year is not None:
            for row in income_rows:
                if row.get("year") == int(year) - 1 and str(row.get("report_type") or "").lower() == rtype:
                    p_rev = _to_float(row.get("t_revenue"))
                    p_cost = _to_float(row.get("cost"))
                    if p_rev and p_rev > 0 and p_cost is not None:
                        prior_gm = (p_rev - p_cost) / p_rev * 100.0
                    break
        if prior_gm is not None:
            gross_margin_diff_yoy = round(gross_margin - prior_gm, 2)

    rd_expense_ratio: float | None = None
    if year is not None and ht_incomes:
        target_fp = f"Q{q_num}"
        for row in ht_incomes:
            if row.get("fiscal_year") == int(year) and str(row.get("fiscal_period") or "").upper() == target_fp:
                rd_val = _to_float(row.get("research_and_development_expenses"))
                op_inc = _to_float(row.get("operating_income"))
                if rd_val is not None and op_inc and op_inc > 0:
                    rd_expense_ratio = round(rd_val / op_inc * 100.0, 2)
                break
    net_margin = (
        round(v, 2)
        if (v := _to_float(ind_metrics.get("sale_net_interest_ratio"))) is not None
        else (
            round(n_profit_yuan / rev_yuan * 100.0, 2)
            if (rev_yuan and rev_yuan > 0 and n_profit_yuan is not None)
            else None
        )
    )
    roe = round(v, 2) if (v := _to_float(ind_metrics.get("index_weighted_avg_roe"))) is not None else None
    debt_to_assets = (
        round(v, 2)
        if (v := _to_float(ind_metrics.get("assets_debt_ratio"))) is not None
        else (round(v, 2) if (v := _to_float(bal.get("asset_liability_ratio"))) is not None else None)
    )
    current_ratio = round(v, 2) if (v := _to_float(ind_metrics.get("current_ratio"))) is not None else None
    asset_turnover = round(v, 2) if (v := _to_float(ind_metrics.get("total_assets_turnover_ratio"))) is not None else None
    cash_to_profit_ratio = (
        round(v / 100.0, 2)
        if (v := _to_float(ind_metrics.get("net_profit_cash_content"))) is not None
        else (
            round(ocf_yuan / n_profit_yuan, 2)
            if (ocf_yuan is not None and n_profit_yuan and n_profit_yuan > 0)
            else None
        )
    )
    equity_multiplier = (
        round(1.0 / (1.0 - debt_to_assets / 100.0), 2)
        if (debt_to_assets is not None and debt_to_assets < 100.0)
        else None
    )

    # 拉取 5 年每日估值序列计算分位数
    pe_ttm = pb = ps_ttm = market_cap_bn = latest_price = None
    pe_percentile_5y = pb_percentile_5y = pe_ttm_date = pe_ttm_source = None
    try:
        val_rows = ftshare_client.fetch_stock_valuation_history(clean_code, years=5, as_of_date=as_of_date)
    except Exception as exc:
        logger.warning("获取 %s 5年估值历史失败: %s", clean_code, exc)
        val_rows = []
    if val_rows:
        latest_val = val_rows[-1]
        pe_ttm = round(v, 2) if (v := _to_float(latest_val.get("pe_ttm"))) is not None else None
        pb = round(v, 2) if (v := _to_float(latest_val.get("pb_mrq"))) is not None else None
        ps_ttm = round(v, 2) if (v := _to_float(latest_val.get("ps_ttm"))) is not None else None
        mcap = _to_float(latest_val.get("total_market_cap"))
        market_cap_bn = round(mcap / 1e8, 2) if mcap is not None and mcap > 0 else None
        latest_price = _to_float(latest_val.get("close_price"))
        pe_ttm_date = str(latest_val.get("trade_date") or "") or None
        pe_ttm_source = "FtShare" if pe_ttm is not None else None

        pe_series = pd.Series([_to_float(r.get("pe_ttm")) for r in val_rows], dtype="float64")
        pb_series = pd.Series([_to_float(r.get("pb_mrq")) for r in val_rows], dtype="float64")
        if pe_ttm is not None:
            pe_percentile_5y = _calculate_percentile(pe_series, pe_ttm)
        if pb is not None:
            pb_percentile_5y = _calculate_percentile(pb_series, pb)

    if asset_turnover is None and t_assets_yuan and t_assets_yuan > 0 and market_cap_bn and ps_ttm and ps_ttm > 0:
        asset_turnover = round((market_cap_bn / ps_ttm) / (t_assets_yuan / 1e8), 2)

    roe_ttm = round(pb / pe_ttm * 100.0, 2) if (pe_ttm and pe_ttm > 0 and pb and pb > 0) else None
    dividend_yield = _compute_dividend_yield(clean_code, latest_price, as_of_date)
    resolved_industry, industry_pe_median = _lookup_industry_pe_from_cache(clean_code, industry, as_of_date)
    with ThreadPoolExecutor(max_workers=2) as extra_pool:
        f_preview = extra_pool.submit(
            contextvars.copy_context().run,
            _build_earnings_preview,
            clean_code,
            as_of_date,
            report_period,
        )
        f_holder = extra_pool.submit(
            contextvars.copy_context().run,
            _build_holder_governance_summary,
            clean_code,
            as_of_date,
        )
        earnings_preview = f_preview.result()
        governance_and_business = f_holder.result()

    fact = FundamentalFact(
        stock_code=display_name,
        pe_ttm_source=pe_ttm_source,
        pe_ttm_date=pe_ttm_date,
        industry=resolved_industry,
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
        deducted_np_growth_yoy=None,
        latest_q_deducted_np_yoy=None,
        debt_to_assets=debt_to_assets,
        current_ratio=current_ratio,
        interest_bearing_debt_ratio=None,
        operating_cash_flow_bn=operating_cash_flow_bn,
        cash_to_profit_ratio=cash_to_profit_ratio,
        rd_expense_ratio=rd_expense_ratio,
        industry_pe_median=industry_pe_median,
        earnings_preview=earnings_preview,
        governance_and_business=governance_and_business,
        summary="",
    )
    fact.summary = _build_fundamental_summary(fact)
    extra_notes: list[str] = []
    if (deduct_roe := _to_float(ind_metrics.get("index_deduct_weighted_avg_roe"))) is not None:
        extra_notes.append(f"扣非加权ROE={round(deduct_roe, 2)}%")
    if (quick_ratio := _to_float(ind_metrics.get("quick_ratio"))) is not None:
        extra_notes.append(f"速动比率={round(quick_ratio, 2)}")
    if extra_notes:
        fact.summary = f"{fact.summary} {'，'.join(extra_notes)}。"
    return fact


def _build_fact_from_dataframes(
    clean_code: str,
    display_name: str,
    industry: str | None,
    df_abstract: pd.DataFrame,
    df_value: pd.DataFrame | None,
    df_debt: pd.DataFrame | None,
    df_benefit: pd.DataFrame | None,
    *,
    value_source_label: str = "传入数据",
    dividend_yield: float | None = None,
) -> FundamentalFact:
    raw_abstract = df_abstract.copy()
    if raw_abstract.empty:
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

    val_metrics = _extract_valuation_metrics(df_value, source_label=value_source_label, cfps=cfps)
    tot_assets_bn, interest_bearing_debt_ratio = _extract_debt_metrics(df_debt, report_period)
    rd_expense_ratio = _extract_rd_expense_ratio(df_benefit, report_period, total_revenue_bn)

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

    fact = FundamentalFact(
        stock_code=display_name,
        pe_ttm_source=val_metrics["pe_ttm_source"],
        pe_ttm_date=val_metrics["pe_ttm_date"],
        industry=industry,
        report_period=report_period,
        market_cap_bn=market_cap_bn,
        pe_ttm=pe_ttm,
        pe_percentile_5y=val_metrics["pe_percentile_5y"],
        pb=pb,
        pb_percentile_5y=val_metrics["pb_percentile_5y"],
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
        operating_cash_flow_bn=val_metrics["operating_cash_flow_bn"],
        cash_to_profit_ratio=cash_to_profit_ratio,
        rd_expense_ratio=rd_expense_ratio,
        summary="",
    )
    fact.summary = _build_fundamental_summary(fact)
    return fact


def _fetch_from_akshare(
    clean_code: str,
    display_name: str,
    industry: str | None,
    as_of_date: str | None,
) -> FundamentalFact:
    """基于 AkShare 同花顺三表摘要、东财 5 年估值与新浪分红构建 FundamentalFact。"""
    frames = akshare_fallback_client.fetch_fundamental_frames(clean_code, as_of_date=as_of_date)
    df_abs = frames.get("df_abstract")
    if df_abs is None or df_abs.empty:
        raise RuntimeError(f"无法获取股票 {clean_code} 的基本面财务数据（AkShare 降级返回为空）")

    df_val = frames.get("df_value")
    latest_price = None
    if df_val is not None and not df_val.empty:
        latest_price = _to_float(df_val.iloc[-1].get("当日收盘价"))
    divs = akshare_fallback_client.fetch_dividends(clean_code, as_of_date=as_of_date)
    div_yield = _compute_dividend_yield(clean_code, latest_price, as_of_date, divs=divs)

    return _build_fact_from_dataframes(
        clean_code=clean_code,
        display_name=display_name,
        industry=industry,
        df_abstract=df_abs,
        df_value=df_val,
        df_debt=frames.get("df_debt"),
        df_benefit=frames.get("df_benefit"),
        value_source_label="AkShare(东财)",
        dividend_yield=div_yield,
    )


def _build_etf_fundamental_fact(
    clean_code: str,
    display_name: str,
    industry: str | None,
    as_of_date: str | None,
) -> FundamentalFact:
    """为沪深场内 ETF 构建信息边界明确的基本面事实（无上市公司财务报表）。"""
    resolved_name = display_name
    price_note = ""
    if display_name == clean_code and not as_of_date:
        quote = fetch_tencent_realtime_quote(clean_code)
        if quote:
            qname = str(quote.get("stock_name") or "").strip()
            if qname and qname != clean_code:
                resolved_name = f"{clean_code} {qname}"
            px = quote.get("current_price")
            if isinstance(px, (int, float)) and px > 0:
                price_note = f"，最新参考价 {px:.3f} 元"

    ref_date = (as_of_date or datetime.now(_SHANGHAI_TZ).date().isoformat())[:10]
    eff_industry = industry or "场内ETF"
    summary = (
        f"标的 {resolved_name} 属于{eff_industry}{price_note}，为指数/资产跟踪型场内基金，"
        "不适用上市公司三大财务报表（无 ROE、营收、净利润及资产负债率等公司财务指标），"
        "基本面评估边界以跟踪指数/赛道景气度、流动性与宏观环境为主。"
    )
    return FundamentalFact(
        stock_code=resolved_name,
        industry=eff_industry,
        report_period=ref_date,
        summary=summary,
    )


def fetch_fundamental_fact(
    stock_code: str,
    df_abstract: pd.DataFrame | None = None,
    df_value: pd.DataFrame | None = None,
    df_debt: pd.DataFrame | None = None,
    df_benefit: pd.DataFrame | None = None,
    stock_name: str | None = None,
    industry: str | None = None,
    as_of_date: str | None = None,
) -> FundamentalFact:
    """获取标的基本面财务与估值指标，组装 FundamentalFact 实体。"""
    clean_code = normalize_stock_code(stock_code)
    display_name = f"{clean_code} {stock_name}" if stock_name else clean_code

    if df_abstract is None and is_etf_code(clean_code):
        return _build_etf_fundamental_fact(clean_code, display_name, industry, as_of_date)

    if df_abstract is None:
        if ftshare_client.is_enabled:
            try:
                return _fetch_from_ftshare(clean_code, display_name, industry, as_of_date)
            except Exception as exc:
                logger.warning("FtShare 基本面获取 %s 失败，降级至 AkShare: %s", clean_code, exc)
        return _fetch_from_akshare(clean_code, display_name, industry, as_of_date)

    return _build_fact_from_dataframes(
        clean_code=clean_code,
        display_name=display_name,
        industry=industry,
        df_abstract=df_abstract,
        df_value=df_value,
        df_debt=df_debt,
        df_benefit=df_benefit,
    )
