"""资金流向与市场情绪数据获取工具。"""

from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from fin_arbiter.research.analysts.schema import SentimentFact
from fin_arbiter.research.data.ftshare import _to_float, ftshare_client, normalize_code
from fin_arbiter.research.data.market_data import normalize_stock_code

logger = logging.getLogger(__name__)


def fetch_stock_fund_flow(
    stock_code: str,
    num_days: int = 20,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """获取个股历史资金流向序列（按日期降序）。"""
    clean_code = normalize_stock_code(stock_code)
    if not ftshare_client.is_enabled:
        raise RuntimeError("未配置 FTSHARE_API_KEY，无法获取资金流向数据")
    flows = ftshare_client.fetch_stock_fund_flow(clean_code, days=num_days, as_of_date=as_of_date)
    if not flows:
        raise ValueError(f"未获取到股票 {clean_code} 的资金流向数据")
    return flows


def fetch_lhb_statistic(
    stock_code: str,
    as_of_date: str | None = None,
) -> dict[str, Any] | None:
    """查询指定交易日龙虎榜总览中是否包含目标标的。"""
    clean_code = normalize_stock_code(stock_code)
    if not ftshare_client.is_enabled:
        return None
    try:
        rows = ftshare_client.fetch_lhb_overview(trade_date=as_of_date)
    except Exception as exc:
        logger.debug("获取龙虎榜总览异常: %s", exc)
        return None

    for row in rows:
        raw_sym = str(row.get("symbol") or "").strip()
        if not raw_sym:
            continue
        try:
            if normalize_code(raw_sym) != clean_code:
                continue
        except ValueError:
            continue
        return {
            "上榜原因": str(row.get("reason") or "异动上榜"),
            "涨跌幅": _to_float(row.get("change_rate")),
            "成交额": _to_float(row.get("turnover")),
        }
    return None


def fetch_stock_hot_rank(
    stock_code: str,
    as_of_date: str | None = None,
) -> tuple[int | None, int | None]:
    """查询个股全市场人气排名及排名变动。"""
    clean_code = normalize_stock_code(stock_code)
    if not ftshare_client.is_enabled:
        return None, None
    try:
        return ftshare_client.fetch_hot_rank(clean_code, trade_date=as_of_date)
    except Exception as exc:
        logger.debug("获取股票 %s 人气排名异常: %s", clean_code, exc)
        return None, None


def _compute_margin_summary(
    clean_code: str,
    as_of_date: str | None,
) -> tuple[float | None, float | None, float | None, str]:
    """计算近 3/5/20 日融资净买入（万元）及融资余额摘要。"""
    if not ftshare_client.is_enabled:
        return None, None, None, ""
    try:
        rows = ftshare_client.fetch_margin_details(clean_code, days=20, as_of_date=as_of_date)
    except Exception as exc:
        logger.debug("获取 %s 两融明细失败: %s", clean_code, exc)
        return None, None, None, ""
    if not rows:
        return None, None, None, ""

    def _sum_net_buy(slice_rows: list[dict[str, Any]]) -> tuple[float | None, int]:
        vals = []
        for r in slice_rows:
            buy = _to_float(r.get("margin_trading_buying_amount"))
            repay = _to_float(r.get("margin_trading_repayment_amount"))
            if buy is not None and repay is not None:
                vals.append(buy - repay)
        if not vals:
            return None, 0
        return round(sum(vals) / 10000.0, 2), len(vals)

    buy_3d_wan, cnt_3d = _sum_net_buy(rows[:3])
    buy_5d_wan, cnt_5d = _sum_net_buy(rows[:5])
    buy_20d_wan, cnt_20d = _sum_net_buy(rows[:20])
    bal = _to_float(rows[0].get("margin_trading_balance"))
    parts = []
    if bal is not None:
        parts.append(f"最新融资余额 {bal / 1e8:.2f} 亿元")
    if buy_3d_wan is not None:
        parts.append(f"近{cnt_3d}日融资净买入 {buy_3d_wan:+.2f} 万元")
    if buy_5d_wan is not None and cnt_5d > cnt_3d:
        parts.append(f"近{cnt_5d}日融资净买入 {buy_5d_wan:+.2f} 万元")
    if buy_20d_wan is not None and cnt_20d > cnt_5d:
        parts.append(f"近{cnt_20d}日融资净买入 {buy_20d_wan:+.2f} 万元")
    return buy_3d_wan, buy_5d_wan, buy_20d_wan, "，".join(parts)


def fetch_sentiment_fact(
    stock_code: str,
    flow_data: list[dict[str, Any]] | pd.DataFrame | None = None,
    df_lhb: pd.DataFrame | None = None,
    hot_rank: int | None = None,
    hot_rank_change: int | None = None,
    as_of_date: str | None = None,
) -> SentimentFact:
    """提取资金流向与市场情绪客观事实。"""
    clean_code = normalize_stock_code(stock_code)

    if flow_data is None:
        raw_flows = fetch_stock_fund_flow(clean_code, num_days=20, as_of_date=as_of_date)
    elif isinstance(flow_data, pd.DataFrame):
        raw_flows = flow_data.to_dict(orient="records")
    else:
        raw_flows = list(flow_data)

    if not raw_flows:
        raise ValueError(f"股票 {clean_code} 资金流向数据为空")

    if hot_rank is None and flow_data is None:
        hot_rank, hot_rank_change = fetch_stock_hot_rank(clean_code, as_of_date=as_of_date)

    latest_flow = raw_flows[0]
    trade_date = str(latest_flow.get("opendate", ""))

    # 当日主力净流入（元转万元）
    net_amount_1d = float(latest_flow.get("netamount", 0.0))
    main_net_inflow_1d = round(net_amount_1d / 10000.0, 2)

    # 近 3 日主力与散户净流入汇总
    flow_3d = raw_flows[:3]
    net_amount_3d = sum(float(item.get("netamount", 0.0)) for item in flow_3d)
    main_net_inflow_3d = round(net_amount_3d / 10000.0, 2)
    retail_net_inflow_3d = round(-main_net_inflow_3d, 2)

    ratio_list = [float(item.get("ratioamount", 0.0)) * 100.0 for item in flow_3d]
    main_inflow_pct_3d = round(sum(ratio_list) / len(ratio_list), 2) if ratio_list else 0.0

    # 近 5 日与近 20 日主力资金聚合
    flow_5d = raw_flows[:5]
    net_amounts_5d = [float(item.get("netamount", 0.0)) for item in flow_5d]
    main_net_inflow_5d = round(sum(net_amounts_5d) / 10000.0, 2)
    ratio_list_5d = [float(item.get("ratioamount", 0.0)) * 100.0 for item in flow_5d]
    main_inflow_pct_5d = round(sum(ratio_list_5d) / len(ratio_list_5d), 2) if ratio_list_5d else 0.0
    main_inflow_days_5d = sum(1 for val in net_amounts_5d if val > 0)

    flow_20d = raw_flows[:20]
    main_net_inflow_20d = round(sum(float(item.get("netamount", 0.0)) for item in flow_20d) / 10000.0, 2)

    cate_na = float(latest_flow.get("cate_na", 0.0))
    cate_ra = float(latest_flow.get("cate_ra", 0.0)) * 100.0
    if cate_na or cate_ra:
        sector_sentiment = f"所属板块当日主力净流入 {cate_na / 10000.0:+.2f} 万元，净流入占比 {cate_ra:+.2f}%"
    else:
        sector_sentiment = None

    if main_net_inflow_3d > 0 and main_inflow_pct_3d >= 2.0:
        market_sentiment = "BULLISH"
    elif main_net_inflow_3d < 0 and main_inflow_pct_3d <= -2.0:
        market_sentiment = "BEARISH"
    else:
        market_sentiment = "NEUTRAL"

    # 龙虎榜特征解析
    lhb_summary: str
    if df_lhb is not None and not df_lhb.empty:
        match = df_lhb[df_lhb["代码"] == clean_code]
        if not match.empty:
            r = match.iloc[0]
            lhb_net_wan = round(float(r.get("龙虎榜净买额", 0.0)) / 10000.0, 2)
            inst_net_wan = round(float(r.get("机构买入净额", 0.0)) / 10000.0, 2)
            lhb_summary = (
                f"近1个月上榜 {int(r.get('上榜次数', 0))} 次(最近 {r.get('最近上榜日', '')})，"
                f"龙虎榜净买额 {lhb_net_wan:+.2f} 万元，机构买入净额 {inst_net_wan:+.2f} 万元，"
                f"买方机构 {int(r.get('买方机构次数', 0))} 次，卖方机构 {int(r.get('卖方机构次数', 0))} 次"
            )
        else:
            lhb_summary = "近期未现身龙虎榜异动名单，交投以常规博弈为主"
    elif df_lhb is None:
        lhb_info = fetch_lhb_statistic(clean_code, as_of_date=as_of_date)
        if lhb_info:
            reason = lhb_info["上榜原因"]
            turnover = lhb_info.get("成交额")
            amt_str = f"，成交额 {turnover / 1e8:.2f} 亿元" if turnover else ""
            lhb_summary = f"当日现身龙虎榜：{reason}{amt_str}"
        else:
            lhb_summary = "近期未现身龙虎榜异动名单，交投以常规博弈为主"
    else:
        lhb_summary = "近期未现身龙虎榜异动名单，交投以常规博弈为主"

    margin_net_buy_3d: float | None = None
    margin_net_buy_5d: float | None = None
    margin_net_buy_20d: float | None = None
    margin_summary = ""
    if flow_data is None:
        margin_net_buy_3d, margin_net_buy_5d, margin_net_buy_20d, margin_summary = _compute_margin_summary(
            clean_code, as_of_date=as_of_date
        )

    summary_parts = [
        f"标的 {clean_code} 交易日 {trade_date}：",
        f"当日主力净流入 {main_net_inflow_1d:+.2f} 万元；",
        f"近3日主力累计净流入 {main_net_inflow_3d:+.2f} 万元(占比 {main_inflow_pct_3d:+.2f}%)，散户累计净流入 {retail_net_inflow_3d:+.2f} 万元；",
        f"近{len(flow_5d)}日主力累计净流入 {main_net_inflow_5d:+.2f} 万元(占比 {main_inflow_pct_5d:+.2f}%，净流入 {main_inflow_days_5d}/{len(flow_5d)} 日)；",
        f"近{len(flow_20d)}日主力累计净流入 {main_net_inflow_20d:+.2f} 万元；",
        f"情绪倾向 {market_sentiment}；",
    ]
    if sector_sentiment:
        summary_parts.append(f"{sector_sentiment}；")
    summary_parts.append(f"{lhb_summary}。")
    if hot_rank is not None:
        summary_parts.append(f"全市场人气排名第 {hot_rank} 位。")
    if margin_summary:
        summary_parts.append(f"{margin_summary}。")

    return SentimentFact(
        stock_code=clean_code,
        trade_date=trade_date,
        main_net_inflow_1d=main_net_inflow_1d,
        main_net_inflow_3d=main_net_inflow_3d,
        main_inflow_pct_3d=main_inflow_pct_3d,
        retail_net_inflow_3d=retail_net_inflow_3d,
        main_net_inflow_5d=main_net_inflow_5d,
        main_inflow_pct_5d=main_inflow_pct_5d,
        main_inflow_days_5d=main_inflow_days_5d,
        main_net_inflow_20d=main_net_inflow_20d,
        margin_net_buy_3d=margin_net_buy_3d,
        margin_net_buy_5d=margin_net_buy_5d,
        margin_net_buy_20d=margin_net_buy_20d,
        lhb_summary=lhb_summary,
        hot_rank=hot_rank,
        hot_rank_change=hot_rank_change,
        sector_sentiment=sector_sentiment,
        market_sentiment=market_sentiment,
        summary="".join(summary_parts),
    )
