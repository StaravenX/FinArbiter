"""资金流向与市场情绪数据获取工具。"""

from __future__ import annotations

import logging
from datetime import date, datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from fin_arbiter.research.analysts.schema import SentimentFact
from fin_arbiter.research.data.akshare_fallback import akshare_fallback_client
from fin_arbiter.research.data.ftshare import _to_float, ftshare_client, normalize_code
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    is_etf_code,
    normalize_stock_code,
)

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")


def _is_historical_date(as_of_date: str | None) -> bool:
    if not as_of_date:
        return False
    try:
        return date.fromisoformat(as_of_date[:10]) < datetime.now(_SHANGHAI_TZ).date()
    except ValueError:
        return False


def fetch_stock_fund_flow(
    stock_code: str,
    num_days: int = 20,
    as_of_date: str | None = None,
) -> list[dict[str, Any]]:
    """获取个股历史资金流向序列（按日期降序，未配置 FtShare 或异常时降级 AkShare）。"""
    clean_code = normalize_stock_code(stock_code)
    flows: list[dict[str, Any]] = []
    if ftshare_client.is_enabled:
        try:
            flows = ftshare_client.fetch_stock_fund_flow(clean_code, days=num_days, as_of_date=as_of_date)
        except Exception as exc:
            logger.warning("FtShare 资金流向获取 %s 失败，降级至 AkShare: %s", clean_code, exc)
    if not flows:
        try:
            flows = akshare_fallback_client.fetch_stock_fund_flow(
                clean_code, days=num_days, as_of_date=as_of_date
            )
        except Exception as exc:
            raise RuntimeError(f"获取股票 {clean_code} 资金流向数据失败: {exc}") from exc
    if not flows:
        raise ValueError(f"未获取到股票 {clean_code} 的资金流向数据")
    return flows


def fetch_lhb_statistic(
    stock_code: str,
    as_of_date: str | None = None,
) -> dict[str, Any] | None:
    """查询指定交易日龙虎榜信息，优先拉取买卖席位明细并汇总机构/北向动向。"""
    clean_code = normalize_stock_code(stock_code)
    if not ftshare_client.is_enabled:
        return None
    try:
        details = ftshare_client.fetch_lhb_stock_details(clean_code, trade_date=as_of_date)
    except Exception as exc:
        logger.debug("获取龙虎榜席位明细异常: %s", exc)
        details = []

    if details:
        row = details[0]
        reasons = row.get("reasons")
        reason_str = "；".join(str(r).strip() for r in reasons if str(r).strip()) if isinstance(reasons, list) else "异动上榜"
        inst_buy_cnt = inst_sell_cnt = 0
        inst_net_yuan = nb_net_yuan = 0.0
        for side_key, is_buy in (("top_buyers", True), ("top_sellers", False)):
            seats = row.get(side_key) or []
            if not isinstance(seats, list):
                continue
            for seat in seats:
                if not isinstance(seat, dict):
                    continue
                stype = str(seat.get("seat_type") or "").lower()
                net_val = _to_float(seat.get("net")) or 0.0
                if stype == "institution":
                    inst_net_yuan += net_val
                    if is_buy:
                        inst_buy_cnt += 1
                    else:
                        inst_sell_cnt += 1
                elif stype == "northbound":
                    nb_net_yuan += net_val
        return {
            "上榜原因": reason_str or "异动上榜",
            "涨跌幅": _to_float(row.get("change_rate")),
            "成交额": _to_float(row.get("turnover")),
            "净买额": _to_float(row.get("net_buy")),
            "机构买方席位数": inst_buy_cnt,
            "机构卖方席位数": inst_sell_cnt,
            "机构净额_万元": round(inst_net_yuan / 10000.0, 2) if (inst_buy_cnt or inst_sell_cnt) else None,
            "北向净额_万元": round(nb_net_yuan / 10000.0, 2) if nb_net_yuan else None,
        }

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
    if ftshare_client.is_enabled:
        try:
            return ftshare_client.fetch_hot_rank(clean_code, trade_date=as_of_date)
        except Exception as exc:
            logger.debug("获取股票 %s 人气排名异常，尝试 AkShare 降级: %s", clean_code, exc)
    if not _is_historical_date(as_of_date):
        return akshare_fallback_client.fetch_hot_rank(clean_code)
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


def _match_board_row(target_name: str, rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """按精确、去“概念”后缀或前缀包含规则匹配东方财富板块记录。"""
    target = target_name.strip()
    if not target:
        return None
    for row in rows:
        bname = str(row.get("board_name") or "").strip()
        if not bname:
            continue
        bcore = bname.removesuffix("概念").strip()
        if bname == target or bcore == target:
            return row
    for row in rows:
        bname = str(row.get("board_name") or "").strip()
        if bname and (target.startswith(bname) or bname.startswith(target)):
            return row
    return None


def _format_board_metric(
    label: str,
    flow_row: dict[str, Any] | None,
    ohlc_by_code: dict[str, dict[str, Any]],
) -> str | None:
    if flow_row is None:
        return None
    bcode = str(flow_row.get("board_code") or "").strip()
    bname = str(flow_row.get("board_name") or label).strip()
    ohlc = ohlc_by_code.get(bcode) if bcode else None
    chg = _to_float(ohlc.get("change_rate")) if ohlc else None
    s_net = _to_float(flow_row.get("main_net"))
    s_pct = _to_float(flow_row.get("main_pct"))
    metrics: list[str] = []
    if chg is not None:
        metrics.append(f"涨跌{chg:+.2f}%")
    if s_net is not None:
        pct_txt = f"({s_pct:+.2f}%)" if s_pct is not None else ""
        metrics.append(f"主力{s_net:+.2f}亿元{pct_txt}")
    if not metrics:
        return None
    return f"{label}[{bname}]{'/'.join(metrics)}"


def _build_etf_sentiment_fact(
    clean_code: str,
    as_of_date: str | None = None,
) -> SentimentFact:
    """场内 ETF 缺少个股主力资金流接口时，基于日 K 成交额与量能特征构建情绪事实。"""
    trade_date = (as_of_date or datetime.now(_SHANGHAI_TZ).date().isoformat())[:10]
    summary_parts = [f"标的 {clean_code} 为场内 ETF，无个股主力/散户分档资金流披露"]
    try:
        df = fetch_daily_kline(clean_code, days=30, as_of_date=as_of_date)
        if not df.empty:
            trade_date = str(df["date"].iloc[-1])
            amt_s = pd.to_numeric(df["amount"], errors="coerce").dropna()
            if not amt_s.empty:
                latest_amt = float(amt_s.iloc[-1]) / 1e8
                avg5 = float(amt_s.tail(5).mean()) / 1e8
                avg20 = float(amt_s.tail(20).mean()) / 1e8
                ratio = round(latest_amt / avg20, 2) if avg20 > 0 else None
                ratio_desc = f"，相对 20 日均额量比 {ratio:.2f}" if ratio is not None else ""
                summary_parts.append(
                    f"当日成交额 {latest_amt:.2f} 亿元（5日均 {avg5:.2f} 亿 / 20日均 {avg20:.2f} 亿{ratio_desc}）"
                )
    except Exception as exc:
        logger.debug("ETF %s 量能情绪补齐失败: %s", clean_code, exc)

    return SentimentFact(
        stock_code=clean_code,
        trade_date=trade_date,
        sector_sentiment="场内ETF流动性追踪（无个股主力/散户分档资金流）",
        market_sentiment="NEUTRAL",
        summary="；".join(summary_parts) + "。",
    )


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
        if is_etf_code(clean_code):
            try:
                raw_flows = fetch_stock_fund_flow(clean_code, num_days=20, as_of_date=as_of_date)
            except Exception:
                return _build_etf_sentiment_fact(clean_code, as_of_date=as_of_date)
        else:
            raw_flows = fetch_stock_fund_flow(clean_code, num_days=20, as_of_date=as_of_date)
    elif isinstance(flow_data, pd.DataFrame):
        raw_flows = flow_data.to_dict(orient="records")
    else:
        raw_flows = list(flow_data)

    if not raw_flows:
        if is_etf_code(clean_code):
            return _build_etf_sentiment_fact(clean_code, as_of_date=as_of_date)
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
    sector_parts: list[str] = []
    if cate_na or cate_ra:
        sector_parts.append(f"所属板块当日主力净流入 {cate_na / 10000.0:+.2f} 万元，净流入占比 {cate_ra:+.2f}%")
    elif flow_data is None and ftshare_client.is_enabled:
        try:
            snap = ftshare_client.get_cached_market_snapshot(as_of_date)
            ind_name = ""
            concepts: list[str] = []
            if snap is not None and not snap.empty and "stock_code" in snap.columns:
                m = snap[snap["stock_code"].astype(str) == clean_code]
                if not m.empty:
                    snap_row = m.iloc[0]
                    if "industry" in snap.columns and pd.notna(snap_row["industry"]):
                        ind_name = str(snap_row["industry"]).strip()
                    if "concept_sectors" in snap.columns and isinstance(snap_row["concept_sectors"], list):
                        concepts = [str(c).strip() for c in snap_row["concept_sectors"] if str(c).strip()]

            if ind_name or concepts:
                ohlc_by_code: dict[str, dict[str, Any]] = {}
                try:
                    for r in ftshare_client.fetch_all_board_daily_ohlc(trade_date=as_of_date):
                        bcode = str(r.get("board_code") or "").strip()
                        if bcode:
                            ohlc_by_code[bcode] = r
                except Exception as exc:
                    logger.debug("获取 %s 板块日线 OHLC 失败: %s", clean_code, exc)

                if ind_name:
                    sec_rows = ftshare_client.fetch_sector_fund_flow(trade_date=as_of_date, board_type="industry")
                    matched_sec = _match_board_row(ind_name, sec_rows)
                    if ind_text := _format_board_metric("行业", matched_sec, ohlc_by_code):
                        sector_parts.append(ind_text)

                if concepts:
                    try:
                        concept_rows = ftshare_client.fetch_sector_fund_flow(
                            trade_date=as_of_date, board_type="concept"
                        )
                        seen_codes: set[str] = set()
                        for cname in concepts:
                            matched_c = _match_board_row(cname, concept_rows)
                            if matched_c is None:
                                continue
                            bcode = str(matched_c.get("board_code") or "").strip()
                            if bcode and bcode in seen_codes:
                                continue
                            if c_text := _format_board_metric("概念", matched_c, ohlc_by_code):
                                if bcode:
                                    seen_codes.add(bcode)
                                sector_parts.append(c_text)
                            if len(seen_codes) >= 3:
                                break
                    except Exception as exc:
                        logger.debug("获取 %s 概念板块资金流失败: %s", clean_code, exc)
        except Exception as exc:
            logger.debug("获取 %s 板块资金与涨跌失败: %s", clean_code, exc)

    sector_sentiment = "；".join(sector_parts) if sector_parts else None

    if main_net_inflow_3d > 0 and main_inflow_pct_3d >= 2.0:
        market_sentiment = "BULLISH"
    elif main_net_inflow_3d < 0 and main_inflow_pct_3d <= -2.0:
        market_sentiment = "BEARISH"
    else:
        market_sentiment = "NEUTRAL"

    # 龙虎榜特征解析（无 FtShare 且非历史日期时回退 AkShare 近 1 月龙虎榜统计）
    if df_lhb is None and not ftshare_client.is_enabled and not _is_historical_date(as_of_date):
        df_lhb = akshare_fallback_client.fetch_lhb_statistics()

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
            parts = [f"当日现身龙虎榜：{reason}"]
            if turnover:
                parts.append(f"成交额 {turnover / 1e8:.2f} 亿元")
            if lhb_info.get("机构净额_万元") is not None:
                parts.append(
                    f"机构席位买{lhb_info.get('机构买方席位数', 0)}/卖{lhb_info.get('机构卖方席位数', 0)}"
                    f"（净额 {lhb_info['机构净额_万元']:+.2f} 万元）"
                )
            if lhb_info.get("北向净额_万元") is not None:
                parts.append(f"沪深股通席位净额 {lhb_info['北向净额_万元']:+.2f} 万元")
            lhb_summary = "，".join(parts)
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
