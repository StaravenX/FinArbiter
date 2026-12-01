"""资金流向与市场情绪数据采掘工具。"""

import logging
from datetime import datetime
from typing import Any

import akshare as ak
import pandas as pd
import requests

from fin_arbiter.research.analysts.schema import SentimentFact
from fin_arbiter.research.data.iwencai import iwencai_client
from fin_arbiter.research.data.market_data import normalize_stock_code, to_market_symbol

logger = logging.getLogger(__name__)

SINA_MONEY_FLOW_URL = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/MoneyFlow.ssl_qsfx_zjlrqs"


def fetch_stock_fund_flow(stock_code: str, num_days: int = 20) -> list[dict[str, Any]]:
    """获取标的历史主力资金流向明细。

    Args:
        stock_code: 股票代码。
        num_days: 获取的历史交易日天数，默认 20 日。

    Returns:
        包含每日主力资金流向的字典列表，按日期降序排列。
    """
    clean_code = normalize_stock_code(stock_code)
    symbol = to_market_symbol(clean_code)

    session = requests.Session()
    session.trust_env = False

    params = {
        "page": 1,
        "num": num_days,
        "sort": "opendate",
        "asc": 0,
        "daima": symbol,
    }
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    }

    try:
        response = session.get(SINA_MONEY_FLOW_URL, params=params, headers=headers, timeout=5)
        response.raise_for_status()
        data = response.json()
        if not isinstance(data, list) or len(data) == 0:
            raise ValueError(f"未检索到股票 {clean_code} 的资金流数据")
        return data
    except Exception as exc:
        logger.warning("获取股票 %s 资金流向数据失败: %s", clean_code, exc)
        raise RuntimeError(f"获取股票 {clean_code} 资金流向数据失败: {exc}") from exc


def fetch_lhb_statistic(stock_code: str) -> dict[str, Any] | None:
    """获取标的近一月龙虎榜与机构席位统计。

    Args:
        stock_code: 股票代码。

    Returns:
        若上榜则返回龙虎榜统计字典，未上榜则返回 None。
    """
    clean_code = normalize_stock_code(stock_code)
    try:
        df_lhb = ak.stock_lhb_stock_statistic_em(symbol="近一月")
        if df_lhb is None or df_lhb.empty:
            return None
        match = df_lhb[df_lhb["代码"] == clean_code]
        if match.empty:
            return None
        row = match.iloc[0]
        return {
            "上榜次数": int(row.get("上榜次数", 0)),
            "最近上榜日": str(row.get("最近上榜日", "")),
            "龙虎榜净买额": float(row.get("龙虎榜净买额", 0.0)),
            "机构买入净额": float(row.get("机构买入净额", 0.0)),
            "买方机构次数": int(row.get("买方机构次数", 0)),
            "卖方机构次数": int(row.get("卖方机构次数", 0)),
        }
    except Exception as exc:
        logger.debug("获取股票 %s 龙虎榜数据异常: %s", clean_code, exc)
        return None


def fetch_stock_hot_rank(stock_code: str) -> tuple[int | None, int | None]:
    """获取标的全市场人气排名与变动位次。

    Args:
        stock_code: 股票代码。

    Returns:
        元组 (当前排名, 变动位次)。获取失败或未匹配时返回 (None, None)。
    """
    clean_code = normalize_stock_code(stock_code)
    prefix = "SH" if clean_code.startswith(("60", "68")) else "SZ"
    sym = f"{prefix}{clean_code}"

    session = requests.Session()
    session.trust_env = False
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

    try:
        # 1. 查询全市场前 100 榜单
        url_all = "https://emappdata.eastmoney.com/stockrank/getAllCurrentList"
        payload_all = {
            "appId": "appId01",
            "globalId": "786e4c21-70dc-435a-93bb-38",
            "marketType": "",
            "pageNo": 1,
            "pageSize": 100,
        }
        res_all = session.post(url_all, json=payload_all, headers=headers, timeout=3)
        if res_all.status_code == 200:
            items = res_all.json().get("data", [])
            for item in items:
                if item.get("sc") == sym:
                    rank = int(item.get("rk", 0)) if item.get("rk") is not None else None
                    change = int(item.get("rc", 0)) if item.get("rc") is not None else None
                    return rank, change

        # 2. 未在前 100 时查询单股实时排名
        url_single = "https://emappdata.eastmoney.com/stockrank/getCurrentList"
        payload_single = {
            "appId": "appId01",
            "globalId": "786e4c21-70dc-435a-93bb-38",
            "marketType": "",
            "srcSecurityCode": sym,
        }
        res_single = session.post(url_single, json=payload_single, headers=headers, timeout=3)
        if res_single.status_code == 200:
            data_single = res_single.json().get("data", [])
            if data_single:
                latest_rank = data_single[-1].get("rank")
                init_rank = data_single[0].get("rank")
                change = (init_rank - latest_rank) if init_rank and latest_rank else 0
                return latest_rank, change
    except Exception as exc:
        logger.debug("获取股票 %s 人气排名异常: %s", clean_code, exc)

    return None, None


def fetch_sentiment_fact(
    stock_code: str,
    flow_data: list[dict[str, Any]] | pd.DataFrame | None = None,
    df_lhb: pd.DataFrame | None = None,
    hot_rank: int | None = None,
    hot_rank_change: int | None = None,
) -> SentimentFact:
    """提取资金流向与市场情绪客观事实。

    Args:
        stock_code: 股票代码。
        flow_data: 可选的资金流向数据列表或 DataFrame。
        df_lhb: 可选的龙虎榜统计 DataFrame。
        hot_rank: 可选的人气排名。
        hot_rank_change: 可选的人气排名变动。

    Returns:
        结构化 SentimentFact 实体。
    """
    clean_code = normalize_stock_code(stock_code)

    # 1. 资金流向数据标准化与可选问财增强
    iw_sent: dict[str, Any] | None = None
    if flow_data is None:
        iw_sent = iwencai_client.fetch_sentiment_enrichment(clean_code) if iwencai_client.is_enabled else None
        try:
            raw_flows = fetch_stock_fund_flow(clean_code, num_days=20)
        except Exception:
            if iw_sent and iw_sent.get("main_net_inflow_1d_wan") is not None:
                raw_flows = [
                    {
                        "opendate": iw_sent.get("trade_date") or datetime.now().strftime("%Y-%m-%d"),
                        "netamount": float(iw_sent["main_net_inflow_1d_wan"]) * 10000.0,
                        "ratioamount": 0.0,
                        "cate_na": 0.0,
                        "cate_ra": 0.0,
                    }
                ]
            else:
                raise
    elif isinstance(flow_data, pd.DataFrame):
        raw_flows = flow_data.to_dict(orient="records")
    else:
        raw_flows = list(flow_data)

    if not raw_flows:
        raise ValueError(f"股票 {clean_code} 资金流向数据为空")

    # 人气排名自动获取
    if hot_rank is None and flow_data is None:
        hot_rank, hot_rank_change = fetch_stock_hot_rank(clean_code)

    latest_flow = raw_flows[0]
    trade_date = str(latest_flow.get("opendate", ""))

    # 当日主力净流入(元转万元)
    net_amount_1d = float(latest_flow.get("netamount", 0.0))
    main_net_inflow_1d = round(net_amount_1d / 10000.0, 2)

    # 近3日主力与散户净流入汇总
    flow_3d = raw_flows[:3]
    net_amount_3d = sum(float(item.get("netamount", 0.0)) for item in flow_3d)
    main_net_inflow_3d = round(net_amount_3d / 10000.0, 2)
    retail_net_inflow_3d = round(-main_net_inflow_3d, 2)

    # 近3日主力净流入占成交额比例平均值
    ratio_list = [float(item.get("ratioamount", 0.0)) * 100.0 for item in flow_3d]
    main_inflow_pct_3d = round(sum(ratio_list) / len(ratio_list), 2) if ratio_list else 0.0

    # 所属板块情绪
    cate_na = float(latest_flow.get("cate_na", 0.0))
    cate_ra = float(latest_flow.get("cate_ra", 0.0)) * 100.0
    cate_na_wan = round(cate_na / 10000.0, 2)
    sector_sentiment = (
        f"所属板块当日主力净流入 {cate_na_wan:+.2f} 万元，"
        f"净流入占比 {cate_ra:+.2f}%"
    )

    # 市场情绪倾向定性
    if main_net_inflow_3d > 0 and main_inflow_pct_3d >= 2.0:
        market_sentiment = "BULLISH"
    elif main_net_inflow_3d < 0 and main_inflow_pct_3d <= -2.0:
        market_sentiment = "BEARISH"
    else:
        market_sentiment = "NEUTRAL"

    # 2. 龙虎榜特征解析
    lhb_info: dict[str, Any] | None = None
    if df_lhb is not None and not df_lhb.empty:
        match = df_lhb[df_lhb["代码"] == clean_code]
        if not match.empty:
            r = match.iloc[0]
            lhb_info = {
                "上榜次数": int(r.get("上榜次数", 0)),
                "最近上榜日": str(r.get("最近上榜日", "")),
                "龙虎榜净买额": float(r.get("龙虎榜净买额", 0.0)),
                "机构买入净额": float(r.get("机构买入净额", 0.0)),
                "买方机构次数": int(r.get("买方机构次数", 0)),
                "卖方机构次数": int(r.get("卖方机构次数", 0)),
            }
    elif df_lhb is None:
        lhb_info = fetch_lhb_statistic(clean_code)

    if lhb_info:
        lhb_net_wan = round(lhb_info["龙虎榜净买额"] / 10000.0, 2)
        inst_net_wan = round(lhb_info["机构买入净额"] / 10000.0, 2)
        lhb_summary = (
            f"近1个月上榜 {lhb_info['上榜次数']} 次(最近 {lhb_info['最近上榜日']})，"
            f"龙虎榜净买额 {lhb_net_wan:+.2f} 万元，机构买入净额 {inst_net_wan:+.2f} 万元，"
            f"买方机构 {lhb_info['买方机构次数']} 次，卖方机构 {lhb_info['卖方机构次数']} 次"
        )
    else:
        lhb_summary = "近1个月未现身龙虎榜异动名单，交投以常规博弈为主"

    # 3. 客观摘要提炼
    summary_parts = [
        f"标的 {clean_code} 交易日 {trade_date}：",
        f"当日主力净流入 {main_net_inflow_1d:+.2f} 万元；",
        f"近3日主力累计净流入 {main_net_inflow_3d:+.2f} 万元(占比 {main_inflow_pct_3d:+.2f}%)，散户累计净流入 {retail_net_inflow_3d:+.2f} 万元；",
        f"情绪倾向 {market_sentiment}；{sector_sentiment}；{lhb_summary}。",
    ]
    margin_net_buy_3d = iw_sent.get("margin_net_buy_3d_wan") if iw_sent else None
    if hot_rank is not None:
        summary_parts.append(f"全市场人气排名第 {hot_rank} 位。")
    if iw_sent and iw_sent.get("summary_line"):
        summary_parts.append(f"{iw_sent['summary_line']}。")

    summary = "".join(summary_parts)

    return SentimentFact(
        stock_code=clean_code,
        trade_date=trade_date,
        main_net_inflow_1d=main_net_inflow_1d,
        main_net_inflow_3d=main_net_inflow_3d,
        main_inflow_pct_3d=main_inflow_pct_3d,
        retail_net_inflow_3d=retail_net_inflow_3d,
        margin_net_buy_3d=margin_net_buy_3d,
        lhb_summary=lhb_summary,
        hot_rank=hot_rank,
        hot_rank_change=hot_rank_change,
        sector_sentiment=sector_sentiment,
        market_sentiment=market_sentiment,
        summary=summary,
    )
