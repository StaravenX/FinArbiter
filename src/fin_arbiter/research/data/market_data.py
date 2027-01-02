"""行情数据获取与清洗工具。"""

import logging
import re
from typing import Any

import pandas as pd
import requests

from fin_arbiter.research.data.akshare_fallback import akshare_fallback_client
from fin_arbiter.research.data.ftshare import ftshare_client
from fin_arbiter.research.data.symbols import (
    get_exchange_prefix,
    is_etf_code,
    normalize_stock_code,
    price_decimals,
    to_market_symbol,
)

__all__ = [
    "fetch_daily_kline",
    "fetch_index_daily_kline",
    "fetch_tencent_realtime_quote",
    "get_exchange_prefix",
    "is_etf_code",
    "normalize_stock_code",
    "price_decimals",
    "to_market_symbol",
]

_TENCENT_KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
_TENCENT_QUOTE_URL = "https://qt.gtimg.cn/q="
_TENCENT_TIMEOUT = (5.0, 10.0)
_TARGET_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "pct_change",
    "turnover_rate",
]

logger = logging.getLogger(__name__)


def fetch_tencent_realtime_quote(stock_code: str) -> dict[str, Any] | None:
    """通过腾讯行情接口查询单只 A 股或场内 ETF 的简称、现价与当日涨跌幅。"""
    code = normalize_stock_code(stock_code)
    symbol = to_market_symbol(code)
    try:
        resp = requests.get(f"{_TENCENT_QUOTE_URL}{symbol}", timeout=_TENCENT_TIMEOUT)
        resp.raise_for_status()
        resp.encoding = "gbk"
    except Exception as exc:
        logger.debug("腾讯实时行情查询 %s 失败: %s", symbol, exc)
        return None

    m = re.search(rf'v_{re.escape(symbol)}="(.*)";?', resp.text)
    if not m or not m.group(1):
        return None
    fields = m.group(1).split("~")
    if len(fields) <= 32:
        return None
    name = fields[1].strip()
    px = _parse_optional_float(fields[3])
    pct = _parse_optional_float(fields[32])
    if not name and px is None:
        return None
    return {
        "stock_code": code,
        "stock_name": name or code,
        "current_price": px if px is not None else 0.0,
        "industry": "场内ETF" if is_etf_code(code) else None,
        "pct_change_1d": pct if pct is not None else 0.0,
    }


def _parse_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, (bool, dict, list)):
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except (ValueError, TypeError):
        return None


def _fetch_tencent_daily_kline(symbol: str, days: int, adjust: str) -> pd.DataFrame:
    """从腾讯财经纯 JSON 接口获取日 K 线（未配置 FtShare Key 时的零配置兜底）。"""
    param_adjust = adjust if adjust in {"qfq", "hfq"} else ""
    count = max(int(days) + 1, 2)
    resp = requests.get(
        _TENCENT_KLINE_URL,
        params={"param": f"{symbol},day,,,{count},{param_adjust}"},
        timeout=_TENCENT_TIMEOUT,
    )
    resp.raise_for_status()
    payload = resp.json()

    stock_data = ((payload.get("data") or {}).get(symbol)) if isinstance(payload, dict) else None
    if not isinstance(stock_data, dict):
        return pd.DataFrame()

    key = f"{param_adjust}day" if param_adjust else "day"
    rows = stock_data.get(key) or stock_data.get("day") or []
    if not isinstance(rows, list) or not rows:
        return pd.DataFrame()

    records: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) < 6:
            continue
        open_p = _parse_optional_float(row[1])
        close_p = _parse_optional_float(row[2])
        high_p = _parse_optional_float(row[3])
        low_p = _parse_optional_float(row[4])
        vol_hand = _parse_optional_float(row[5])
        if None in (open_p, close_p, high_p, low_p, vol_hand):
            continue
        volume = vol_hand * 100.0
        turnover_rate = _parse_optional_float(row[7]) if len(row) > 7 else None
        amount_wan = _parse_optional_float(row[8]) if len(row) > 8 else None
        amount = amount_wan * 10000.0 if amount_wan is not None else close_p * volume
        records.append(
            {
                "date": str(row[0]).strip(),
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": volume,
                "amount": amount,
                "turnover_rate": turnover_rate,
            }
        )
    return pd.DataFrame(records)


def fetch_daily_kline(
    stock_code: str,
    days: int = 180,
    adjust: str = "qfq",
    as_of_date: str | None = None,
) -> pd.DataFrame:
    """获取标的历史日 K 线数据并清洗标准化。

    已配置 FTSHARE_API_KEY 时优先走 FtShare 接口（支持严格 as_of_date 截断）；
    未配置或异常时降级至腾讯纯 JSON 日 K 接口。
    """
    clean_code = normalize_stock_code(stock_code)
    symbol = to_market_symbol(clean_code)

    df = pd.DataFrame()
    if ftshare_client.is_enabled and not is_etf_code(clean_code):
        try:
            df = ftshare_client.fetch_daily_kline(
                clean_code,
                days=days,
                adjust=adjust,
                as_of_date=as_of_date,
            )
        except Exception as exc:
            logger.warning("FtShare 日K线获取 %s 失败，降级至腾讯接口: %s", clean_code, exc)

    if df.empty:
        try:
            fetch_days = days if not as_of_date else max(days, 360)
            df = _fetch_tencent_daily_kline(symbol=symbol, days=fetch_days, adjust=adjust)
            if as_of_date and not df.empty:
                cutoff = pd.to_datetime(as_of_date).strftime("%Y-%m-%d")
                if (pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d") <= cutoff).sum() == 0:
                    df = pd.DataFrame()
        except Exception as exc:
            logger.warning("腾讯日K线获取 %s 失败，降级至 AkShare: %s", clean_code, exc)
            df = pd.DataFrame()

    if df.empty:
        try:
            df = akshare_fallback_client.fetch_daily_kline(
                clean_code,
                days=days,
                adjust=adjust,
                as_of_date=as_of_date,
            )
        except Exception as exc:
            raise RuntimeError(f"获取股票 {clean_code} 行情数据失败: {exc}") from exc

    if df is None or df.empty:
        raise ValueError(f"未检索到股票 {clean_code} 的行情数据")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    if as_of_date:
        cutoff = pd.to_datetime(as_of_date).strftime("%Y-%m-%d")
        df = df[df["date"] <= cutoff]
    if df.empty:
        raise ValueError(f"未检索到股票 {clean_code} 截至 {as_of_date} 的行情数据")

    df = df.sort_values("date").drop_duplicates(subset=["date"], keep="last").reset_index(drop=True)
    # 切片前计算涨跌幅，避免首行缺失
    df["pct_change"] = (df["close"].pct_change() * 100).round(2)
    df["turnover_rate"] = pd.to_numeric(df["turnover_rate"], errors="coerce").round(4)

    return df[_TARGET_COLUMNS].tail(days).reset_index(drop=True)


def fetch_index_daily_kline(symbol: str = "sh000300", days: int = 180) -> pd.DataFrame:
    """获取宽基指数日 K 线数据；网络异常或无数据时返回空表以便上游降级。"""
    try:
        df = _fetch_tencent_daily_kline(symbol=symbol, days=days, adjust="")
    except Exception as exc:
        logger.warning("获取指数 %s 日K线失败: %s", symbol, exc)
        return pd.DataFrame()

    if df is None or df.empty:
        return pd.DataFrame()

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("date").reset_index(drop=True)
    cols = ["date", "open", "high", "low", "close", "volume", "amount"]
    return df[cols].tail(days).reset_index(drop=True)
