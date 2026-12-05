"""行情数据获取与清洗工具。"""

import logging
import re
import threading
from typing import Any

import akshare as ak
import pandas as pd
import requests

_DAILY_KLINE_LOCK = threading.Lock()
_TENCENT_KLINE_URL = "https://proxy.finance.qq.com/ifzqgtimg/appstock/app/newfqkline/get"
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


def normalize_stock_code(stock_code: str) -> str:
    """标准化6位A股股票代码，去除市场后缀与空白。"""
    cleaned = re.sub(r"\D", "", stock_code.strip())
    if len(cleaned) != 6:
        raise ValueError(f"无效的股票代码: {stock_code}，必须包含6位数字")
    return cleaned


def to_market_symbol(stock_code: str) -> str:
    """转换为带交易所前缀的代码（如 sh600519、sz000001、bj830832）。"""
    code = normalize_stock_code(stock_code)
    if code.startswith(("60", "68", "90")):
        return f"sh{code}"
    if code.startswith(("00", "30", "20")):
        return f"sz{code}"
    return f"bj{code}"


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
    """从腾讯财经纯 JSON 接口获取日K线数据（线程安全，无需 JS 运行时）。"""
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


def _fetch_akshare_daily_kline(symbol: str, adjust: str) -> pd.DataFrame:
    """使用 akshare（新浪源）抓取日K线作为降级兜底，并串行保护 V8 运行时。"""
    with _DAILY_KLINE_LOCK:
        raw_df = ak.stock_zh_a_daily(symbol=symbol, adjust=adjust)
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    df = raw_df.copy()
    if "turnover" in df.columns:
        df["turnover_rate"] = df["turnover"] * 100
    elif "turnover_rate" not in df.columns:
        df["turnover_rate"] = None
    return df


def fetch_daily_kline(
    stock_code: str,
    days: int = 180,
    adjust: str = "qfq",
) -> pd.DataFrame:
    """获取标的历史日K线数据并清洗标准化。

    优先请求腾讯纯 JSON 日K接口（支持多线程并发）；异常或空数据时降级至新浪源。
    """
    clean_code = normalize_stock_code(stock_code)
    symbol = to_market_symbol(clean_code)

    df = pd.DataFrame()
    primary_exc: Exception | None = None
    try:
        df = _fetch_tencent_daily_kline(symbol=symbol, days=days, adjust=adjust)
    except Exception as exc:
        primary_exc = exc
        logger.warning("腾讯日K线接口获取 %s 失败，降级至新浪接口: %s", clean_code, exc)

    if df.empty:
        if primary_exc is None:
            logger.warning("腾讯日K线接口返回空数据 (%s)，降级至新浪接口", clean_code)
        try:
            df = _fetch_akshare_daily_kline(symbol=symbol, adjust=adjust)
        except Exception as exc:
            raise RuntimeError(f"获取股票 {clean_code} 行情数据失败: {exc}") from exc

    if df is None or df.empty:
        raise ValueError(f"未检索到股票 {clean_code} 的行情数据")

    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("date").reset_index(drop=True)

    # 在切片前计算涨跌幅，确保切片后首行数值不为 NaN
    df["pct_change"] = (df["close"].pct_change() * 100).round(2)
    df["turnover_rate"] = pd.to_numeric(df["turnover_rate"], errors="coerce").round(4)

    return df[_TARGET_COLUMNS].tail(days).reset_index(drop=True)


def fetch_index_daily_kline(symbol: str = "sh000300", days: int = 180) -> pd.DataFrame:
    """获取宽基指数日K线数据；网络异常或无数据时返回空表以便上游降级。"""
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
