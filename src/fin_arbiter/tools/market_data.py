"""行情数据获取与清洗工具。"""

import re

import akshare as ak
import pandas as pd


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


def fetch_daily_kline(
    stock_code: str,
    days: int = 180,
    adjust: str = "qfq",
) -> pd.DataFrame:
    """获取标的前复权历史日K线数据并清洗标准化。

    Args:
        stock_code: 股票代码（支持 '600519' 或 '600519.SH'）。
        days: 获取的最近交易日天数，默认 180 天。
        adjust: 复权类型，默认前复权 'qfq'。

    Returns:
        包含标准化列的 DataFrame，按日期升序排列:
        ['date', 'open', 'high', 'low', 'close', 'volume', 'amount', 'pct_change', 'turnover_rate']

    Raises:
        ValueError: 股票代码不合法或未检索到行情数据。
        RuntimeError: 外部数据源接口请求异常。
    """
    clean_code = normalize_stock_code(stock_code)
    symbol = to_market_symbol(clean_code)

    try:
        raw_df = ak.stock_zh_a_daily(symbol=symbol, adjust=adjust)
    except Exception as exc:
        raise RuntimeError(f"获取股票 {clean_code} 行情数据失败: {exc}") from exc

    if raw_df is None or raw_df.empty:
        raise ValueError(f"未检索到股票 {clean_code} 的行情数据")

    df = raw_df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    df = df.sort_values("date").reset_index(drop=True)

    # 在切片前计算涨跌幅，确保切片后首行数值不为 NaN
    df["pct_change"] = (df["close"].pct_change() * 100).round(2)
    df["turnover_rate"] = (df["turnover"] * 100).round(4)

    target_columns = [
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
    return df[target_columns].tail(days).reset_index(drop=True)


def fetch_intraday_kline(
    stock_code: str,
    period: str = "1",
    days: int = 1,
) -> pd.DataFrame:
    """获取标的日内分钟级K线（分时走势）并清洗计算均价线。

    Args:
        stock_code: 股票代码（支持 '600519' 或 '600519.SH'）。
        period: 分钟级别周期，可选 '1', '5', '15', '30', '60'，默认 '1'。
        days: 获取的最近交易日天数，默认 1 天（即当天分时走势）。

    Returns:
        包含标准化列的 DataFrame，按时间升序排列:
        ['datetime', 'open', 'high', 'low', 'close', 'volume', 'amount', 'vwap']

    Raises:
        ValueError: 周期不支持、股票代码不合法或未检索到行情数据。
        RuntimeError: 外部数据源接口请求异常。
    """
    valid_periods = {"1", "5", "15", "30", "60"}
    if period not in valid_periods:
        raise ValueError(f"不支持的周期: {period}，可选范围为 {valid_periods}")

    clean_code = normalize_stock_code(stock_code)
    symbol = to_market_symbol(clean_code)

    try:
        raw_df = ak.stock_zh_a_minute(symbol=symbol, period=period)
    except Exception as exc:
        raise RuntimeError(f"获取股票 {clean_code} 分钟行情数据失败: {exc}") from exc

    if raw_df is None or raw_df.empty:
        raise ValueError(f"未检索到股票 {clean_code} 的分钟行情数据")

    df = raw_df.copy().rename(columns={"day": "datetime"})
    numeric_cols = ["open", "high", "low", "close", "volume", "amount"]
    df[numeric_cols] = df[numeric_cols].astype(float)

    df["_date"] = df["datetime"].str.slice(0, 10)
    available_dates = df["_date"].drop_duplicates().tolist()
    target_dates = set(available_dates[-days:])
    df = df[df["_date"].isin(target_dates)].copy()

    # 计算分时成交量加权均价（VWAP）
    cumsum_amount = df.groupby("_date")["amount"].cumsum()
    cumsum_volume = df.groupby("_date")["volume"].cumsum()
    df["vwap"] = (cumsum_amount / cumsum_volume.replace(0, pd.NA)).fillna(df["close"]).round(2)

    target_columns = ["datetime", "open", "high", "low", "close", "volume", "amount", "vwap"]
    return df[target_columns].reset_index(drop=True)
