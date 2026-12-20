"""技术指标计算与量化特征提取工具。"""

import pandas as pd

from fin_arbiter.research.analysts.schema import TechnicalFact


def calculate_technical_indicators(
    df: pd.DataFrame,
    stock_code: str,
    chart_path: str | None = None,
) -> TechnicalFact:
    """计算标的历史日K线的技术指标并生成 TechnicalFact 事实实体。

    Args:
        df: 包含日K线标准化字段的 DataFrame，需按日期升序排列。
            必要字段: ['date', 'open', 'high', 'low', 'close', 'volume']。
        stock_code: 标的代码。
        chart_path: 可选的K线图表文件路径。

    Returns:
        TechnicalFact 结构化事实对象。

    Raises:
        ValueError: 数据行数不足20行或缺少必要列。
    """
    required_cols = {"date", "open", "high", "low", "close", "volume"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要的数据列: {missing}")

    if len(df) < 20:
        raise ValueError(f"计算技术指标至少需要20个交易日K线数据，当前仅 {len(df)} 行")

    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    current_price = round(float(close.iloc[-1]), 2)
    trade_date = str(df["date"].iloc[-1])

    # 1. 动量与涨跌幅
    pct_change_1d = round(float((close.iloc[-1] - close.iloc[-2]) / close.iloc[-2] * 100), 2)
    pct_change_5d = (
        round(float((close.iloc[-1] - close.iloc[-6]) / close.iloc[-6] * 100), 2)
        if len(df) >= 6
        else None
    )
    pct_change_20d = (
        round(float((close.iloc[-1] - close.iloc[-21]) / close.iloc[-21] * 100), 2)
        if len(df) >= 21
        else None
    )

    # 2. 均线系统
    ma5 = round(float(close.rolling(5).mean().iloc[-1]), 2)
    ma10 = round(float(close.rolling(10).mean().iloc[-1]), 2) if len(df) >= 10 else None
    ma20 = round(float(close.rolling(20).mean().iloc[-1]), 2)
    ma60 = round(float(close.rolling(60).mean().iloc[-1]), 2) if len(df) >= 60 else None
    bias_ma20 = round(float((current_price - ma20) / ma20 * 100), 2)

    ma_trend = _evaluate_ma_trend(current_price, ma5, ma10, ma20, ma60)

    # 3. 量价配合与换手率
    turnover_rate = (
        round(float(df["turnover_rate"].iloc[-1]), 4)
        if "turnover_rate" in df.columns and pd.notna(df["turnover_rate"].iloc[-1])
        else None
    )

    vol_ratio_5d = None
    if len(df) >= 6:
        prior_5d_vol_mean = float(volume.iloc[-6:-1].mean())
        if prior_5d_vol_mean > 0:
            vol_ratio_5d = round(float(volume.iloc[-1] / prior_5d_vol_mean), 2)

    volume_price_pattern = _evaluate_volume_price_pattern(pct_change_1d, vol_ratio_5d)

    # 4. RSI-14 (Wilder 平滑)
    rsi_14 = _calculate_rsi_14(close)

    # 5. MACD (12, 26, 9)
    macd_signal = _calculate_macd_signal(close)

    # 6. 布林带 (20, 2)
    bollinger_status = _evaluate_bollinger_status(close, ma20)

    # 7. 价格波动区间与高点回撤（客观统计）
    recent_20 = df.tail(20)
    recent_20d_low = round(float(recent_20["low"].min()), 2)
    recent_20d_high = round(float(recent_20["high"].max()), 2)
    raw_period_high = float(high.max())
    period_high = round(raw_period_high, 2) if raw_period_high > 0 else None
    drawdown_from_high_pct = (
        round(float((current_price - raw_period_high) / raw_period_high * 100), 2)
        if raw_period_high > 0
        else None
    )

    # 8. ATR-14 绝对波动幅与波动率
    raw_atr_14 = _calculate_atr_14(high, low, close) if current_price > 0 else None
    atr_14 = round(raw_atr_14, 2) if raw_atr_14 is not None else None
    atr_14_pct = round(raw_atr_14 / current_price * 100, 2) if raw_atr_14 is not None else None

    # 9. 客观技术面事实提炼
    summary = _generate_technical_summary(
        ma_trend=ma_trend,
        current_price=current_price,
        bias_ma20=bias_ma20,
        rsi_14=rsi_14,
        macd_signal=macd_signal,
        volume_price_pattern=volume_price_pattern,
        vol_ratio_5d=vol_ratio_5d,
        recent_20d_low=recent_20d_low,
        recent_20d_high=recent_20d_high,
        period_high=period_high,
        drawdown_from_high_pct=drawdown_from_high_pct,
        atr_14_pct=atr_14_pct,
    )

    return TechnicalFact(
        stock_code=stock_code,
        trade_date=trade_date,
        current_price=current_price,
        pct_change_1d=pct_change_1d,
        pct_change_5d=pct_change_5d,
        pct_change_20d=pct_change_20d,
        ma5=ma5,
        ma10=ma10,
        ma20=ma20,
        ma60=ma60,
        bias_ma20=bias_ma20,
        ma_trend=ma_trend,
        turnover_rate=turnover_rate,
        vol_ratio_5d=vol_ratio_5d,
        volume_price_pattern=volume_price_pattern,
        rsi_14=rsi_14,
        macd_signal=macd_signal,
        bollinger_status=bollinger_status,
        recent_20d_low=recent_20d_low,
        recent_20d_high=recent_20d_high,
        period_high=period_high,
        drawdown_from_high_pct=drawdown_from_high_pct,
        atr_14=atr_14,
        atr_14_pct=atr_14_pct,
        chart_path=chart_path,
        summary=summary,
    )


def _evaluate_ma_trend(
    price: float,
    ma5: float,
    ma10: float | None,
    ma20: float,
    ma60: float | None,
) -> str:
    if ma60 is not None:
        if ma10 is not None and ma5 > ma10 > ma20 > ma60:
            return "全多头排列(价在MA5上方)" if price >= ma5 else "全多头排列(价在MA5下方)"
        if ma10 is not None and ma5 < ma10 < ma20 < ma60:
            return "全空头排列(价在MA5下方)" if price <= ma5 else "全空头排列(价在MA5上方)"

        # 价格受制于中期 MA60 之下
        if price < ma60:
            if ma10 is not None and ma5 > ma20 > ma10:
                return "中期受制MA60，短线站上MA5/MA20但MA10与MA20仍缠绕"
            if ma10 is not None and ma5 > ma10 > ma20:
                return "中期受制MA60，短线多头反弹修复"
            if ma5 < ma20:
                return "MA60下方弱势整理"
        else:
            if ma5 > ma20 and (ma10 is None or ma5 > ma10):
                return "站上MA60，短线偏强"

    if ma10 is not None and ma5 > ma10 > ma20 and price >= ma10:
        return "短线多头(依托10日线)"
    if ma5 > ma20 and price >= ma20:
        return "短线偏强(站上MA20)"
    if ma5 < ma20 and price < ma20:
        return "短线偏弱(承压MA20)"
    return "均线震荡纠缠"


def _evaluate_volume_price_pattern(pct_change: float, vol_ratio: float | None) -> str:
    if vol_ratio is None:
        return "量价平稳"
    if pct_change >= 2.0 and vol_ratio >= 1.3:
        return "放量大涨"
    if pct_change > 0 and vol_ratio >= 1.1:
        return "放量上涨"
    if pct_change >= 2.0 and vol_ratio < 0.7:
        return "大涨缩量"
    if pct_change > 0 and vol_ratio < 0.8:
        return "缩量温和收阳"
    if pct_change <= -2.0 and vol_ratio >= 1.3:
        return "放量杀跌"
    if pct_change < 0 and vol_ratio >= 1.1:
        return "放量下跌"
    if pct_change < 0 and vol_ratio < 0.8:
        return "缩量回调"
    return "量价平稳"


def _calculate_rsi_14(close: pd.Series) -> float:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False).mean()
    denom = avg_loss.iloc[-1]
    if denom == 0 or pd.isna(denom):
        return 100.0 if avg_gain.iloc[-1] > 0 else 50.0
    rs = float(avg_gain.iloc[-1] / denom)
    return round(float(100 - (100 / (1 + rs))), 2)


def _calculate_macd_signal(close: pd.Series) -> str:
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    dif = ema12 - ema26
    dea = dif.ewm(span=9, adjust=False).mean()
    hist = (dif - dea) * 2

    cur_dif, prev_dif = float(dif.iloc[-1]), float(dif.iloc[-2])
    cur_dea, prev_dea = float(dea.iloc[-1]), float(dea.iloc[-2])
    cur_hist, prev_hist = float(hist.iloc[-1]), float(hist.iloc[-2])

    if prev_dif <= prev_dea and cur_dif > cur_dea:
        return "零轴上方金叉" if cur_dif > 0 else "零轴下方金叉"
    if prev_dif >= prev_dea and cur_dif < cur_dea:
        return "零轴上方死叉" if cur_dif > 0 else "零轴下方死叉"

    if cur_dif > cur_dea:
        return "多头走强(红柱放大)" if cur_hist >= prev_hist else "多头动能衰减(红柱收窄)"
    return "空头走强(绿柱放大)" if cur_hist <= prev_hist else "空头动能衰减(绿柱收窄)"


def _evaluate_bollinger_status(close: pd.Series, ma20: float) -> str:
    recent_20 = close.tail(20)
    std = float(recent_20.std(ddof=0))
    upper = ma20 + 2 * std
    lower = ma20 - 2 * std
    cur_price = float(close.iloc[-1])

    bandwidth = (upper - lower) / ma20 * 100 if ma20 > 0 else 0
    squeeze_tag = "(布林带紧绷收口)" if bandwidth < 8.0 else ""

    if cur_price >= upper:
        return f"位于上轨上方{squeeze_tag}"
    if cur_price <= lower:
        return f"位于下轨下方{squeeze_tag}"
    if cur_price >= ma20:
        return f"中轨与上轨间运行{squeeze_tag}"
    return f"中轨与下轨间运行{squeeze_tag}"


def _calculate_atr_14(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> float | None:
    if len(close) < 14:
        return None
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return float(tr.rolling(14).mean().iloc[-1])


def _calculate_atr_14_pct(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    current_price: float,
) -> float | None:
    if current_price <= 0:
        return None
    atr14 = _calculate_atr_14(high, low, close)
    return round(atr14 / current_price * 100, 2) if atr14 is not None else None


def _generate_technical_summary(
    ma_trend: str,
    current_price: float,
    bias_ma20: float | None,
    rsi_14: float,
    macd_signal: str,
    volume_price_pattern: str,
    vol_ratio_5d: float | None,
    recent_20d_low: float | None,
    recent_20d_high: float | None,
    period_high: float | None,
    drawdown_from_high_pct: float | None,
    atr_14_pct: float | None,
) -> str:
    bias_str = f"偏离MA20乖离率{bias_ma20:+.2f}%" if bias_ma20 is not None else "均线数据不足"
    vol_str = f"，5日量比{vol_ratio_5d:.2f}" if vol_ratio_5d is not None else ""
    drawdown_str = (
        f"，区间高点{period_high}元(回撤{drawdown_from_high_pct:+.2f}%)"
        if period_high is not None and drawdown_from_high_pct is not None
        else ""
    )
    atr_str = f"，ATR波动率{atr_14_pct:.2f}%" if atr_14_pct is not None else ""

    return (
        f"{ma_trend}，现价{current_price}元({bias_str})；"
        f"RSI(14)={rsi_14:.1f}，MACD呈{macd_signal}；"
        f"量价形态为{volume_price_pattern}{vol_str}；"
        f"近20日价格区间[{recent_20d_low}, {recent_20d_high}]元{drawdown_str}{atr_str}。"
    )
