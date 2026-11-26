"""K线与均线图表可视化工具。"""

import threading
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

_CHART_LOCK = threading.Lock()


def generate_candlestick_chart(
    df: pd.DataFrame,
    stock_code: str,
    output_dir: str | Path = "charts",
    days_to_plot: int = 60,
) -> str:
    """绘制日K线蜡烛图与均线成交量图，并保存为本地图片。

    Args:
        df: 包含 ['date', 'open', 'high', 'low', 'close', 'volume'] 的 DataFrame。
        stock_code: 股票代码。
        output_dir: 图表输出目录，默认为 "charts"。
        days_to_plot: 绘制的最近交易日天数，默认 60 天。

    Returns:
        保存的图表文件绝对路径字符串。

    Raises:
        ValueError: 数据为空或缺少必须字段。
    """
    if df.empty:
        raise ValueError("K线数据为空，无法生成图表")

    required_cols = {"date", "open", "high", "low", "close", "volume"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"缺少必要绘图字段: {missing}")

    calc_df = df.copy()
    close_all = calc_df["close"].astype(float)
    calc_df["ma5"] = close_all.rolling(5).mean()
    calc_df["ma10"] = close_all.rolling(10).mean()
    calc_df["ma20"] = close_all.rolling(20).mean()
    calc_df["ma60"] = close_all.rolling(60).mean() if len(calc_df) >= 60 else None

    vol_all = calc_df["volume"].astype(float)
    calc_df["vol_ma5"] = vol_all.rolling(5).mean()
    calc_df["vol_ma10"] = vol_all.rolling(10).mean() if len(calc_df) >= 10 else None

    # 均线计算完毕后，再截取绘图窗口
    plot_df = calc_df.tail(days_to_plot).copy().reset_index(drop=True)
    n = len(plot_df)

    latest_date = str(plot_df["date"].iloc[-1])
    latest_close = float(plot_df["close"].iloc[-1])

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{stock_code}_{latest_date}.png"
    filepath = out_dir / filename

    # pyplot 依赖全局当前图形状态，加锁避免并发绘图互相覆盖
    with _CHART_LOCK:
        plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
        plt.rcParams["axes.unicode_minus"] = False

        fig = None
        try:
            fig, (ax_k, ax_vol) = plt.subplots(
                2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
            )

            x_indices = np.arange(n)
            up = plot_df["close"] >= plot_df["open"]
            down = ~up

            color_up = "#ef5350"    # A股红涨
            color_down = "#26a69a"  # A股绿跌

            # 1. 绘制K线蜡烛与影线
            if up.any():
                ax_k.bar(
                    x_indices[up],
                    plot_df["close"][up] - plot_df["open"][up],
                    bottom=plot_df["open"][up],
                    color=color_up,
                    width=0.6,
                )
                ax_k.vlines(
                    x_indices[up],
                    plot_df["low"][up],
                    plot_df["high"][up],
                    color=color_up,
                    linewidth=1.0,
                )

            if down.any():
                ax_k.bar(
                    x_indices[down],
                    plot_df["open"][down] - plot_df["close"][down],
                    bottom=plot_df["close"][down],
                    color=color_down,
                    width=0.6,
                )
                ax_k.vlines(
                    x_indices[down],
                    plot_df["low"][down],
                    plot_df["high"][down],
                    color=color_down,
                    linewidth=1.0,
                )

            # 2. 绘制均线 (MA5, MA10, MA20, MA60)
            ax_k.plot(x_indices, plot_df["ma5"], label="MA5", color="#ff9800", linewidth=1.2)
            if "ma10" in plot_df.columns and plot_df["ma10"].notna().any():
                ax_k.plot(x_indices, plot_df["ma10"], label="MA10", color="#e91e63", linewidth=1.2)
            ax_k.plot(x_indices, plot_df["ma20"], label="MA20", color="#9c27b0", linewidth=1.2)
            if plot_df["ma60"] is not None and plot_df["ma60"].notna().any():
                ax_k.plot(x_indices, plot_df["ma60"], label="MA60", color="#2196f3", linewidth=1.2)

            ax_k.set_title(f"{stock_code} 日K线走势 ({latest_date} 收盘: {latest_close:.2f})")
            ax_k.legend(loc="upper left")
            ax_k.grid(True, linestyle="--", alpha=0.3)

            # 3. 绘制成交量柱状图与均量线 (VOL5, VOL10)
            if up.any():
                ax_vol.bar(x_indices[up], plot_df["volume"][up], color=color_up, width=0.6)
            if down.any():
                ax_vol.bar(x_indices[down], plot_df["volume"][down], color=color_down, width=0.6)
            if "vol_ma5" in plot_df.columns and plot_df["vol_ma5"].notna().any():
                ax_vol.plot(x_indices, plot_df["vol_ma5"], label="VOL5", color="#ff9800", linewidth=1.0)
            if "vol_ma10" in plot_df.columns and plot_df["vol_ma10"].notna().any():
                ax_vol.plot(x_indices, plot_df["vol_ma10"], label="VOL10", color="#2196f3", linewidth=1.0)

            ax_vol.set_ylabel("成交量")
            ax_vol.legend(loc="upper left", fontsize=8)
            ax_vol.grid(True, linestyle="--", alpha=0.3)

            # 4. X轴日期标签采样
            step = max(1, n // 6)
            tick_indices = list(range(0, n, step))
            if (n - 1) not in tick_indices:
                tick_indices.append(n - 1)
            ax_vol.set_xticks(tick_indices)
            ax_vol.set_xticklabels([plot_df["date"].iloc[i] for i in tick_indices], rotation=20)

            plt.tight_layout()
            plt.savefig(filepath, dpi=120)
        finally:
            if fig is not None:
                plt.close(fig)

    return str(filepath.resolve())
