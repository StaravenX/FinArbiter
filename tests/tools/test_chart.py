from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import pytest

from fin_arbiter.research.data.chart import generate_candlestick_chart


def _make_mock_kline(num_days: int = 40) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=num_days).strftime("%Y-%m-%d").tolist()
    records = []
    base_price = 100.0
    for i in range(num_days):
        p = base_price + i * 0.5
        records.append(
            {
                "date": dates[i],
                "open": round(p - 0.5, 2),
                "high": round(p + 1.2, 2),
                "low": round(p - 1.0, 2),
                "close": round(p + 0.3, 2),
                "volume": 50000.0 + i * 200,
                "amount": (50000.0 + i * 200) * p,
            }
        )
    return pd.DataFrame(records)


def test_chart_generation_validation():
    # 空数据异常
    with pytest.raises(ValueError, match="K线数据为空"):
        generate_candlestick_chart(pd.DataFrame(), "600519")

    # 缺少列异常
    df_missing = pd.DataFrame({"date": ["2026-01-01"], "close": [10.0]})
    with pytest.raises(ValueError, match="缺少必要绘图字段"):
        generate_candlestick_chart(df_missing, "600519")


def test_chart_generation_success(tmp_path):
    df = _make_mock_kline(40)
    chart_path = generate_candlestick_chart(
        df=df,
        stock_code="600519",
        output_dir=tmp_path,
        days_to_plot=30,
    )

    path_obj = Path(chart_path)
    assert path_obj.exists()
    assert path_obj.is_file()
    assert path_obj.suffix == ".png"
    # 验证渲染生成的图片文件大于 10KB
    assert path_obj.stat().st_size > 10000


def test_chart_generation_concurrent_thread_safety(tmp_path):
    df_a = _make_mock_kline(35)
    df_b = _make_mock_kline(35)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_a = pool.submit(generate_candlestick_chart, df_a, "600519", tmp_path, 30)
        f_b = pool.submit(generate_candlestick_chart, df_b, "000858", tmp_path, 30)
        path_a = Path(f_a.result(timeout=10))
        path_b = Path(f_b.result(timeout=10))

    assert path_a.exists() and path_a.stat().st_size > 10000
    assert path_b.exists() and path_b.stat().st_size > 10000
    assert path_a != path_b
