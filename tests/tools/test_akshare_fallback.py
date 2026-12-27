"""AkShare 零密钥降级客户端离线单元测试。"""

from __future__ import annotations

import pandas as pd
import pytest

import fin_arbiter.research.data.akshare_fallback as ak_mod
from fin_arbiter.research.data.akshare_fallback import AkShareFallbackClient


def test_fetch_market_snapshot_em_primary_and_sina_fallback(monkeypatch: pytest.MonkeyPatch):
    client = AkShareFallbackClient()

    # 1. 东财正常路径：总市值/流通市值由元换算为亿元并命中 TTL 缓存
    em_calls = 0

    def _fake_em():
        nonlocal em_calls
        em_calls += 1
        return pd.DataFrame(
            [
                {
                    "代码": "600519",
                    "名称": "贵州茅台",
                    "最新价": 1530.0,
                    "涨跌幅": 1.2,
                    "成交量": 20000,
                    "成交额": 3e9,
                    "换手率": 0.16,
                    "市盈率-动态": 23.5,
                    "市净率": 8.1,
                    "总市值": 19200e8,
                    "流通市值": 19200e8,
                    "振幅": 1.5,
                }
            ]
        )

    monkeypatch.setattr(ak_mod.ak, "stock_zh_a_spot_em", _fake_em)
    df1 = client.fetch_market_snapshot()
    df2 = client.fetch_market_snapshot()
    assert em_calls == 1
    assert df1.attrs["source"] == "AkShare(EM)"
    assert df1.attrs["pe_basis"] == "PE(动态)"
    assert df1.iloc[0]["总市值"] == pytest.approx(19200.0)
    assert len(df2) == 1

    # 2. 东财断连自动切新浪并计算 amplitude_1d
    client.clear_cache()
    monkeypatch.setattr(
        ak_mod.ak,
        "stock_zh_a_spot_em",
        lambda: (_ for _ in ()).throw(ConnectionError("RemoteDisconnected")),
    )
    monkeypatch.setattr(
        ak_mod.ak,
        "stock_zh_a_spot",
        lambda: pd.DataFrame(
            [
                {
                    "代码": "sh600519",
                    "名称": "贵州茅台",
                    "最新价": 1530.0,
                    "涨跌幅": 1.0,
                    "成交量": 20000,
                    "成交额": 3e9,
                    "最高": 1545.0,
                    "最低": 1515.0,
                    "昨收": 1500.0,
                }
            ]
        ),
    )
    df_sina = client.fetch_market_snapshot()
    assert df_sina.attrs["source"] == "AkShare(Sina)"
    assert df_sina.iloc[0]["stock_code"] == "600519"
    assert df_sina.iloc[0]["amplitude_1d"] == pytest.approx(2.0)


def test_fetch_fundamental_frames_pit_truncation_and_partial_tolerance(monkeypatch: pytest.MonkeyPatch):
    client = AkShareFallbackClient()
    monkeypatch.setattr(
        ak_mod.ak,
        "stock_financial_abstract_ths",
        lambda symbol, indicator="按报告期": pd.DataFrame(
            [
                {"报告期": "2026-09-30", "营业总收入": "1300亿", "净资产收益率": "24%"},
                {"报告期": "2026-06-30", "营业总收入": "900亿", "净资产收益率": "18%"},
            ]
        ),
    )
    monkeypatch.setattr(
        ak_mod.ak,
        "stock_value_em",
        lambda symbol: pd.DataFrame(
            [
                {"数据日期": "2026-06-30", "当日收盘价": 1500.0, "PE(TTM)": 22.0, "市净率": 7.5},
                {"数据日期": "2026-08-01", "当日收盘价": 1600.0, "PE(TTM)": 24.0, "市净率": 8.0},
            ]
        ),
    )
    monkeypatch.setattr(
        ak_mod.ak,
        "stock_financial_debt_ths",
        lambda symbol, indicator="按报告期": (_ for _ in ()).throw(RuntimeError("debt timeout")),
    )
    monkeypatch.setattr(
        ak_mod.ak,
        "stock_financial_benefit_ths",
        lambda symbol, indicator="按报告期": pd.DataFrame([{"报告期": "2026-06-30", "研发费用": "10亿"}]),
    )

    frames = client.fetch_fundamental_frames("600519", as_of_date="2026-07-01")
    assert list(frames["df_abstract"]["报告期"]) == ["2026-06-30"]
    assert list(frames["df_value"]["数据日期"]) == ["2026-06-30"]
    assert frames["df_debt"] is None
    assert frames["df_benefit"] is not None


def test_fetch_fund_flow_dividends_news_notices_and_global(monkeypatch: pytest.MonkeyPatch):
    client = AkShareFallbackClient()

    monkeypatch.setattr(
        ak_mod.requests,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(ConnectionError("sina down")),
    )
    monkeypatch.setattr(
        ak_mod.ak,
        "stock_individual_fund_flow",
        lambda stock, market: pd.DataFrame(
            [
                {"日期": "2026-06-30", "主力净流入-净额": 1e7, "主力净流入-净占比": 2.5},
                {"日期": "2026-07-02", "主力净流入-净额": -2e7, "主力净流入-净占比": -4.0},
            ]
        ),
    )
    flows = client.fetch_stock_fund_flow("600519", days=5, as_of_date="2026-07-01")
    assert len(flows) == 1
    assert flows[0]["opendate"] == "2026-06-30"
    assert flows[0]["ratioamount"] == pytest.approx(0.025)

    monkeypatch.setattr(
        ak_mod.ak,
        "stock_history_dividend_detail",
        lambda symbol, indicator="分红": pd.DataFrame(
            [
                {"公告日期": "2026-05-10", "除权除息日": "2026-06-15", "派息": 25.6, "送股": 0, "转增": 0, "进度": "实施"},
                {"公告日期": "2026-08-10", "除权除息日": "2026-09-15", "派息": 10.0, "送股": 0, "转增": 0, "进度": "实施"},
            ]
        ),
    )
    divs = client.fetch_dividends("600519", as_of_date="2026-07-01")
    assert len(divs) == 1
    assert divs[0]["cash_dividend_ratio"] == pytest.approx(25.6)

    monkeypatch.setattr(
        ak_mod.ak,
        "stock_hot_rank_em",
        lambda: pd.DataFrame([{"当前排名": 8, "代码": "SH600519", "股票名称": "贵州茅台"}]),
    )
    assert client.fetch_hot_rank("600519") == (8, None)

    monkeypatch.setattr(
        ak_mod.ak,
        "stock_news_em",
        lambda symbol: pd.DataFrame(
            [{"新闻标题": "茅台分红落地", "新闻内容": "分红派息完成。", "发布时间": "2026-12-18 10:00", "文章来源": "每经"}]
        ),
    )
    news = client.fetch_stock_news("600519", limit=3)
    assert news == [{"date": "2026-12-18", "source": "每经", "title": "茅台分红落地", "summary": "分红派息完成。"}]

    monkeypatch.setattr(
        ak_mod.ak,
        "stock_zh_a_disclosure_report_cninfo",
        lambda symbol, market, start_date, end_date: pd.DataFrame(
            [
                {"公告标题": "中期利润分配公告", "公告时间": "2026-06-20"},
                {"公告标题": "未来公告", "公告时间": "2026-07-05"},
            ]
        ),
    )
    notices = client.fetch_stock_notices("600519", limit=5, as_of_date="2026-07-01")
    assert len(notices) == 1 and notices[0]["title"] == "中期利润分配公告"

    monkeypatch.setattr(
        ak_mod.ak,
        "index_us_stock_sina",
        lambda symbol: pd.DataFrame(
            [{"date": "2026-06-29", "close": 100.0}, {"date": "2026-06-30", "close": 102.0}, {"date": "2026-07-02", "close": 105.0}]
        ),
    )
    monkeypatch.setattr(
        ak_mod.ak,
        "stock_hk_index_daily_sina",
        lambda symbol: pd.DataFrame([{"date": "2026-06-29", "close": 200.0}, {"date": "2026-06-30", "close": 198.0}]),
    )
    indices = client.fetch_global_indices(as_of_date="2026-07-01")
    assert len(indices) == 4
    assert any("纳斯达克: 102.00 (+2.00%) (2026-06-30)" in s for s in indices)
    assert any("恒生指数: 198.00 (-1.00%) (2026-06-30)" in s for s in indices)
