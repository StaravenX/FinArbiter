"""Tests for sentiment_data tools."""

import pandas as pd
import pytest

from fin_arbiter.core.schema import SentimentFact
from fin_arbiter.research.data.sentiment_data import (
    fetch_sentiment_fact,
)


def _make_mock_flow_data() -> list[dict]:
    """构造3个交易日的资金流向数据(按日期降序)。"""
    return [
        {
            "opendate": "2026-10-15",
            "trade": "280.00",
            "netamount": "50000000.0",  # +5000万元
            "ratioamount": "0.08",  # +8.0%
            "r0_net": "40000000.0",
            "cate_na": "200000000.0",  # 板块+20000万元
            "cate_ra": "0.05",  # 板块+5.0%
        },
        {
            "opendate": "2026-10-14",
            "trade": "275.00",
            "netamount": "30000000.0",  # +3000万元
            "ratioamount": "0.06",  # +6.0%
            "r0_net": "25000000.0",
            "cate_na": "150000000.0",
            "cate_ra": "0.04",
        },
        {
            "opendate": "2026-10-13",
            "trade": "270.00",
            "netamount": "20000000.0",  # +2000万元
            "ratioamount": "0.04",  # +4.0%
            "r0_net": "15000000.0",
            "cate_na": "100000000.0",
            "cate_ra": "0.03",
        },
    ]


def _make_mock_outflow_data() -> list[dict]:
    """构造主力连续撤离的资金流向数据。"""
    return [
        {
            "opendate": "2026-10-15",
            "trade": "150.00",
            "netamount": "-60000000.0",  # -6000万元
            "ratioamount": "-0.09",
            "r0_net": "-50000000.0",
            "cate_na": "-180000000.0",
            "cate_ra": "-0.06",
        },
        {
            "opendate": "2026-10-14",
            "trade": "155.00",
            "netamount": "-40000000.0",  # -4000万元
            "ratioamount": "-0.07",
            "r0_net": "-30000000.0",
            "cate_na": "-120000000.0",
            "cate_ra": "-0.05",
        },
        {
            "opendate": "2026-10-13",
            "trade": "160.00",
            "netamount": "-20000000.0",  # -2000万元
            "ratioamount": "-0.05",
            "r0_net": "-15000000.0",
            "cate_na": "-80000000.0",
            "cate_ra": "-0.03",
        },
    ]


def _make_mock_lhb_df() -> pd.DataFrame:
    """构造龙虎榜统计数据。"""
    return pd.DataFrame(
        [
            {
                "代码": "300750",
                "名称": "宁德时代",
                "上榜次数": 2,
                "最近上榜日": "2026-10-10",
                "龙虎榜净买额": 350000000.0,  # 35000 万元
                "机构买入净额": 280000000.0,  # 28000 万元
                "买方机构次数": 3,
                "卖方机构次数": 1,
            }
        ]
    )


def test_fetch_sentiment_fact_bullish_inflow():
    """测试主力持续净流入与散户背离场景。"""
    flows = _make_mock_flow_data()
    df_lhb = _make_mock_lhb_df()

    fact = fetch_sentiment_fact(
        stock_code="300750",
        flow_data=flows,
        df_lhb=df_lhb,
        hot_rank=5,
        hot_rank_change=2,
    )

    assert isinstance(fact, SentimentFact)
    assert fact.stock_code == "300750"
    assert fact.trade_date == "2026-10-15"
    assert fact.main_net_inflow_1d == 5000.0  # 5000万元
    assert fact.main_net_inflow_3d == 10000.0  # (5000+3000+2000)万元
    assert fact.retail_net_inflow_3d == -10000.0  # 散户净流出
    assert fact.main_inflow_pct_3d == 6.0  # (8+6+4)/3 = 6.0%
    assert fact.market_sentiment == "BULLISH"
    assert fact.hot_rank == 5
    assert fact.hot_rank_change == 2
    assert "近1个月上榜 2 次" in fact.lhb_summary
    assert "机构买入净额 +28000.00 万元" in fact.lhb_summary


def test_fetch_sentiment_fact_bearish_outflow():
    """测试主力连续净流出场景。"""
    flows = _make_mock_outflow_data()

    fact = fetch_sentiment_fact(
        stock_code="600519",
        flow_data=flows,
        df_lhb=pd.DataFrame(),  # 未上榜
    )

    assert fact.stock_code == "600519"
    assert fact.main_net_inflow_1d == -6000.0
    assert fact.main_net_inflow_3d == -12000.0
    assert fact.retail_net_inflow_3d == 12000.0
    assert fact.market_sentiment == "BEARISH"
    assert "未现身龙虎榜异动名单" in fact.lhb_summary


def test_fetch_sentiment_fact_empty_flow_raises():
    """测试空资金流数据时抛出异常。"""
    with pytest.raises(ValueError, match="资金流向数据为空"):
        fetch_sentiment_fact(stock_code="000001", flow_data=[])


def test_fetch_sentiment_fact_ftshare_pipeline(monkeypatch):
    """验证在线路径从 FtShare 汇总资金流、两融近3日净买入、龙虎榜与人气排名。"""
    import fin_arbiter.research.data.sentiment_data as sent_mod

    monkeypatch.setattr(sent_mod.ftshare_client, "_explicit_api_key", "ft-key")
    monkeypatch.setattr(
        sent_mod.ftshare_client,
        "fetch_stock_fund_flow",
        lambda code, days=20, as_of_date=None: [
            {"opendate": "2026-12-18", "netamount": 52000000.0, "ratioamount": 0.05},
            {"opendate": "2026-12-17", "netamount": 18000000.0, "ratioamount": 0.02},
        ],
    )
    monkeypatch.setattr(
        sent_mod.ftshare_client,
        "fetch_margin_details",
        lambda code, days=10, as_of_date=None: [
            {
                "date": "2026-12-17",
                "margin_trading_balance": 16730000000.0,
                "margin_trading_buying_amount": 300000000.0,
                "margin_trading_repayment_amount": 250000000.0,
            },
            {
                "date": "2026-12-16",
                "margin_trading_balance": 16680000000.0,
                "margin_trading_buying_amount": 210000000.0,
                "margin_trading_repayment_amount": 200000000.0,
            },
        ],
    )
    monkeypatch.setattr(
        sent_mod.ftshare_client,
        "fetch_lhb_overview",
        lambda trade_date=None: [
            {"symbol": "300308.SZ", "reason": "日涨幅偏离值达7%", "turnover": 1200000000.0, "change_rate": 0.09}
        ],
    )
    monkeypatch.setattr(sent_mod.ftshare_client, "fetch_hot_rank", lambda code, trade_date=None: (12, 3))

    fact = fetch_sentiment_fact(stock_code="300308", as_of_date="2026-12-18")

    assert fact.trade_date == "2026-12-18"
    assert fact.main_net_inflow_1d == 5200.0
    assert fact.main_net_inflow_3d == 7000.0
    assert fact.margin_net_buy_3d == 6000.0
    assert fact.hot_rank == 12
    assert fact.hot_rank_change == 3
    assert "当日现身龙虎榜" in (fact.lhb_summary or "")
    assert "167.30 亿元" in fact.summary


def test_fetch_sentiment_fact_akshare_fallback_without_ftshare_key(monkeypatch):
    import fin_arbiter.research.data.sentiment_data as sent_mod

    monkeypatch.setattr(sent_mod.ftshare_client, "_explicit_api_key", "")
    monkeypatch.setattr(
        sent_mod.akshare_fallback_client,
        "fetch_stock_fund_flow",
        lambda code, days=20, as_of_date=None: _make_mock_flow_data(),
    )
    monkeypatch.setattr(sent_mod.akshare_fallback_client, "fetch_hot_rank", lambda code: (6, None))
    monkeypatch.setattr(sent_mod.akshare_fallback_client, "fetch_lhb_statistics", _make_mock_lhb_df)

    fact = fetch_sentiment_fact(stock_code="300750")
    assert fact.main_net_inflow_1d == 5000.0
    assert fact.hot_rank == 6
    assert "近1个月上榜 2 次" in (fact.lhb_summary or "")

    monkeypatch.setattr(
        sent_mod.akshare_fallback_client,
        "fetch_stock_fund_flow",
        lambda code, days=20, as_of_date=None: [],
    )
    with pytest.raises(ValueError, match="未获取到股票"):
        fetch_sentiment_fact(stock_code="300308")


def test_fetch_sentiment_fact_lhb_details_and_sector_flow(monkeypatch):
    import fin_arbiter.research.data.sentiment_data as sent_mod

    monkeypatch.setattr(sent_mod.ftshare_client, "_explicit_api_key", "ft-key")
    monkeypatch.setattr(
        sent_mod.ftshare_client,
        "fetch_stock_fund_flow",
        lambda code, days=20, as_of_date=None: [{"opendate": "2026-04-09", "netamount": 20000000.0, "ratioamount": 0.03}],
    )
    monkeypatch.setattr(sent_mod.ftshare_client, "fetch_margin_details", lambda code, days=10, as_of_date=None: [])
    monkeypatch.setattr(sent_mod.ftshare_client, "fetch_hot_rank", lambda code, trade_date=None: (None, None))
    monkeypatch.setattr(
        sent_mod.ftshare_client,
        "fetch_lhb_stock_details",
        lambda code, trade_date=None: [
            {
                "reasons": ["日涨幅偏离值达7%"],
                "turnover": 5e8,
                "top_buyers": [
                    {"seat_type": "institution", "net": 30000000.0},
                    {"seat_type": "northbound", "net": 15000000.0},
                ],
                "top_sellers": [{"seat_type": "institution", "net": -10000000.0}],
            }
        ],
    )
    monkeypatch.setattr(
        sent_mod.ftshare_client,
        "get_cached_market_snapshot",
        lambda trade_date=None: pd.DataFrame(
            [{"stock_code": "300308", "industry": "通信设备", "concept_sectors": ["CPO"]}]
        ),
    )
    monkeypatch.setattr(
        sent_mod.ftshare_client,
        "fetch_sector_fund_flow",
        lambda trade_date=None, board_type="industry": (
            [{"board_code": "BK1128", "board_name": "CPO概念", "main_net": "5.88", "main_pct": "0.30"}]
            if board_type == "concept"
            else [{"board_code": "BK0448", "board_name": "通信设备", "main_net": "15.2", "main_pct": "2.4"}]
        ),
    )
    monkeypatch.setattr(
        sent_mod.ftshare_client,
        "fetch_all_board_daily_ohlc",
        lambda trade_date=None: [
            {"board_code": "BK0448", "board_name": "通信设备", "change_rate": "1.80"},
            {"board_code": "BK1128", "board_name": "CPO概念", "change_rate": "2.35"},
        ],
    )
    fact = fetch_sentiment_fact(stock_code="300308", as_of_date="2026-04-09")
    assert "机构席位买1/卖1（净额 +2000.00 万元）" in (fact.lhb_summary or "")
    assert "沪深股通席位净额 +1500.00 万元" in (fact.lhb_summary or "")
    assert "行业[通信设备]涨跌+1.80%/主力+15.20亿元(+2.40%)" in (fact.sector_sentiment or "")
    assert "概念[CPO概念]涨跌+2.35%/主力+5.88亿元(+0.30%)" in (fact.sector_sentiment or "")
    assert "全市场主力" not in (fact.sector_sentiment or "")
