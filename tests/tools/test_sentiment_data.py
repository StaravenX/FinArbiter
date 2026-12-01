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


def test_fetch_sentiment_fact_iwencai_enrichment_and_fallback(monkeypatch):
    """验证启用同花顺时注入两融指标，且免费资金源异常时可降级完成组装。"""
    import fin_arbiter.research.data.sentiment_data as sent_mod

    monkeypatch.setattr(sent_mod.iwencai_client, "_explicit_api_key", "test-key")
    monkeypatch.setattr(
        sent_mod.iwencai_client,
        "fetch_sentiment_enrichment",
        lambda code: {
            "main_net_inflow_1d_wan": 5200.0,
            "margin_balance_bn": 158.8,
            "margin_net_buy_3d_wan": 6000.0,
            "trade_date": "2026-11-30",
            "summary_line": "最新融资余额 158.80 亿元，近2日融资净买入 +6000.00 万元",
        },
    )
    monkeypatch.setattr(
        sent_mod,
        "fetch_stock_fund_flow",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("新浪接口超时")),
    )
    monkeypatch.setattr(sent_mod, "fetch_stock_hot_rank", lambda code: (12, 3))
    monkeypatch.setattr(sent_mod, "fetch_lhb_statistic", lambda code: None)

    fact = fetch_sentiment_fact(stock_code="300308")

    assert fact.trade_date == "2026-11-30"
    assert fact.main_net_inflow_1d == 5200.0
    assert fact.margin_net_buy_3d == 6000.0
    assert "158.80 亿元" in fact.summary
