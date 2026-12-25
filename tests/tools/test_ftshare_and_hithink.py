"""FtShare 与 Hithink 官方 REST 客户端离线单元测试。"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from fin_arbiter.core.config import settings
from fin_arbiter.research.data.ftshare import FtShareClient, to_ftshare_symbol
from fin_arbiter.research.data.hithink import HithinkClient


def _mock_resp(payload: dict, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


def test_ftshare_symbol_normalization() -> None:
    assert to_ftshare_symbol("600519") == "600519.SH"
    assert to_ftshare_symbol("300308.SZ") == "300308.SZ"
    assert to_ftshare_symbol("830832") == "830832.BJ"


def test_ftshare_financial_statements_pit_filter(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, dict]] = []

    def _fake_get(url: str, headers: dict, params: dict, timeout: float):
        calls.append((url, params))
        if "finance/income" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "items": [
                            {"year": 2026, "report_type": "q2", "publish_date": "2026-08-25", "t_revenue": "100"},
                            {"year": 2026, "report_type": "q3", "publish_date": "2026-10-30", "t_revenue": "200"},
                        ]
                    },
                }
            )
        return _mock_resp({"code": 200, "data": {"items": []}})

    monkeypatch.setattr("fin_arbiter.research.data.ftshare.requests.get", _fake_get)
    client = FtShareClient(api_key="test-key", snapshot_cache_dir=None)
    stmts = client.fetch_financial_statements("300308", as_of_date="2026-09-30")
    assert len(stmts["income"]) == 1
    assert stmts["income"][0]["report_type"] == "q2"
    # balance/cashflow 必须带市场后缀，income 使用 6 位裸代码
    income_params = [p for u, p in calls if "finance/income" in u]
    balance_params = [p for u, p in calls if "finance/balance" in u]
    assert all(p["stock_code"] == "300308" for p in income_params)
    assert all(p["stock_code"] == "300308.SZ" for p in balance_params)


def test_ftshare_financial_statements_comparative_restatement_pit(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_get(url: str, headers: dict, params: dict, timeout: float):
        if "finance/income" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "items": [
                            {"year": 2024, "report_type": "annual", "publish_date": "2026-04-28", "t_revenue": "300"},
                            {"year": 2025, "report_type": "q3", "publish_date": "2026-10-31", "t_revenue": "250"},
                            {"year": 2025, "report_type": "annual", "publish_date": "2026-04-28", "t_revenue": "360"},
                        ]
                    },
                }
            )
        return _mock_resp({"code": 200, "data": {"items": []}})

    monkeypatch.setattr("fin_arbiter.research.data.ftshare.requests.get", _fake_get)
    client = FtShareClient(api_key="test-key", snapshot_cache_dir=None)
    stmts = client.fetch_financial_statements("601058", as_of_date="2026-04-09")
    income = stmts["income"]
    assert [(r["year"], r["report_type"]) for r in income] == [(2024, "annual"), (2025, "q3")]
    assert income[0]["publish_date"] == "2025-05-01"
    assert income[1]["publish_date"] == "2025-11-01"


def test_ftshare_market_snapshot_disk_cache_and_join(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    def _fake_get(url: str, headers: dict, params: dict, timeout: float):
        nonlocal call_count
        call_count += 1
        if "stock-history-list" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "pages": 1,
                        "total": 1,
                        "records": [
                            {
                                "symbol": "300308.SZ",
                                "name": "中际旭创",
                                "close": "450.0",
                                "change_rate": 0.02,
                                "turnover": "1000000000",
                                "volume": 2000000,
                                "turnover_rate": 0.03,
                                "amplitude": 0.04,
                                "market_cap": "500000000000",
                                "tradable_a_market_cap": "450000000000",
                                "pe_ttm": 20.5,
                                "industry_sector": "通信设备",
                                "concept_sectors": ["光模块", "CPO"],
                                "st": False,
                            }
                        ],
                    },
                }
            )
        if "suspension-list" in url:
            return _mock_resp({"code": 200, "data": {"pages": 1, "total": 0, "records": []}})
        return _mock_resp(
            {
                "code": 200,
                "data": {
                    "pages": 1,
                    "total": 1,
                    "records": [{"stock_code": "300308", "pb_mrq": "5.5", "ps_ttm": "6.2"}],
                },
            }
        )

    monkeypatch.setattr("fin_arbiter.research.data.ftshare.requests.get", _fake_get)
    client = FtShareClient(api_key="test-key", snapshot_cache_dir=tmp_path)
    df1 = client.fetch_market_snapshot(trade_date="2026-07-01")
    assert isinstance(df1, pd.DataFrame) and len(df1) == 1
    assert df1.iloc[0]["pb"] == 5.5
    assert df1.iloc[0]["industry"] == "通信设备"
    assert df1.iloc[0]["pct_change_1d"] == 2.0
    assert bool(df1.iloc[0]["is_suspended"]) is False
    assert call_count == 3

    # 新实例复用本地磁盘缓存，零网络请求
    client2 = FtShareClient(api_key="test-key", snapshot_cache_dir=tmp_path)
    df2 = client2.fetch_market_snapshot(trade_date="2026-07-01")
    assert len(df2) == 1
    assert call_count == 3
    cached_only = client2.get_cached_market_snapshot("2026-07-01")
    assert cached_only is not None and len(cached_only) == 1
    assert call_count == 3


def test_hithink_anomaly_and_indicators_parsing(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_get(url: str, headers: dict, params: dict, timeout: float):
        assert headers["X-api-key"] == "ht-key"
        if "anomaly/analysis" in url:
            return _mock_resp(
                {
                    "code": 0,
                    "message": "success",
                    "data": {
                        "items": [
                            {
                                "first_publish_time": 1796953610398,
                                "tag_name": "大涨",
                                "analysis_content": "CPO板块修复反弹",
                                "key_word_list": ["CPO"],
                            }
                        ]
                    },
                }
            )
        if "financials/indicators" in url:
            return _mock_resp(
                {
                    "code": 0,
                    "message": "success",
                    "data": {
                        "abilities": [
                            {
                                "ability": "profitability",
                                "indicators": [{"index_id": "sale_gross_margin", "value": "46.39"}],
                            }
                        ]
                    },
                }
            )
        if "financials/income-statements" in url:
            return _mock_resp(
                {
                    "code": 0,
                    "message": "success",
                    "data": {
                        "item": [
                            {
                                "fiscal_year": 2026,
                                "fiscal_period": "Q3",
                                "report_date_ms": 1793289600000,  # 2026-10-30
                                "operating_income": 100.0,
                                "research_and_development_expenses": 5.0,
                            },
                            {
                                "fiscal_year": 2026,
                                "fiscal_period": "Q2",
                                "report_date_ms": 1787616000000,  # 2026-08-25
                                "operating_income": 60.0,
                                "research_and_development_expenses": 3.0,
                            },
                        ]
                    },
                }
            )
        return _mock_resp({"code": 4001, "message": "daily_limited"}, status_code=429)

    monkeypatch.setattr("fin_arbiter.research.data.hithink.requests.get", _fake_get)
    client = HithinkClient(api_key="ht-key")
    anomalies = client.fetch_anomaly_analysis("300308", "2026-12-01", "2026-12-18")
    assert len(anomalies) == 1
    assert anomalies[0]["tag"] == "大涨"

    indicators = client.fetch_financial_indicators("300308", "2026-3")
    assert indicators["sale_gross_margin"] == 46.39

    incomes = client.fetch_income_statements("300308", as_of_date="2026-09-30")
    assert len(incomes) == 1
    assert incomes[0]["fiscal_period"] == "Q2"

    # 429 优雅降级返回空列表
    assert client.fetch_hot_topics(limit=3) == []


def test_clients_disabled_when_keys_isolated() -> None:
    assert settings.ftshare_api_key == ""
    assert settings.hithink_api_key == ""


def test_ftshare_extended_free_endpoints_pit_and_aggregation(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fake_get(url: str, headers: dict, params: dict, timeout: float):
        if "stock-performance-forecast" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "items": [
                            {"year": 2026, "report_type": "q1", "publish_date": "2026-04-08", "forecast_type": "预增"},
                            {"year": 2026, "report_type": "q2", "publish_date": "2026-07-15", "forecast_type": "略增"},
                        ]
                    },
                }
            )
        if "stock-performance-express" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "items": [
                            {"year": 2025, "report_type": "annual", "publish_date": "2026-02-28", "net_profit_yoy": "108.8"}
                        ]
                    },
                }
            )
        if "stock-holder-nums" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "items": [
                            {"report_date": "2025-12-31", "publish_date": "2026-03-31", "holder_num": 100000},
                            {"report_date": "2026-03-31", "publish_date": "2026-04-30", "holder_num": 120000},
                        ]
                    },
                }
            )
        if "stock-holder-ften" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "items": [
                            {"publish_date": "2026-03-31", "share_holding": "35.0", "fen_holders": []},
                            {"publish_date": "2026-04-30", "share_holding": "36.0", "fen_holders": []},
                        ]
                    },
                }
            )
        if "stock-share-chg" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "items": [
                            {"holder_name": "张三", "shareholding_change_info": "减持", "change_quantity": "100000", "announcement_date": "2026-04-01"},
                            {"holder_name": "未来人", "shareholding_change_info": "减持", "change_quantity": "100000", "announcement_date": "2026-06-01"},
                        ]
                    },
                }
            )
        if "stock-ggmx" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "records": [
                            {"executive_name": "王某", "position": "高管", "change_direction": "减持", "change_shares": "40000", "change_amount": "18000000", "notice_date": "2026-04-05"}
                        ]
                    },
                }
            )
        if "block-trades" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "pages": 1,
                        "records": [
                            {"symbol": "300308.SZ", "volume": 200000, "premium_rate": -0.02, "buyer_name": "机构专用"},
                            {"symbol": "000001.SZ", "volume": 100000, "premium_rate": 0.0, "buyer_name": "营业部"},
                        ],
                    },
                }
            )
        if "corporate/contract/by-symbol" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "records": [
                            {"contract_type_name": "项目中标", "contract_name": "AI算力项目", "amounts": "500000000", "dim_rdate": "2026-03-20"},
                            {"contract_type_name": "未来合同", "contract_name": "跳过", "amounts": "100000000", "dim_rdate": "2026-08-01"},
                        ]
                    },
                }
            )
        if "announcements/market-announcements" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "records": [
                            {"announcement_title": "回购进展公告", "announcement_time": "2026-04-08 00:00:00", "categories": ["buyback"]},
                            {"announcement_title": "未来公告", "announcement_time": "2026-05-01 00:00:00", "categories": ["board"]},
                        ]
                    },
                }
            )
        if "abnormal-trading-details-full" in url:
            return _mock_resp({"code": 200, "data": {"records": [{"stock_code": "300308.SZ", "reasons": ["涨幅偏离7%"]}]}})
        if "eastmoney-sector-flow" in url:
            if params.get("board_type") == "concept":
                return _mock_resp({"code": 200, "data": {"pages": 1, "records": [{"board_code": "BK1128", "board_name": "CPO概念", "main_net": "5.88", "main_pct": "0.30"}]}})
            return _mock_resp({"code": 200, "data": {"pages": 1, "records": [{"board_code": "BK0448", "board_name": "通信设备", "main_net": "12.5", "main_pct": "3.2"}]}})
        if "eastmoney-all-board-daily-ohlc" in url:
            return _mock_resp({"code": 200, "data": {"pages": 1, "records": [{"board_code": "BK1128", "board_name": "CPO概念", "date": "2026-04-09", "change_rate": "2.35"}]}})
        if "market-sentiment" in url:
            return _mock_resp({"code": 200, "data": {"limit_up_count": 53, "limit_down_count": 1, "max_boards": 5}})
        if "northbound" in url:
            return _mock_resp({"code": 200, "data": {"date": "20260409", "total_amount": "259318260000"}})
        if "exchange-margin-summaries" in url:
            return _mock_resp(
                {
                    "code": 200,
                    "data": {
                        "records": [
                            {"exchange": "SSE", "trade_date": "2026-04-09", "rzye": 10000e8, "rzmre": 500e8},
                            {"exchange": "SZSE", "trade_date": "2026-04-09", "rzye": 9000e8, "rzmre": 400e8},
                            {"exchange": "SSE", "trade_date": "2026-04-08", "rzye": 9900e8, "rzmre": 450e8},
                        ]
                    },
                }
            )
        if "suspension-list" in url:
            return _mock_resp({"code": 200, "data": {"pages": 1, "records": [{"symbol": "000552.SZ"}]}})
        if "pledge/pledge-detail" in url or "unlock/stock_unlock" in url:
            return _mock_resp({"code": 200, "data": {"items": []}})
        return _mock_resp({"code": 200, "data": {"records": []}})

    monkeypatch.setattr("fin_arbiter.research.data.ftshare.requests.get", _fake_get)
    client = FtShareClient(api_key="test-key", snapshot_cache_dir=None)

    assert len(client.fetch_performance_forecast("300308", as_of_date="2026-04-09")) == 1
    assert len(client.fetch_performance_express("300308", as_of_date="2026-04-09")) == 1
    assert len(client.fetch_holder_nums("300308", as_of_date="2026-04-09")) == 1
    assert len(client.fetch_top_float_holders("300308", as_of_date="2026-04-09")) == 1
    assert len(client.fetch_shareholder_changes("300308", as_of_date="2026-04-09")) == 1
    assert len(client.fetch_executive_changes("300308", as_of_date="2026-04-09")) == 1
    assert len(client.fetch_stock_block_trades("300308", as_of_date="2026-04-09")) == 1
    assert len(client.fetch_major_contracts("300308", as_of_date="2026-04-09")) == 1
    anns = client.fetch_stock_announcements("300308", as_of_date="2026-04-09")
    assert len(anns) == 1 and anns[0]["title"] == "回购进展公告"

    risk_events = client.fetch_risk_events("300308", as_of_date="2026-04-09")
    assert any("股东增减持" in e for e in risk_events)
    assert any("董监高变动" in e for e in risk_events)
    assert any("大宗交易" in e and "机构专用" in e for e in risk_events)
    assert any("重大合同" in e for e in risk_events)

    assert len(client.fetch_lhb_stock_details("300308", trade_date="2026-04-09")) == 1
    assert client.fetch_sector_fund_flow("2026-04-09")[0]["board_name"] == "通信设备"
    assert client.fetch_sector_fund_flow("2026-04-09", board_type="concept")[0]["board_code"] == "BK1128"
    assert client.fetch_all_board_daily_ohlc("2026-04-09")[0]["change_rate"] == "2.35"
    assert (client.fetch_market_sentiment("2026-04-09") or {})["limit_up_count"] == 53
    assert (client.fetch_northbound_flow("2026-04-09") or {})["total_amount"] == "259318260000"
    mg = client.fetch_exchange_margin_summary(days=5, as_of_date="2026-04-09")
    assert mg[0]["trade_date"] == "2026-04-09" and mg[0]["rzye_bn"] == 19000.0
    assert client.fetch_suspension_list("2026-04-09") == {"000552"}
