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
    assert call_count == 2

    # 新实例复用本地磁盘缓存，零网络请求
    client2 = FtShareClient(api_key="test-key", snapshot_cache_dir=tmp_path)
    df2 = client2.fetch_market_snapshot(trade_date="2026-07-01")
    assert len(df2) == 1
    assert call_count == 2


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
