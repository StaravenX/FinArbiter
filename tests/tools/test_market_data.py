"""行情获取与标准化工具离线单元测试。"""

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import requests

from fin_arbiter.core.config import DEFAULT_HTTP_TIMEOUT
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    normalize_stock_code,
    to_market_symbol,
)


def test_normalize_stock_code():
    assert normalize_stock_code("600519") == "600519"
    assert normalize_stock_code("600519.SH") == "600519"
    assert normalize_stock_code(" sz000001 ") == "000001"

    with pytest.raises(ValueError, match="必须包含6位数字"):
        normalize_stock_code("12345")

    with pytest.raises(ValueError, match="必须包含6位数字"):
        normalize_stock_code("ABCDEF")


def test_to_market_symbol():
    assert to_market_symbol("600519") == "sh600519"
    assert to_market_symbol("688981") == "sh688981"
    assert to_market_symbol("000001") == "sz000001"
    assert to_market_symbol("300750") == "sz300750"
    assert to_market_symbol("830832") == "bj830832"


def test_fetch_daily_kline_ftshare_primary_and_pit_cutoff(monkeypatch):
    import fin_arbiter.research.data.market_data as md_mod

    monkeypatch.setattr(md_mod.ftshare_client, "_explicit_api_key", "ft-key")
    ft_df = pd.DataFrame(
        [
            {
                "date": "2026-10-10",
                "open": 100.0,
                "high": 103.0,
                "low": 99.0,
                "close": 102.0,
                "volume": 10000.0,
                "amount": 1000000.0,
                "turnover_rate": 0.80,
            },
            {
                "date": "2026-10-11",
                "open": 102.0,
                "high": 106.0,
                "low": 101.0,
                "close": 105.0,
                "volume": 12000.0,
                "amount": 1250000.0,
                "turnover_rate": 0.95,
            },
            {
                "date": "2026-10-12",
                "open": 105.0,
                "high": 108.0,
                "low": 104.0,
                "close": 106.0,
                "volume": 11000.0,
                "amount": 1150000.0,
                "turnover_rate": 0.88,
            },
        ]
    )
    with (
        patch.object(md_mod.ftshare_client, "fetch_daily_kline", return_value=ft_df) as mock_ft,
        patch("fin_arbiter.research.data.market_data.requests.get") as mock_get,
    ):
        df = fetch_daily_kline("600519", days=2, as_of_date="2026-10-11")

    mock_ft.assert_called_once()
    mock_get.assert_not_called()
    assert len(df) == 2
    assert df.iloc[-1]["date"] == "2026-10-11"
    assert df.iloc[-1]["pct_change"] == 2.94


def test_fetch_daily_kline_tencent_zero_key_fallback():
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "code": 0,
        "data": {
            "sh600519": {
                "qfqday": [
                    ["2026-10-10", "100.0", "102.0", "103.0", "99.0", "100.0", {}, "0.80", "102.0"],
                    ["2026-10-11", "102.0", "105.0", "106.0", "101.0", "120.0", {}, "0.95", "125.0"],
                    ["2026-10-12", "105.0", "106.0", "108.0", "104.0", "110.0", {}, "0.88", "115.0"],
                ]
            }
        },
    }

    with patch("fin_arbiter.research.data.market_data.requests.get", return_value=mock_resp) as mock_get:
        df = fetch_daily_kline("600519", days=2)

    assert mock_get.call_args.kwargs["params"] == {"param": "sh600519,day,,,3,qfq"}
    assert len(df) == 2
    assert list(df.columns) == [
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
    assert df.iloc[0]["pct_change"] == 2.94
    assert df.iloc[-1]["volume"] == 11000.0
    assert df.iloc[-1]["amount"] == 1150000.0
    assert df.iloc[-1]["turnover_rate"] == 0.88


def test_fetch_daily_kline_ftshare_error_falls_back_to_tencent(monkeypatch):
    import fin_arbiter.research.data.market_data as md_mod

    monkeypatch.setattr(md_mod.ftshare_client, "_explicit_api_key", "ft-key")
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "data": {
            "sh600519": {
                "qfqday": [
                    ["2026-10-10", "100.0", "102.0", "103.0", "99.0", "100.0", {}, "0.80", "102.0"],
                    ["2026-10-11", "102.0", "105.0", "106.0", "101.0", "120.0", {}, "0.95", "125.0"],
                ]
            }
        }
    }

    with (
        patch.object(md_mod.ftshare_client, "fetch_daily_kline", side_effect=RuntimeError("ft down")),
        patch("fin_arbiter.research.data.market_data.requests.get", return_value=mock_resp),
    ):
        df = fetch_daily_kline("600519", days=2)

    assert len(df) == 2
    assert df.iloc[-1]["close"] == 105.0


def test_fetch_daily_kline_tencent_concurrent_without_blocking():
    count_lock = threading.Lock()
    active = 0
    max_active = 0

    def _fast_tencent(url, params=None, timeout=None):
        nonlocal active, max_active
        sym = params["param"].split(",")[0]
        with count_lock:
            active += 1
            max_active = max(max_active, active)
        time.sleep(0.04)
        with count_lock:
            active -= 1
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        resp.json.return_value = {
            "data": {
                sym: {
                    "qfqday": [
                        ["2026-10-10", "10.0", "10.2", "10.3", "9.9", "100", {}, "1.0", "10.2"],
                        ["2026-10-11", "10.2", "10.5", "10.6", "10.1", "120", {}, "1.1", "12.5"],
                    ]
                }
            }
        }
        return resp

    with (
        patch("fin_arbiter.research.data.market_data.requests.get", side_effect=_fast_tencent),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        f1 = pool.submit(fetch_daily_kline, "600519", 2)
        f2 = pool.submit(fetch_daily_kline, "000858", 2)
        df1 = f1.result(timeout=5)
        df2 = f2.result(timeout=5)

    assert max_active == 2
    assert len(df1) == 2
    assert len(df2) == 2


def test_requests_default_timeout_injected_without_overwriting_explicit():
    seen_timeouts: list[object] = []

    def _fake_send(self, prep, **kwargs):
        seen_timeouts.append(kwargs.get("timeout"))
        resp = MagicMock(spec=requests.Response)
        resp.status_code = 200
        return resp

    with (
        patch.object(requests.Session, "send", _fake_send),
        requests.Session() as sess,
    ):
        sess.get("https://example.com")
        sess.get("https://example.com", timeout=3.5)

    assert seen_timeouts == [DEFAULT_HTTP_TIMEOUT, 3.5]
