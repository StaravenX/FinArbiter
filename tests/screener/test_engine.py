"""量化初筛执行引擎单元测试。"""

import json
from unittest.mock import MagicMock

import pandas as pd
import pytest

from fin_arbiter.research.screener.engine import (
    MarketSnapshotUnavailableError,
    QuantScreenerEngine,
    _fetch_sina_market_snapshot,
)
from fin_arbiter.research.screener.schema import (
    FactorOperator,
    FactorPriority,
    ScreenerFactorCriteria,
    ScreenerStrategy,
)


@pytest.fixture
def sample_market_df() -> pd.DataFrame:
    """构造标准测试行情数据集。"""
    return pd.DataFrame(
        [
            {
                "代码": "sh600519",
                "名称": "贵州茅台",
                "最新价": 1600.0,
                "涨跌幅": 2.5,
                "成交额": 5000000000.0,
                "换手率": 0.8,
                "市盈率-动态": 25.0,
                "行业": "白酒",
            },
            {
                "代码": "sz000001",
                "名称": "平安银行",
                "最新价": 11.2,
                "涨跌幅": 0.5,
                "成交额": 800000000.0,
                "换手率": 1.2,
                "市盈率-动态": 5.5,
                "行业": "银行",
            },
            {
                "代码": "sh688981",
                "名称": "中芯国际",
                "最新价": 85.0,
                "涨跌幅": 5.8,
                "成交额": 3500000000.0,
                "换手率": 6.5,
                "市盈率-动态": 45.0,
                "行业": "半导体",
            },
            {
                "代码": "sz002049",
                "名称": "*ST紫光",
                "最新价": 15.0,
                "涨跌幅": 4.9,
                "成交额": 300000000.0,
                "换手率": 3.0,
                "市盈率-动态": 12.0,
                "行业": "半导体",
            },
            {
                "代码": "sz300750",
                "名称": "宁德时代",
                "最新价": 220.0,
                "涨跌幅": -1.2,
                "成交额": 4000000000.0,
                "换手率": 2.1,
                "市盈率-动态": 22.0,
                "行业": "电池",
            },
        ]
    )


def test_standardize_dataframe(sample_market_df):
    engine = QuantScreenerEngine()
    df = engine._standardize_dataframe(sample_market_df)

    assert "stock_code" in df.columns
    assert "current_price" in df.columns
    assert "pct_change_1d" in df.columns
    assert df.loc[df["stock_name"] == "贵州茅台", "stock_code"].values[0] == "600519"
    assert df.loc[df["stock_name"] == "中芯国际", "stock_code"].values[0] == "688981"


def test_exclude_st_and_multi_factor_filtering(sample_market_df):
    engine = QuantScreenerEngine()
    default_strategy = ScreenerStrategy(
        strategy_name="默认包含ST测试",
        target_industry="半导体",
        criteria=[],
    )
    default_codes = [c.stock_code for c in engine.execute_filter(default_strategy, sample_market_df)]
    assert default_strategy.exclude_st is False
    assert default_strategy.trend_filter is False
    assert "002049" in default_codes
    assert "688981" in default_codes

    st_strategy = ScreenerStrategy(
        strategy_name="显式排除ST测试",
        target_industry="半导体",
        exclude_st=True,
        criteria=[],
    )
    codes = [c.stock_code for c in engine.execute_filter(st_strategy, sample_market_df)]
    assert "002049" not in codes
    assert "688981" in codes

    factor_strategy = ScreenerStrategy(
        strategy_name="多因子测试",
        exclude_st=True,
        criteria=[
            ScreenerFactorCriteria(
                factor_name="pct_change_1d",
                operator=FactorOperator.GTE,
                value=1.0,
                priority=FactorPriority.MANDATORY,
            ),
            ScreenerFactorCriteria(
                factor_name="pe_ttm",
                operator=FactorOperator.LTE,
                value=30.0,
                priority=FactorPriority.MANDATORY,
            ),
        ],
    )
    names = [c.stock_name for c in engine.execute_filter(factor_strategy, sample_market_df)]
    assert "贵州茅台" in names
    assert "平安银行" not in names
    assert "中芯国际" not in names


def test_evaluate_market_breadth_and_resolve_stock_code(sample_market_df):
    engine = QuantScreenerEngine()
    breadth = engine.evaluate_market_breadth(sample_market_df)
    assert breadth == {
        "total_count": 5,
        "decline_count": 1,
        "decline_ratio": 0.2,
    }

    matches = engine.resolve_stock_code("茅台", custom_df=sample_market_df)
    assert len(matches) == 1
    assert matches[0]["stock_code"] == "600519"
    assert matches[0]["industry"] == "白酒"


def _make_mock_sina_item(
    symbol: str,
    code: str,
    name: str = "测试股",
    trade: float | str = 10.0,
    changepercent: float | str = 1.0,
    amount: float | str | None = 10000000.0,
    volume: float | str | None = 100000.0,
    turnoverratio: float | str | None = 1.5,
    per: float | str | None = 15.0,
    pb: float | str | None = 2.0,
) -> dict:
    item = {
        "symbol": symbol,
        "code": code,
        "name": name,
        "trade": str(trade),
        "changepercent": changepercent,
    }
    if amount is not None:
        item["amount"] = amount
    if volume is not None:
        item["volume"] = volume
    if turnoverratio is not None:
        item["turnoverratio"] = turnoverratio
    if per is not None:
        item["per"] = per
    if pb is not None:
        item["pb"] = pb
    return item


def _make_mock_quote_line(symbol: str, name: str = "测试股", trade_date: str = "2026-10-23") -> str:
    parts = [name] + ["10.0"] * 29 + [trade_date, "15:00:00", "00"]
    return f'var hq_str_{symbol}="{",".join(parts)}";\n'


class _MockSinaSession:
    def __init__(
        self,
        count_val: int | str = 2,
        pages_data: list[list[dict]] | None = None,
        custom_quotes: dict[str, str] | None = None,
        raw_quote_text: str | None = None,
    ) -> None:
        self.count_val = count_val
        self.pages_data = pages_data or []
        self.custom_quotes = custom_quotes or {}
        self.raw_quote_text = raw_quote_text

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def get(self, url: str, params: dict | None = None, headers: dict | None = None, timeout=None):
        resp = MagicMock()
        resp.raise_for_status = MagicMock()
        if "Market_Center.getHQNodeStockCount" in url:
            resp.text = json.dumps(str(self.count_val))
            return resp
        if "Market_Center.getHQNodeData" in url:
            p = int((params or {}).get("page", 1)) - 1
            items = self.pages_data[p] if p < len(self.pages_data) else []
            resp.text = json.dumps(items)
            return resp
        if "hq.sinajs.cn/list=" in url:
            if self.raw_quote_text is not None:
                resp.content = self.raw_quote_text.encode("gb18030")
                return resp
            syms = [s.strip() for s in url.split("list=")[-1].split(",") if s.strip()]
            lines = [
                self.custom_quotes.get(s, _make_mock_quote_line(s))
                for s in syms
            ]
            resp.content = "".join(lines).encode("gb18030")
            return resp
        raise ValueError(f"未知 URL: {url}")


def test_engine_market_snapshot_unavailable_and_industry_provider(monkeypatch):
    """验证行情异常保留根因、字段校验以及缺少行业列时回退行业提供器过滤。"""
    engine = QuantScreenerEngine()
    cause_exc = ConnectionResetError("远端行情连接被重置")
    monkeypatch.setattr(
        "fin_arbiter.research.screener.engine._fetch_sina_market_snapshot",
        MagicMock(side_effect=cause_exc),
    )

    with pytest.raises(MarketSnapshotUnavailableError) as exc_info:
        engine.get_market_snapshot()
    assert exc_info.value.__cause__ is cause_exc

    monkeypatch.setattr(
        "fin_arbiter.research.screener.engine._fetch_sina_market_snapshot",
        lambda: pd.DataFrame(),
    )
    with pytest.raises(MarketSnapshotUnavailableError):
        engine.get_market_snapshot()

    with pytest.raises(ValueError):
        engine.get_market_snapshot(custom_df=pd.DataFrame([{"代码": "600001"}]))

    valid_df = pd.DataFrame([{"代码": "600001", "名称": "测试股", "最新价": 10.0, "涨跌幅": 1.0}])
    unsupported = ScreenerStrategy(
        strategy_name="不支持因子",
        criteria=[ScreenerFactorCriteria(factor_name="unknown", operator=FactorOperator.GT, value=1)],
    )
    with pytest.raises(ValueError):
        engine.filter_with_stats(unsupported, market_df=valid_df)

    provider = MagicMock()
    provider.source_name = "东方财富"
    provider.get_industry_members.return_value = ("半导体", {"600001"})
    ind_engine = QuantScreenerEngine(industry_provider=provider)
    industry_strategy = ScreenerStrategy(
        strategy_name="需行业筛选",
        target_industry="半导体",
        criteria=[ScreenerFactorCriteria(factor_name="pct_change_1d", operator=FactorOperator.GT, value=0)],
    )
    result = ind_engine.filter_with_stats(industry_strategy, market_df=valid_df)
    assert [item.stock_code for item in result["candidates"]] == ["600001"]
    assert result["snapshot_metadata"]["industry_source"] == "东方财富"
    provider.get_industry_members.assert_called_once_with("半导体")


def test_engine_pe_allows_zero_and_negative_when_matched():
    """验证估值因子按条件直接过滤，不隐式剔除亏损或零值标的。"""
    market_df = pd.DataFrame(
        [
            {"代码": "600001", "名称": "零PE标的", "最新价": 10.0, "涨跌幅": 1.0, "市盈率-动态": 0.0},
            {"代码": "600002", "名称": "正常估值标的", "最新价": 20.0, "涨跌幅": 2.0, "市盈率-动态": 15.0},
            {"代码": "600003", "名称": "高估值标的", "最新价": 30.0, "涨跌幅": 3.0, "市盈率-动态": 45.0},
            {"代码": "600004", "名称": "亏损标的", "最新价": 5.0, "涨跌幅": -1.0, "市盈率-动态": -10.0},
        ]
    )
    engine = QuantScreenerEngine()
    strategy = ScreenerStrategy(
        strategy_name="估值筛选",
        criteria=[ScreenerFactorCriteria(factor_name="pe_ttm", operator=FactorOperator.BETWEEN, value=[-20, 30])],
    )
    codes = [c.stock_code for c in engine.execute_filter(strategy, market_df=market_df)]
    assert set(codes) == {"600001", "600002", "600004"}
    assert "600003" not in codes


def test_sina_snapshot_fetch_multi_page_mapping_and_dates(monkeypatch):
    """验证多页抓取、SH/SZ/BJ 带前导零代码映射与交易日提取。"""
    p1_items = [
        _make_mock_sina_item(
            "sh600519", "600519", "贵州茅台", trade=1680.5, changepercent=2.35, amount=5.2e9, volume=3.1e6, turnoverratio=0.45, per=28.5, pb=8.2
        ),
        _make_mock_sina_item(
            "sz000001", "000001", "平安银行", trade=11.2, changepercent=-0.5, amount=1.2e9, volume=1.07e8, turnoverratio=1.1, per=5.8, pb=0.65
        ),
    ] + [_make_mock_sina_item(f"sz0000{i:02d}", f"0000{i:02d}", f"深市{i}", trade=10.0 + i) for i in range(2, 80)]
    p2_items = [_make_mock_sina_item("bj920000", "920000", "安徽凤凰", trade=13.5, changepercent=1.5)]

    mock_sess = _MockSinaSession(count_val=81, pages_data=[p1_items, p2_items])
    monkeypatch.setattr("fin_arbiter.research.screener.engine.requests.Session", lambda: mock_sess)

    df = _fetch_sina_market_snapshot()
    assert len(df) == 81
    assert df.attrs["source"] == "新浪"
    assert df.attrs["pe_basis"] == "STATIC"
    assert {"000001", "600519", "920000"} <= set(df["stock_code"])

    pa = df[df["stock_code"] == "000001"].iloc[0]
    assert pa["stock_name"] == "平安银行"
    assert pa["snapshot_trade_date"] == "2026-10-23"


@pytest.mark.parametrize(
    "case_type",
    [
        "duplicate_symbol",
        "truncated_page",
        "symbol_code_mismatch",
        "malformed_prefix",
        "malformed_number",
        "missing_optional_field",
        "missing_quote",
        "malformed_date",
        "empty_quote",
    ],
)
def test_sina_snapshot_tolerates_single_dirty_record(monkeypatch, case_type):
    """验证单只脏数据、重复代码、页数浮动及可选字段或日期缺失时跳过异常项而不中断整批。"""
    valid_item = _make_mock_sina_item("sz000001", "000001", "平安银行", trade=11.2)
    other_item = _make_mock_sina_item("sh600519", "600519", "贵州茅台", trade=1680.0)

    count_val = 2
    pages_data = [[other_item, valid_item]]
    custom_quotes = None
    raw_quote_text = None

    if case_type == "duplicate_symbol":
        pages_data = [[valid_item, _make_mock_sina_item("sz000001", "000001", "副本"), other_item]]
    elif case_type == "truncated_page":
        count_val = 5
        pages_data = [[valid_item]]
    elif case_type == "symbol_code_mismatch":
        pages_data = [[_make_mock_sina_item("sh600519", "600518"), valid_item]]
    elif case_type == "malformed_prefix":
        pages_data = [[_make_mock_sina_item("hk600519", "600519"), valid_item]]
    elif case_type == "malformed_number":
        bad_item = dict(other_item, trade="not_a_number")
        pages_data = [[bad_item, valid_item]]
    elif case_type == "missing_optional_field":
        bad_item = dict(valid_item)
        del bad_item["per"]
        pages_data = [[bad_item]]
    elif case_type == "missing_quote":
        raw_quote_text = _make_mock_quote_line("sh600519")
    elif case_type == "malformed_date":
        custom_quotes = {"sz000001": _make_mock_quote_line("sz000001", trade_date="2026-99-99")}
    elif case_type == "empty_quote":
        custom_quotes = {"sz000001": 'var hq_str_sz000001="";\n'}

    monkeypatch.setattr(
        "fin_arbiter.research.screener.engine.requests.Session",
        lambda: _MockSinaSession(
            count_val=count_val,
            pages_data=pages_data,
            custom_quotes=custom_quotes,
            raw_quote_text=raw_quote_text,
        ),
    )

    df = _fetch_sina_market_snapshot()
    assert len(df) >= 1
    assert "000001" in set(df["stock_code"])


@pytest.mark.parametrize("case_type", ["count_zero", "all_invalid"])
def test_sina_snapshot_fatal_errors(monkeypatch, case_type):
    """验证全市场总数为零或无任何有效记录时抛出异常。"""
    count_val = 0 if case_type == "count_zero" else 1
    pages_data = [] if case_type == "count_zero" else [[_make_mock_sina_item("hk600519", "600519")]]

    monkeypatch.setattr(
        "fin_arbiter.research.screener.engine.requests.Session",
        lambda: _MockSinaSession(count_val=count_val, pages_data=pages_data),
    )

    with pytest.raises(ValueError):
        _fetch_sina_market_snapshot()

    engine = QuantScreenerEngine()
    with pytest.raises(MarketSnapshotUnavailableError):
        engine.get_market_snapshot()


def test_sina_snapshot_cache_success_only_and_recovery(monkeypatch):
    """验证仅成功抓取写入快照缓存，失败不污染缓存且网络恢复后可重试成功。"""
    call_mode = "fail"

    def _mock_session_factory():
        if call_mode == "fail":
            mock = MagicMock()
            mock.__enter__.return_value = mock
            mock.get.side_effect = ConnectionResetError("网络异常")
            return mock
        return _MockSinaSession(count_val=1, pages_data=[[_make_mock_sina_item("sh600519", "600519", "贵州茅台")]])

    monkeypatch.setattr("fin_arbiter.research.screener.engine.requests.Session", _mock_session_factory)
    engine = QuantScreenerEngine(cache_ttl_seconds=300)

    with pytest.raises(MarketSnapshotUnavailableError):
        engine.get_market_snapshot()
    assert engine._cached_market_df is None

    call_mode = "success"
    df1 = engine.get_market_snapshot()
    assert len(df1) == 1
    assert engine._cached_market_df is not None

    call_mode = "fail"
    df2 = engine.get_market_snapshot()
    assert len(df2) == 1
    assert df2.iloc[0]["stock_code"] == "600519"


def test_sina_metadata_in_candidate_rationale(monkeypatch):
    """验证新浪数据源与静态市盈率元数据透传至候选画像与初筛依据。"""
    items = [
        _make_mock_sina_item("sh600519", "600519", "贵州茅台", trade=1680.0, per=25.0, turnoverratio=0.8),
        _make_mock_sina_item("sz000001", "000001", "平安银行", trade=11.2, per=5.5, turnoverratio=1.2),
    ]
    monkeypatch.setattr(
        "fin_arbiter.research.screener.engine.requests.Session",
        lambda: _MockSinaSession(count_val=2, pages_data=[items]),
    )

    engine = QuantScreenerEngine()
    strategy = ScreenerStrategy(
        strategy_name="元数据透传测试",
        criteria=[ScreenerFactorCriteria(factor_name="pct_change_1d", operator=FactorOperator.GTE, value=0.0)],
    )
    candidates = engine.execute_filter(strategy)
    assert len(candidates) == 2
    c = candidates[0]
    assert c.matched_factors["source"] == "新浪"
    assert c.matched_factors["pe_basis"] == "STATIC"
    assert c.matched_factors["snapshot_trade_date"] == "2026-10-23"
    assert "新浪行情截至 2026-10-23" in c.selection_rationale
    assert "静态市盈率" in c.selection_rationale

    stats = engine.filter_with_stats(strategy)
    assert stats["snapshot_metadata"]["source"] == "新浪"
    assert stats["snapshot_metadata"]["pe_basis"] == "STATIC"
    assert stats["snapshot_metadata"]["trade_dates"] == ["2026-10-23"]


def test_sina_market_cap_amplitude_and_custom_sort(monkeypatch):
    """验证市值亿元换算、当日振幅计算与自定义排序方向生效。"""
    items = [
        dict(
            _make_mock_sina_item("sh600519", "600519", "高估值大盘", trade=1600.0, per=30.0, amount=5e9),
            mktcap=20000000.0,  # 2000 亿元
            nmc=19000000.0,
            high="1630.0",
            low="1590.0",
            settlement="1600.0",
        ),
        dict(
            _make_mock_sina_item("sz000001", "000001", "低估值中盘", trade=10.0, per=6.0, amount=1e9),
            mktcap=2000000.0,  # 200 亿元
            nmc=1800000.0,
            high="10.5",
            low="10.0",
            settlement="10.0",
        ),
    ]
    monkeypatch.setattr(
        "fin_arbiter.research.screener.engine.requests.Session",
        lambda: _MockSinaSession(count_val=2, pages_data=[items]),
    )

    engine = QuantScreenerEngine()
    strategy = ScreenerStrategy(
        strategy_name="市值与振幅排序测试",
        sort_by="pe_ttm",
        sort_ascending=True,
        criteria=[
            ScreenerFactorCriteria(factor_name="market_cap_bn", operator=FactorOperator.BETWEEN, value=[100.0, 2500.0]),
            ScreenerFactorCriteria(factor_name="amplitude_1d", operator=FactorOperator.LTE, value=6.0),
        ],
    )
    candidates = engine.execute_filter(strategy)
    assert [c.stock_code for c in candidates] == ["000001", "600519"]
    assert candidates[0].market_cap_bn == 200.0
    assert candidates[0].float_market_cap_bn == 180.0
    assert candidates[0].matched_factors["amplitude_1d"] == 5.0
    assert "总市值 200.0亿元" in candidates[0].selection_rationale
