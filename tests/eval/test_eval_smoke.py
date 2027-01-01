"""离线评测工具链冒烟测试（纯离线 Mock，不调用外网与 LLM）。"""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path

from eval.arms import EvalMemoryStore
from eval.pit_data import mask_facts_payload
from eval.simulator import PortfolioSimulator
from fin_arbiter.memory.service import (
    MemoryContext,
    fetch_memory_evidence_for_judge,
    memory_context_scope,
)


def test_mask_facts_payload_hides_identity_and_year() -> None:
    raw = {
        "technical": {
            "stock_code": "300308",
            "trade_date": "2026-07-01",
            "current_price": 123.45,
            "summary": "标的 300308（中际旭创）2026-07-01 收盘 123.45 元，突破 20260620 高点。",
        },
        "fundamental": {
            "stock_code": "300308",
            "industry": "通信设备",
            "report_period": "2026Q1",
            "pe_ttm": 25.6,
            "roe_ttm": 21.4,
            "summary": "300308.SZ 中际旭创 2026Q1 财报发布于 2026-04-28。",
        },
        "sentiment": {
            "stock_code": "300308",
            "trade_date": "2026-07-01",
            "main_net_inflow_1d": 5120.5,
            "summary": "中际旭创 2026 年热度第 12 名。",
        },
        "news": {
            "stock_code": "300308",
            "as_of_date": "2026-07-01",
            "upcoming_calendar_events": ["[限售解禁 2026-09-10] 占总股本 1.50%"],
            "global_market_snapshot": ["纳斯达克: 19500.00 (+0.85%) (2026-06-30)"],
            "summary": "标的 300308 截至 2026-07-01。",
        },
    }

    masked = mask_facts_payload(
        raw,
        stock_code="300308",
        alias="STK001",
        stock_name="中际旭创",
        year_shift=-4,
    )
    blob = str(masked)
    assert "300308" not in blob
    assert "中际旭创" not in blob
    assert "2026" not in blob
    assert "通信设备" not in blob
    assert "STK001" in blob
    assert masked["technical"]["current_price"] == 123.45
    assert masked["fundamental"]["pe_ttm"] == 25.6
    assert masked["fundamental"]["roe_ttm"] == 21.4
    assert masked["sentiment"]["main_net_inflow_1d"] == 5120.5
    assert masked["fundamental"]["report_period"] == "2022Q1"
    assert masked["news"]["as_of_date"] == "2022-07-01"


def test_simulator_t_plus_1_fees_limit_and_stop_loss() -> None:
    d1, d2, d3 = date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 3)
    bars = {
        "600519": {
            d1: {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "limit_up": 110.0, "limit_down": 90.0},
            d2: {"open": 100.0, "high": 101.0, "low": 93.0, "close": 94.0, "limit_up": 111.1, "limit_down": 90.9},
            d3: {"open": 95.0, "high": 97.0, "low": 94.0, "close": 96.0, "limit_up": 103.4, "limit_down": 84.6},
        },
        "000001": {
            d1: {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "limit_up": 11.0, "limit_down": 9.0},
        },
    }
    sim = PortfolioSimulator(
        initial_cash=Decimal(100000),
        max_holdings=5,
        trading_days=[d1, d2, d3],
        bars=bars,
    )

    # 1) d1 限价单成交 600519，并测试 000001 限价在 gtc=False 时立即拒单
    sim.execute_rebalance_orders(
        d1,
        [
            {
                "side": "BUY",
                "stock_code": "600519",
                "target_position_pct": 25.0,
                "entry_price_low": 98.0,
                "entry_price_high": 101.0,
                "stop_loss_price": 95.0,
                "target_profit_price": 120.0,
            },
            {
                "side": "BUY",
                "stock_code": "000001",
                "target_position_pct": 20.0,
                "entry_price_low": 9.0,
                "entry_price_high": 9.5,
                "stop_loss_price": 8.5,
                "target_profit_price": 12.0,
            },
        ],
        gtc=False,
    )
    assert "600519" in sim.holdings
    # 25,000 元买 100 元/股应按 100 股整手买 200 股（含手续费）
    assert sim.holdings["600519"].shares == 200
    assert any(t.stock_code == "000001" and t.reason == "PRICE_OUT_OF_RANGE" for t in sim.trades)

    # 当日 T+1 锁仓，不可卖出
    assert not sim._execute_sell("600519", d1, 200, 101.0, "TEST_T1")
    assert any(t.reason == "T_PLUS_1_LOCKED" for t in sim.trades)
    sim.mark_end_of_day(d1)

    # d2 低至 93 触及止损价 95，按 95 成交
    sim.check_intraday_exits(d2)
    assert "600519" not in sim.holdings
    assert any(t.side == "SELL" and t.reason == "STOP_LOSS" and t.price == 95.0 for t in sim.trades)
    sim.mark_end_of_day(d2)
    sim.mark_end_of_day(d3)

    summary = sim.summarize(benchmark_nav_end=1.0)
    assert summary["total_fees"] > 0
    assert summary["total_return_pct"] < 0
    assert summary["closed_trades"] == 1
    assert summary["win_rate_pct"] == 0.0


def test_eval_memory_store_sqlite_isolation_and_pit_retrieval(tmp_path: Path) -> None:
    db_path = tmp_path / "memory.sqlite"
    store = EvalMemoryStore(db_path)
    try:
        d1 = date(2026, 7, 1)
        d2 = date(2026, 7, 8)
        dt1 = datetime(2022, 7, 1, 18, 0, tzinfo=UTC)
        dt2 = datetime(2022, 7, 8, 18, 0, tzinfo=UTC)

        store.record_decision(
            alias="STK001",
            rating="BUY",
            signal_date=d1,
            shifted_signal_dt=dt1,
            entry_price=100.0,
            stop_loss=92.0,
            target_profit=115.0,
            recommended_position_pct=20.0,
            executive_summary="试跑买入建议",
        )
        bars = {
            "600519": {
                date(2026, 7, 2): {"open": 100.0, "high": 101.0, "low": 97.0, "close": 98.0},
                date(2026, 7, 8): {"open": 98.0, "high": 99.0, "low": 95.0, "close": 96.0},
            }
        }
        settled, _ = store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code={"STK001": "600519"},
            bars=bars,
            enable_deep_reflection=False,
        )
        assert settled == 1

        ctx = MemoryContext(
            as_of=dt2,
            use_memory=True,
            max_memories=3,
            lazy_settle=False,
            session_factory=store.session_generator,
        )
        with memory_context_scope(ctx):
            ev = fetch_memory_evidence_for_judge(
                "STK001",
                industry="脱敏行业",
                query_text="STK001 评估",
                embedder=lambda _: [],
            )
        assert ev.provenance.status == "HIT"
        assert ev.rag_text is not None
        assert "STK001" in ev.rag_text
        assert "600519" not in ev.rag_text
        assert "2026" not in ev.rag_text
    finally:
        store.close()


def test_simulator_gtc_weekly_limit_buy_and_expiry() -> None:
    d1, d2, d3 = date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 8)
    bars = {
        "600519": {
            d1: {"open": 105.0, "high": 106.0, "low": 103.0, "close": 104.0, "limit_up": 115.0, "limit_down": 95.0},
            d2: {"open": 103.0, "high": 104.0, "low": 99.5, "close": 101.0, "limit_up": 114.4, "limit_down": 93.6},
            d3: {"open": 101.0, "high": 102.0, "low": 100.0, "close": 101.5, "limit_up": 111.1, "limit_down": 90.9},
        },
        "000001": {
            d1: {"open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0, "limit_up": 11.0, "limit_down": 9.0},
            d2: {"open": 10.1, "high": 10.3, "low": 9.9, "close": 10.1, "limit_up": 11.0, "limit_down": 9.0},
            d3: {"open": 10.2, "high": 10.4, "low": 10.0, "close": 10.3, "limit_up": 11.1, "limit_down": 9.1},
        },
    }
    sim = PortfolioSimulator(
        initial_cash=Decimal(1000000),
        max_holdings=5,
        trading_days=[d1, d2, d3],
        bars=bars,
    )
    sim.execute_rebalance_orders(
        d1,
        [
            {
                "side": "BUY",
                "stock_code": "600519",
                "target_position_pct": 20.0,
                "entry_price_low": 98.0,
                "entry_price_high": 100.0,
                "stop_loss_price": 92.0,
                "target_profit_price": 120.0,
            },
            {
                "side": "BUY",
                "stock_code": "000001",
                "target_position_pct": 20.0,
                "entry_price_low": 8.8,
                "entry_price_high": 9.2,
                "stop_loss_price": 8.0,
                "target_profit_price": 12.0,
            },
        ],
        gtc=True,
    )
    # d1 两笔均未触及限价，保持挂单
    assert "600519" not in sim.holdings
    assert len(sim.active_buy_orders) == 2

    # d2 600519 盘中回落至 99.5 触及 100.0 限价成交，000001 继续挂单
    sim.process_pending_buys(d2)
    assert "600519" in sim.holdings
    assert len(sim.active_buy_orders) == 1

    # d3 换周到期撤销未成交的 000001
    sim.expire_pending_buys(d3)
    assert sim.active_buy_orders == []
    assert any(t.stock_code == "000001" and t.reason == "PRICE_OUT_OF_RANGE" for t in sim.trades)


def test_eval_memory_store_symmetric_playbook_rules(tmp_path: Path) -> None:
    db_path = tmp_path / "memory_sym.sqlite"
    store = EvalMemoryStore(db_path)
    try:
        d1 = date(2026, 7, 1)
        d2 = date(2026, 7, 8)
        dt1 = datetime(2022, 7, 1, 18, 0, tzinfo=UTC)
        dt2 = datetime(2022, 7, 8, 18, 0, tzinfo=UTC)

        # 小样本（4 笔）不触发任何全局 Playbook 规则
        alias_to_code: dict[str, str] = {}
        bars: dict[str, dict[date, dict[str, float]]] = {}
        for i in range(1, 3):
            alias = f"STK{i:03d}"
            code = f"6000{i:02d}"
            alias_to_code[alias] = code
            store.record_decision(
                alias=alias,
                rating="BUY",
                signal_date=d1,
                shifted_signal_dt=dt1,
                entry_price=100.0,
                stop_loss=90.0,
                target_profit=120.0,
                recommended_position_pct=20.0,
                executive_summary="看多测试",
            )
            bars[code] = {d2: {"open": 95.0, "high": 96.0, "low": 94.0, "close": 95.0}}
        for i in range(3, 5):
            alias = f"STK{i:03d}"
            code = f"6000{i:02d}"
            alias_to_code[alias] = code
            store.record_decision(
                alias=alias,
                rating="WATCH",
                signal_date=d1,
                shifted_signal_dt=dt1,
                entry_price=100.0,
                stop_loss=None,
                target_profit=None,
                recommended_position_pct=0.0,
                executive_summary="观望测试",
            )
            bars[code] = {d2: {"open": 107.0, "high": 109.0, "low": 106.0, "close": 108.0}}

        settled, new_rules = store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code=alias_to_code,
            bars=bars,
            enable_deep_reflection=False,
        )
        assert settled == 4
        assert new_rules == 0

        # 关闭深度复盘时仅落 FACT_ONLY 事实摘要，不生成硬编码 Playbook 规则
        for i in range(5, 11):
            alias = f"STK{i:03d}"
            code = f"6000{i:02d}"
            alias_to_code[alias] = code
            store.record_decision(
                alias=alias,
                rating="BUY",
                signal_date=d1,
                shifted_signal_dt=dt1,
                entry_price=100.0,
                stop_loss=90.0,
                target_profit=120.0,
                recommended_position_pct=20.0,
                executive_summary="看多回撤测试",
            )
            bars[code] = {d2: {"open": 95.0, "high": 96.0, "low": 94.0, "close": 95.0}}
        settled2, new_rules2 = store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code=alias_to_code,
            bars=bars,
            enable_deep_reflection=False,
        )
        assert settled2 == 6
        assert new_rules2 == 0

        ctx = MemoryContext(
            as_of=dt2,
            use_memory=True,
            max_memories=3,
            lazy_settle=False,
            session_factory=store.session_generator,
        )
        with memory_context_scope(ctx):
            ev = fetch_memory_evidence_for_judge(
                "STK001",
                industry="脱敏行业",
                query_text="STK001 评估",
                embedder=lambda _: [],
            )
        assert ev.playbook_text is None
        assert ev.rag_text is not None
    finally:
        store.close()


def test_portfolio_global_context_rendering() -> None:
    from fin_arbiter.core.schema import StockHoldingContext
    from fin_arbiter.research.debate.arena import format_facts_summary

    d1 = date(2026, 4, 1)
    bars = {
        "600519": {
            d1: {"open": 100.0, "high": 102.0, "low": 99.0, "close": 100.0, "limit_up": 110.0, "limit_down": 90.0},
        }
    }
    sim = PortfolioSimulator(initial_cash=Decimal(1000000), max_holdings=5, trading_days=[d1], bars=bars)

    empty_ctx = sim.get_holding_context("600519", 100.0, td=d1, alias="STK001")
    assert empty_ctx.account_holdings_count == 0
    assert empty_ctx.account_total_position_pct == 0.0
    assert empty_ctx.account_cash_pct == 100.0

    rendered_empty = format_facts_summary({}, {}, {}, {}, holding_context=empty_ctx)
    assert "账户当前持仓只数: 0 只" in rendered_empty
    assert "账户股票总仓位: 0.00%" in rendered_empty
    assert "账户可用现金占比: 100.00%" in rendered_empty

    sim.execute_rebalance_orders(
        d1,
        [{"side": "BUY", "stock_code": "600519", "target_position_pct": 20.0, "entry_price_high": None}],
        gtc=True,
    )
    held_ctx = sim.get_holding_context("600519", 100.0, td=d1, alias="STK001")
    assert held_ctx.account_holdings_count == 1
    assert held_ctx.account_total_position_pct is not None and 19.0 <= held_ctx.account_total_position_pct <= 21.0
    assert held_ctx.account_cash_pct is not None and 79.0 <= held_ctx.account_cash_pct <= 81.0

    minimal_ctx = StockHoldingContext(stock_code="600519", is_holding=False)
    rendered_min = format_facts_summary({}, {}, {}, {}, holding_context=minimal_ctx)
    assert "账户当前持仓只数" not in rendered_min
    assert "账户股票总仓位" not in rendered_min
    assert "账户可用现金占比" not in rendered_min


def test_multifactor_scoring_and_industry_diversification() -> None:
    import pandas as pd

    from fin_arbiter.research.screener.engine import QuantScreenerEngine

    rows = [
        {
            "stock_code": "600001",
            "stock_name": "城商行A",
            "current_price": 15.0,
            "pct_change_1d": 0.5,
            "amount": 5e8,
            "turnover_rate": 0.8,
            "amplitude_1d": 1.5,
            "pe_ttm": 6.0,
            "pb": 0.8,
            "market_cap_bn": 600.0,
            "industry": "城商行Ⅲ",
            "pct_change_5d_snap": 0.5,
            "pct_change_20d_snap": 1.5,
        },
        {
            "stock_code": "600002",
            "stock_name": "股份制银行B",
            "current_price": 35.0,
            "pct_change_1d": 0.4,
            "amount": 8e8,
            "turnover_rate": 0.6,
            "amplitude_1d": 1.4,
            "pe_ttm": 7.0,
            "pb": 0.9,
            "market_cap_bn": 900.0,
            "industry": "股份制银行Ⅲ",
            "pct_change_5d_snap": 0.2,
            "pct_change_20d_snap": 1.2,
        },
        {
            "stock_code": "600003",
            "stock_name": "国有大行C",
            "current_price": 6.0,
            "pct_change_1d": 0.2,
            "amount": 9e8,
            "turnover_rate": 0.5,
            "amplitude_1d": 1.2,
            "pe_ttm": 5.5,
            "pb": 0.6,
            "market_cap_bn": 1500.0,
            "industry": "国有大型银行Ⅲ",
            "pct_change_5d_snap": 0.1,
            "pct_change_20d_snap": 0.8,
        },
        {
            "stock_code": "600004",
            "stock_name": "城商行D",
            "current_price": 12.0,
            "pct_change_1d": 0.3,
            "amount": 4e8,
            "turnover_rate": 0.9,
            "amplitude_1d": 1.6,
            "pe_ttm": 6.5,
            "pb": 0.85,
            "market_cap_bn": 520.0,
            "industry": "城商行Ⅲ",
            "pct_change_5d_snap": 0.2,
            "pct_change_20d_snap": 1.0,
        },
        {
            "stock_code": "600005",
            "stock_name": "国有大行E",
            "current_price": 5.0,
            "pct_change_1d": 0.1,
            "amount": 7e8,
            "turnover_rate": 0.4,
            "amplitude_1d": 1.1,
            "pe_ttm": 5.8,
            "pb": 0.65,
            "market_cap_bn": 1200.0,
            "industry": "国有大型银行Ⅲ",
            "pct_change_5d_snap": 0.0,
            "pct_change_20d_snap": 0.5,
        },
        {
            "stock_code": "300001",
            "stock_name": "成长科技A",
            "current_price": 80.0,
            "pct_change_1d": 3.5,
            "amount": 8e8,
            "turnover_rate": 6.0,
            "amplitude_1d": 6.5,
            "pe_ttm": 40.0,
            "pb": 6.0,
            "market_cap_bn": 120.0,
            "industry": "半导体Ⅲ",
            "pct_change_5d_snap": 3.0,
            "pct_change_20d_snap": 19.0,
        },
        {
            "stock_code": "300002",
            "stock_name": "成长科技B",
            "current_price": 65.0,
            "pct_change_1d": 2.8,
            "amount": 6e8,
            "turnover_rate": 5.5,
            "amplitude_1d": 6.0,
            "pe_ttm": 45.0,
            "pb": 6.5,
            "market_cap_bn": 110.0,
            "industry": "半导体Ⅲ",
            "pct_change_5d_snap": 2.5,
            "pct_change_20d_snap": 16.0,
        },
        {
            "stock_code": "300003",
            "stock_name": "成长科技C",
            "current_price": 55.0,
            "pct_change_1d": 2.1,
            "amount": 5e8,
            "turnover_rate": 5.2,
            "amplitude_1d": 5.8,
            "pe_ttm": 38.0,
            "pb": 5.8,
            "market_cap_bn": 100.0,
            "industry": "半导体Ⅲ",
            "pct_change_5d_snap": 2.0,
            "pct_change_20d_snap": 15.0,
        },
        {
            "stock_code": "300004",
            "stock_name": "成长科技D",
            "current_price": 45.0,
            "pct_change_1d": 1.9,
            "amount": 4.5e8,
            "turnover_rate": 4.8,
            "amplitude_1d": 5.5,
            "pe_ttm": 42.0,
            "pb": 6.2,
            "market_cap_bn": 95.0,
            "industry": "半导体Ⅲ",
            "pct_change_5d_snap": 1.5,
            "pct_change_20d_snap": 14.0,
        },
        {
            "stock_code": "300005",
            "stock_name": "成长科技E",
            "current_price": 40.0,
            "pct_change_1d": 1.6,
            "amount": 4e8,
            "turnover_rate": 4.5,
            "amplitude_1d": 5.2,
            "pe_ttm": 36.0,
            "pb": 5.5,
            "market_cap_bn": 90.0,
            "industry": "半导体Ⅲ",
            "pct_change_5d_snap": 1.2,
            "pct_change_20d_snap": 13.0,
        },
    ]

    engine = QuantScreenerEngine()
    df = engine.get_market_snapshot(pd.DataFrame(rows))
    assert df.loc[df["stock_code"] == "300001", "momentum_20d"].iloc[0] == 19.0
    assert df.loc[df["stock_code"] == "300001", "momentum_5d"].iloc[0] == 3.0
    assert abs(df.loc[df["stock_code"] == "300001", "momentum_20d_ex_5d"].iloc[0] - 15.53) <= 0.01
    assert df.loc[df["stock_code"] == "600001", "implied_roe"].iloc[0] == 13.33

    # 动态权重切换：高动量权重 vs 高价值低波权重，榜首应反转
    mom_df = df.assign(
        composite_score=engine.compute_multifactor_score(
            df,
            factor_weights={"momentum_20d": 0.8, "implied_roe": 0.2},
        )
    ).sort_values(by="composite_score", ascending=False)
    assert mom_df.iloc[0]["stock_code"] == "300001"

    def_df = df.assign(
        composite_score=engine.compute_multifactor_score(
            df,
            factor_weights={"value": 0.5, "low_volatility": 0.5},
        )
    ).sort_values(by="composite_score", ascending=False)
    assert def_df.iloc[0]["stock_code"] in {"600001", "600002", "600003", "600004", "600005"}

    # 银行三级子行业归并限额（城商行Ⅲ / 股份制银行Ⅲ / 国有大型银行Ⅲ 统一计为银行）
    diversified = engine.diversify_by_industry(def_df, max_per_industry=2)
    bank_kept = [c for c in diversified["stock_code"] if c.startswith("600")]
    assert len(bank_kept) == 2

    # 离线市场画像计算：风格收益差与行业分化
    breadth = engine.evaluate_market_breadth(df, include_index_trend=False)
    assert breadth["total_count"] == 10
    assert breadth["adv_20d_ratio"] == 1.0
    spreads = breadth["style_spreads"]
    assert spreads["growth_vs_value_20d"] > 10.0
    assert spreads["small_vs_large_20d"] > 10.0
    assert spreads["high_vol_vs_low_vol_20d"] > 10.0
    assert breadth["industry_dispersion_20d"] > 10.0
    assert breadth["top_industries_20d"][0]["industry"] == "半导体"
    assert breadth["bottom_industries_20d"][0]["industry"] == "银行"


def test_load_qfq_bars_uses_qfq_adjust_and_caches(tmp_path: Path, monkeypatch) -> None:
    import pandas as pd

    from eval import pit_data

    calls: list[dict[str, object]] = []

    def _fake_kline(code: str, *, days: int, adjust: str, as_of_date: str) -> pd.DataFrame:
        calls.append({"code": code, "days": days, "adjust": adjust, "as_of_date": as_of_date})
        return pd.DataFrame(
            [
                {"date": "2026-03-31", "open": 10.0, "high": 10.2, "low": 9.9, "close": 10.0},
                {"date": "2026-04-01", "open": 10.1, "high": 10.5, "low": 10.0, "close": 10.4},
            ]
        )

    monkeypatch.setattr(pit_data, "fetch_daily_kline", _fake_kline)
    cache_dir = tmp_path / "cache"
    bars = pit_data.load_qfq_bars(
        ["600519"],
        date(2026, 4, 1),
        date(2026, 4, 30),
        cache_dir=cache_dir,
    )
    assert len(calls) == 1
    assert calls[0]["adjust"] == "qfq"
    assert calls[0]["as_of_date"] == "2026-04-30"
    b = bars["600519"][date(2026, 4, 1)]
    assert b["close"] == 10.4
    assert b["limit_up"] == 11.0
    assert b["limit_down"] == 9.0

    # 二次加载命中缓存，不重复拉取
    bars_cached = pit_data.load_qfq_bars(
        ["600519"],
        date(2026, 4, 1),
        date(2026, 4, 30),
        cache_dir=cache_dir,
    )
    assert len(calls) == 1
    assert bars_cached["600519"][date(2026, 4, 1)]["close"] == 10.4


def test_strict_limit_gtc_and_open_only_execution() -> None:
    from fin_arbiter.research.judgement.portfolio_manager import build_limit_buy_orders

    d1, d2 = date(2026, 4, 17), date(2026, 4, 20)
    bars = {
        # 首日开盘位于限价上限内：直接按开盘价全额建仓
        "300502": {
            d1: {"open": 99.5, "high": 103.0, "low": 99.0, "close": 102.0, "limit_up": 120.0, "limit_down": 80.0},
            d2: {"open": 102.0, "high": 104.0, "low": 101.0, "close": 103.0, "limit_up": 122.4, "limit_down": 81.6},
        },
        # 首日高开且全天未回落至 99.0：不追高，保留 GTC 挂单至次日回踩 99.0 成交
        "601778": {
            d1: {"open": 102.0, "high": 104.0, "low": 101.0, "close": 103.0, "limit_up": 110.0, "limit_down": 90.0},
            d2: {"open": 101.5, "high": 102.0, "low": 98.5, "close": 100.0, "limit_up": 113.3, "limit_down": 92.7},
        },
        # 显式 open_only=True 遇到跳空仍按 OPEN_GAP_ABOVE_CAP 拒单
        "600001": {
            d1: {"open": 105.1, "high": 106.0, "low": 101.0, "close": 102.0, "limit_up": 110.0, "limit_down": 90.0},
            d2: {"open": 101.5, "high": 103.0, "low": 98.5, "close": 100.0, "limit_up": 112.2, "limit_down": 91.8},
        },
    }
    sim = PortfolioSimulator(
        initial_cash=Decimal(1000000),
        max_holdings=5,
        trading_days=[d1, d2],
        bars=bars,
    )
    orders = [
        *build_limit_buy_orders(
            stock_code="300502",
            signal_price=100.0,
            target_position_pct=20.0,
            entry_price_high=100.0,
            atr_14_pct=3.0,
            reason="PM_BUY(BUY)",
        ),
        *build_limit_buy_orders(
            stock_code="601778",
            signal_price=100.0,
            target_position_pct=20.0,
            entry_price_high=99.0,
            atr_14_pct=3.0,
            reason="PM_BUY(BUY)",
        ),
        {
            "side": "BUY",
            "stock_code": "600001",
            "target_position_pct": 10.0,
            "entry_price_high": 102.5,
            "open_only": True,
            "reason": "MANUAL_OPEN_ONLY",
        },
    ]
    sim.execute_rebalance_orders(d1, orders, gtc=True)
    assert "300502" in sim.holdings
    assert 19.0 <= float(sim.holdings["300502"].total_cost) / 1000000.0 * 100.0 <= 20.5
    assert "601778" not in sim.holdings
    assert "600001" not in sim.holdings
    assert any(t.stock_code == "600001" and t.reason == "OPEN_GAP_ABOVE_CAP" for t in sim.trades)
    assert not any(t.stock_code == "601778" and t.reason == "OPEN_GAP_ABOVE_CAP" for t in sim.trades)

    sim.process_pending_buys(d2)
    assert "601778" in sim.holdings
    assert any(t.stock_code == "601778" and t.price == 99.0 and t.reason == "INTRADAY_LIMIT_HIT" for t in sim.trades)


def test_portfolio_simulator_no_forced_intraday_take_profit() -> None:
    d1, d2, d3 = date(2026, 4, 1), date(2026, 4, 2), date(2026, 4, 3)
    bars = {
        "600519": {
            d1: {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0, "limit_up": 110.0, "limit_down": 90.0},
            d2: {"open": 103.0, "high": 118.0, "low": 102.0, "close": 115.0, "limit_up": 120.0, "limit_down": 90.0},
            d3: {"open": 95.0, "high": 96.0, "low": 88.0, "close": 89.0, "limit_up": 126.5, "limit_down": 85.0},
        },
    }
    sim = PortfolioSimulator(
        initial_cash=Decimal(100000),
        max_holdings=5,
        trading_days=[d1, d2, d3],
        bars=bars,
    )
    sim.execute_rebalance_orders(
        d1,
        [
            {
                "side": "BUY",
                "stock_code": "600519",
                "target_position_pct": 25.0,
                "entry_price_low": 98.0,
                "entry_price_high": 101.0,
                "stop_loss_price": 90.0,
                "target_profit_price": 110.0,
            },
        ],
        gtc=False,
    )
    assert "600519" in sim.holdings
    sim.mark_end_of_day(d1)

    sim.check_intraday_exits(d2)
    assert "600519" in sim.holdings
    assert not any(t.reason == "TARGET_PROFIT" for t in sim.trades)
    sim.mark_end_of_day(d2)

    sim.check_intraday_exits(d3)
    assert "600519" not in sim.holdings
    assert any(t.side == "SELL" and t.reason == "STOP_LOSS" and t.price == 90.0 for t in sim.trades)


def test_eval_memory_store_deep_reflection_and_distill_flow(tmp_path: Path, monkeypatch) -> None:
    import uuid
    from typing import Any

    from eval import arms
    from fin_arbiter.memory.schema import (
        CausalCategory,
        CausalHypothesisItem,
        EvidenceStrength,
        JudgmentReviewItem,
        JudgmentVerdict,
        OutcomeEvaluation,
        PlaybookDistillResponse,
        PlaybookOperation,
        PlaybookRuleResponse,
        PlaybookStatus,
        ProcessEvaluation,
        ProcessQuality,
        ReusableLessonItem,
        StructuredReflectionAnalysis,
    )

    fake_analysis = StructuredReflectionAnalysis(
        outcome_evaluation=OutcomeEvaluation(outcome_type="LOSS", narrative="触及止损"),
        judgment_reviews=[
            JudgmentReviewItem(
                statement="支撑位未破",
                verdict=JudgmentVerdict.FALSIFIED,
                original_evidence_ids=["ORIG_01"],
                subsequent_evidence_ids=["SUBS_01"],
                reasoning="观察期内跌破止损位",
            )
        ],
        process_evaluation=ProcessEvaluation(
            process_quality=ProcessQuality.SOUND,
            evidence_ids=["ORIG_01"],
            narrative="止损纪律执行合规",
        ),
        causal_hypotheses=[
            CausalHypothesisItem(
                category=CausalCategory.ANALYTICAL_JUDGMENT,
                hypothesis="乖离偏高",
                evidence_strength=EvidenceStrength.MEDIUM,
                evidence_ids=["SUBS_01"],
            )
        ],
        reusable_lessons=[
            ReusableLessonItem(
                lesson="高乖离追买前核验成交承接",
                applicability_conditions=["短期偏离均线较高"],
                invalidation_conditions=["缩量回踩支撑确认"],
                confidence=EvidenceStrength.HIGH,
                evidence_ids=["ORIG_01", "SUBS_01"],
            )
        ],
        evidence_limitations=[],
    )
    distill_calls: list[Any] = []

    def _fake_reflect(**kwargs: Any):
        return fake_analysis, "【模型深度复盘】STK001 触及止损。", "mock-model"

    def _fake_distill(session: Any, req: Any, model: Any = None):
        distill_calls.append(req)
        return PlaybookDistillResponse(
            triggered=True,
            activated_rules=[
                PlaybookRuleResponse(
                    id=uuid.uuid4(),
                    rule_id="PB-001",
                    version=1,
                    rule_text="核验短期乖离与承接",
                    applicable_scope="ALL",
                    operation=PlaybookOperation.ADD,
                    status=PlaybookStatus.ACTIVE,
                    created_at=req.as_of,
                    updated_at=req.as_of,
                )
            ],
        )

    monkeypatch.setattr(arms, "generate_structured_reflection", _fake_reflect)
    monkeypatch.setattr(arms, "distill_playbook", _fake_distill)

    store = EvalMemoryStore(tmp_path / "memory_deep.sqlite")
    try:
        d1, d2 = date(2026, 7, 1), date(2026, 7, 8)
        dt1 = datetime(2022, 7, 1, 18, 0, tzinfo=UTC)
        dt2 = datetime(2022, 7, 8, 18, 0, tzinfo=UTC)
        store.record_decision(
            alias="STK001",
            rating="BUY",
            signal_date=d1,
            shifted_signal_dt=dt1,
            entry_price=100.0,
            stop_loss=92.0,
            target_profit=115.0,
            recommended_position_pct=20.0,
            executive_summary="试跑买入",
            review_conditions=["跌破 92 止损"],
            atr_14_pct=3.0,
            analyst_summaries={"technical": "多头排列"},
        )
        bars = {
            "600519": {
                date(2026, 7, 2): {"open": 100.0, "high": 101.0, "low": 91.0, "close": 92.0},
                date(2026, 7, 8): {"open": 92.0, "high": 93.0, "low": 90.0, "close": 91.0},
            }
        }
        bench_bars = {
            d1: {"close": 4000.0},
            date(2026, 7, 8): {"close": 3960.0},
        }
        st = arms.ArmStats()
        settled, new_rules = store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code={"STK001": "600519"},
            bars=bars,
            benchmark_bars=bench_bars,
            enable_deep_reflection=True,
            stats=st,
        )
        assert settled == 1
        assert new_rules == 1
        assert len(distill_calls) == 1
        assert st.llm_calls == 2
    finally:
        store.close()


def test_compute_decision_quality_metrics() -> None:
    from eval.run_backtest import _compute_decision_quality_metrics

    days = [date(2026, 4, i) for i in (1, 2, 3, 7, 8, 9, 10, 13, 14, 15, 16, 17)]
    bars = {
        "600001": {
            days[1]: {"open": 10.0, "high": 10.5, "low": 9.9, "close": 10.2},
            days[5]: {"open": 10.8, "high": 11.2, "low": 10.7, "close": 11.0},
        },
        "600002": {
            days[1]: {"open": 20.0, "high": 20.2, "low": 19.0, "close": 19.2},
            days[5]: {"open": 18.8, "high": 19.0, "low": 18.0, "close": 18.5},
        },
    }
    bench_map = {d: 4000.0 for d in days}
    bench_map[days[5]] = 4080.0
    sim = PortfolioSimulator(initial_cash=Decimal(100000), max_holdings=5, trading_days=days, bars=bars)
    sim.equity_curve = [{"trade_date": d.isoformat(), "nav": 1.0 + i * 0.005} for i, d in enumerate(days)]
    weekly_logs = [
        {
            "signal_date": days[0].isoformat(),
            "arm_actions": {
                "full_memory_on": [
                    {"code": "600001", "rating": "BUY->PM:BUY(20%)", "status": "PASSED"},
                    {"code": "600002", "rating": "WATCH->PM:SKIP(0%)", "status": "PASSED"},
                ]
            },
        }
    ]
    dq = _compute_decision_quality_metrics(
        "full_memory_on",
        weekly_logs,
        sim,
        bars,
        bench_map,
        days,
        {"total_return_pct": 5.5, "max_drawdown_pct": -2.0},
    )
    assert dq["bullish_signals"] == 1
    assert dq["bullish_hit_rate_5d_pct"] == 100.0
    assert dq["bullish_beat_bench_5d_pct"] == 100.0
    assert dq["avoid_signals"] == 1
    assert dq["avoid_down_precision_5d_pct"] == 100.0
    assert dq["avoid_underperform_bench_5d_pct"] == 100.0
    assert dq["calmar_ratio"] == 2.75


def test_run_full_finarbiter_arm_persists_debate_memory_and_tokens(tmp_path: Path, monkeypatch) -> None:
    import json
    import uuid
    from typing import Any

    from eval import arms
    from fin_arbiter.core.execution import get_current_execution_context
    from fin_arbiter.core.schema import StockHoldingContext
    from fin_arbiter.records.schema import AccountMode, AccountPositionsSnapshot
    from fin_arbiter.research.analysts.schema import (
        AnalystReportsBundle,
        TechnicalFact,
        TechnicalInterpretation,
    )
    from fin_arbiter.research.debate.schema import DebateMemo, DebateRound, FullDebateRecord
    from fin_arbiter.research.judgement.schema import FinalArbitrationDecision, RatingAction

    bundle = AnalystReportsBundle(
        stock_code="STK001",
        technical_fact=TechnicalFact(
            stock_code="STK001",
            trade_date="2022-07-08",
            current_price=100.0,
            pct_change_1d=1.2,
            ma5=99.0,
            ma20=98.0,
            ma_trend="短线偏强",
            rsi_14=55.0,
            macd_signal="多头走强",
            summary="技术摘要",
        ),
        technical_report=TechnicalInterpretation(
            stock_code="STK001",
            trade_date="2022-07-08",
            trend_state="偏强",
            volume_price_analysis="平稳",
            bullish_signals=["站上均线"],
            bearish_signals=[],
            summary="技术研报",
        ),
    )
    fake_debate = FullDebateRecord(
        stock_code="STK001",
        rounds=[DebateRound(round_num=1, bull_statement="趋势向上", bear_statement="关注估值")],
        memo=DebateMemo(
            stock_code="STK001",
            bullish_arguments=["趋势向上"],
            bearish_arguments=["关注估值"],
            consensus_strengths=["站上均线"],
            consensus_risk_factors=[],
            dominant_side="BULL_DOMINANT",
            debate_verdict="偏多",
        ),
    )
    fake_decision = FinalArbitrationDecision(
        stock_code="STK001",
        current_price=100.0,
        rating=RatingAction.WATCH,
        confidence_score=60,
        recommended_position_pct=0.0,
        executive_summary="观望测试",
    )

    class _FakeArena:
        def conduct_debate(self, **kwargs: Any) -> FullDebateRecord:
            ctx = get_current_execution_context()
            if ctx is not None:
                ctx.record_token_usage(input_tokens=1200, output_tokens=300, cached_tokens=200)
            return fake_debate

    class _FakeJudge:
        def judge(self, **kwargs: Any) -> FinalArbitrationDecision:
            ctx = get_current_execution_context()
            if ctx is not None:
                ctx.record_token_usage(input_tokens=800, output_tokens=200, cached_tokens=100)
            return fake_decision

    monkeypatch.setattr(arms, "DebateArena", _FakeArena)
    monkeypatch.setattr(arms, "JudgementJudge", _FakeJudge)

    store = EvalMemoryStore(tmp_path / "memory.sqlite")
    try:
        d1, d2 = date(2026, 7, 1), date(2026, 7, 8)
        dt1 = datetime(2022, 7, 1, 18, 0, tzinfo=UTC)
        dt2 = datetime(2022, 7, 8, 18, 0, tzinfo=UTC)
        store.record_decision(
            alias="STK001",
            rating="BUY",
            signal_date=d1,
            shifted_signal_dt=dt1,
            entry_price=100.0,
            stop_loss=92.0,
            target_profit=115.0,
            recommended_position_pct=20.0,
            executive_summary="历史买入记录",
        )
        store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code={"STK001": "600519"},
            bars={"600519": {date(2026, 7, 8): {"open": 100.0, "high": 102.0, "low": 98.0, "close": 101.0}}},
            enable_deep_reflection=False,
        )

        snap = AccountPositionsSnapshot(
            account_id=uuid.uuid4(),
            account_name="test",
            mode=AccountMode.BACKTEST,
            account_version=1,
            cash=Decimal(1000000),
            positions=[],
            total_market_value=Decimal(0),
            total_equity=Decimal(1000000),
            valuation_complete=True,
            as_of=dt2,
        )
        cache_dir = tmp_path / "cache"
        st1 = arms.ArmStats()
        arms.run_full_finarbiter_arm(
            arm_name="full_memory_on",
            as_of_date="2026-07-08",
            real_code="600519",
            alias="STK001",
            bundle=bundle,
            holding_ctx_masked=StockHoldingContext(stock_code="STK001", is_holding=False),
            holding_ctx_real=StockHoldingContext(stock_code="600519", is_holding=False),
            snapshot=snap,
            cache_dir=cache_dir,
            stats=st1,
            memory_store=store,
            shifted_as_of_dt=dt2,
        )

        saved_matches = list((cache_dir / "decisions_cache").glob("full_memory_on_2026-07-08_600519_0_m*.json"))
        assert len(saved_matches) == 1
        saved_path = saved_matches[0]
        saved = json.loads(saved_path.read_text(encoding="utf-8"))
        assert saved["memory_hit"] is True
        assert saved["debate_record"]["memo"]["dominant_side"] == "BULL_DOMINANT"
        assert saved["memory_provenance"]["status"] == "HIT"
        assert saved["memory_text"] is not None
        assert saved["token_usage"]["input_tokens"] == 2000
        assert saved["token_usage"]["output_tokens"] == 500
        assert saved["token_usage"]["cached_tokens"] == 300
        d1_stats = st1.to_dict()
        assert d1_stats["input_tokens"] == 2000
        assert d1_stats["output_tokens"] == 500
        assert d1_stats["cached_tokens"] == 300
        assert d1_stats["total_tokens"] == 2500

        # 二次命中记忆哈希缓存时也能正确恢复 Token 统计
        st2 = arms.ArmStats()
        arms.run_full_finarbiter_arm(
            arm_name="full_memory_on",
            as_of_date="2026-07-08",
            real_code="600519",
            alias="STK001",
            bundle=bundle,
            holding_ctx_masked=StockHoldingContext(stock_code="STK001", is_holding=False),
            holding_ctx_real=StockHoldingContext(stock_code="600519", is_holding=False),
            snapshot=snap,
            cache_dir=cache_dir,
            stats=st2,
            memory_store=store,
            shifted_as_of_dt=dt2,
        )
        d2_stats = st2.to_dict()
        assert d2_stats["input_tokens"] == 2000
        assert d2_stats["output_tokens"] == 500
        assert d2_stats["cached_tokens"] == 300
        assert d2_stats["total_tokens"] == 2500
    finally:
        store.close()


def test_dynamic_screener_free_range_tighten_fallback(tmp_path: Path, monkeypatch) -> None:
    import pandas as pd

    from eval import pit_data
    from fin_arbiter.research.screener.schema import ScreenerStrategy, ScreeningCandidate

    fake_cands = [
        ScreeningCandidate(stock_code=f"60000{i}", stock_name=f"测试{i}", current_price=10.0 + i)
        for i in range(1, 8)
    ]

    class _FakeEngine:
        def __init__(self, **kwargs):
            pass

        def get_market_snapshot(self, df):
            return df

        def evaluate_market_breadth(self, df, **kwargs):
            return {"total_count": 100, "decline_ratio": 0.4}

        def filter_with_stats(self, strategy, market_df, preview_limit=20, **kwargs):
            cands, _, _ = self._run_screening(strategy, market_df)
            return {
                "candidates": cands[:preview_limit],
                "factor_quantiles": {"pe_ttm": {"p20": 10.0, "p50": 20.0, "p80": 30.0}},
            }

        def _run_screening(self, strategy, df):
            if strategy.strategy_name == "过严":
                return fake_cands[:1], None, None
            return fake_cands, None, None

    class _FakePlanner:
        def compile_strategy(self, *args, **kwargs):
            return ScreenerStrategy(strategy_name="初始", min_candidates=3, max_candidates=5)

        def adjust_strategy(self, strategy, count, action, **kwargs):
            return ScreenerStrategy(strategy_name="过严", min_candidates=3, max_candidates=5)

    monkeypatch.setattr(pit_data, "_load_filtered_pit_snapshot", lambda d: pd.DataFrame([{"stock_code": "600001"}]))
    monkeypatch.setattr(pit_data, "QuantScreenerEngine", _FakeEngine)
    monkeypatch.setattr(pit_data, "ScreenerPlannerAgent", _FakePlanner)

    fresh, _, meta = pit_data.screen_weekly_candidates_dynamic(
        "2026-04-01",
        top_n=None,
        cache_dir=tmp_path,
    )
    assert meta["adjusted_action"] == "TIGHTEN"
    assert meta["selected_range"] == [3, 5]
    assert len(fresh) == 5


def test_default_momentum_strategy_has_no_pe_filter():
    from eval import pit_data

    strategy = pit_data._build_default_strategy()
    factor_names = [c.factor_name for c in strategy.criteria]
    assert "pe_ttm" not in factor_names
    assert "market_cap_bn" in factor_names
    assert "amount" in factor_names


def test_build_memory_query_context_and_resolve_regime_label() -> None:
    from fin_arbiter.research.analysts.schema import (
        AnalystReportsBundle,
        FundamentalFact,
        FundamentalInterpretation,
        NewsInterpretation,
        SentimentInterpretation,
        TechnicalInterpretation,
    )
    from fin_arbiter.research.workflow import build_memory_query_context, resolve_regime_label

    masked_bundle = AnalystReportsBundle(
        stock_code="STK001",
        fundamental_fact=FundamentalFact(
            stock_code="STK001",
            report_period="2022Q1",
            industry="脱敏行业",
            summary="基本面事实摘要",
        ),
        technical_report=TechnicalInterpretation(
            stock_code="STK001",
            trade_date="2022-07-08",
            trend_state="震荡上行",
            volume_price_analysis="放量",
            bullish_signals=[],
            bearish_signals=[],
            summary="突破箱体上沿",
        ),
        fundamental_report=FundamentalInterpretation(
            stock_code="STK001",
            report_period="2022Q1",
            valuation_assessment="合理",
            profitability_analysis="稳定",
            growth_and_cash_flow="健康",
            solvency_and_debt="稳健",
            fundamental_strengths=[],
            fundamental_risks=[],
            summary="盈利增速稳定",
        ),
        sentiment_report=SentimentInterpretation(
            stock_code="STK001",
            trade_date="2022-07-08",
            main_force_intent="主力温和吸筹",
            retail_divergence="无明显背离",
            market_heat_cycle="中性偏暖",
            bullish_signals=[],
            bearish_signals=[],
            summary="资金净流入",
        ),
        news_report=NewsInterpretation(
            stock_code="STK001",
            as_of_date="2022-07-08",
            macro_policy_impact="行业政策平稳",
            company_announcement_impact="无重大公告",
            catalysts_and_risks="平稳",
            bullish_signals=[],
            bearish_signals=[],
            summary="暂无重大利空",
        ),
    )
    industry, query_text = build_memory_query_context(masked_bundle)
    assert industry is None
    assert query_text is not None
    assert "震荡上行" in query_text
    assert "突破箱体上沿" in query_text
    assert "盈利增速稳定" in query_text
    assert "主力温和吸筹" in query_text
    assert "暂无重大利空" in query_text
    assert len(query_text) <= 400

    # 技术面摘要超长时，四维均衡预算仍应保留基本面、资金与消息关键信息
    long_tech_bundle = masked_bundle.model_copy(
        update={
            "technical_report": masked_bundle.technical_report.model_copy(
                update={"summary": "均线多头排列" * 120}
            )
        }
    )
    _, long_q = build_memory_query_context(long_tech_bundle)
    assert long_q is not None
    assert "盈利增速稳定" in long_q
    assert "主力温和吸筹" in long_q
    assert "暂无重大利空" in long_q
    assert len(long_q) <= 400

    unknown_bundle = AnalystReportsBundle(
        stock_code="600519",
        fundamental_fact=FundamentalFact(
            stock_code="600519",
            report_period="2026Q1",
            industry="UNKNOWN",
            summary="未知行业事实",
        ),
    )
    assert build_memory_query_context(unknown_bundle) == (None, None)

    real_bundle = AnalystReportsBundle(
        stock_code="600519",
        fundamental_fact=FundamentalFact(
            stock_code="600519",
            report_period="2026Q1",
            industry="白酒",
            summary="白酒行业事实",
        ),
    )
    assert build_memory_query_context(real_bundle)[0] == "白酒"

    assert resolve_regime_label({"regime_composite": {"regime_label": "bullish"}}) == "BULLISH"
    assert resolve_regime_label({"adv_5d_ratio": 0.75, "adv_20d_ratio": 0.80, "index_trends": {"sh000985": {"above_ma20": True, "above_ma60": True}}}) == "BULLISH"
    assert resolve_regime_label(None) is None


def test_eval_memory_settle_outcome_classification(tmp_path: Path) -> None:
    from sqlalchemy import select

    from fin_arbiter.memory.models import AgentMemory
    from fin_arbiter.records.models import DecisionArchive

    store = EvalMemoryStore(tmp_path / "memory_outcomes.sqlite")
    try:
        d1 = date(2026, 7, 1)
        d2 = date(2026, 7, 8)
        dt1 = datetime(2022, 7, 1, 18, 0, tzinfo=UTC)
        dt2 = datetime(2022, 7, 8, 18, 0, tzinfo=UTC)

        hold_id = store.record_decision(
            alias="STK001",
            rating="HOLD",
            signal_date=d1,
            shifted_signal_dt=dt1,
            entry_price=100.0,
            stop_loss=92.0,
            target_profit=115.0,
            recommended_position_pct=20.0,
            executive_summary="继续持有",
            atr_14_pct=3.0,
            market_regime_label="BULLISH",
            memory_provenance={"playbook_rule_ids": ["PB-TEST"]},
        )
        watch_small_id = store.record_decision(
            alias="STK002",
            rating="WATCH",
            signal_date=d1,
            shifted_signal_dt=dt1,
            entry_price=100.0,
            stop_loss=None,
            target_profit=None,
            recommended_position_pct=0.0,
            executive_summary="观望微涨",
            atr_14_pct=3.0,
        )
        watch_miss_id = store.record_decision(
            alias="STK003",
            rating="WATCH",
            signal_date=d1,
            shifted_signal_dt=dt1,
            entry_price=100.0,
            stop_loss=None,
            target_profit=None,
            recommended_position_pct=0.0,
            executive_summary="观望踏空",
            atr_14_pct=3.0,
        )

        bars = {
            "600001": {d2: {"open": 100.0, "high": 106.0, "low": 99.0, "close": 105.0}},
            "600002": {d2: {"open": 100.0, "high": 103.0, "low": 99.0, "close": 102.0}},
            "600003": {d2: {"open": 100.0, "high": 113.0, "low": 100.0, "close": 112.0}},
        }
        bench_bars = {d1: {"close": 4000.0}, d2: {"close": 4040.0}}

        settled, _ = store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code={"STK001": "600001", "STK002": "600002", "STK003": "600003"},
            bars=bars,
            benchmark_bars=bench_bars,
            enable_deep_reflection=False,
        )
        assert settled == 3

        with store._factory() as session:
            m_hold = session.execute(select(AgentMemory).where(AgentMemory.id == hold_id)).scalar_one()
            m_watch_small = session.execute(select(AgentMemory).where(AgentMemory.id == watch_small_id)).scalar_one()
            m_watch_miss = session.execute(select(AgentMemory).where(AgentMemory.id == watch_miss_id)).scalar_one()
            d_hold = session.execute(select(DecisionArchive).where(DecisionArchive.id == m_hold.decision_id)).scalar_one()

            assert m_hold.industry == "UNKNOWN"
            assert d_hold.report_payload["market_regime_label"] == "BULLISH"
            assert d_hold.report_payload["memory_provenance"] == {"playbook_rule_ids": ["PB-TEST"]}
            assert m_hold.advice_result["outcome"] == "PROFIT"
            assert m_watch_small.advice_result["outcome"] == "WATCH_OBSERVED"
            assert m_watch_miss.advice_result["outcome"] == "MISSED_OPPORTUNITY"
    finally:
        store.close()


def test_eval_memory_playbook_feedback_and_auto_retire(tmp_path: Path) -> None:
    import uuid

    from sqlalchemy import select

    from fin_arbiter.memory.models import AgentPlaybookRule

    store = EvalMemoryStore(tmp_path / "memory_feedback.sqlite")
    try:
        d1 = date(2026, 7, 1)
        d2 = date(2026, 7, 8)
        dt1 = datetime(2022, 7, 1, 18, 0, tzinfo=UTC)
        dt2 = datetime(2022, 7, 8, 18, 0, tzinfo=UTC)

        with store._factory() as session:
            session.add(
                AgentPlaybookRule(
                    id=uuid.uuid4(),
                    rule_id="PB-901",
                    version=1,
                    rule_text="测试自动熔断规则",
                    applicable_scope="ALL",
                    applicable_regime="ALL",
                    operation="ADD",
                    status="ACTIVE",
                    approved_by="AUTO",
                    effective_at=dt1,
                    created_at=dt1,
                    updated_at=dt1,
                )
            )
            session.commit()

        prov = {"playbook_rule_ids": ["PB-901"]}
        # 1 次盈利
        store.record_decision(
            alias="STK001",
            rating="BUY",
            signal_date=d1,
            shifted_signal_dt=dt1,
            entry_price=100.0,
            stop_loss=90.0,
            target_profit=120.0,
            recommended_position_pct=20.0,
            executive_summary="遵循 PB-901 做出正反馈裁决",
            memory_provenance=prov,
        )
        bars = {"600001": {d2: {"open": 100.0, "high": 106.0, "low": 99.0, "close": 105.0}}}
        store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code={"STK001": "600001"},
            bars=bars,
            enable_deep_reflection=False,
        )
        with store._factory() as session:
            rule = session.execute(select(AgentPlaybookRule).where(AgentPlaybookRule.rule_id == "PB-901")).scalar_one()
            assert rule.helpful_count == 1
            assert rule.contradicted_count == 0
            assert rule.status == "ACTIVE"

        # 同批次 5 笔负反馈统一完成计数（1 盈 5 亏）后在批末触发 AUTO 规则自动熔断为 RETIRED
        alias_to_code: dict[str, str] = {}
        loss_bars: dict[str, dict[date, dict[str, float]]] = {}
        for i in range(2, 7):
            alias = f"STK{i:03d}"
            code = f"60000{i}"
            alias_to_code[alias] = code
            store.record_decision(
                alias=alias,
                rating="BUY",
                signal_date=d1,
                shifted_signal_dt=dt1,
                entry_price=100.0,
                stop_loss=90.0,
                target_profit=120.0,
                recommended_position_pct=20.0,
                executive_summary="依据 PB-901 做出买入裁决（负反馈样本）",
                memory_provenance=prov,
            )
            loss_bars[code] = {d2: {"open": 100.0, "high": 100.0, "low": 92.0, "close": 93.0}}

        store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code=alias_to_code,
            bars=loss_bars,
            enable_deep_reflection=False,
        )
        with store._factory() as session:
            rule = session.execute(select(AgentPlaybookRule).where(AgentPlaybookRule.rule_id == "PB-901")).scalar_one()
            assert rule.helpful_count == 1
            assert rule.contradicted_count == 5
            assert rule.status == "RETIRED"
            assert rule.retired_at is not None

        # 熔断后的后续批次不再累加反馈
        d3 = date(2026, 7, 15)
        dt3 = datetime(2022, 7, 15, 18, 0, tzinfo=UTC)
        store.record_decision(
            alias="STK099",
            rating="BUY",
            signal_date=d2,
            shifted_signal_dt=dt2,
            entry_price=100.0,
            stop_loss=90.0,
            target_profit=120.0,
            recommended_position_pct=20.0,
            executive_summary="熔断后继续引用 PB-901 的负反馈样本",
            memory_provenance=prov,
        )
        store.settle_due_before(
            current_date=d3,
            shifted_now_dt=dt3,
            alias_to_code={"STK099": "600099"},
            bars={"600099": {d3: {"open": 100.0, "high": 100.0, "low": 92.0, "close": 93.0}}},
            enable_deep_reflection=False,
        )
        with store._factory() as session:
            rule = session.execute(select(AgentPlaybookRule).where(AgentPlaybookRule.rule_id == "PB-901")).scalar_one()
            assert rule.contradicted_count == 5
    finally:
        store.close()


def test_run_full_finarbiter_arm_provenance_out_and_query_context(tmp_path: Path, monkeypatch) -> None:
    import uuid
    from typing import Any

    from eval import arms
    from fin_arbiter.core.schema import StockHoldingContext
    from fin_arbiter.memory.schema import JudgeMemoryEvidence, MemoryProvenanceRecord
    from fin_arbiter.records.schema import AccountMode, AccountPositionsSnapshot
    from fin_arbiter.research.analysts.schema import (
        AnalystReportsBundle,
        FundamentalFact,
        TechnicalFact,
        TechnicalInterpretation,
    )
    from fin_arbiter.research.debate.schema import DebateMemo, DebateRound, FullDebateRecord
    from fin_arbiter.research.judgement.schema import FinalArbitrationDecision, RatingAction

    captured_calls: list[dict[str, Any]] = []

    def _fake_fetch(stock_code: str, **kwargs: Any) -> JudgeMemoryEvidence:
        captured_calls.append({"stock_code": stock_code, **kwargs})
        return JudgeMemoryEvidence(
            playbook_text="规则1",
            rag_text="案例1",
            provenance=MemoryProvenanceRecord(
                use_memory=True,
                playbook_rule_ids=["PB-001"],
                hit_memory_ids=["MEM-001"],
                status="HIT",
            ),
        )

    fake_debate = FullDebateRecord(
        stock_code="STK001",
        rounds=[DebateRound(round_num=1, bull_statement="a", bear_statement="b")],
        memo=DebateMemo(
            stock_code="STK001",
            bullish_arguments=["a"],
            bearish_arguments=["b"],
            consensus_strengths=[],
            consensus_risk_factors=[],
            dominant_side="BULL_DOMINANT",
            debate_verdict="偏多",
        ),
    )
    fake_decision = FinalArbitrationDecision(
        stock_code="STK001",
        current_price=100.0,
        rating=RatingAction.WATCH,
        confidence_score=60,
        recommended_position_pct=0.0,
        executive_summary="观望",
    )

    class _FakeArena:
        def conduct_debate(self, **kwargs: Any) -> FullDebateRecord:
            return fake_debate

    class _FakeJudge:
        def judge(self, **kwargs: Any) -> FinalArbitrationDecision:
            return fake_decision

    monkeypatch.setattr(arms, "fetch_memory_evidence_for_judge", _fake_fetch)
    monkeypatch.setattr(arms, "DebateArena", _FakeArena)
    monkeypatch.setattr(arms, "JudgementJudge", _FakeJudge)

    bundle = AnalystReportsBundle(
        stock_code="STK001",
        fundamental_fact=FundamentalFact(
            stock_code="STK001",
            report_period="2022Q1",
            industry="脱敏行业",
            summary="基本面事实摘要",
        ),
        technical_fact=TechnicalFact(
            stock_code="STK001",
            trade_date="2022-07-08",
            current_price=100.0,
            pct_change_1d=1.2,
            ma5=99.0,
            ma20=98.0,
            ma_trend="短线偏强",
            rsi_14=55.0,
            macd_signal="多头走强",
            summary="技术摘要",
        ),
        technical_report=TechnicalInterpretation(
            stock_code="STK001",
            trade_date="2022-07-08",
            trend_state="放量突破",
            volume_price_analysis="量价齐升",
            bullish_signals=["站上均线"],
            bearish_signals=[],
            summary="站稳二十日线",
        ),
    )
    snap = AccountPositionsSnapshot(
        account_id=uuid.uuid4(),
        account_name="test",
        mode=AccountMode.BACKTEST,
        account_version=1,
        cash=Decimal(1000000),
        positions=[],
        total_market_value=Decimal(0),
        total_equity=Decimal(1000000),
        valuation_complete=True,
        as_of=datetime(2022, 7, 8, 18, 0, tzinfo=UTC),
    )
    store = EvalMemoryStore(tmp_path / "memory_prov.sqlite")
    try:
        cache_dir = tmp_path / "cache"
        prov_fresh: dict[str, Any] = {}
        arms.run_full_finarbiter_arm(
            arm_name="full_memory_on",
            as_of_date="2026-07-08",
            real_code="600519",
            alias="STK001",
            bundle=bundle,
            holding_ctx_masked=StockHoldingContext(stock_code="STK001", is_holding=False),
            holding_ctx_real=StockHoldingContext(stock_code="600519", is_holding=False),
            snapshot=snap,
            cache_dir=cache_dir,
            stats=arms.ArmStats(),
            memory_store=store,
            shifted_as_of_dt=datetime(2022, 7, 8, 18, 0, tzinfo=UTC),
            market_regime={"regime_composite": {"regime_label": "bullish"}},
            provenance_out=prov_fresh,
        )
        assert len(captured_calls) == 1
        assert captured_calls[0]["industry"] is None
        assert "放量突破" in captured_calls[0]["query_text"]
        assert "站稳二十日线" in captured_calls[0]["query_text"]
        assert captured_calls[0]["current_regime"] == "BULLISH"
        assert prov_fresh["playbook_rule_ids"] == ["PB-001"]
        assert prov_fresh["hit_memory_ids"] == ["MEM-001"]

        # 命中缓存时也应回填 provenance_out
        prov_cached: dict[str, Any] = {"stale": True}
        arms.run_full_finarbiter_arm(
            arm_name="full_memory_on",
            as_of_date="2026-07-08",
            real_code="600519",
            alias="STK001",
            bundle=bundle,
            holding_ctx_masked=StockHoldingContext(stock_code="STK001", is_holding=False),
            holding_ctx_real=StockHoldingContext(stock_code="600519", is_holding=False),
            snapshot=snap,
            cache_dir=cache_dir,
            stats=arms.ArmStats(),
            memory_store=store,
            shifted_as_of_dt=datetime(2022, 7, 8, 18, 0, tzinfo=UTC),
            market_regime={"regime_composite": {"regime_label": "bullish"}},
            provenance_out=prov_cached,
        )
        assert "stale" not in prov_cached
        assert prov_cached["playbook_rule_ids"] == ["PB-001"]
        assert prov_cached["hit_memory_ids"] == ["MEM-001"]
    finally:
        store.close()


def test_run_full_finarbiter_arm_reuses_off_only_when_no_memory_hit(tmp_path: Path, monkeypatch) -> None:
    import json
    import uuid
    from datetime import UTC, datetime
    from decimal import Decimal

    from eval import arms
    from eval.arms import EvalMemoryStore
    from fin_arbiter.core.schema import StockHoldingContext
    from fin_arbiter.memory.schema import JudgeMemoryEvidence, MemoryProvenanceRecord
    from fin_arbiter.records.schema import AccountMode, AccountPositionsSnapshot
    from fin_arbiter.research.analysts.schema import AnalystReportsBundle, TechnicalFact
    from fin_arbiter.research.debate.schema import DebateMemo, FullDebateRecord
    from fin_arbiter.research.judgement.schema import FinalArbitrationDecision, RatingAction

    dec = FinalArbitrationDecision(
        stock_code="STK001",
        current_price=100.0,
        rating=RatingAction.WATCH,
        holding_horizon="MEDIUM_TERM",
        confidence_score=65,
        executive_summary="观望",
    )
    debate = FullDebateRecord(
        stock_code="STK001",
        rounds=[],
        memo=DebateMemo(
            stock_code="STK001",
            dominant_side="BALANCED",
            debate_verdict="平衡",
            bullish_arguments=[],
            bearish_arguments=[],
            key_disagreements=[],
            consensus_risk_factors=[],
        ),
    )
    bundle = AnalystReportsBundle(
        stock_code="STK001",
        technical_fact=TechnicalFact(
            stock_code="STK001",
            trade_date="2026-04-16",
            current_price=100.0,
            pct_change_1d=1.2,
            ma5=99.0,
            ma20=96.0,
            ma_trend="多头排列",
            rsi_14=55.0,
            macd_signal="金叉",
            atr_14_pct=3.0,
            summary="趋势偏多",
        ),
    )
    snap = AccountPositionsSnapshot(
        account_id=uuid.uuid4(),
        account_name="test",
        mode=AccountMode.BACKTEST,
        account_version=1,
        cash=Decimal(1000000),
        positions=[],
        total_market_value=Decimal(0),
        total_equity=Decimal(1000000),
        valuation_complete=True,
        as_of=datetime(2022, 4, 16, 18, 0, tzinfo=UTC),
    )

    cache_dir = tmp_path / "cache"
    off_file = cache_dir / "decisions_cache" / "full_memory_off_2026-04-16_600519_0.json"
    off_file.parent.mkdir(parents=True, exist_ok=True)
    off_file.write_text(
        json.dumps({"decision": dec.model_dump(mode="json"), "debate_record": debate.model_dump(mode="json")}),
        encoding="utf-8",
    )

    llm_calls = {"count": 0}

    def _fake_debate(self, **kwargs):
        llm_calls["count"] += 1
        return debate

    def _fake_judge(self, **kwargs):
        llm_calls["count"] += 1
        return dec

    monkeypatch.setattr(arms.DebateArena, "conduct_debate", _fake_debate)
    monkeypatch.setattr(arms.JudgementJudge, "judge", _fake_judge)

    store = EvalMemoryStore(tmp_path / "memory_reuse.sqlite")
    try:
        # 1) 无记忆命中时直接复用 off，零 LLM 调用
        monkeypatch.setattr(
            arms,
            "fetch_memory_evidence_for_judge",
            lambda *a, **k: JudgeMemoryEvidence(
                playbook_text=None,
                rag_text=None,
                provenance=MemoryProvenanceRecord(use_memory=True, status="EMPTY"),
            ),
        )
        st_no_hit = arms.ArmStats()
        arms.run_full_finarbiter_arm(
            arm_name="full_memory_on",
            as_of_date="2026-04-16",
            real_code="600519",
            alias="STK001",
            bundle=bundle,
            holding_ctx_masked=StockHoldingContext(stock_code="STK001", is_holding=False),
            holding_ctx_real=StockHoldingContext(stock_code="600519", is_holding=False),
            snapshot=snap,
            cache_dir=cache_dir,
            stats=st_no_hit,
            memory_store=store,
            shifted_as_of_dt=datetime(2022, 4, 16, 18, 0, tzinfo=UTC),
            reuse_arm_name="full_memory_off",
        )
        assert llm_calls["count"] == 0
        assert st_no_hit.llm_calls == 0

        # 2) 有记忆命中时复用 off 辩论底稿以控制多轮随机方差，由 Judge 结合 Playbook/RAG 独立裁决
        monkeypatch.setattr(
            arms,
            "fetch_memory_evidence_for_judge",
            lambda *a, **k: JudgeMemoryEvidence(
                playbook_text="PB-001 规则",
                rag_text=None,
                provenance=MemoryProvenanceRecord(use_memory=True, status="HIT", playbook_rule_ids=["PB-001"]),
            ),
        )
        st_hit = arms.ArmStats()
        arms.run_full_finarbiter_arm(
            arm_name="full_memory_on",
            as_of_date="2026-04-16",
            real_code="600519",
            alias="STK001",
            bundle=bundle,
            holding_ctx_masked=StockHoldingContext(stock_code="STK001", is_holding=False),
            holding_ctx_real=StockHoldingContext(stock_code="600519", is_holding=False),
            snapshot=snap,
            cache_dir=cache_dir,
            stats=st_hit,
            memory_store=store,
            shifted_as_of_dt=datetime(2022, 4, 16, 18, 0, tzinfo=UTC),
            reuse_arm_name="full_memory_off",
        )
        assert llm_calls["count"] == 1
        assert st_hit.memory_hits == 1
    finally:
        store.close()


def test_simulator_reduce_under_one_lot_and_per_tranche_t1_and_sl_cancels_gtc() -> None:
    d1, d2, d3 = date(2026, 7, 1), date(2026, 7, 2), date(2026, 7, 3)
    bars = {
        "600001": {
            d1: {"open": 100.0, "high": 102.0, "low": 99.0, "close": 100.0, "limit_up": 110.0, "limit_down": 90.0},
            d2: {"open": 100.0, "high": 101.0, "low": 95.0, "close": 96.0, "limit_up": 110.0, "limit_down": 90.0},
            d3: {"open": 96.0, "high": 97.0, "low": 88.0, "close": 89.0, "limit_up": 105.6, "limit_down": 86.4},
        }
    }
    sim = PortfolioSimulator(
        initial_cash=Decimal(100000),
        max_holdings=5,
        trading_days=[d1, d2, d3],
        bars=bars,
    )
    # 1) 建仓 200 股（约 20% 仓位），同时挂一笔限价补仓单
    sim.execute_rebalance_orders(
        d1,
        [
            {"side": "BUY", "stock_code": "600001", "target_position_pct": 25.0, "stop_loss_price": 90.0},
            {
                "side": "BUY",
                "stock_code": "600001",
                "target_position_pct": 12.0,
                "entry_price_high": 96.0,
                "stop_loss_price": 90.0,
            },
        ],
        gtc=True,
    )
    assert sim.holdings["600001"].shares == 200

    # 2) REDUCE 目标 18%（差额不足 100 股）时跳过减仓，不得误清仓
    sim.execute_rebalance_orders(
        d2,
        [{"side": "SELL", "stock_code": "600001", "target_position_pct": 18.0, "liquidate": False, "reason": "PM_REDUCE"}],
        gtc=False,
    )
    assert sim.holdings["600001"].shares == 200

    # 3) d2 补仓至目标 35% 成交 100 股后，老仓 200 股仍应在 d2 可卖（按批次独立计算 T+1）
    sim.execute_rebalance_orders(
        d2,
        [{"side": "BUY", "stock_code": "600001", "target_position_pct": 35.0, "stop_loss_price": 90.0}],
        gtc=False,
    )
    assert sim.holdings["600001"].shares == 300
    assert sim.holdings["600001"].sellable_shares(d2) == 200
    assert sim.holdings["600001"].sellable_shares(d3) == 300

    # 4) d3 挂同标的 GTC 买单后盘中触发止损，应同步撤销该标的残余买单
    sim.active_buy_orders.append({"side": "BUY", "stock_code": "600001", "target_position_pct": 10.0})
    sim.check_intraday_exits(d3)
    assert "600001" not in sim.holdings
    assert not any(o["stock_code"] == "600001" for o in sim.active_buy_orders)


def test_pit_mask_chinese_adjacent_dates_sector_and_holders() -> None:
    from eval.pit_data import mask_facts_payload

    sample = {
        "note": "截至2026-08-19，行业[通信设备]、概念[光模块] 2026Q2营收大增，2025年报显示前十大流通股东: 中央汇金(10%), 易方达(5%)；另有20260818公告。",
    }
    masked = mask_facts_payload(sample, stock_code="300502", alias="STK001", stock_name="新易盛")
    txt = masked["note"]
    assert "2026-08-19" not in txt and "2022-08-19" in txt
    assert "2026Q2" not in txt and "2022Q2" in txt
    assert "2025年" not in txt and "2021年" in txt
    assert "20260818" not in txt and "20220818" in txt
    assert "通信设备" not in txt and "光模块" not in txt
    assert "脱敏板块" in txt
    assert "中央汇金" not in txt and "易方达" not in txt


def test_eval_memory_pm_skip_settles_unexecuted_without_playbook_penalty(tmp_path: Path) -> None:
    import uuid

    from sqlalchemy import select

    from fin_arbiter.memory.models import AgentMemory, AgentPlaybookRule

    store = EvalMemoryStore(tmp_path / "memory_skip.sqlite")
    try:
        d1, d2 = date(2026, 7, 1), date(2026, 7, 8)
        dt1 = datetime(2022, 7, 1, 18, 0, tzinfo=UTC)
        dt2 = datetime(2022, 7, 8, 18, 0, tzinfo=UTC)
        with store._factory() as session:
            session.add(
                AgentPlaybookRule(
                    id=uuid.uuid4(),
                    rule_id="PB-001",
                    version=1,
                    rule_text="测试准则",
                    applicable_scope="ALL",
                    applicable_regime="ALL",
                    operation="ADD",
                    status="ACTIVE",
                    approved_by="AUTO",
                    effective_at=dt1,
                    created_at=dt1,
                    updated_at=dt1,
                )
            )
            session.commit()

        store.record_decision(
            alias="STK001",
            rating="BUY",
            signal_date=d1,
            shifted_signal_dt=dt1,
            entry_price=100.0,
            stop_loss=90.0,
            target_profit=120.0,
            recommended_position_pct=20.0,
            executive_summary="依据 PB-001 给出买入建议",
            memory_provenance={"playbook_rule_ids": ["PB-001"]},
            executed_action="SKIP",
        )
        store.settle_due_before(
            current_date=d2,
            shifted_now_dt=dt2,
            alias_to_code={"STK001": "600001"},
            bars={"600001": {d2: {"open": 100.0, "high": 100.0, "low": 88.0, "close": 89.0}}},
            enable_deep_reflection=False,
        )
        with store._factory() as session:
            mem = session.execute(select(AgentMemory)).scalar_one()
            assert (mem.advice_result or {}).get("outcome") == "UNEXECUTED"
            rule = session.execute(select(AgentPlaybookRule).where(AgentPlaybookRule.rule_id == "PB-001")).scalar_one()
            assert rule.contradicted_count == 0
            assert rule.helpful_count == 0
    finally:
        store.close()


def test_export_pit_memory_snapshot_truncates_future_state(tmp_path: Path) -> None:
    import uuid

    from sqlalchemy import select

    from eval.arms import export_pit_memory_snapshot
    from fin_arbiter.memory.models import AgentMemory, AgentPlaybookRule

    src_db = tmp_path / "full.sqlite"
    dst_db = tmp_path / "pit_0630.sqlite"
    store = EvalMemoryStore(src_db)
    try:
        dt_jun10 = datetime(2022, 6, 10, 18, 0, tzinfo=UTC)
        dt_jun20 = datetime(2022, 6, 20, 18, 0, tzinfo=UTC)
        dt_jul05 = datetime(2022, 7, 5, 18, 0, tzinfo=UTC)
        with store._factory() as session:
            session.add_all(
                [
                    AgentPlaybookRule(
                        id=uuid.uuid4(),
                        rule_id="PB-001",
                        version=1,
                        rule_text="六月生效七月被淘汰的规则",
                        applicable_scope="ALL",
                        applicable_regime="ALL",
                        operation="ADD",
                        status="RETIRED",
                        approved_by="AUTO",
                        helpful_count=5,
                        contradicted_count=6,
                        effective_at=dt_jun10,
                        retired_at=dt_jul05,
                        created_at=dt_jun10,
                        updated_at=dt_jul05,
                    ),
                    AgentPlaybookRule(
                        id=uuid.uuid4(),
                        rule_id="PB-002",
                        version=1,
                        rule_text="七月才新建的未来规则",
                        applicable_scope="ALL",
                        applicable_regime="ALL",
                        operation="ADD",
                        status="ACTIVE",
                        approved_by="AUTO",
                        effective_at=dt_jul05,
                        created_at=dt_jul05,
                        updated_at=dt_jul05,
                    ),
                ]
            )
            session.commit()

        store.record_decision(
            alias="STK001",
            rating="BUY",
            signal_date=date(2026, 6, 12),
            shifted_signal_dt=datetime(2022, 6, 12, 18, 0, tzinfo=UTC),
            entry_price=100.0,
            stop_loss=90.0,
            target_profit=120.0,
            recommended_position_pct=20.0,
            executive_summary="依据 PB-001",
            memory_provenance={"playbook_rule_ids": ["PB-001"], "playbook_rule_versions": {"PB-001": 1}},
        )
        store.settle_due_before(
            current_date=date(2026, 6, 20),
            shifted_now_dt=dt_jun20,
            alias_to_code={"STK001": "600001"},
            bars={"600001": {date(2026, 6, 20): {"open": 100.0, "high": 108.0, "low": 99.0, "close": 107.0}}},
            enable_deep_reflection=False,
        )
        # 一条七月才结算的未来记忆
        store.record_decision(
            alias="STK002",
            rating="BUY",
            signal_date=date(2026, 6, 25),
            shifted_signal_dt=datetime(2022, 6, 25, 18, 0, tzinfo=UTC),
            entry_price=100.0,
            stop_loss=90.0,
            target_profit=120.0,
            recommended_position_pct=20.0,
            executive_summary="未来结算",
            memory_provenance={"playbook_rule_ids": ["PB-001"], "playbook_rule_versions": {"PB-001": 1}},
        )
        store.settle_due_before(
            current_date=date(2026, 7, 5),
            shifted_now_dt=dt_jul05,
            alias_to_code={"STK002": "600002"},
            bars={"600002": {date(2026, 7, 5): {"open": 100.0, "high": 100.0, "low": 91.0, "close": 92.0}}},
            enable_deep_reflection=False,
        )
    finally:
        store.close()

    stats = export_pit_memory_snapshot(src_db, dst_db, cutoff_date=date(2026, 6, 30))
    assert stats["settled_memories"] == 1
    assert stats["active_rules"] == 1
    out_store = EvalMemoryStore(dst_db)
    try:
        with out_store._factory() as session:
            mems = session.execute(select(AgentMemory)).scalars().all()
            assert len(mems) == 1 and mems[0].stock_code == "STK001"
            rules = session.execute(select(AgentPlaybookRule)).scalars().all()
            assert len(rules) == 1
            assert rules[0].rule_id == "PB-001"
            assert rules[0].status == "ACTIVE"
            assert rules[0].retired_at is None
            assert rules[0].helpful_count == 1
            assert rules[0].contradicted_count == 0
    finally:
        out_store.close()
