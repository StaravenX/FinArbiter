"""组合管理师（PortfolioManagerAgent）与波动率止损下限单元测试。"""

from unittest.mock import MagicMock

from fin_arbiter.research.judgement.portfolio_manager import (
    PORTFOLIO_MANAGER_SYSTEM_PROMPT,
    PortfolioAllocationOrder,
    PortfolioAllocationPlan,
    PortfolioManagerAgent,
    StockVerdictInput,
    apply_volatility_stop_loss_floor,
    build_two_tranche_buy_orders,
    enforce_portfolio_constraints,
)


def test_apply_volatility_stop_loss_floor() -> None:
    # 过窄止损（-2.8%）按默认 8% 下限展宽
    assert apply_volatility_stop_loss_floor(100.0, 97.2, atr_14_pct=2.0) == 92.0
    # 高波动标的（ATR=4.5%，2.5倍=11.25%）动态展宽
    assert apply_volatility_stop_loss_floor(100.0, 95.0, atr_14_pct=4.5) == 88.75
    # 已有止损更宽时保持原值
    assert apply_volatility_stop_loss_floor(100.0, 86.0, atr_14_pct=2.0) == 86.0
    # 极高 ATR 按 15% 上限封顶
    assert apply_volatility_stop_loss_floor(100.0, 99.0, atr_14_pct=10.0) == 85.0
    # 缺失止损价时使用下限价兜底
    assert apply_volatility_stop_loss_floor(100.0, None, atr_14_pct=2.0) == 92.0


def test_enforce_portfolio_constraints_guardrails() -> None:
    verdicts = [
        StockVerdictInput(stock_code="S1", current_price=10.0, rating="HIGH_RISK_AVOID", confidence_score=80, is_holding=True, current_position_pct=20.0),
        StockVerdictInput(stock_code="S2", current_price=10.0, rating="HIGH_RISK_AVOID", confidence_score=75, is_holding=False),
        StockVerdictInput(stock_code="S3", current_price=10.0, rating="BUY", confidence_score=65),
        StockVerdictInput(stock_code="S4", current_price=10.0, rating="BUY", confidence_score=62),
        StockVerdictInput(stock_code="S5", current_price=10.0, rating="WATCH", confidence_score=60),
        StockVerdictInput(stock_code="S6", current_price=10.0, rating="WATCH", confidence_score=58),
    ]
    raw_plan = PortfolioAllocationPlan(
        market_regime_view="BULLISH",
        target_total_position_pct=98.0,
        allocation_rationale="测试护栏",
        orders=[
            PortfolioAllocationOrder(stock_code="S1", action="HOLD", target_position_pct=20.0, priority=1),
            PortfolioAllocationOrder(stock_code="S2", action="BUY", target_position_pct=25.0, priority=1),
            PortfolioAllocationOrder(stock_code="S3", action="BUY", target_position_pct=45.0, priority=1),
            PortfolioAllocationOrder(stock_code="S4", action="BUY", target_position_pct=30.0, priority=2),
            PortfolioAllocationOrder(stock_code="S5", action="BUY", target_position_pct=30.0, priority=3),
            PortfolioAllocationOrder(stock_code="S6", action="BUY", target_position_pct=25.0, priority=4),
        ],
    )
    enforced = enforce_portfolio_constraints(
        raw_plan,
        verdicts,
        max_holdings=3,
        max_single_position_pct=30.0,
        max_total_position_pct=85.0,
    )
    by_code = {o.stock_code: o for o in enforced.orders}
    assert enforced.target_total_position_pct == 85.0
    assert by_code["S1"].action == "SELL" and by_code["S1"].target_position_pct == 0.0
    assert by_code["S2"].action == "SKIP" and by_code["S2"].target_position_pct == 0.0
    assert by_code["S5"].action == "SKIP" and by_code["S5"].target_position_pct == 0.0
    assert by_code["S6"].action == "SKIP" and by_code["S6"].target_position_pct == 0.0
    active = [o for o in enforced.orders if o.target_position_pct > 0]
    assert len(active) == 2
    assert all(o.target_position_pct <= 30.0 for o in active)
    assert sum(o.target_position_pct for o in active) <= 85.01


def test_enforce_portfolio_constraints_with_fixed_holdings() -> None:
    verdicts = [
        StockVerdictInput(stock_code="N1", current_price=10.0, rating="BUY", confidence_score=75),
        StockVerdictInput(stock_code="N2", current_price=10.0, rating="BUY", confidence_score=70),
        StockVerdictInput(stock_code="N3", current_price=10.0, rating="BUY", confidence_score=65),
    ]
    raw_plan = PortfolioAllocationPlan(
        market_regime_view="BULLISH",
        target_total_position_pct=95.0,
        allocation_rationale="方式 A 部分组合约束测试",
        orders=[
            PortfolioAllocationOrder(stock_code="N1", action="BUY", target_position_pct=25.0, priority=1),
            PortfolioAllocationOrder(stock_code="N2", action="BUY", target_position_pct=25.0, priority=2),
            PortfolioAllocationOrder(stock_code="N3", action="BUY", target_position_pct=20.0, priority=3),
        ],
    )
    enforced = enforce_portfolio_constraints(
        raw_plan,
        verdicts,
        max_holdings=5,
        max_single_position_pct=30.0,
        max_total_position_pct=95.0,
        fixed_holdings_count=3,
        fixed_position_pct=60.0,
    )
    by_code = {o.stock_code: o for o in enforced.orders}
    # 最多持仓 5 只，既有未评估 3 只占槽，新买最多保留 2 只
    assert by_code["N3"].action == "SKIP" and by_code["N3"].target_position_pct == 0.0
    # 剩余仓位预算 = 95% - 60% = 35%，N1(25)+N2(25)=50 按比例缩放至 17.5+17.5=35
    assert by_code["N1"].target_position_pct == 17.5
    assert by_code["N2"].target_position_pct == 17.5
    assert sum(o.target_position_pct for o in enforced.orders) == 35.0


def test_portfolio_manager_allocate_and_neutral_prompt(monkeypatch) -> None:
    for word in ("避免", "防止", "建议", "警惕", "勿"):
        assert word not in PORTFOLIO_MANAGER_SYSTEM_PROMPT
    assert "100% 满仓" in PORTFOLIO_MANAGER_SYSTEM_PROMPT
    assert "0%–40%" in PORTFOLIO_MANAGER_SYSTEM_PROMPT
    assert "40%–75%" in PORTFOLIO_MANAGER_SYSTEM_PROMPT
    assert "75%–95%" in PORTFOLIO_MANAGER_SYSTEM_PROMPT
    assert "未持仓 WATCH 标的保持观望" in PORTFOLIO_MANAGER_SYSTEM_PROMPT

    captured: dict = {}

    def _fake_generate(**kwargs):
        captured.update(kwargs)
        return PortfolioAllocationPlan(
            market_regime_view="BULLISH",
            target_total_position_pct=80.0,
            allocation_rationale="指数多头，适度配仓并补位优质观察标的",
            orders=[
                PortfolioAllocationOrder(stock_code="STK001", action="BUY", target_position_pct=40.0, priority=1),
                PortfolioAllocationOrder(stock_code="STK002", action="BUY", target_position_pct=25.0, priority=2),
                PortfolioAllocationOrder(stock_code="STK003", action="BUY", target_position_pct=20.0, priority=3),
            ],
        )

    monkeypatch.setattr(
        "fin_arbiter.research.judgement.portfolio_manager.generate_structured_output",
        _fake_generate,
    )

    pm = PortfolioManagerAgent(model=MagicMock())
    plan = pm.allocate(
        market_regime={"total_count": 5000, "decline_ratio": 0.2},
        account_summary={"total_equity": 1000000.0, "cash_pct": 100.0},
        verdicts=[
            StockVerdictInput(stock_code="STK001", current_price=50.0, rating="BUY", confidence_score=65),
            StockVerdictInput(stock_code="STK002", current_price=30.0, rating="WATCH", confidence_score=62),
            StockVerdictInput(stock_code="STK003", current_price=20.0, rating="HIGH_RISK_AVOID", confidence_score=78),
        ],
        max_holdings=5,
        max_single_position_pct=30.0,
        max_total_position_pct=95.0,
    )
    by_code = {o.stock_code: o for o in plan.orders}
    assert captured["system_prompt"] == PORTFOLIO_MANAGER_SYSTEM_PROMPT
    assert by_code["STK001"].target_position_pct == 30.0
    assert by_code["STK002"].action == "SKIP" and by_code["STK002"].target_position_pct == 0.0
    assert by_code["STK003"].action == "SKIP" and by_code["STK003"].target_position_pct == 0.0


def test_build_two_tranche_buy_orders() -> None:
    # NEUTRAL/BULLISH 默认首仓保护档 85%（GTC）+ 回踩限价档（GTC）
    two = build_two_tranche_buy_orders(
        stock_code="300502",
        signal_price=100.0,
        target_position_pct=20.0,
        entry_price_high=98.0,
        entry_price_low=96.0,
        stop_loss_price=97.0,
        target_profit_price=120.0,
        atr_14_pct=4.0,
        market_regime_view="NEUTRAL",
        reason="PM_BUY(BUY)",
    )
    assert len(two) == 2
    starter, limit_ord = two
    assert starter["open_only"] is False
    assert starter["target_position_pct"] == 17.0
    assert starter["entry_price_high"] == 104.0  # 1.0 * 4.0% = 4.0% 保护上限
    assert starter["stop_loss_price"] == 88.2  # max(2.5*4%, 8%) = 10% 止损缓冲基于 98.0
    assert limit_ord["open_only"] is False
    assert limit_ord["target_position_pct"] == 20.0
    assert limit_ord["entry_price_high"] == 98.0

    # BEARISH 且限价低于现价超 1.5% 时保留 70% 首仓
    bear_two = build_two_tranche_buy_orders(
        stock_code="300502",
        signal_price=100.0,
        target_position_pct=20.0,
        entry_price_high=96.0,
        atr_14_pct=4.0,
        market_regime_view="BEARISH",
    )
    assert bear_two[0]["target_position_pct"] == 14.0

    # BEARISH 但限价贴近现价时提升至 85%
    bear_near = build_two_tranche_buy_orders(
        stock_code="300502",
        signal_price=100.0,
        target_position_pct=20.0,
        entry_price_high=99.0,
        atr_14_pct=4.0,
        market_regime_view="BEARISH",
    )
    assert bear_near[0]["target_position_pct"] == 17.0

    bull_two = build_two_tranche_buy_orders(
        stock_code="300502",
        signal_price=100.0,
        target_position_pct=20.0,
        entry_price_high=96.0,
        atr_14_pct=4.0,
        market_regime_view="BULLISH",
    )
    assert bull_two[0]["target_position_pct"] == 17.0

    near_two = build_two_tranche_buy_orders(
        stock_code="300502",
        signal_price=100.0,
        target_position_pct=20.0,
        entry_price_high=99.0,
        atr_14_pct=4.0,
        market_regime_view="NEUTRAL",
    )
    assert near_two[0]["target_position_pct"] == 17.0

    # 高开保护夹紧区间 [2.5%, 6.0%]
    low_atr = build_two_tranche_buy_orders(
        stock_code="600519",
        signal_price=100.0,
        target_position_pct=16.0,
        entry_price_high=100.0,
        atr_14_pct=1.0,
    )
    assert low_atr[0]["entry_price_high"] == 102.5
    high_atr = build_two_tranche_buy_orders(
        stock_code="300308",
        signal_price=100.0,
        target_position_pct=16.0,
        entry_price_high=100.0,
        atr_14_pct=8.0,
    )
    assert high_atr[0]["entry_price_high"] == 106.0

    # 无裁判限价时返回单笔带保护上限的 GTC 单并自动补齐 15% 止盈目标
    watch_buy = build_two_tranche_buy_orders(
        stock_code="300750",
        signal_price=100.0,
        target_position_pct=12.0,
        entry_price_high=None,
        atr_14_pct=3.0,
    )
    assert len(watch_buy) == 1
    assert watch_buy[0]["open_only"] is False
    assert watch_buy[0]["target_position_pct"] == 12.0
    assert watch_buy[0]["entry_price_high"] == 103.0
    assert watch_buy[0]["target_profit_price"] == 115.0


def test_portfolio_manager_strips_single_day_breadth_when_multi_period_present(monkeypatch) -> None:
    captured: list[str] = []

    def _fake_generate(**kwargs):
        captured.append(kwargs["user_prompt"])
        return PortfolioAllocationPlan(
            market_regime_view="BULLISH",
            target_total_position_pct=70.0,
            allocation_rationale="测试",
            orders=[PortfolioAllocationOrder(stock_code="S1", action="BUY", target_position_pct=20.0, priority=1)],
        )

    monkeypatch.setattr(
        "fin_arbiter.research.judgement.portfolio_manager.generate_structured_output",
        _fake_generate,
    )
    pm = PortfolioManagerAgent(model=MagicMock())
    verdicts = [StockVerdictInput(stock_code="S1", current_price=10.0, rating="BUY", confidence_score=70)]

    pm.allocate(
        market_regime={
            "total_count": 5000,
            "decline_count": 3700,
            "decline_ratio": 0.74,
            "median_pct_1d": -1.3,
            "adv_20d_ratio": 0.58,
            "index_trends": {
                "sh000985": {"pct_20d": 5.5, "pct_5d": 1.1, "above_ma20": True, "above_ma60": True},
                "sh000300": {"pct_20d": 5.5, "pct_5d": 1.1, "above_ma20": True, "above_ma60": True},
            },
            "market_sentiment_stats": {"limit_up_count": 78, "break_rate": 0.2},
            "top_concepts_1d": [{"board_name": "商业航天", "main_net_bn": 75.6}],
        },
        account_summary={"total_equity": 1000000.0},
        verdicts=verdicts,
    )
    assert "decline_ratio" not in captured[0]
    assert "decline_count" not in captured[0]
    assert "median_pct_1d" not in captured[0]
    assert "market_sentiment_stats" not in captured[0]
    assert "top_concepts_1d" not in captured[0]
    assert "regime_composite" in captured[0]
    assert "index_trends" in captured[0]
    assert "adv_20d_ratio" in captured[0]
    assert captured[0].index("regime_composite") < captured[0].index("index_trends")

    pm.allocate(
        market_regime={"total_count": 5000, "decline_ratio": 0.74},
        account_summary={"total_equity": 1000000.0},
        verdicts=verdicts,
    )
    assert "decline_ratio" in captured[1]


def test_portfolio_allocation_plan_validates_required_stock_codes() -> None:
    import pytest
    from pydantic import ValidationError

    # 不传 context 时保持向后兼容
    plan = PortfolioAllocationPlan(
        market_regime_view="NEUTRAL",
        target_total_position_pct=20.0,
        orders=[PortfolioAllocationOrder(stock_code="STK001", action="HOLD", target_position_pct=20.0)],
    )
    assert len(plan.orders) == 1

    # 传 required_stock_codes 时漏标抛出校验异常
    with pytest.raises(ValidationError, match="STK002"):
        PortfolioAllocationPlan.model_validate(
            {
                "market_regime_view": "BULLISH",
                "target_total_position_pct": 80.0,
                "orders": [
                    {"stock_code": "STK001", "action": "HOLD", "target_position_pct": 20.0},
                ],
            },
            context={"required_stock_codes": ["STK001", "STK002", "STK003"]},
        )

    # 全覆盖时正常通过
    ok = PortfolioAllocationPlan.model_validate(
        {
            "market_regime_view": "BULLISH",
            "target_total_position_pct": 50.0,
            "orders": [
                {"stock_code": "STK001", "action": "HOLD", "target_position_pct": 25.0},
                {"stock_code": "STK002", "action": "BUY", "target_position_pct": 25.0},
            ],
        },
        context={"required_stock_codes": ["STK001", "STK002"]},
    )
    assert {o.stock_code for o in ok.orders} == {"STK001", "STK002"}

    # BUY/HOLD/REDUCE 不允许目标仓位为 0（无 context 时同样生效）
    for bad_action in ("BUY", "HOLD", "REDUCE"):
        with pytest.raises(ValidationError, match="target_position_pct"):
            PortfolioAllocationPlan.model_validate(
                {
                    "market_regime_view": "NEUTRAL",
                    "target_total_position_pct": 20.0,
                    "orders": [
                        {"stock_code": "STK001", "action": bad_action, "target_position_pct": 0.0},
                    ],
                },
            )

    # 仅传 locked_regime_view 时校验市场体制锁定
    with pytest.raises(ValidationError, match="market_regime_view"):
        PortfolioAllocationPlan.model_validate(
            {
                "market_regime_view": "BULLISH",
                "target_total_position_pct": 60.0,
                "orders": [
                    {"stock_code": "STK001", "action": "BUY", "target_position_pct": 20.0},
                ],
            },
            context={"locked_regime_view": "BEARISH"},
        )
    locked_ok = PortfolioAllocationPlan.model_validate(
        {
            "market_regime_view": "BEARISH",
            "target_total_position_pct": 20.0,
            "orders": [
                {"stock_code": "STK001", "action": "BUY", "target_position_pct": 20.0},
            ],
        },
        context={"locked_regime_view": "BEARISH"},
    )
    assert locked_ok.market_regime_view == "BEARISH"


def test_portfolio_manager_locked_regime_view_allocation(monkeypatch) -> None:
    captured: dict = {}

    def _fake_generate(**kwargs):
        captured.update(kwargs)
        return PortfolioAllocationPlan(
            market_regime_view="BEARISH",
            target_total_position_pct=25.0,
            allocation_rationale="防守配置",
            orders=[PortfolioAllocationOrder(stock_code="STK001", action="BUY", target_position_pct=20.0, priority=1)],
        )

    monkeypatch.setattr(
        "fin_arbiter.research.judgement.portfolio_manager.generate_structured_output",
        _fake_generate,
    )
    pm = PortfolioManagerAgent(model=MagicMock())

    # 空 verdicts 时直接透传 locked_regime_view，不调用模型
    empty_plan = pm.allocate(
        market_regime={"total_count": 5000, "decline_ratio": 0.7},
        account_summary={"total_equity": 1000000.0},
        verdicts=[],
        locked_regime_view="BEARISH",
    )
    assert empty_plan.market_regime_view == "BEARISH"
    assert empty_plan.orders == []
    assert captured == {}

    plan = pm.allocate(
        market_regime={"total_count": 5000, "decline_ratio": 0.7},
        account_summary={"total_equity": 1000000.0},
        verdicts=[StockVerdictInput(stock_code="STK001", current_price=10.0, rating="BUY", confidence_score=70)],
        locked_regime_view="BEARISH",
    )
    assert plan.market_regime_view == "BEARISH"
    assert "市场环境定性锁定: BEARISH" in captured["user_prompt"]
    assert captured["validation_context"] == {
        "required_stock_codes": ["STK001"],
        "locked_regime_view": "BEARISH",
    }


def test_portfolio_manager_injects_playbook_and_recent_feedback(monkeypatch) -> None:
    captured: list[str] = []

    def _fake_generate(**kwargs):
        captured.append(kwargs["user_prompt"])
        return PortfolioAllocationPlan(
            market_regime_view="NEUTRAL",
            target_total_position_pct=50.0,
            allocation_rationale="结合滚动反馈收紧仓位",
            orders=[PortfolioAllocationOrder(stock_code="STK001", action="BUY", target_position_pct=20.0, priority=1)],
        )

    monkeypatch.setattr(
        "fin_arbiter.research.judgement.portfolio_manager.generate_structured_output",
        _fake_generate,
    )
    pm = PortfolioManagerAgent(model=MagicMock())
    pm.allocate(
        market_regime={"total_count": 5000, "decline_ratio": 0.5},
        account_summary={"total_equity": 1000000.0},
        verdicts=[StockVerdictInput(stock_code="STK001", current_price=10.0, rating="BUY", confidence_score=70)],
        playbook_text="【全局交易准则 Playbook】:\n- [PB-001 v1] 风险控制准则",
        recent_feedback={"window_decisions": 10, "win_rate_pct": 40.0, "stop_loss_rate_pct": 30.0},
    )
    assert "近期滚动结算反馈" in captured[0]
    assert "stop_loss_rate_pct" in captured[0]
    assert "PB-001 v1" in captured[0]
