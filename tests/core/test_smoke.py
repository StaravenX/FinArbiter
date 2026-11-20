"""Smoke test for FinArbiter scaffold."""

from fin_arbiter import __version__
from fin_arbiter.core.schema import FinalArbitrationDecision, RatingAction


def test_version_exported():
    assert __version__ == "0.1.0"


def test_schema_instantiation(sample_stock_code):
    decision = FinalArbitrationDecision(
        stock_code=sample_stock_code,
        current_price=1665.0,
        rating=RatingAction.BUY,
        entry_price_low=1650.0,
        entry_price_high=1680.0,
        target_profit_price=1800.0,
        recommended_position_pct=15.0,
        stop_loss_price=1600.0,
        executive_summary="基本面良好，动量突破前期阻力位，严格执行 1600 元防守止损。",
    )
    assert decision.stock_code == "600519"
    assert decision.rating == RatingAction.BUY
    assert decision.entry_price_low == 1650.0
    assert decision.risk_reward_ratio == 2.08
