"""回测模块公共行情日历与合成数据包测试夹具。"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")


def stamp(day: int, hour: int = 15, minute: int = 0) -> datetime:
    return datetime(2026, 4, day, hour, minute, tzinfo=TZ)


def bundle_dict() -> dict:
    calendar, bars = [], []
    for offset in range(8):
        day = date(2026, 4, 17) + timedelta(days=offset)
        trading = day.weekday() < 5
        calendar.append(
            {
                "trade_date": day,
                "is_trading_day": trading,
                "open_time": stamp(day.day, 9, 30) if trading else None,
                "close_time": stamp(day.day) if trading else None,
            }
        )
        if not trading:
            continue
        for code, price in (("600519", "10"), ("000001", "20"), ("688981", "50")):
            px = Decimal(price)
            bars.append(
                {
                    "trade_date": day,
                    "stock_code": code,
                    "open_price": px,
                    "close_price": px,
                    "high_price": px,
                    "low_price": px,
                    "volume": 100000,
                    "is_suspended": False,
                    "has_price_limit": True,
                    "limit_up_price": px * Decimal("1.1"),
                    "limit_down_price": px * Decimal(".9"),
                    "open_available_at": stamp(day.day, 9, 30),
                    "close_available_at": stamp(day.day),
                    "status_available_at": stamp(day.day, 9),
                }
            )
    rules = [
        {
            "stock_code": code,
            "min_buy_quantity": 100,
            "step_size": 100,
            "sell_step_size": 100,
            "price_tick": "0.01",
            "t_plus": 1,
            "allow_odd_lot_sell": True,
            "published_at": stamp(1, 0),
            "effective_from": date(2026, 4, 1),
        }
        for code in ("600519", "000001", "688981")
    ]
    fees = {
        "commission_rate": "0",
        "min_commission": "0",
        "transfer_fee_rate": "0",
        "stamp_tax_rate": "0",
        "buy_slippage_bps": "0",
        "sell_slippage_bps": "0",
        "buy_slippage_ticks": 0,
        "sell_slippage_ticks": 0,
    }
    return {
        "bundle_version": "synthetic-v1",
        "price_basis": "UNADJUSTED",
        "calendar": calendar,
        "bars": bars,
        "rules": rules,
        "fee_schedule": fees,
        "corporate_actions": [],
    }
