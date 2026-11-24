"""冻结输入规范化、时点估值查询与前视防穿越校验。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from typing import Any
from zoneinfo import ZoneInfo

from fin_arbiter.backtest.schema import (
    BacktestDataBundle,
    CorporateAction,
    MarketDailyBar,
    StockTradingRule,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")


class DataValidationError(ValueError):
    """回测数据包或时间序列契约非法。"""


class PITViolationError(ValueError):
    """触发 Point-in-Time 未来数据泄露或时间倒置校验失败。"""


def aware(value: Any) -> datetime:
    """校验时间值必须带时区并规范化为 UTC datetime。"""
    result = value if isinstance(value, datetime) else datetime.fromisoformat(str(value))
    if result.tzinfo is None or result.utcoffset() is None:
        raise DataValidationError("时间必须包含时区")
    return result.astimezone(UTC)


def serialize_canonical(obj: Any) -> Any:
    """将 Decimal、日期与 UUID 递归规范化为 JSON 兼容原生值。"""
    if isinstance(obj, Decimal):
        if not obj.is_finite():
            raise DataValidationError("非有限金额")
        return format(obj.normalize(), "f") if obj else "0"
    if isinstance(obj, datetime):
        return aware(obj).isoformat()
    if isinstance(obj, date):
        return obj.isoformat()
    if isinstance(obj, uuid.UUID):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): serialize_canonical(v) for k, v in sorted(obj.items())}
    if isinstance(obj, (list, tuple)):
        return [serialize_canonical(v) for v in obj]
    return obj


def next_day_start(day: date) -> datetime:
    """返回上海时区下一自然日零点。"""
    return datetime.combine(day + timedelta(days=1), datetime.min.time(), SHANGHAI)


def resolve_signal_time(decision: dict[str, Any], research: dict[str, Any]) -> datetime:
    """提取可作为交易信号起点的研究完成时刻，并拦截日期穿越未来的档案。"""
    completed = aware(research["completed_at"])
    completed_shanghai_day = completed.astimezone(SHANGHAI).date()
    dates = decision.get("dates") or {}
    if not isinstance(dates, dict):
        raise PITViolationError("档案日期快照格式非法")

    for field in ("trade_date", "sentiment_date", "news_date"):
        raw = dates.get(field)
        if not raw:
            continue
        try:
            fact_day = date.fromisoformat(str(raw).strip())
        except ValueError:
            continue
        if fact_day > completed_shanghai_day:
            raise PITViolationError(f"决策底稿 {field} ({fact_day}) 晚于研究完成日期")
    return completed


class IndexedDataBundle:
    """面向事件回放与时点查询的离线数据包索引。"""

    def __init__(self, bundle: BacktestDataBundle) -> None:
        self.bundle = bundle
        self.bundle_version = bundle.bundle_version
        self.fee_schedule = bundle.fee_schedule
        self.days = sorted(bundle.calendar, key=lambda d: d.trade_date)
        self.all_calendar_days = {d.trade_date: d for d in self.days}
        self._validate_calendar()

        self.trading_days = [d for d in self.days if d.is_trading_day]
        self.bars_by_stock_date: dict[tuple[str, date], MarketDailyBar] = {}
        self._index_bars(bundle)

        self.rules_by_stock: dict[str, list[StockTradingRule]] = {}
        self._index_rules(bundle)

        self._validate_actions(bundle.corporate_actions)

    def _validate_calendar(self) -> None:
        if len(self.days) != len(self.all_calendar_days):
            raise DataValidationError("日历重复日期")
        if (self.days[-1].trade_date - self.days[0].trade_date).days + 1 != len(self.days):
            raise DataValidationError("日历须包含区间内的全部连续日期")
        for d in self.days:
            if d.is_trading_day:
                if d.open_time is None or d.close_time is None or d.open_time >= d.close_time:
                    raise DataValidationError("交易日需要合法开收盘时间")
                if any(t.astimezone(SHANGHAI).date() != d.trade_date for t in (d.open_time, d.close_time)):
                    raise DataValidationError("开收盘时间与交易所日期不符")
            elif d.open_time is not None or d.close_time is not None:
                raise DataValidationError("非交易日的开收盘时间须为空")

    def _index_bars(self, bundle: BacktestDataBundle) -> None:
        for bar in sorted(bundle.bars, key=lambda b: (b.stock_code, b.trade_date)):
            key = (bar.stock_code, bar.trade_date)
            d = self.all_calendar_days.get(bar.trade_date)
            if key in self.bars_by_stock_date or d is None or not d.is_trading_day:
                raise DataValidationError("行情日期重复、非交易日或超出日历")
            if bar.open_available_at and d.open_time and bar.open_available_at < d.open_time:
                raise DataValidationError("开盘价格可用时间须在开盘时或之后")
            if bar.close_available_at and d.close_time and bar.close_available_at < d.close_time:
                raise DataValidationError("收盘价格可用时间须在收盘时或之后")
            self.bars_by_stock_date[key] = bar

    def _index_rules(self, bundle: BacktestDataBundle) -> None:
        for rule in sorted(bundle.rules, key=lambda r: (r.stock_code, r.effective_from)):
            rules = self.rules_by_stock.setdefault(rule.stock_code, [])
            if rules and (rules[-1].effective_to is None or rules[-1].effective_to >= rule.effective_from):
                raise DataValidationError("标的交易规则生效区间重叠")
            rules.append(rule)

    @staticmethod
    def _validate_actions(actions: list[CorporateAction]) -> None:
        ids: set[str] = set()
        for action in actions:
            if action.action_id in ids:
                raise DataValidationError("重复企业行动")
            ids.add(action.action_id)
            if action.announcement_at.astimezone(SHANGHAI).date() > action.record_date:
                raise DataValidationError("企业行动公告晚于登记日")

    def find_effective_rule(
        self, stock_code: str, trade_date: date, at: datetime | None = None
    ) -> StockTradingRule | None:
        """查找在指定交易日和时点已公布且生效的交易规则。"""
        day = self.all_calendar_days.get(trade_date)
        cutoff = at or (day.open_time if day else None)
        return next(
            (
                r
                for r in self.rules_by_stock.get(stock_code, [])
                if r.effective_from <= trade_date
                and (r.effective_to is None or trade_date <= r.effective_to)
                and cutoff is not None
                and r.published_at <= cutoff
            ),
            None,
        )

    def get_bar(self, stock_code: str, trade_date: date) -> MarketDailyBar | None:
        """获取指定标的与交易日的行情记录。"""
        return self.bars_by_stock_date.get((stock_code, trade_date))

    def get_next_trading_day(self, current_date: date):
        """获取严格晚于指定日期的下一交易日。"""
        return next((d for d in self.trading_days if d.trade_date > current_date), None)

    def sellable(self, acquired: date | None, current: date, t_plus: int) -> bool:
        """判断买入批次在当前交易日是否满足 T+N 可卖要求。"""
        if acquired is None:
            return True
        sessions = sum(acquired < d.trade_date <= current for d in self.trading_days)
        return sessions >= t_plus

    def close_at(self, code: str, at: datetime) -> tuple[Decimal | None, bool, date | None]:
        """仅查询指定时刻之前已可用收盘价；跨缺口或跨除权时不猜测。"""
        candidates = [d for d in self.trading_days if d.close_time is not None and d.close_time <= at]
        if not candidates:
            return None, False, None

        latest = candidates[-1]
        if any(
            latest.trade_date < a.ex_date <= at.astimezone(SHANGHAI).date()
            and a.announcement_at <= at
            for a in self.bundle.corporate_actions
            if a.stock_code == code
        ):
            return None, False, None

        bar = self.get_bar(code, latest.trade_date)
        if bar is None:
            return None, False, None
        if bar.close_price is not None and bar.close_available_at is not None and bar.close_available_at <= at:
            return bar.close_price, bar.is_suspended, latest.trade_date
        if not bar.is_suspended or bar.status_available_at > at:
            return None, False, None

        for day in reversed(candidates[:-1]):
            previous = self.get_bar(code, day.trade_date)
            if previous is None:
                return None, False, None
            if any(
                day.trade_date < a.ex_date <= latest.trade_date
                for a in self.bundle.corporate_actions
                if a.stock_code == code
            ):
                return None, False, None
            if (
                previous.close_price is not None
                and previous.close_available_at is not None
                and previous.close_available_at <= at
            ):
                return previous.close_price, True, day.trade_date
        return None, False, None
