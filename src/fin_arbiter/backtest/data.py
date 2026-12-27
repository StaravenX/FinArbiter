"""冻结输入规范化、时点估值查询与前视防穿越校验。"""

from __future__ import annotations

import contextvars
import logging
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, date, datetime, time, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from zoneinfo import ZoneInfo

from fin_arbiter.backtest.schema import (
    BacktestDataBundle,
    BacktestMode,
    CorporateAction,
    CorporateActionType,
    FeeSchedule,
    MarketDailyBar,
    StockTradingRule,
    TradingCalendarDay,
)
from fin_arbiter.research.data.akshare_fallback import akshare_fallback_client
from fin_arbiter.research.data.ftshare import _to_float, ftshare_client
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    fetch_index_daily_kline,
    normalize_stock_code,
)

SHANGHAI = ZoneInfo("Asia/Shanghai")
_MARKET_OPEN_CST = time(9, 30, 0)
_MARKET_CLOSE_CST = time(15, 0, 0)
_QUANT_01 = Decimal("0.01")
logger = logging.getLogger(__name__)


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


def _limit_ratio(stock_code: str) -> Decimal:
    if stock_code.startswith(("688", "300", "301")):
        return Decimal("0.20")
    if stock_code.startswith(("8", "4", "92")):
        return Decimal("0.30")
    return Decimal("0.10")


def _round_price(value: Decimal) -> Decimal:
    return max(_QUANT_01, value.quantize(_QUANT_01, rounding=ROUND_HALF_UP))


def _default_fee_schedule() -> FeeSchedule:
    return FeeSchedule(
        commission_rate=Decimal("0.00025"),
        min_commission=Decimal(5),
        transfer_fee_rate=Decimal("0.00001"),
        stamp_tax_rate=Decimal("0.0005"),
        buy_slippage_bps=Decimal(5),
        sell_slippage_bps=Decimal(5),
        buy_slippage_ticks=0,
        sell_slippage_ticks=0,
    )


def _default_trading_rule(stock_code: str) -> StockTradingRule:
    return StockTradingRule(
        stock_code=stock_code,
        min_buy_quantity=100,
        step_size=100,
        sell_step_size=100,
        price_tick=_QUANT_01,
        t_plus=1,
        allow_odd_lot_sell=True,
        published_at=datetime(2000, 1, 1, tzinfo=UTC),
        effective_from=date(2000, 1, 1),
    )


def _build_corporate_actions(
    stock_codes: list[str],
    start_day: date,
    end_day: date,
) -> list[CorporateAction]:
    """从分红记录补充模拟区间内的现金分红与送转事件（FtShare 优先，无 Key 时降级 AkShare）。"""
    actions: list[CorporateAction] = []
    for code in stock_codes:
        divs: list[dict[str, Any]] = []
        source_ver = "ftshare"
        if ftshare_client.is_enabled:
            try:
                divs = ftshare_client.fetch_dividends(code, as_of_date=end_day.isoformat())
            except Exception as exc:
                logger.debug("FtShare 获取 %s 除权分红失败，降级 AkShare: %s", code, exc)
        if not divs:
            source_ver = "akshare"
            try:
                divs = akshare_fallback_client.fetch_dividends(code, as_of_date=end_day.isoformat())
            except Exception as exc:
                logger.debug("AkShare 获取 %s 除权分红跳过: %s", code, exc)
                continue
        for idx, row in enumerate(divs):
            ex_raw = str(row.get("ex_dividend_date") or "").strip()[:10]
            ann_raw = str(row.get("ann_date") or "").strip()[:10]
            if not ex_raw or not ann_raw:
                continue
            try:
                ex_date = date.fromisoformat(ex_raw)
                ann_date = date.fromisoformat(ann_raw)
            except ValueError:
                continue
            if not (start_day < ex_date <= end_day):
                continue
            record_date = ex_date - timedelta(days=1)
            payable_date = ex_date
            cash_per_10 = _to_float(row.get("cash_dividend_ratio")) or 0.0
            bonus_per_10 = (_to_float(row.get("bonus_issue_ratio")) or 0.0) + (
                _to_float(row.get("bonus_issue_from_capital_reserves_ratio")) or 0.0
            )
            if cash_per_10 <= 0 and bonus_per_10 <= 0:
                continue
            cash_ps = Decimal(str(round(cash_per_10 / 10.0, 6)))
            split_ratio = Decimal(str(round(bonus_per_10 / 10.0, 6)))
            if cash_ps > 0 and split_ratio > 0:
                act_type = CorporateActionType.DIVIDEND_AND_SPLIT
            elif split_ratio > 0:
                act_type = CorporateActionType.STOCK_SPLIT
            else:
                act_type = CorporateActionType.CASH_DIVIDEND
            ann_dt = datetime.combine(min(ann_date, record_date), time.min, SHANGHAI).astimezone(UTC)
            actions.append(
                CorporateAction(
                    action_id=f"{code}-{ex_date.isoformat()}-{idx}",
                    stock_code=code,
                    action_type=act_type,
                    announcement_at=ann_dt,
                    record_date=record_date,
                    ex_date=ex_date,
                    payable_date=payable_date,
                    listing_date=ex_date if split_ratio > 0 else None,
                    cash_dividend_per_share=cash_ps,
                    stock_split_ratio=split_ratio,
                    source_version=source_ver,
                )
            )
    return actions


def build_auto_data_bundle(
    mode: BacktestMode,
    sources: dict[str, Any],
    *,
    start_date: date | None = None,
    end_date: date | None = None,
    initial_positions: list[dict[str, Any]] | None = None,
) -> BacktestDataBundle:
    """根据账户流水或决策档案自动拉取未复权日 K、交易日历、涨跌停与除权事件。"""
    today_cst = datetime.now(SHANGHAI).date()
    codes_set: set[str] = set()
    event_dates: list[date] = []

    if mode == BacktestMode.LEDGER_REPLAY:
        entries = sources.get("entries") or []
        if not entries:
            raise DataValidationError("账户尚无成交流水，无法执行净值回放")
        for entry in entries:
            raw_code = entry.get("stock_code")
            if raw_code:
                codes_set.add(normalize_stock_code(str(raw_code)))
            if entry.get("occurred_at"):
                event_dates.append(aware(entry["occurred_at"]).astimezone(SHANGHAI).date())
    else:
        for pos in initial_positions or []:
            if pos.get("stock_code"):
                codes_set.add(normalize_stock_code(str(pos["stock_code"])))
        for item in sources.get("decisions") or []:
            dec = item.get("decision") or {}
            if dec.get("stock_code"):
                codes_set.add(normalize_stock_code(str(dec["stock_code"])))
            sig_at = resolve_signal_time(dec, item.get("research") or {})
            event_dates.append(sig_at.astimezone(SHANGHAI).date())

    eff_start = start_date or (min(event_dates) if event_dates else today_cst - timedelta(days=30))
    eff_end = end_date or max(today_cst, max(event_dates, default=eff_start))
    if eff_start > eff_end:
        raise DataValidationError("回测区间起止日期倒置")

    stock_codes = sorted(codes_set)
    span_days = max((eff_end - eff_start).days + 30, 60)

    stock_frames: dict[str, Any] = {}
    if stock_codes:
        with ThreadPoolExecutor(max_workers=min(4, len(stock_codes))) as pool:
            futs = {
                code: pool.submit(
                    contextvars.copy_context().run,
                    fetch_daily_kline,
                    code,
                    days=span_days,
                    adjust="",
                    as_of_date=eff_end.isoformat(),
                )
                for code in stock_codes
            }
            for code, fut in futs.items():
                stock_frames[code] = fut.result()

    trade_date_set: set[date] = set()
    if ftshare_client.is_enabled:
        try:
            cal_list = ftshare_client.fetch_trading_calendar(eff_start - timedelta(days=10), eff_end)
            for ds in cal_list:
                d_obj = date.fromisoformat(ds)
                if eff_start <= d_obj <= eff_end:
                    trade_date_set.add(d_obj)
        except Exception as exc:
            logger.debug("FtShare 交易日历获取失败，回退至行情日期推导: %s", exc)

    if not trade_date_set:
        idx_df = fetch_index_daily_kline("sh000300", days=span_days)
        if idx_df is not None and not idx_df.empty:
            for ds in idx_df["date"].astype(str):
                d_obj = date.fromisoformat(ds[:10])
                if eff_start <= d_obj <= eff_end:
                    trade_date_set.add(d_obj)
        for frame in stock_frames.values():
            if frame is not None and not frame.empty:
                for ds in frame["date"].astype(str):
                    d_obj = date.fromisoformat(ds[:10])
                    if eff_start <= d_obj <= eff_end:
                        trade_date_set.add(d_obj)
    if not trade_date_set:
        cur = eff_start
        while cur <= eff_end:
            if cur.weekday() < 5:
                trade_date_set.add(cur)
            cur += timedelta(days=1)

    calendar_days: list[TradingCalendarDay] = []
    cur = eff_start
    while cur <= eff_end:
        is_td = cur in trade_date_set
        calendar_days.append(
            TradingCalendarDay(
                trade_date=cur,
                is_trading_day=is_td,
                open_time=datetime.combine(cur, _MARKET_OPEN_CST, SHANGHAI).astimezone(UTC) if is_td else None,
                close_time=datetime.combine(cur, _MARKET_CLOSE_CST, SHANGHAI).astimezone(UTC) if is_td else None,
            )
        )
        cur += timedelta(days=1)

    bars: list[MarketDailyBar] = []
    rules: list[StockTradingRule] = []
    trading_dates_sorted = sorted(trade_date_set)

    for code in stock_codes:
        rules.append(_default_trading_rule(code))
        frame = stock_frames.get(code)
        ratio = _limit_ratio(code)
        row_by_date: dict[date, Any] = {}
        prev_close: Decimal | None = None
        if frame is not None and not frame.empty:
            for _, row in frame.iterrows():
                d_obj = date.fromisoformat(str(row["date"])[:10])
                if d_obj < eff_start:
                    c_val = _to_float(row.get("close"))
                    if c_val and c_val > 0:
                        prev_close = Decimal(str(round(c_val, 4)))
                elif d_obj <= eff_end:
                    row_by_date[d_obj] = row

        for td in trading_dates_sorted:
            open_utc = datetime.combine(td, _MARKET_OPEN_CST, SHANGHAI).astimezone(UTC)
            close_utc = datetime.combine(td, _MARKET_CLOSE_CST, SHANGHAI).astimezone(UTC)
            row = row_by_date.get(td)
            if row is None:
                bars.append(
                    MarketDailyBar(
                        trade_date=td,
                        stock_code=code,
                        is_suspended=True,
                        has_price_limit=False,
                        status_available_at=open_utc,
                    )
                )
                continue
            op = _to_float(row.get("open"))
            hp = _to_float(row.get("high"))
            lp = _to_float(row.get("low"))
            cp = _to_float(row.get("close"))
            vol = _to_float(row.get("volume"))
            if None in (op, hp, lp, cp) or min(op, hp, lp, cp) <= 0:
                bars.append(
                    MarketDailyBar(
                        trade_date=td,
                        stock_code=code,
                        is_suspended=True,
                        has_price_limit=False,
                        status_available_at=open_utc,
                    )
                )
                continue
            op_d = _round_price(Decimal(str(op)))
            hp_d = _round_price(Decimal(str(hp)))
            lp_d = _round_price(Decimal(str(lp)))
            cp_d = _round_price(Decimal(str(cp)))
            if lp_d > hp_d:
                lp_d, hp_d = hp_d, lp_d
            base_px = prev_close or op_d
            lim_up = max(hp_d, _round_price(base_px * (Decimal(1) + ratio)))
            lim_down = min(lp_d, _round_price(base_px * (Decimal(1) - ratio)))
            bars.append(
                MarketDailyBar(
                    trade_date=td,
                    stock_code=code,
                    open_price=op_d,
                    high_price=hp_d,
                    low_price=lp_d,
                    close_price=cp_d,
                    volume=max(0, int(vol or 0)),
                    is_suspended=False,
                    has_price_limit=True,
                    limit_up_price=lim_up,
                    limit_down_price=lim_down,
                    open_available_at=open_utc,
                    close_available_at=close_utc,
                    status_available_at=open_utc,
                )
            )
            prev_close = cp_d

    corporate_actions = (
        _build_corporate_actions(stock_codes, eff_start, eff_end)
        if mode == BacktestMode.DECISION_SIMULATION
        else []
    )
    return BacktestDataBundle(
        bundle_version=f"auto-{eff_start.isoformat()}-{eff_end.isoformat()}",
        price_basis="UNADJUSTED",
        calendar=calendar_days,
        bars=bars,
        rules=rules,
        fee_schedule=_default_fee_schedule(),
        corporate_actions=corporate_actions,
    )
