"""投资组合估值、保守可卖量估算与执行约束校验引擎。"""

from __future__ import annotations

import decimal
import logging
import re
import uuid
from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime
from decimal import ROUND_HALF_UP, Decimal
from typing import Any
from zoneinfo import ZoneInfo

import requests

from fin_arbiter.core.execution import get_current_execution_context
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.records.ledger import (
    PositionState,
    ensure_utc,
    quantize_8,
    replay_ledger,
    to_accounting_entry,
)
from fin_arbiter.records.models import PortfolioAccount
from fin_arbiter.records.schema import (
    AccountMode,
    AccountPositionsSnapshot,
    AccountValuationPosition,
)
from fin_arbiter.research.data.market_data import normalize_stock_code, to_market_symbol
from fin_arbiter.research.judgement.schema import (
    ArbitrationResult,
    ExecutionCheckResult,
    ExecutionCheckStatus,
    FinalArbitrationDecision,
    RatingAction,
)

SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
logger = logging.getLogger(__name__)

_SINA_QUOTE_URL = "https://hq.sinajs.cn/list="
_SINA_HEADERS = {"Referer": "https://finance.sina.com.cn/"}
_SINA_TIMEOUT = (5, 15)
_SINA_BATCH_SIZE = 100
_SINA_QUOTE_SOURCE = "新浪财经"
_HQ_LINE_PATTERN = re.compile(r'var\s+hq_str_([a-zA-Z0-9]+)="([^"]*)";?')


def estimate_sellable_shares(
    entries: Sequence[object],
    stock_code: str,
    current_shares: int,
    as_of: datetime | None = None,
) -> int:
    """按上海业务日期保守估算可卖股数，扣除当日买入与期初新增。"""
    if current_shares <= 0:
        return 0

    norm_code = normalize_stock_code(stock_code)
    as_of_utc = ensure_utc(as_of)
    parsed = [to_accounting_entry(e) for e in entries]
    reversed_ids: set[uuid.UUID] = {
        e.reverses_entry_id
        for e in parsed
        if e.kind == "REVERSAL" and e.reverses_entry_id is not None
    }

    advice_date = (as_of_utc or datetime.now(UTC)).astimezone(SHANGHAI_TZ).date()
    same_day_acquired = 0
    for e in parsed:
        if e.kind == "REVERSAL" or e.id in reversed_ids:
            continue
        if not e.stock_code or normalize_stock_code(e.stock_code) != norm_code:
            continue
        occurred_utc = ensure_utc(e.occurred_at)
        if as_of_utc is not None and occurred_utc is not None and occurred_utc > as_of_utc:
            continue
        if (
            e.kind in ("BUY", "OPENING_POSITION")
            and occurred_utc is not None
            and occurred_utc.astimezone(SHANGHAI_TZ).date() == advice_date
        ):
            same_day_acquired += e.quantity or 0

    return max(0, current_shares - same_day_acquired)


def _parse_sina_quote_line(payload: str) -> dict[str, Any] | None:
    fields = payload.strip().split(",")
    if len(fields) <= 30:
        return None
    try:
        price_dec = Decimal(fields[3].strip())
        trade_date_str = date.fromisoformat(fields[30].strip()).isoformat()
    except (decimal.InvalidOperation, TypeError, ValueError):
        return None
    if not price_dec.is_finite() or price_dec <= 0:
        return None
    return {
        "price": quantize_8(price_dec),
        "trade_date": trade_date_str,
        "source": _SINA_QUOTE_SOURCE,
        "stock_name": fields[0].strip(),
    }


def default_price_provider(
    symbols: list[str],
    *,
    batch_size: int = _SINA_BATCH_SIZE,
) -> dict[str, dict[str, Any]]:
    """批量获取新浪最新行情与交易日期，单只字段异常时静默跳过。"""
    clean_codes: list[str] = []
    seen: set[str] = set()
    for s in symbols:
        try:
            norm = normalize_stock_code(str(s))
        except (ValueError, TypeError):
            continue
        if norm not in seen:
            seen.add(norm)
            clean_codes.append(norm)

    if not clean_codes:
        return {}

    results: dict[str, dict[str, Any]] = {}
    with requests.Session() as session:
        for i in range(0, len(clean_codes), batch_size):
            ctx = get_current_execution_context()
            if ctx is not None:
                ctx.check_active()
            batch = clean_codes[i : i + batch_size]
            symbol_to_norm = {to_market_symbol(c).lower(): c for c in batch}
            url = f"{_SINA_QUOTE_URL}{','.join(symbol_to_norm.keys())}"
            try:
                resp = session.get(url, headers=_SINA_HEADERS, timeout=_SINA_TIMEOUT)
                resp.raise_for_status()
                text = resp.content.decode("gb18030", errors="replace")
            except Exception as exc:
                logger.warning("获取新浪行情失败 (%s): %s", ",".join(batch), exc)
                continue

            for match in _HQ_LINE_PATTERN.finditer(text):
                norm_code = symbol_to_norm.get(match.group(1).lower())
                if not norm_code or not match.group(2).strip():
                    continue
                parsed = _parse_sina_quote_line(match.group(2))
                if parsed is not None:
                    results[norm_code] = parsed
    return results


def build_account_valuation_snapshot(
    account: PortfolioAccount,
    entries: Sequence[object],
    price_provider: Callable[[list[str]], dict[str, dict[str, Any]]] | None = None,
    as_of: datetime | None = None,
) -> AccountPositionsSnapshot:
    """计算账户在指定切片下的资金、持仓估值与权益分布。"""
    as_of_utc = ensure_utc(as_of)
    replay_res = replay_ledger(entries, as_of=as_of_utc)
    cash = replay_res.cash
    held_positions: dict[str, PositionState] = replay_res.positions

    if not held_positions:
        return AccountPositionsSnapshot(
            account_id=account.id,
            account_name=account.name,
            mode=AccountMode(account.mode),
            account_version=account.version,
            cash=cash,
            positions=[],
            total_cost=Decimal(0),
            total_market_value=Decimal(0),
            total_equity=cash,
            total_unrealized_pnl=Decimal(0),
            total_unrealized_pnl_pct=Decimal(0),
            total_realized_pnl=replay_res.total_realized_pnl,
            valuation_complete=True,
            as_of=as_of_utc,
        )

    quotes = (price_provider or default_price_provider)(list(held_positions.keys()))
    pos_snapshots: list[AccountValuationPosition] = []
    market_values: list[Decimal] = []
    has_incomplete_quote = False
    total_cost = quantize_8(
        sum((p.remaining_total_cost for p in held_positions.values()), start=Decimal(0))
    )

    for code, pos in sorted(held_positions.items()):
        quote = quotes.get(code)
        sellable = estimate_sellable_shares(entries, code, pos.quantity, as_of=as_of_utc)

        stock_name: str | None = None
        current_px: Decimal | None = None
        market_val: Decimal | None = None
        unrealized: Decimal | None = None
        unrealized_pct: Decimal | None = None
        q_source: str | None = None
        t_date: str | None = None

        if quote and quote.get("price") is not None and quote["price"] > 0 and quote.get("trade_date"):
            raw_name = str(quote.get("stock_name") or "").strip()
            stock_name = raw_name or None
            current_px = Decimal(str(quote["price"]))
            market_val = quantize_8(Decimal(pos.quantity) * current_px)
            market_values.append(market_val)
            unrealized = quantize_8(market_val - pos.remaining_total_cost)
            if pos.remaining_total_cost > 0:
                with decimal.localcontext() as ctx:
                    ctx.prec = 38
                    ctx.rounding = decimal.ROUND_HALF_UP
                    unrealized_pct = quantize_8(
                        (market_val - pos.remaining_total_cost) / pos.remaining_total_cost * Decimal(100)
                    )
            q_source = quote.get("source")
            t_date = quote.get("trade_date")
        else:
            has_incomplete_quote = True

        pos_snapshots.append(
            AccountValuationPosition(
                stock_code=code,
                stock_name=stock_name,
                quantity=pos.quantity,
                average_cost=pos.average_cost,
                remaining_total_cost=pos.remaining_total_cost,
                current_price=current_px,
                market_value=market_val,
                unrealized_pnl=unrealized,
                unrealized_pnl_pct=unrealized_pct,
                position_pct=None,
                quote_source=q_source,
                trade_date=t_date,
                sellable_shares=sellable,
            )
        )

    total_unrealized_pnl: Decimal | None = None
    total_unrealized_pnl_pct: Decimal | None = None
    if has_incomplete_quote:
        total_market_val = None
        total_equity = None
        valuation_complete = False
    else:
        total_market_val = quantize_8(sum(market_values, start=Decimal(0)))
        total_equity = quantize_8(cash + total_market_val)
        total_unrealized_pnl = quantize_8(total_market_val - total_cost)
        if total_cost > 0:
            with decimal.localcontext() as ctx:
                ctx.prec = 38
                ctx.rounding = decimal.ROUND_HALF_UP
                total_unrealized_pnl_pct = quantize_8(
                    (total_unrealized_pnl / total_cost) * Decimal(100)
                )
        else:
            total_unrealized_pnl_pct = Decimal(0)
        valuation_complete = True
        if total_equity > 0:
            for p in pos_snapshots:
                if p.market_value is not None:
                    p.position_pct = quantize_8((p.market_value / total_equity) * Decimal(100))

    return AccountPositionsSnapshot(
        account_id=account.id,
        account_name=account.name,
        mode=AccountMode(account.mode),
        account_version=account.version,
        cash=cash,
        positions=pos_snapshots,
        total_cost=total_cost,
        total_market_value=total_market_val,
        total_equity=total_equity,
        total_unrealized_pnl=total_unrealized_pnl,
        total_unrealized_pnl_pct=total_unrealized_pnl_pct,
        total_realized_pnl=replay_res.total_realized_pnl,
        valuation_complete=valuation_complete,
        as_of=as_of_utc,
    )


def _make_check(
    status: ExecutionCheckStatus,
    reason: str,
    *,
    snapshot: AccountPositionsSnapshot | None = None,
    available_cash: Decimal | None = None,
    required_cash: Decimal | None = None,
    required_reduction_shares: int | None = None,
    sellable_shares: int | None = None,
    is_hypothetical: bool = False,
) -> ExecutionCheckResult:
    return ExecutionCheckResult(
        status=status,
        reasons=[reason],
        required_cash=required_cash,
        available_cash=available_cash if available_cash is not None else (snapshot.cash if snapshot else None),
        required_reduction_shares=required_reduction_shares,
        sellable_shares=sellable_shares,
        account_version_at_check=snapshot.account_version if snapshot else None,
        is_hypothetical=is_hypothetical,
    )


def _check_sell_shares(
    required_shares: int,
    sellable_shares: int,
    snapshot: AccountPositionsSnapshot,
) -> ExecutionCheckResult:
    if required_shares > sellable_shares:
        return _make_check(
            ExecutionCheckStatus.BLOCKED,
            f"减配折算卖出股数 ({required_shares} 股) 超出保守估算可卖数量 ({sellable_shares} 股)",
            snapshot=snapshot,
            required_reduction_shares=required_shares,
            sellable_shares=sellable_shares,
        )
    return _make_check(
        ExecutionCheckStatus.PASSED,
        f"减配数量校验通过: 折算股数 {required_shares} 股 <= 可卖股数 {sellable_shares} 股",
        snapshot=snapshot,
        required_reduction_shares=required_shares,
        sellable_shares=sellable_shares,
    )


def check_execution_constraints(
    decision: FinalArbitrationDecision,
    holding_context: StockHoldingContext,
    snapshot: AccountPositionsSnapshot | None,
) -> ExecutionCheckResult:
    """校验评估建议的可用现金与保守可卖数量约束。"""
    if holding_context.source != "ACCOUNT":
        return _make_check(
            ExecutionCheckStatus.BLOCKED,
            "模拟分析",
            snapshot=snapshot,
            is_hypothetical=True,
        )
    if snapshot is None:
        return _make_check(ExecutionCheckStatus.BLOCKED, "未提供可信账户快照，无法执行约束校验")

    norm_code = normalize_stock_code(holding_context.stock_code)
    pos = next(
        (p for p in snapshot.positions if normalize_stock_code(p.stock_code) == norm_code),
        None,
    )
    held_quantity = pos.quantity if pos else 0
    held_market_value = pos.market_value if pos else Decimal(0)
    pos_px = pos.current_price if pos else None
    sellable_shares = pos.sellable_shares if pos else 0

    if decision.rating == RatingAction.HOLD and decision.pm_action not in {"BUY", "REDUCE", "SELL"}:
        return _make_check(
            ExecutionCheckStatus.PASSED,
            "维持现有持仓，无需调整资金或股数",
            snapshot=snapshot,
            sellable_shares=sellable_shares,
        )

    if decision.recommended_position_pct is None:
        return _make_check(
            ExecutionCheckStatus.BLOCKED,
            "未提供目标仓位占比，无法执行约束校验",
            snapshot=snapshot,
            sellable_shares=sellable_shares if held_quantity > 0 else None,
        )

    target_pct = Decimal(str(decision.recommended_position_pct))

    if held_quantity == 0 and target_pct == 0:
        return _make_check(
            ExecutionCheckStatus.PASSED,
            "标的无存量持仓且目标仓位为 0，无需调整资金或股数",
            snapshot=snapshot,
            sellable_shares=0,
        )

    valuation_ready = snapshot.valuation_complete and snapshot.total_equity is not None
    price_ready = held_quantity == 0 or (
        pos_px is not None and pos_px > 0 and held_market_value is not None
    )

    if not valuation_ready or not price_ready:
        if held_quantity > 0 and target_pct == 0:
            if held_quantity > sellable_shares:
                return _check_sell_shares(held_quantity, sellable_shares, snapshot)
            return _make_check(
                ExecutionCheckStatus.BLOCKED,
                "账户持仓估值或行情不完整，组合总权益未知，无法确认清仓约束",
                snapshot=snapshot,
                required_reduction_shares=held_quantity,
                sellable_shares=sellable_shares,
            )
        reason = (
            "持仓标的行情价格未知，无法测算目标仓位调整"
            if not price_ready
            else "账户持仓行情或有效日期不完整，组合总权益未知，无法准确测算仓位调整"
        )
        return _make_check(
            ExecutionCheckStatus.BLOCKED,
            reason,
            snapshot=snapshot,
            sellable_shares=sellable_shares if held_quantity > 0 else None,
        )

    assert snapshot.total_equity is not None
    if snapshot.total_equity <= 0:
        return _make_check(
            ExecutionCheckStatus.BLOCKED,
            "账户总权益为零或非正数，无法按比例调仓",
            snapshot=snapshot,
            sellable_shares=sellable_shares if held_quantity > 0 else None,
        )

    assert held_market_value is not None
    target_market_val = quantize_8(snapshot.total_equity * target_pct / Decimal(100))

    if target_market_val > held_market_value:
        required_cash = quantize_8(target_market_val - held_market_value)
        if required_cash > snapshot.cash:
            return _make_check(
                ExecutionCheckStatus.BLOCKED,
                f"增配所需资金 ({required_cash:,.2f} 元) 超出账户可用现金 ({snapshot.cash:,.2f} 元)",
                snapshot=snapshot,
                required_cash=required_cash,
            )
        return _make_check(
            ExecutionCheckStatus.PASSED,
            f"增配资金校验通过: 所需资金 {required_cash:,.2f} 元 <= 可用现金 {snapshot.cash:,.2f} 元",
            snapshot=snapshot,
            required_cash=required_cash,
        )

    if target_market_val < held_market_value:
        if target_pct == 0:
            required_shares = held_quantity
        else:
            assert pos_px is not None
            reduction_amt = held_market_value - target_market_val
            with decimal.localcontext() as ctx:
                ctx.prec = 38
                ctx.rounding = decimal.ROUND_HALF_UP
                required_shares = int((reduction_amt / pos_px).to_integral_value(rounding=ROUND_HALF_UP))
            required_shares = min(required_shares, held_quantity)
        return _check_sell_shares(required_shares, sellable_shares, snapshot)

    return _make_check(
        ExecutionCheckStatus.PASSED,
        "目标仓位与当前持仓一致，无需调整资金或股数",
        snapshot=snapshot,
        sellable_shares=sellable_shares,
    )


def check_aggregate_cash_constraints(
    reports: list[ArbitrationResult],
    available_cash: Decimal,
) -> None:
    """多标的同时增配时合并校验总资金占用，超限则统一标为阻断。"""
    if not reports:
        return

    latest_by_code = {r.stock_code: r for r in reports}
    buying_reports: list[ArbitrationResult] = []
    total_cash_needed = Decimal(0)

    for r in latest_by_code.values():
        chk = r.execution_check
        if (
            chk is not None
            and chk.status == ExecutionCheckStatus.PASSED
            and chk.required_cash is not None
            and chk.required_cash > 0
        ):
            buying_reports.append(r)
            total_cash_needed += chk.required_cash

    if total_cash_needed > available_cash:
        for r in buying_reports:
            assert r.execution_check is not None
            r.execution_check.status = ExecutionCheckStatus.BLOCKED
            r.execution_check.reasons.insert(
                0,
                f"多标的合并增配所需总资金 ({total_cash_needed:,.2f} 元) 超出账户可用现金 ({available_cash:,.2f} 元)",
            )
