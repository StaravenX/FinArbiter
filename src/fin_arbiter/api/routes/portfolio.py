"""持仓与交易流水 HTTP 路由接口模块。"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.core.database import (
    DatabaseUnavailableError,
    DatabaseUnconfiguredError,
    get_db_session,
)
from fin_arbiter.core.llm import generate_structured_output
from fin_arbiter.memory.settlement import is_exchange_trading_day
from fin_arbiter.records.accounts import (
    AccountNotFoundError,
    InvalidLedgerOperationError,
    create_account,
    delete_account,
    get_account,
    get_entries,
    get_snapshot,
    list_accounts,
    record_entries,
    update_account,
)
from fin_arbiter.records.advice import build_account_valuation_snapshot
from fin_arbiter.records.fees import (
    AccountFeeConfig,
    estimate_trade_fees,
    resolve_account_fee_config,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive, LedgerEntry, ResearchArchive
from fin_arbiter.records.schema import (
    AccountEquityCurvePoint,
    AccountEquityCurveResponse,
    AccountPositionsSnapshot,
    AccountResponse,
    CandidateDecisionOption,
    CreateAccountRequest,
    LedgerEntryKind,
    LedgerEntryResponse,
    ParsedEntryDraft,
    ParseEntriesRequest,
    ParseEntriesResponse,
    QuoteHintResponse,
    RecordEntriesRequest,
    RecordEntriesResponse,
    SnapshotResponse,
    UpdateAccountRequest,
)
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    fetch_index_daily_kline,
    fetch_tencent_realtime_quote,
    is_etf_code,
    normalize_stock_code,
)
from fin_arbiter.research.screener import QuantScreenerEngine

logger = logging.getLogger(__name__)
_SHANGHAI_TZ = timezone(timedelta(hours=8))
_SIX_DIGITS_RE = re.compile(r"^\d{6}$")

router = APIRouter(prefix="/portfolio", tags=["Portfolio"])


@contextmanager
def _map_portfolio_errors() -> Generator[None]:
    """统一将持仓账本领域异常与数据库异常映射为标准 HTTP 状态码。"""
    try:
        yield
    except AccountNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except InvalidLedgerOperationError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except (DatabaseUnconfiguredError, DatabaseUnavailableError, SQLAlchemyError) as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="数据库服务不可用",
        ) from exc


def get_portfolio_db() -> Generator[Session]:
    """提供数据库会话，并在初始化阶段将数据库异常映射为 503。"""
    with _map_portfolio_errors():
        yield from get_db_session()


@router.post("/accounts", response_model=ApiResponse[AccountResponse])
def create_account_endpoint(
    request: CreateAccountRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AccountResponse]:
    """创建投资组合账户。"""
    with _map_portfolio_errors(), session.begin():
        data = AccountResponse.model_validate(create_account(session, request))
    return ApiResponse(data=data)


@router.get("/accounts", response_model=ApiResponse[list[AccountResponse]])
def list_accounts_endpoint(
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[list[AccountResponse]]:
    """查询全部投资组合账户。"""
    with _map_portfolio_errors():
        accounts = list_accounts(session)
    return ApiResponse(data=[AccountResponse.model_validate(acc) for acc in accounts])


@router.patch("/accounts/{account_id}", response_model=ApiResponse[AccountResponse])
def update_account_endpoint(
    account_id: uuid.UUID,
    request: UpdateAccountRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[AccountResponse]:
    """更新投资组合账户名称或自定义交易费率配置。"""
    with _map_portfolio_errors(), session.begin():
        data = AccountResponse.model_validate(update_account(session, account_id, request))
    return ApiResponse(data=data)


@router.delete("/accounts/{account_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_account_endpoint(
    account_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> Response:
    """删除投资组合账户及其名下全部分录流水（不影响已归档研报）。"""
    with _map_portfolio_errors(), session.begin():
        delete_account(session, account_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/accounts/{account_id}/snapshot", response_model=ApiResponse[SnapshotResponse])
def get_snapshot_endpoint(
    account_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
    as_of: Annotated[datetime | None, Query(description="可选业务事实截止时间")] = None,
) -> ApiResponse[SnapshotResponse]:
    """获取账户持仓与资金快照。"""
    with _map_portfolio_errors():
        snapshot = get_snapshot(session, account_id, as_of=as_of)
    return ApiResponse(data=snapshot)


def _extract_decision_price_level(payload: dict | None, key: str) -> Decimal | None:
    raw = ((payload or {}).get("decision") or {}).get(key)
    if raw is None:
        return None
    try:
        val = Decimal(str(raw)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return val if val > 0 else None
    except Exception:
        return None


def _load_candidate_decisions_by_code(
    session: Session,
    stock_codes: list[str],
    per_code_limit: int = 8,
) -> dict[str, list[CandidateDecisionOption]]:
    codes = list(dict.fromkeys(c for c in stock_codes if c))
    if not codes:
        return {}
    rows = session.execute(
        select(DecisionArchive, ResearchArchive.completed_at)
        .outerjoin(ResearchArchive, DecisionArchive.research_id == ResearchArchive.id)
        .where(DecisionArchive.stock_code.in_(codes))
        .order_by(ResearchArchive.completed_at.desc(), DecisionArchive.ordinal.asc())
        .limit(max(20, len(codes) * per_code_limit))
    ).all()

    grouped: dict[str, list[CandidateDecisionOption]] = {c: [] for c in codes}
    for dec, completed_at in rows:
        bucket = grouped.setdefault(dec.stock_code, [])
        if len(bucket) >= per_code_limit:
            continue
        bucket.append(
            CandidateDecisionOption(
                id=dec.id,
                stock_code=dec.stock_code,
                rating=dec.rating,
                completed_at=completed_at,
                stop_loss_price=_extract_decision_price_level(dec.report_payload, "stop_loss_price"),
                target_profit_price=_extract_decision_price_level(dec.report_payload, "target_profit_price"),
            )
        )
    return grouped


def _attach_position_risk_alerts(
    session: Session,
    valuation: AccountPositionsSnapshot,
) -> AccountPositionsSnapshot:
    """为持仓估值附加最近一次研判的止损/止盈参考位与触发预警。"""
    if not valuation.positions:
        return valuation
    codes = [p.stock_code for p in valuation.positions]
    candidates = _load_candidate_decisions_by_code(session, codes, per_code_limit=1)
    for pos in valuation.positions:
        opts = candidates.get(pos.stock_code) or []
        if not opts:
            continue
        latest = opts[0]
        pos.latest_decision_id = latest.id
        pos.latest_decision_rating = latest.rating
        pos.latest_decision_at = latest.completed_at
        pos.stop_loss_price = latest.stop_loss_price
        pos.target_profit_price = latest.target_profit_price

        px = pos.current_price
        if px is None or px <= 0:
            continue
        sl = latest.stop_loss_price
        tp = latest.target_profit_price
        if sl is not None and px <= sl:
            gap_pct = ((px - sl) / sl) * Decimal(100)
            pos.risk_alert_level = "STOP_LOSS_BREACHED"
            pos.risk_alert_message = f"已跌破止损位 ¥{sl:.2f}（{gap_pct:.1f}%）"
        elif sl is not None and px <= sl * Decimal("1.02"):
            gap_pct = ((px - sl) / sl) * Decimal(100)
            pos.risk_alert_level = "STOP_LOSS_NEAR"
            pos.risk_alert_message = f"临近止损位 ¥{sl:.2f}（距止损 +{gap_pct:.1f}%）"
        elif tp is not None and px >= tp:
            gap_pct = ((px - tp) / tp) * Decimal(100)
            pos.risk_alert_level = "TARGET_PROFIT_HIT"
            pos.risk_alert_message = f"已达目标止盈位 ¥{tp:.2f}（+{gap_pct:.1f}%）"
        elif tp is not None and px >= tp * Decimal("0.98"):
            gap_pct = ((tp - px) / tp) * Decimal(100)
            pos.risk_alert_level = "TARGET_PROFIT_NEAR"
            pos.risk_alert_message = f"接近目标位 ¥{tp:.2f}（差 {gap_pct:.1f}%）"
    return valuation


def _compute_account_equity_curve(
    account_id: uuid.UUID,
    entries: list[LedgerEntry],
    *,
    days: int = 90,
) -> AccountEquityCurveResponse:
    """基于不可变流水与历史日线动态计算每日收盘净值与时间加权收益（无需每日开机快照）。"""
    reversed_ids = {
        e.reverses_entry_id
        for e in entries
        if e.kind == LedgerEntryKind.REVERSAL.value and e.reverses_entry_id is not None
    }
    active_entries = [
        e
        for e in sorted(entries, key=lambda item: (item.sequence, item.id))
        if e.kind != LedgerEntryKind.REVERSAL.value and e.id not in reversed_ids
    ]
    if not active_entries:
        return AccountEquityCurveResponse(account_id=account_id)

    today_cn = datetime.now(_SHANGHAI_TZ).date()
    entries_by_day: dict[date, list[LedgerEntry]] = {}
    stock_codes: set[str] = set()
    first_day: date | None = None

    for e in active_entries:
        occ_utc = ensure_utc(e.occurred_at) or e.occurred_at
        d_cn = occ_utc.astimezone(_SHANGHAI_TZ).date()
        entries_by_day.setdefault(d_cn, []).append(e)
        if first_day is None or d_cn < first_day:
            first_day = d_cn
        if e.stock_code:
            stock_codes.add(e.stock_code)

    assert first_day is not None
    end_day = max(first_day, today_cn)
    span_cal = max(30, (end_day - first_day).days + 20)

    # 拉取涉及股票与沪深300历史日线收盘价
    close_maps: dict[str, dict[str, float]] = {}
    for code in sorted(stock_codes):
        try:
            df = fetch_daily_kline(code, days=min(span_cal, 365), adjust="")
            if df is not None and not df.empty:
                close_maps[code] = {
                    str(row["date"])[:10]: float(row["close"])
                    for _, row in df.iterrows()
                    if row.get("close") is not None and float(row["close"]) > 0
                }
        except Exception as exc:
            logger.debug("账户净值曲线获取 %s 日线失败: %s", code, exc)

    bench_map: dict[str, float] = {}
    try:
        idx_df = fetch_index_daily_kline("sh000300", days=min(span_cal, 365))
        if idx_df is not None and not idx_df.empty:
            bench_map = {
                str(row["date"])[:10]: float(row["close"])
                for _, row in idx_df.iterrows()
                if row.get("close") is not None and float(row["close"]) > 0
            }
    except Exception as exc:
        logger.debug("账户净值曲线获取沪深300日线失败: %s", exc)

    # 逐自然日应用流水，并在每个交易日收盘按当日收盘价记一次资产点
    cash = 0.0
    shares: dict[str, int] = {}
    cost_basis: dict[str, float] = {}
    last_known_price: dict[str, float] = {}
    pending_flow = 0.0

    nav = 1.0
    peak_nav = 1.0
    max_dd = 0.0
    prev_equity: float | None = None
    bench_base: float | None = None
    last_bench_close: float | None = None

    all_points: list[AccountEquityCurvePoint] = []
    cur = first_day
    while cur <= end_day:
        day_entries = entries_by_day.get(cur) or []
        for e in day_entries:
            kind = e.kind
            amt = float(e.amount or 0)
            px = float(e.price or 0)
            qty = int(e.quantity or 0)
            fee = float(e.fees or 0)
            code = e.stock_code or ""

            if kind == LedgerEntryKind.DEPOSIT.value:
                cash += amt
                pending_flow += amt
            elif kind == LedgerEntryKind.WITHDRAW.value:
                cash -= amt
                pending_flow -= amt
            elif kind == LedgerEntryKind.OPENING_POSITION.value and code and qty > 0:
                shares[code] = shares.get(code, 0) + qty
                cost_basis[code] = cost_basis.get(code, 0.0) + px * qty
                if px > 0:
                    last_known_price[code] = px
                pending_flow += px * qty
            elif kind == LedgerEntryKind.BUY.value and code and qty > 0:
                total_spend = px * qty + fee
                cash -= total_spend
                shares[code] = shares.get(code, 0) + qty
                cost_basis[code] = cost_basis.get(code, 0.0) + total_spend
                if px > 0:
                    last_known_price[code] = px
            elif kind == LedgerEntryKind.SELL.value and code and qty > 0:
                prev_qty = shares.get(code, 0)
                if prev_qty > 0:
                    sell_ratio = min(1.0, qty / prev_qty)
                    cost_basis[code] = max(0.0, cost_basis.get(code, 0.0) * (1.0 - sell_ratio))
                    shares[code] = max(0, prev_qty - qty)
                    if shares[code] == 0:
                        shares.pop(code, None)
                        cost_basis.pop(code, None)
                cash += px * qty - fee
                if px > 0:
                    last_known_price[code] = px
            elif kind == LedgerEntryKind.DIVIDEND.value:
                cash += amt
            elif kind == LedgerEntryKind.FEE.value:
                cash -= amt

        d_str = cur.isoformat()
        if is_exchange_trading_day(cur):
            mv = 0.0
            for code, qty in shares.items():
                day_close = (close_maps.get(code) or {}).get(d_str)
                if day_close is not None:
                    last_known_price[code] = day_close
                ref_px = last_known_price.get(code)
                if ref_px is None and qty > 0:
                    ref_px = cost_basis.get(code, 0.0) / qty
                mv += qty * (ref_px or 0.0)

            equity = max(0.0, cash + mv)
            if prev_equity is not None and prev_equity > 1e-6:
                daily_ret = (equity - pending_flow - prev_equity) / prev_equity
                daily_ret = max(-0.99, daily_ret)
                nav *= 1.0 + daily_ret
            prev_equity = equity
            pending_flow = 0.0

            peak_nav = max(peak_nav, nav)
            dd = ((nav - peak_nav) / peak_nav) * 100.0 if peak_nav > 0 else 0.0
            max_dd = min(max_dd, dd)

            if d_str in bench_map:
                last_bench_close = bench_map[d_str]
                if bench_base is None:
                    bench_base = last_bench_close
            bench_ret = (
                round(((last_bench_close / bench_base) - 1.0) * 100.0, 2)
                if bench_base and last_bench_close
                else None
            )

            all_points.append(
                AccountEquityCurvePoint(
                    trade_date=d_str,
                    total_equity=round(equity, 2),
                    cash=round(cash, 2),
                    market_value=round(mv, 2),
                    cum_return_pct=round((nav - 1.0) * 100.0, 2),
                    benchmark_return_pct=bench_ret,
                    drawdown_pct=round(dd, 2),
                )
            )
        cur += timedelta(days=1)

    if days > 0 and len(all_points) > days:
        points = all_points[-days:]
        # 截取窗口后重新归零窗口起点，方便查看近 N 日表现
        base_nav = 1.0 + points[0].cum_return_pct / 100.0
        base_bench = (
            1.0 + points[0].benchmark_return_pct / 100.0
            if points[0].benchmark_return_pct is not None
            else None
        )
        win_peak = 1.0
        win_max_dd = 0.0
        rebased: list[AccountEquityCurvePoint] = []
        for pt in points:
            cur_nav = (1.0 + pt.cum_return_pct / 100.0) / base_nav if base_nav > 0 else 1.0
            win_peak = max(win_peak, cur_nav)
            w_dd = ((cur_nav - win_peak) / win_peak) * 100.0 if win_peak > 0 else 0.0
            win_max_dd = min(win_max_dd, w_dd)
            w_bench = (
                round((((1.0 + pt.benchmark_return_pct / 100.0) / base_bench) - 1.0) * 100.0, 2)
                if base_bench and base_bench > 0 and pt.benchmark_return_pct is not None
                else None
            )
            rebased.append(
                pt.model_copy(
                    update={
                        "cum_return_pct": round((cur_nav - 1.0) * 100.0, 2),
                        "benchmark_return_pct": w_bench,
                        "drawdown_pct": round(w_dd, 2),
                    }
                )
            )
        points = rebased
        max_dd = win_max_dd
    else:
        points = all_points

    if not points:
        return AccountEquityCurveResponse(account_id=account_id)

    total_ret = points[-1].cum_return_pct
    bench_final = points[-1].benchmark_return_pct
    excess = round(total_ret - bench_final, 2) if bench_final is not None else None
    return AccountEquityCurveResponse(
        account_id=account_id,
        start_date=points[0].trade_date,
        end_date=points[-1].trade_date,
        trading_days=len(points),
        total_return_pct=total_ret,
        benchmark_return_pct=bench_final,
        excess_return_pct=excess,
        max_drawdown_pct=round(max_dd, 2),
        points=points,
    )


@router.get(
    "/accounts/{account_id}/valuation",
    response_model=ApiResponse[AccountPositionsSnapshot],
)
async def get_valuation_endpoint(
    account_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
    as_of: Annotated[datetime | None, Query(description="可选业务事实截止时间")] = None,
) -> ApiResponse[AccountPositionsSnapshot]:
    """拉取最新行情并计算账户实时市值、浮动盈亏、仓位占比与止损止盈风控预警。"""
    with _map_portfolio_errors():
        account = get_account(session, account_id)
        entries = get_entries(session, account_id)
        valuation = await asyncio.to_thread(
            build_account_valuation_snapshot,
            account,
            entries,
            as_of=as_of,
        )
        valuation = _attach_position_risk_alerts(session, valuation)
    return ApiResponse(data=valuation)


@router.get(
    "/accounts/{account_id}/equity-curve",
    response_model=ApiResponse[AccountEquityCurveResponse],
)
async def get_equity_curve_endpoint(
    account_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
    days: Annotated[int, Query(ge=0, le=365, description="返回最近交易日数，0 表示全部历史")] = 90,
) -> ApiResponse[AccountEquityCurveResponse]:
    """基于账本不可变流水与历史日线动态核算账户收盘净值曲线与沪深300对比。"""
    with _map_portfolio_errors():
        get_account(session, account_id)
        entries = get_entries(session, account_id)
        curve = await asyncio.to_thread(
            _compute_account_equity_curve,
            account_id,
            entries,
            days=days,
        )
    return ApiResponse(data=curve)


@router.get(
    "/accounts/{account_id}/entries",
    response_model=ApiResponse[list[LedgerEntryResponse]],
)
def get_entries_endpoint(
    account_id: uuid.UUID,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[list[LedgerEntryResponse]]:
    """获取账户按序号升序排列的分录流水。"""
    with _map_portfolio_errors():
        entries = get_entries(session, account_id)
    return ApiResponse(data=[LedgerEntryResponse.model_validate(e) for e in entries])


@router.post(
    "/accounts/{account_id}/entries",
    response_model=ApiResponse[RecordEntriesResponse],
)
def record_entries_endpoint(
    account_id: uuid.UUID,
    request: RecordEntriesRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[RecordEntriesResponse]:
    """原子记录一笔或多笔账本分录。"""
    with _map_portfolio_errors(), session.begin():
        version_before, version_after, entries = record_entries(session, account_id, request)
        data = RecordEntriesResponse(
            account_id=account_id,
            version_before=version_before,
            version_after=version_after,
            entries=[LedgerEntryResponse.model_validate(e) for e in entries],
        )
    return ApiResponse(data=data)


def _lookup_stock_hint(raw_code: str) -> QuoteHintResponse:
    code = normalize_stock_code(raw_code)
    stock_name: str | None = None
    latest_price: Decimal | None = None
    trade_date: str | None = None
    price_quant = Decimal("0.001") if is_etf_code(code) else Decimal("0.01")

    try:
        df = fetch_daily_kline(code, days=10)
        if not df.empty:
            last = df.iloc[-1]
            latest_price = Decimal(str(last["close"])).quantize(
                price_quant, rounding=ROUND_HALF_UP
            )
            trade_date = str(last["date"])
    except Exception as exc:
        logger.debug("读取 %s 最新参考价失败: %s", code, exc)

    try:
        matches = QuantScreenerEngine().resolve_stock_code(code, limit=1)
        if matches:
            stock_name = str(matches[0].get("stock_name") or "").strip() or None
            if latest_price is None and matches[0].get("current_price") is not None:
                latest_price = Decimal(str(matches[0]["current_price"])).quantize(
                    price_quant, rounding=ROUND_HALF_UP
                )
    except Exception as exc:
        logger.debug("查询 %s 标的名称失败: %s", code, exc)

    if stock_name is None and is_etf_code(code):
        quote = fetch_tencent_realtime_quote(code)
        if quote:
            stock_name = str(quote.get("stock_name") or "").strip() or None
            if latest_price is None and quote.get("current_price"):
                latest_price = Decimal(str(quote["current_price"])).quantize(
                    price_quant, rounding=ROUND_HALF_UP
                )

    return QuoteHintResponse(
        stock_code=code,
        stock_name=stock_name,
        latest_price=latest_price,
        trade_date=trade_date,
    )


class _LlmEntryItem(BaseModel):
    kind: str = Field(description="DEPOSIT, WITHDRAW, OPENING_POSITION, BUY, SELL")
    stock_code: str | None = Field(default=None, description="6位股票代码")
    stock_name: str | None = Field(default=None, description="股票中文简称")
    price: float | None = Field(default=None, description="成交单价或期初成本价")
    quantity: int | None = Field(default=None, description="成交股数（1手=100股）")
    amount: float | None = Field(default=None, description="资金金额（仅 DEPOSIT/WITHDRAW）")
    fees: float | None = Field(default=None, description="明确给出的手续费/税费总计，未提及则为 null")
    occurred_at: str | None = Field(default=None, description="ISO 8601 时间字符串，如 2026-12-28T14:30:00+08:00")
    note: str | None = Field(default=None, description="备注说明")


class _LlmEntryBatch(BaseModel):
    entries: list[_LlmEntryItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _parse_occurred_at(raw: str | None) -> datetime | None:
    if not raw or not raw.strip():
        return None
    text = raw.strip()
    if len(text) == 10:
        text = f"{text}T15:00:00+08:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=_SHANGHAI_TZ)
    return dt.astimezone(UTC)


def _parse_entries_from_text(
    text: str,
    images: list[str] | None = None,
    fee_config: AccountFeeConfig | None = None,
) -> ParseEntriesResponse:
    now_cn = datetime.now(_SHANGHAI_TZ)
    system_prompt = (
        "你是股票持仓账本分录解析器。根据用户提供的自然语言描述、券商交割单文本或券商持仓/成交截图，"
        "提取为结构化分录列表。\n"
        f"当前北京时间：{now_cn.strftime('%Y-%m-%d %H:%M:%S')}。\n"
        "字段契约：\n"
        "- kind 取值：DEPOSIT（入金）、WITHDRAW（出金）、OPENING_POSITION（期初持仓）、BUY（买入）、SELL（卖出）。\n"
        "- 若图片为券商账户当前持仓汇总页，每只持仓提取为 OPENING_POSITION（价格取成本价，数量取持仓股数），若同时显示可用资金可另提取为 DEPOSIT。\n"
        "- 若图片或文本为成交/交割记录，按方向提取为 BUY 或 SELL。\n"
        "- BUY / SELL / OPENING_POSITION 需要 stock_code（或 stock_name）、price、quantity；1手等于100股。\n"
        "- DEPOSIT / WITHDRAW 需要 amount。\n"
        "- 若包含相对日期（如今天、昨天），基于当前北京时间换算为 ISO 8601 时间。\n"
        "- 若未提及手续费，fees 填 null；若信息缺失或存在歧义，将说明写入 warnings。"
    )
    effective_prompt = (
        text.strip()
        if text.strip()
        else "请识别上传的券商持仓或交割单截图中的所有持仓、资金与成交明细。"
    )
    batch = generate_structured_output(
        system_prompt=system_prompt,
        user_prompt=effective_prompt,
        response_model=_LlmEntryBatch,
        temperature=0.0,
        image_urls=images or None,
    )

    screener = QuantScreenerEngine()
    drafts: list[ParsedEntryDraft] = []
    warnings = list(batch.warnings)

    for idx, item in enumerate(batch.entries, start=1):
        raw_kind = item.kind.strip().upper()
        if raw_kind not in {"DEPOSIT", "WITHDRAW", "OPENING_POSITION", "BUY", "SELL"}:
            warnings.append(f"第 {idx} 条类型 {item.kind} 无法识别，已跳过")
            continue
        kind = LedgerEntryKind(raw_kind)

        stock_code: str | None = None
        stock_name = item.stock_name.strip() if item.stock_name else None
        if kind in {LedgerEntryKind.BUY, LedgerEntryKind.SELL, LedgerEntryKind.OPENING_POSITION}:
            candidate_code = (item.stock_code or "").strip()
            if candidate_code:
                try:
                    normalized = normalize_stock_code(candidate_code)
                    if _SIX_DIGITS_RE.match(normalized):
                        stock_code = normalized
                except ValueError:
                    stock_code = None
            if stock_code is None and stock_name:
                try:
                    found = screener.resolve_stock_code(stock_name, limit=1)
                    if found:
                        stock_code = normalize_stock_code(str(found[0]["stock_code"]))
                        stock_name = str(found[0].get("stock_name") or stock_name)
                except Exception as exc:
                    logger.debug("按名称 %s 检索代码失败: %s", stock_name, exc)
            if stock_code is None:
                warnings.append(f"第 {idx} 条未能识别股票代码，请手动补全")

        is_trade = kind in {
            LedgerEntryKind.BUY,
            LedgerEntryKind.SELL,
            LedgerEntryKind.OPENING_POSITION,
        }
        price = (
            Decimal(str(item.price)).quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)
            if is_trade and item.price is not None and item.price > 0
            else None
        )
        quantity = (
            item.quantity if is_trade and item.quantity is not None and item.quantity > 0 else None
        )
        amount = (
            Decimal(str(item.amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            if not is_trade and item.amount is not None and item.amount > 0
            else None
        )
        if item.fees is not None and item.fees >= 0:
            fees = Decimal(str(item.fees)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        elif kind in {LedgerEntryKind.BUY, LedgerEntryKind.SELL} and price and quantity:
            fees = estimate_trade_fees(kind, stock_code, price, quantity, fee_config)
        else:
            fees = Decimal(0)

        drafts.append(
            ParsedEntryDraft(
                kind=kind,
                stock_code=stock_code,
                stock_name=stock_name,
                price=price,
                quantity=quantity,
                amount=amount,
                fees=fees,
                occurred_at=_parse_occurred_at(item.occurred_at),
                note=item.note.strip() if item.note else None,
            )
        )

    return ParseEntriesResponse(entries=drafts, warnings=warnings)


@router.get("/quote-hint", response_model=ApiResponse[QuoteHintResponse])
async def get_quote_hint_endpoint(
    stock_code: Annotated[str, Query(min_length=4, max_length=16, description="6位股票代码")],
) -> ApiResponse[QuoteHintResponse]:
    """查询标的最新参考收盘价与名称，用于前端登记流水自动预填。"""
    try:
        data = await asyncio.to_thread(_lookup_stock_hint, stock_code)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    return ApiResponse(data=data)


@router.post("/parse-entries", response_model=ApiResponse[ParseEntriesResponse])
async def parse_entries_endpoint(
    request: ParseEntriesRequest,
    session: Annotated[Session, Depends(get_portfolio_db)],
) -> ApiResponse[ParseEntriesResponse]:
    """解析自然语言记账描述、交割单文本或持仓/成交截图为待确认分录草案，并匹配同标的研判档案。"""
    fee_config: AccountFeeConfig | None = None
    if request.account_id is not None:
        with _map_portfolio_errors():
            account = get_account(session, request.account_id)
            fee_config = resolve_account_fee_config(account.fee_config)

    try:
        data = await asyncio.to_thread(
            _parse_entries_from_text,
            request.text,
            request.images,
            fee_config,
        )
    except Exception as exc:
        logger.warning("解析记账内容失败: %s", exc)
        msg = str(exc)
        if request.images and any(
            kw in msg.lower() for kw in ("image", "vision", "multimodal", "content type", "unsupported")
        ):
            detail = "当前配置的普通模型不支持图片识别，请在系统设置切换多模态模型（如 Gemini / GPT-4o / Qwen-VL）后重试"
        else:
            detail = f"解析失败：{msg}"
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=detail,
        ) from exc

    trade_codes = [
        d.stock_code
        for d in data.entries
        if d.stock_code and d.kind in {LedgerEntryKind.BUY, LedgerEntryKind.SELL}
    ]
    if trade_codes:
        try:
            candidates_by_code = _load_candidate_decisions_by_code(session, trade_codes, per_code_limit=10)
            for draft in data.entries:
                if draft.stock_code and draft.kind in {LedgerEntryKind.BUY, LedgerEntryKind.SELL}:
                    opts = candidates_by_code.get(draft.stock_code) or []
                    draft.candidate_decisions = opts
                    draft.suggested_decision_id = opts[0].id if opts else None
        except Exception as exc:
            logger.debug("解析分录时匹配历史研判档案失败: %s", exc)

    return ApiResponse(data=data)
