"""FinArbiter 实时模拟实盘周度真实行情撮合与账本记账脚本。

根据已完结交易日的真实日 K 线行情，按与 PortfolioSimulator 一致的规则
（开盘底仓保护上限、当周 GTC 限价、T+1、100 股整手、涨跌停拦截、日频止损保护、
无盘中强制止盈）逐日撮合各策略臂本周委托计划，幂等写入对应 SIMULATION 账本，
并汇总多臂累计净值对比报告。
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import uuid
from datetime import UTC, date, datetime, time, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import select

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from eval.simulator import HoldingLot, PortfolioSimulator, calculate_fees
from fin_arbiter.core.database import get_session_factory
from fin_arbiter.records.accounts import record_entries
from fin_arbiter.records.context import resolve_account_binding
from fin_arbiter.records.models import LedgerEntry
from fin_arbiter.records.schema import (
    LedgerEntryCreateRequest,
    LedgerEntryKind,
    RecordEntriesRequest,
)
from fin_arbiter.research.data.market_data import (
    fetch_daily_kline,
    fetch_index_daily_kline,
)

SHANGHAI_TZ = timezone(timedelta(hours=8))
DEFAULT_LIVE_ROOT = _REPO_ROOT / "eval_runs" / "live_paper_2026Q4"
ALL_STRATEGY_ARMS = ("quant_only", "baseline_a_single_llm", "full_memory_off", "full_memory_on")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("settle_live_week")


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _extract_start_date(week_label: str) -> date:
    m = re.search(r"(\d{4}-\d{2}-\d{2})", week_label)
    if not m:
        raise ValueError(f"无法从 week_label={week_label!r} 提取 YYYY-MM-DD，请显式传入 --start-date")
    return date.fromisoformat(m.group(1))


def _limit_ratio(stock_code: str) -> float:
    if stock_code.startswith(("30", "68")):
        return 0.20
    if stock_code.startswith(("8", "4", "92")):
        return 0.30
    return 0.10


def _df_to_bars(df: pd.DataFrame | None, stock_code: str) -> dict[date, dict[str, float]]:
    if df is None or df.empty:
        return {}
    rows: list[tuple[date, dict[str, float]]] = []
    for _, row in df.iterrows():
        raw_d = row.get("date")
        if raw_d is None:
            continue
        td = date.fromisoformat(str(raw_d)[:10])
        rows.append(
            (
                td,
                {
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                },
            )
        )
    rows.sort(key=lambda item: item[0])
    ratio = _limit_ratio(stock_code)
    result: dict[date, dict[str, float]] = {}
    prev_close: float | None = None
    for td, b in rows:
        base = prev_close if (prev_close is not None and prev_close > 0) else b["open"]
        result[td] = {
            **b,
            "limit_up": round(base * (1.0 + ratio), 2),
            "limit_down": round(base * (1.0 - ratio), 2),
        }
        prev_close = b["close"]
    return result


def _filter_closed_trading_days(
    all_dates: list[date],
    start_date: date,
    end_date: date,
    now_cst: datetime,
) -> list[date]:
    today = now_cst.date()
    market_closed_today = now_cst.time() >= time(15, 5)
    out: list[date] = []
    for td in sorted(set(all_dates)):
        if td < start_date or td > end_date:
            continue
        if td > today:
            continue
        if td == today and not market_closed_today:
            continue
        out.append(td)
    return out


def _make_idempotency_note(
    week_label: str,
    arm: str,
    trade_date: str,
    side: str,
    stock_code: str,
    reason: str,
) -> str:
    return f"live_settle:{week_label}:{arm}:{trade_date}:{side}:{stock_code}:{reason}"


def _build_simulator_from_binding(
    binding: Any,
    trading_days: list[date],
    bars: dict[str, dict[date, dict[str, float]]],
    prior_orders: dict[str, dict[str, Any]],
) -> PortfolioSimulator:
    snap = binding.snapshot
    sim = PortfolioSimulator(
        initial_cash=Decimal(str(snap.cash)),
        max_holdings=5,
        trading_days=trading_days,
        bars=bars,
    )
    earliest_day = trading_days[0] if trading_days else date.today()
    for pos in snap.positions:
        meta = prior_orders.get(pos.stock_code, {})
        sim.holdings[pos.stock_code] = HoldingLot(
            stock_code=pos.stock_code,
            shares=int(pos.quantity),
            total_cost=Decimal(str(pos.remaining_total_cost)),
            acquired_date=earliest_day - timedelta(days=1),
            stop_loss_price=meta.get("stop_loss_price"),
            target_profit_price=meta.get("target_profit_price"),
            last_close=float(pos.current_price) if pos.current_price is not None else float(pos.average_cost),
        )
    # 修正期初总权益基准，确保日度净值以总权益而非仅现金起算
    init_eq = float(sim.total_equity(earliest_day - timedelta(days=1)))
    sim.initial_cash = Decimal(str(round(init_eq, 2)))
    sim._prev_equity = init_eq
    return sim


def _load_existing_notes(account_id: uuid.UUID) -> set[str]:
    with get_session_factory()() as session:
        notes = session.execute(
            select(LedgerEntry.note).where(
                LedgerEntry.account_id == account_id,
                LedgerEntry.note.is_not(None),
            )
        ).scalars().all()
    return {str(n) for n in notes if n}


def _update_comparison_summary(live_root: Path) -> None:
    week_dirs = sorted(
        p for p in live_root.iterdir() if p.is_dir() and (p / "settlement_result.json").exists()
    )
    if not week_dirs:
        return

    all_weeks: list[dict[str, Any]] = []
    latest_by_arm: dict[str, dict[str, Any]] = {}
    bench_nav = 1.0
    for wd in week_dirs:
        sr = json.loads((wd / "settlement_result.json").read_text(encoding="utf-8"))
        all_weeks.append(
            {
                "week_label": sr["week_label"],
                "start_date": sr["start_date"],
                "end_date": sr["end_date"],
                "closed_days": sr["closed_days"],
                "dry_run": sr.get("dry_run", False),
                "csi300_week_return_pct": sr.get("csi300", {}).get("week_return_pct"),
                "arms": {
                    arm: {
                        "week_return_pct": info.get("week_return_pct"),
                        "ending_equity": info.get("ending_equity"),
                        "filled_trades": info.get("filled_trades_count", 0),
                        "recorded_entries": info.get("recorded_entries_count", 0),
                    }
                    for arm, info in sr.get("arms", {}).items()
                },
            }
        )
        c_ret = sr.get("csi300", {}).get("week_return_pct")
        if c_ret is not None and not sr.get("dry_run", False):
            bench_nav *= 1.0 + float(c_ret) / 100.0
        for arm, info in sr.get("arms", {}).items():
            latest_by_arm[arm] = info

    bench_total_pct = round((bench_nav - 1.0) * 100.0, 2)
    comparison: dict[str, Any] = {
        "updated_at_cst": datetime.now(SHANGHAI_TZ).isoformat(),
        "weeks_settled": len(all_weeks),
        "csi300_total_return_pct": bench_total_pct,
        "arms": {},
        "weekly_history": all_weeks,
    }
    lines = [
        "# FinArbiter 实时模拟实盘多臂累计对比报告",
        "",
        f"- 更新时间（北京时间）：`{datetime.now(SHANGHAI_TZ).strftime('%Y-%m-%d %H:%M:%S')}`",
        f"- 已结算周数：`{len(all_weeks)}` | 沪深 300 累计收益：`{bench_total_pct:+.2f}%`",
        "",
        "| 策略臂 | 期末权益 | 累计收益率 | 超额收益(vs沪深300) | 持仓只数 | 最新现金占比 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in ALL_STRATEGY_ARMS:
        info = latest_by_arm.get(arm)
        if not info:
            continue
        eq = float(info.get("ending_equity") or 1_000_000.0)
        tot_ret = round((eq / 1_000_000.0 - 1.0) * 100.0, 2)
        excess = round(tot_ret - bench_total_pct, 2)
        holdings_cnt = len(info.get("ending_holdings") or {})
        cash_pct = round(float(info.get("ending_cash") or 0.0) / eq * 100.0, 1) if eq > 0 else 0.0
        comparison["arms"][arm] = {
            "ending_equity": round(eq, 2),
            "total_return_pct": tot_ret,
            "excess_return_pct": excess,
            "holdings_count": holdings_cnt,
            "cash_pct": cash_pct,
        }
        lines.append(
            f"| `{arm}` | ¥{eq:,.2f} | {tot_ret:+.2f}% | {excess:+.2f}% | {holdings_cnt} | {cash_pct:.1f}% |"
        )

    lines.extend(["", "## 周度明细", ""])
    for w in all_weeks:
        dry_tag = " [DRY-RUN]" if w["dry_run"] else ""
        c_ret = w["csi300_week_return_pct"]
        c_str = f"{c_ret:+.2f}%" if c_ret is not None else "—"
        lines.append(
            f"- `{w['week_label']}`{dry_tag}（{len(w['closed_days'])} 个已收盘日）：沪深300 `{c_str}` | "
            + " | ".join(
                f"`{a}`: {v['week_return_pct']:+.2f}% ({v['filled_trades']}笔)"
                if v.get("week_return_pct") is not None
                else f"`{a}`: —"
                for a, v in w["arms"].items()
            )
        )
    lines.append("")

    _write_json(live_root / "live_comparison_summary.json", comparison)
    (live_root / "live_comparison_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="FinArbiter 实时模拟实盘周度撮合与记账")
    parser.add_argument("--week-label", required=True)
    parser.add_argument("--start-date", default="")
    parser.add_argument("--end-date", default="")
    parser.add_argument("--live-root", default=str(DEFAULT_LIVE_ROOT))
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    now_cst = datetime.now(SHANGHAI_TZ)
    live_root = Path(args.live_root)
    week_dir = live_root / args.week_label
    arms_dir = week_dir / "arms"
    if not arms_dir.exists():
        raise FileNotFoundError(f"未找到多臂委托目录: {arms_dir}")

    start_date = date.fromisoformat(args.start_date) if args.start_date else _extract_start_date(args.week_label)
    end_date = date.fromisoformat(args.end_date) if args.end_date else (start_date + timedelta(days=4))

    arm_payloads: dict[str, dict[str, Any]] = {}
    all_codes: set[str] = set()
    for arm in ALL_STRATEGY_ARMS:
        p = arms_dir / f"{arm}.json"
        if not p.exists():
            continue
        payload = json.loads(p.read_text(encoding="utf-8"))
        arm_payloads[arm] = payload
        for o in payload.get("execution_orders") or []:
            if o.get("stock_code"):
                all_codes.add(str(o["stock_code"]))
        for h in (payload.get("account_summary") or {}).get("holdings") or []:
            if h.get("stock_code"):
                all_codes.add(str(h["stock_code"]))

    if not arm_payloads:
        raise RuntimeError(f"目录 {arms_dir} 下无任何策略臂留档文件")

    # 拉取沪深 300 指数日线确定已收盘交易日
    idx_df = fetch_index_daily_kline("sh000300", days=60)
    idx_bars = _df_to_bars(idx_df, "000300")
    closed_days = _filter_closed_trading_days(list(idx_bars.keys()), start_date, end_date, now_cst)

    bars_map: dict[str, dict[date, dict[str, float]]] = {}
    for code in sorted(all_codes):
        try:
            bars_map[code] = _df_to_bars(fetch_daily_kline(code, days=60, adjust=""), code)
        except Exception as exc:
            logger.warning("拉取 %s 日线失败: %s", code, exc)
            bars_map[code] = {}

    if not closed_days:
        logger.info(
            "区间 [%s, %s] 尚无已完结收盘交易日（当前北京时间 %s），不写入任何账本分录",
            start_date,
            end_date,
            now_cst.strftime("%Y-%m-%d %H:%M:%S"),
        )
        _write_json(
            week_dir / "settlement_result.json",
            {
                "week_label": args.week_label,
                "start_date": start_date.isoformat(),
                "end_date": end_date.isoformat(),
                "dry_run": args.dry_run,
                "closed_days": [],
                "status": "NO_CLOSED_TRADING_DAYS",
                "csi300": {"week_return_pct": None, "bars": {}},
                "arms": {},
            },
        )
        return 0

    prev_idx_days = [d for d in sorted(idx_bars.keys()) if d < closed_days[0]]
    bench_base = idx_bars[prev_idx_days[-1]]["close"] if prev_idx_days else idx_bars[closed_days[0]]["open"]
    bench_end = idx_bars[closed_days[-1]]["close"]
    bench_week_ret = round(((bench_end / bench_base) - 1.0) * 100.0, 2) if bench_base > 0 else None

    settlement_arms: dict[str, Any] = {}
    for arm, payload in arm_payloads.items():
        acc_id_str = (payload.get("account_summary") or {}).get("account_id")
        if not acc_id_str:
            logger.warning("臂 %s 缺少 account_id，跳过", arm)
            continue
        acc_id = uuid.UUID(str(acc_id_str))
        binding = resolve_account_binding(account_id=str(acc_id))
        existing_notes = _load_existing_notes(acc_id)
        decision_id_map: dict[str, str] = payload.get("decision_id_map") or {}
        exec_orders = [
            o for o in (payload.get("execution_orders") or []) if o.get("side") in {"BUY", "SELL"}
        ]
        hold_meta = {
            o["stock_code"]: o
            for o in (payload.get("execution_orders") or [])
            if o.get("side") == "HOLD" and o.get("stock_code")
        }

        sim = _build_simulator_from_binding(binding, closed_days, bars_map, hold_meta)
        for idx, td in enumerate(closed_days):
            if idx == 0:
                sim.execute_rebalance_orders(td, exec_orders, gtc=True)
            else:
                sim.process_pending_buys(td)
            sim.check_intraday_exits(td)
            sim.mark_end_of_day(td)

        filled = [t for t in sim.trades if t.status == "FILLED"]
        new_entries: list[LedgerEntryCreateRequest] = []
        for tr in filled:
            note = _make_idempotency_note(args.week_label, arm, tr.trade_date, tr.side, tr.stock_code, tr.reason)
            if note in existing_notes:
                continue
            td_obj = date.fromisoformat(tr.trade_date)
            exec_time = time(9, 35) if "OPEN" in tr.reason or tr.reason.startswith("PM_") else time(14, 55)
            occ_utc = datetime.combine(td_obj, exec_time, tzinfo=SHANGHAI_TZ).astimezone(UTC)
            px = Decimal(str(round(float(tr.price or 0.0), 4)))
            fees = calculate_fees(tr.side, px, tr.shares)
            dec_id_raw = decision_id_map.get(tr.stock_code)
            dec_uuid = uuid.UUID(dec_id_raw) if dec_id_raw else None
            new_entries.append(
                LedgerEntryCreateRequest(
                    kind=LedgerEntryKind.BUY if tr.side == "BUY" else LedgerEntryKind.SELL,
                    stock_code=tr.stock_code,
                    quantity=tr.shares,
                    price=px,
                    fees=fees,
                    decision_id=dec_uuid,
                    note=note,
                    occurred_at=occ_utc,
                )
            )

        recorded_count = 0
        if new_entries and not args.dry_run:
            with get_session_factory()() as session, session.begin():
                _, _, inserted = record_entries(session, acc_id, RecordEntriesRequest(entries=new_entries))
                recorded_count = len(inserted)
            logger.info("臂 %s 写入 %d 笔真实成交分录（account=%s）", arm, recorded_count, acc_id)
        elif new_entries:
            logger.info("[DRY-RUN] 臂 %s 预计写入 %d 笔分录（account=%s）", arm, len(new_entries), acc_id)

        summary = sim.summarize()
        settlement_arms[arm] = {
            "account_id": str(acc_id),
            "week_return_pct": summary["total_return_pct"],
            "ending_equity": summary["final_equity"],
            "ending_cash": round(float(sim.cash), 2),
            "ending_holdings": summary["ending_holdings"],
            "filled_trades_count": len(filled),
            "recorded_entries_count": recorded_count,
            "trades": [t.to_dict() for t in sim.trades],
            "equity_curve": sim.equity_curve,
        }

    _write_json(
        week_dir / "settlement_result.json",
        {
            "week_label": args.week_label,
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "dry_run": args.dry_run,
            "closed_days": [d.isoformat() for d in closed_days],
            "status": "DRY_RUN" if args.dry_run else "SETTLED",
            "csi300": {
                "week_return_pct": bench_week_ret,
                "base_close": bench_base,
                "end_close": bench_end,
            },
            "arms": settlement_arms,
        },
    )
    _update_comparison_summary(live_root)
    logger.info("周度结算完成: %s (closed_days=%d, dry_run=%s)", args.week_label, len(closed_days), args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
