"""历史 PIT 脱敏全市场周频回测命令行入口。"""

from __future__ import annotations

import argparse
import contextvars
import csv
import hashlib
import json
import logging
import os
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from eval.arms import (
    ALL_ARMS,
    ArmStats,
    EvalMemoryStore,
    get_or_run_masked_analysts,
    run_baseline_a_single_llm,
    run_baseline_b_analysts_only,
    run_full_finarbiter_arm,
)
from eval.pit_data import (
    build_rebalance_schedule,
    evaluate_pit_market_regime,
    fetch_pit_facts,
    load_benchmark_series,
    load_qfq_bars,
    resolve_shifted_datetime,
    screen_weekly_candidates,
    screen_weekly_candidates_dynamic,
)
from eval.simulator import PortfolioSimulator
from fin_arbiter.core.execution import (
    ExecutionContext,
    execution_context_scope,
    execution_stage_scope,
)
from fin_arbiter.research.judgement.portfolio_manager import (
    PortfolioAllocationPlan,
    PortfolioManagerAgent,
    StockVerdictInput,
    apply_volatility_stop_loss_floor,
    build_limit_buy_orders,
    enforce_portfolio_constraints,
)
from fin_arbiter.research.judgement.schema import FinalArbitrationDecision, RatingAction
from fin_arbiter.research.workflow import resolve_regime_label

logger = logging.getLogger("eval.backtest")


def _alias_for(code: str, registry: dict[str, str]) -> str:
    if code not in registry:
        used_nums = [
            int(v[3:])
            for v in registry.values()
            if isinstance(v, str) and v.startswith("STK") and v[3:].isdigit()
        ]
        next_num = (max(used_nums) + 1) if used_nums else (len(registry) + 1)
        registry[code] = f"STK{next_num:03d}"
    return registry[code]


def _decision_to_order(
    code: str,
    decision: FinalArbitrationDecision,
    is_holding: bool,
    *,
    entry_ref_price: float = 0.0,
    atr_14_pct: float | None = None,
) -> dict[str, Any] | None:
    rating = decision.rating
    if rating in {RatingAction.BUY, RatingAction.STRONG_BUY}:
        ref_px = decision.entry_price_high or entry_ref_price or decision.current_price
        safe_sl = apply_volatility_stop_loss_floor(ref_px, decision.stop_loss_price, atr_14_pct=atr_14_pct)
        return {
            "side": "BUY",
            "stock_code": code,
            "target_position_pct": decision.recommended_position_pct or 20.0,
            "entry_price_low": decision.entry_price_low,
            "entry_price_high": decision.entry_price_high,
            "stop_loss_price": safe_sl,
            "target_profit_price": decision.target_profit_price,
            "reason": f"{rating.value}",
        }
    if is_holding and rating == RatingAction.REDUCE:
        return {
            "side": "SELL",
            "stock_code": code,
            "target_position_pct": decision.recommended_position_pct or 0.0,
            "liquidate": False,
            "reason": "REDUCE",
        }
    if is_holding and rating == RatingAction.HIGH_RISK_AVOID:
        return {
            "side": "SELL",
            "stock_code": code,
            "liquidate": True,
            "reason": "HIGH_RISK_AVOID",
        }
    return None


def _update_holding_levels(
    sim: PortfolioSimulator,
    code: str,
    decision: FinalArbitrationDecision,
) -> None:
    lot = sim.holdings.get(code)
    if lot is None:
        return
    if decision.stop_loss_price is not None:
        lot.stop_loss_price = decision.stop_loss_price
    if decision.target_profit_price is not None:
        lot.target_profit_price = decision.target_profit_price


def _compute_decision_quality_metrics(
    arm: str,
    weekly_logs: list[dict[str, Any]],
    sim: PortfolioSimulator,
    bars: dict[str, dict[date, dict[str, float]]],
    bench_map: dict[date, float],
    trading_days: list[date],
    summary: dict[str, Any],
) -> dict[str, Any]:
    """计算决策命中率、排雷准确率、盈亏比、止损率、卡玛比率与后半程表现。"""
    td_index = {d: i for i, d in enumerate(trading_days)}
    mid_date = trading_days[len(trading_days) // 2] if trading_days else None

    bull_rets: list[float] = []
    bull_beat: list[bool] = []
    bull_2h_hits: list[bool] = []
    avoid_rets: list[float] = []
    avoid_under: list[bool] = []

    for wlog in weekly_logs:
        sig_str = wlog.get("signal_date")
        if not sig_str:
            continue
        sig_d = date.fromisoformat(sig_str)
        sig_idx = td_index.get(sig_d)
        if sig_idx is None or sig_idx + 1 >= len(trading_days):
            continue
        start_td = trading_days[sig_idx + 1]
        end_td = trading_days[min(sig_idx + 5, len(trading_days) - 1)]

        for act in (wlog.get("arm_actions") or {}).get(arm, []):
            code = str(act.get("code") or "")
            rating_str = str(act.get("rating") or "")
            code_bars = bars.get(code) or {}
            bar_sig = code_bars.get(sig_d)
            bar0 = code_bars.get(start_td)
            bar1 = code_bars.get(end_td)
            if not bar1:
                continue
            if bar_sig and bar_sig.get("close", 0) > 0:
                stk_ret = (float(bar1["close"]) / float(bar_sig["close"]) - 1.0) * 100.0
                b_start = bench_map.get(sig_d)
            elif bar0 and bar0.get("open", 0) > 0:
                stk_ret = (float(bar1["close"]) / float(bar0["open"]) - 1.0) * 100.0
                b_start = bench_map.get(start_td)
            else:
                continue
            b_end = bench_map.get(end_td)
            bench_ret = ((b_end / b_start - 1.0) * 100.0) if (b_start and b_end and b_start > 0) else None

            raw_rating = rating_str.split("->", 1)[0].strip()
            pm_act = rating_str.split("->PM:", 1)[1].split("(", 1)[0].strip() if "->PM:" in rating_str else ""
            is_bull = (pm_act == "BUY") if pm_act else (raw_rating in {"BUY", "STRONG_BUY", "QUANT_BUY"})
            is_avoid = (pm_act == "SKIP") if pm_act else (raw_rating in {"WATCH", "HIGH_RISK_AVOID"})

            if is_bull:
                bull_rets.append(stk_ret)
                if bench_ret is not None:
                    bull_beat.append(stk_ret > bench_ret)
                if mid_date is not None and sig_d >= mid_date:
                    bull_2h_hits.append(stk_ret > 0)
            elif is_avoid:
                avoid_rets.append(stk_ret)
                if bench_ret is not None:
                    avoid_under.append(stk_ret < bench_ret)

    closed_sells = [
        t for t in sim.trades if t.status == "FILLED" and t.side == "SELL" and t.realized_pnl is not None
    ]
    win_pnls = [float(t.realized_pnl) for t in closed_sells if (t.realized_pnl or 0.0) > 0]
    loss_pnls = [float(t.realized_pnl) for t in closed_sells if (t.realized_pnl or 0.0) < 0]
    avg_win = (sum(win_pnls) / len(win_pnls)) if win_pnls else None
    avg_loss = (sum(loss_pnls) / len(loss_pnls)) if loss_pnls else None
    payoff_ratio = round(avg_win / abs(avg_loss), 2) if (avg_win is not None and avg_loss) else None
    stop_loss_count = sum(1 for t in closed_sells if t.reason == "STOP_LOSS")
    stop_loss_rate_pct = round(stop_loss_count / len(closed_sells) * 100.0, 1) if closed_sells else None

    max_dd = float(summary.get("max_drawdown_pct") or 0.0)
    calmar_ratio = round(float(summary.get("total_return_pct") or 0.0) / abs(max_dd), 2) if max_dd < 0 else None

    second_half_ret: float | None = None
    if len(sim.equity_curve) >= 2:
        mid_idx = len(sim.equity_curve) // 2
        nav0 = float(sim.equity_curve[mid_idx]["nav"])
        nav1 = float(sim.equity_curve[-1]["nav"])
        if nav0 > 0:
            second_half_ret = round((nav1 / nav0 - 1.0) * 100.0, 2)

    return {
        "bullish_signals": len(bull_rets),
        "bullish_hit_rate_5d_pct": round(sum(1 for r in bull_rets if r > 0) / len(bull_rets) * 100.0, 1) if bull_rets else None,
        "bullish_beat_bench_5d_pct": round(sum(1 for b in bull_beat if b) / len(bull_beat) * 100.0, 1) if bull_beat else None,
        "bullish_avg_ret_5d_pct": round(sum(bull_rets) / len(bull_rets), 2) if bull_rets else None,
        "avoid_signals": len(avoid_rets),
        "avoid_down_precision_5d_pct": round(sum(1 for r in avoid_rets if r <= 0) / len(avoid_rets) * 100.0, 1) if avoid_rets else None,
        "avoid_underperform_bench_5d_pct": round(sum(1 for b in avoid_under if b) / len(avoid_under) * 100.0, 1) if avoid_under else None,
        "payoff_ratio": payoff_ratio,
        "stop_loss_rate_pct": stop_loss_rate_pct,
        "calmar_ratio": calmar_ratio,
        "second_half_return_pct": second_half_ret,
        "second_half_bullish_hit_rate_pct": (
            round(sum(1 for h in bull_2h_hits if h) / len(bull_2h_hits) * 100.0, 1) if bull_2h_hits else None
        ),
    }


def _validate_legacy_pm_cache(
    raw_plan: dict[str, Any],
    pm_inputs: list[StockVerdictInput],
) -> PortfolioAllocationPlan | None:
    """校验历史未带签名哈希的 PM 缓存是否与当前标的集和业务约束一致。"""
    try:
        plan = PortfolioAllocationPlan.model_validate(raw_plan)
    except Exception:
        return None
    input_by_code = {v.stock_code: v for v in pm_inputs}
    if {o.stock_code for o in plan.orders} != set(input_by_code.keys()):
        return None
    for o in plan.orders:
        inp = input_by_code[o.stock_code]
        if o.action in {"BUY", "HOLD", "REDUCE"} and o.target_position_pct <= 0.0:
            return None
        if not inp.is_holding and o.action in {"HOLD", "REDUCE", "SELL"}:
            return None
        if inp.is_holding and o.action == "SKIP":
            return None
        if inp.rating == "HIGH_RISK_AVOID" and o.action == "BUY":
            return None
    if (
        plan.target_total_position_pct >= 5.0
        and sum(o.target_position_pct for o in plan.orders) <= 0.0
        and any(v.rating in {"BUY", "STRONG_BUY", "HOLD"} for v in pm_inputs)
    ):
        return None
    return plan


def _write_markdown_report(
    *,
    output_path: Path,
    meta: dict[str, Any],
    summaries: dict[str, dict[str, Any]],
    stats_map: dict[str, dict[str, Any]],
    weekly_logs: list[dict[str, Any]],
) -> None:
    cand_desc = (
        "动态区间 3–5 只（Planner 自主确定）"
        if meta.get("screener_mode") == "dynamic"
        else f"Top {meta['top_candidates']}"
    )
    lines = [
        "# 历史 PIT 脱敏全市场周频回测报告",
        "",
        f"- **回测区间**：`{meta['start_date']}` ~ `{meta['end_date']}`（共 {meta['trading_days_count']} 个交易日，{meta['rebalance_count']} 次周频调仓）",
        f"- **调仓日列表**：{', '.join(meta['rebalance_days'])}",
        f"- **初始资金**：¥{meta['initial_cash']:,.0f} | **最多持仓**：{meta['max_holdings']} 只 | **每周新选**：{cand_desc} | **选股模式**：`{meta.get('screener_mode', 'static')}` | **组合管理师**：`{meta.get('portfolio_manager', False)}` | **行情口径**：`{meta.get('price_adjust', 'qfq')}`",
        "- **基线口径**：`quant_only` 为纯选股基线（等权，直接复用同套选股打分结果等权买入 Top 标的，跳过单股 AI 分析、多空辩论与 PM 裁决，配固定 `-8%` 止损 / `+15%` 止盈与跌出候选池轮换）；报告拆解动态 Planner 入选股 5 日等权收益与 PM/执行层组合净值。",
        "- **反泄露口径**：真实代码/名称脱敏为 `STKxxx`，行业置为 `脱敏行业`，日期整体平移 `-4` 年，屏蔽自由文本新闻/公告/异动正文，仅保留量化三面与结构化风控/外盘涨跌。",
        "",
        "## 一、6 组消融对比总表",
        "",
        "| 实验臂 | 期末权益 | 总收益率 | 超额收益(vs沪深300) | 最大回撤 | 夏普 | 成交笔数 | 限价成交率 | 平仓胜率 | 总费用 | LLM调用 | Token(输入/输出) | 耗时(s) | 风控拦截 | 记忆结算/命中 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for arm in meta["arms"]:
        s = summaries[arm]
        st = stats_map.get(arm, {})
        excess = f"{s['excess_return_pct']:+.2f}%" if s.get("excess_return_pct") is not None else "—"
        sharpe = f"{s['sharpe']:.2f}" if s.get("sharpe") is not None else "—"
        fill_rate = f"{s['limit_fill_rate_pct']:.1f}%" if s.get("limit_fill_rate_pct") is not None else "—"
        win_rate = f"{s['win_rate_pct']:.1f}%" if s.get("win_rate_pct") is not None else "—"
        tok_in = int(st.get("input_tokens") or 0)
        tok_out = int(st.get("output_tokens") or 0)
        tok_info = f"{tok_in:,}/{tok_out:,}" if (tok_in or tok_out) else "—"
        mem_info = (
            f"{st.get('memory_settled', 0)}/{st.get('memory_hits', 0)}"
            if arm == "full_memory_on"
            else "—"
        )
        lines.append(
            f"| `{arm}` | ¥{s['final_equity']:,.2f} | {s['total_return_pct']:+.2f}% | {excess} | "
            f"{s['max_drawdown_pct']:.2f}% | {sharpe} | {s['filled_trades']} | {fill_rate} | {win_rate} | "
            f"¥{s['total_fees']:,.2f} | {st.get('llm_calls', 0)} | {tok_info} | {st.get('elapsed_seconds', 0.0):.1f} | "
            f"{st.get('blocked_by_check', 0)} | {mem_info} |"
        )

    sa = meta.get("shared_analysts_stats") or {}
    ps = meta.get("planner_stats") or {}
    if sa.get("llm_calls") or ps.get("llm_calls"):
        lines.append("")
        if sa.get("llm_calls"):
            lines.append(
                f"- 共享四维分析师层累计：调用 `{sa.get('llm_calls', 0)}` 次，"
                f"耗时 `{sa.get('elapsed_seconds', 0.0):.1f}s`，"
                f"Token `{sa.get('input_tokens', 0):,}/{sa.get('output_tokens', 0):,}`"
                f"（缓存命中 `{sa.get('cached_tokens', 0):,}`）"
            )
        if ps.get("llm_calls"):
            lines.append(
                f"- 共享动态 Planner 累计：调用 `{ps.get('llm_calls', 0)}` 次，"
                f"耗时 `{ps.get('elapsed_seconds', 0.0):.1f}s`，"
                f"Token `{ps.get('input_tokens', 0):,}/{ps.get('output_tokens', 0):,}`"
                f"（缓存命中 `{ps.get('cached_tokens', 0):,}`）"
            )

    def _fmt_pct(v: Any) -> str:
        return f"{v:.1f}%" if v is not None else "—"

    lines.extend(
        [
            "",
            "## 一（附）、决策质量与风险调整指标对比",
            "",
            "| 实验臂 | PM建仓/加仓指令数 | 指令5日胜率 | 指令5日跑赢基准率 | 指令5日均收益 | 排雷信号数 | 排雷下跌准确率 | 排雷跑输基准率 | 盈亏比 | 止损率 | 卡玛比率 | 后半程收益 | 后半程指令胜率 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for arm in meta["arms"]:
        dq = summaries[arm].get("decision_quality") or {}
        if not dq:
            continue
        avg_r = f"{dq['bullish_avg_ret_5d_pct']:+.2f}%" if dq.get("bullish_avg_ret_5d_pct") is not None else "—"
        pr = f"{dq['payoff_ratio']:.2f}" if dq.get("payoff_ratio") is not None else "—"
        cal = f"{dq['calmar_ratio']:.2f}" if dq.get("calmar_ratio") is not None else "—"
        h2_ret = f"{dq['second_half_return_pct']:+.2f}%" if dq.get("second_half_return_pct") is not None else "—"
        lines.append(
            f"| `{arm}` | {dq.get('bullish_signals', 0)} | {_fmt_pct(dq.get('bullish_hit_rate_5d_pct'))} | "
            f"{_fmt_pct(dq.get('bullish_beat_bench_5d_pct'))} | {avg_r} | {dq.get('avoid_signals', 0)} | "
            f"{_fmt_pct(dq.get('avoid_down_precision_5d_pct'))} | {_fmt_pct(dq.get('avoid_underperform_bench_5d_pct'))} | "
            f"{pr} | {_fmt_pct(dq.get('stop_loss_rate_pct'))} | {cal} | {h2_ret} | "
            f"{_fmt_pct(dq.get('second_half_bullish_hit_rate_pct'))} |"
        )

    lines.extend(
        [
            "",
            "- 口径说明：「PM建仓/加仓指令数」统计 `PM:BUY`（含对已有持仓的加仓指令，不含 `PM:HOLD`）；真实持有期决策准确率请结合总表及分阶段表的「平仓胜率」评估。",
            "",
            "## 二、周度选股与调仓日志",
            "",
        ]
    )
    for wlog in weekly_logs:
        lines.append(f"### 信号日 `{wlog['signal_date']}` -> 执行日 `{wlog['exec_date']}`")
        if wlog.get("candidates"):
            lines.append(f"- 静态量化候选 Top 标的：{', '.join(wlog['candidates'])}")
        if wlog.get("dynamic_candidates"):
            weights_str = json.dumps(wlog.get("dynamic_factor_weights") or {}, ensure_ascii=False)
            adj_tag = f" | 调整:{wlog['dynamic_adjusted_action']}" if wlog.get("dynamic_adjusted_action") else ""
            fb_tag = " | [静态兜底]" if wlog.get("dynamic_fallback_used") else ""
            eq5_tag = (
                f" | 5日等权均收益:{wlog['dynamic_eq_ret_5d_pct']:+.2f}%"
                if wlog.get("dynamic_eq_ret_5d_pct") is not None
                else ""
            )
            lines.append(
                f"- 动态 Planner 候选 Top 标的：{', '.join(wlog['dynamic_candidates'])}"
                f"（策略：`{wlog.get('dynamic_strategy_name', '')}` | 情绪:`{wlog.get('dynamic_sentiment', '')}`"
                f" | 权重:{weights_str}{adj_tag}{fb_tag}{eq5_tag}）"
            )
        for arm, pm_info in wlog.get("pm_plans", {}).items():
            lines.append(
                f"- `{arm}` PM 计划：环境=`{pm_info['market_regime_view']}` | 目标总仓=`{pm_info['target_total_position_pct']:.1f}%`"
            )
        for arm, actions in wlog.get("arm_actions", {}).items():
            summary_items = ", ".join(f"{a['code']}:{a['rating']}({a['status']})" for a in actions) or "无"
            lines.append(f"- `{arm}`：{summary_items}")
        lines.append("")

    output_path.write_text("\n".join(lines), encoding="utf-8")


def _atomic_write_text(path: Path, text: str) -> None:
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _write_equity_csv(
    output_path: Path,
    trading_days: list[date],
    curves: dict[str, list[dict[str, Any]]],
    arms: list[str],
) -> None:
    by_arm_day = {
        arm: {p["trade_date"]: p["nav"] for p in curves.get(arm, [])}
        for arm in arms
    }
    tmp_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["trade_date", *arms])
        for td in trading_days:
            ds = td.isoformat()
            writer.writerow([ds, *[by_arm_day[arm].get(ds, "") for arm in arms]])
    os.replace(tmp_path, output_path)


def run_eval(args: argparse.Namespace) -> dict[str, Any]:
    from fin_arbiter.backtest.pit_runner import BENCHMARK_KEYS, BENCHMARK_SPECS

    start_date = date.fromisoformat(args.start_date)
    end_date = date.fromisoformat(args.end_date)
    benchmark_key = str(getattr(args, "benchmark", "csi300") or "csi300").strip()
    if benchmark_key not in BENCHMARK_SPECS:
        raise ValueError(f"未知基准指数: {benchmark_key}，可选: {', '.join(BENCHMARK_SPECS.keys())}")

    allowed_arms = set(ALL_ARMS) | set(BENCHMARK_KEYS)
    if args.arms == "all":
        selected_arms = [benchmark_key if a == "csi300" else a for a in ALL_ARMS]
    else:
        selected_arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for arm in selected_arms:
        if arm not in allowed_arms:
            raise ValueError(f"未知实验臂: {arm}，可选: {', '.join(ALL_ARMS)}")
    if benchmark_key != "csi300" and "csi300" in selected_arms and benchmark_key not in selected_arms:
        selected_arms = [benchmark_key if a == "csi300" else a for a in selected_arms]

    run_dir = Path(args.run_dir) if args.run_dir else Path("eval_runs") / f"backtest_{args.start_date}_{args.end_date}"
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = run_dir / "cache"

    trading_days, rebalance_days = build_rebalance_schedule(
        start_date, end_date, rebalance_every=args.rebalance_every
    )
    rebalance_to_exec: dict[date, date] = {}
    for sig_d in rebalance_days:
        idx = trading_days.index(sig_d)
        rebalance_to_exec[sig_d] = trading_days[idx + 1]
    exec_to_signal: dict[date, date] = {v: k for k, v in rebalance_to_exec.items()}

    bench_series = load_benchmark_series(
        start_date, end_date, cache_dir=cache_dir, benchmark=benchmark_key
    )
    bench_map = dict(bench_series)
    bench_start = bench_series[0][1] if bench_series else 1.0
    bench_curve: list[dict[str, Any]] = []
    peak_nav = 1.0
    prev_nav = 1.0
    last_bench = bench_start
    for td in trading_days:
        px = bench_map.get(td, last_bench)
        last_bench = px
        nav = px / bench_start if bench_start > 0 else 1.0
        daily_ret = (nav / prev_nav - 1.0) if prev_nav > 0 else 0.0
        prev_nav = nav
        peak_nav = max(peak_nav, nav)
        dd = (nav / peak_nav - 1.0) * 100.0 if peak_nav > 0 else 0.0
        bench_curve.append(
            {
                "trade_date": td.isoformat(),
                "equity": round(float(args.initial_cash) * nav, 2),
                "cash": 0.0,
                "nav": round(nav, 6),
                "daily_return": round(daily_ret, 6),
                "cumulative_return_pct": round((nav - 1.0) * 100.0, 2),
                "drawdown_pct": round(dd, 2),
                "holdings_count": 0,
            }
        )

    sims: dict[str, PortfolioSimulator] = {
        arm: PortfolioSimulator(
            initial_cash=Decimal(str(args.initial_cash)),
            max_holdings=args.max_holdings,
            trading_days=trading_days,
            bars={},
        )
        for arm in selected_arms
        if arm not in BENCHMARK_KEYS
    }
    stats_map: dict[str, ArmStats] = {arm: ArmStats() for arm in selected_arms}
    analyst_shared_stats = ArmStats()
    planner_shared_stats = ArmStats()
    screener_mode = getattr(args, "screener_mode", "static")
    use_pm = bool(getattr(args, "portfolio_manager", False))
    max_single_pos = float(getattr(args, "max_single_position_pct", 30.0))
    has_llm_arms = any(a not in BENCHMARK_KEYS and a != "quant_only" for a in selected_arms)
    pm_agent = PortfolioManagerAgent() if (use_pm and has_llm_arms) else None

    code_to_alias: dict[str, str] = {}
    alias_to_code: dict[str, str] = {}
    alias_map_arg = getattr(args, "alias_map", None)
    if alias_map_arg:
        raw_alias = json.loads(Path(alias_map_arg).read_text(encoding="utf-8"))
        for k, v in raw_alias.items():
            code_s, alias_s = str(k), str(v)
            if alias_s in alias_to_code and alias_to_code[alias_s] != code_s:
                raise ValueError(f"alias_map 存在重复代号冲突: {alias_s} -> {alias_to_code[alias_s]} / {code_s}")
            code_to_alias[code_s] = alias_s
            alias_to_code[alias_s] = code_s
        logger.info("已载入脱敏代码映射表 (%d 条): %s", len(code_to_alias), alias_map_arg)

    bars_cache: dict[str, dict[date, dict[str, float]]] = {}
    weekly_logs: list[dict[str, Any]] = []
    pending_orders: dict[str, list[dict[str, Any]]] = {arm: [] for arm in sims}
    pending_level_updates: dict[str, list[tuple[str, FinalArbitrationDecision]]] = {arm: [] for arm in sims}

    mem_store: EvalMemoryStore | None = None
    seed_memory_db = getattr(args, "seed_memory_db", None)
    warmup_until_raw = getattr(args, "warmup_until", None)
    warmup_until_date = date.fromisoformat(warmup_until_raw) if warmup_until_raw else None
    if "full_memory_on" in selected_arms:
        mem_db = run_dir / "memory.sqlite"
        if mem_db.exists():
            mem_db.unlink()
        if seed_memory_db:
            seed_path = Path(seed_memory_db)
            if not seed_path.exists():
                raise FileNotFoundError(f"预热记忆库不存在: {seed_path}")
            shutil.copy2(seed_path, mem_db)
            logger.info("已载入预热记忆库快照至 %s (源: %s)", mem_db, seed_path)
        mem_store = EvalMemoryStore(mem_db)

    def _flush_snapshot(current_td: date | None, *, in_progress: bool) -> dict[str, Any]:
        active_days = (
            [d for d in trading_days if d <= current_td] if current_td is not None else list(trading_days)
        )
        cur_td_iso = current_td.isoformat() if current_td is not None else None
        cur_bench_curve = (
            [p for p in bench_curve if p["trade_date"] <= cur_td_iso]
            if cur_td_iso is not None
            else bench_curve
        )
        cur_bench_nav = cur_bench_curve[-1]["nav"] if cur_bench_curve else 1.0

        curves: dict[str, list[dict[str, Any]]] = {}
        summaries: dict[str, dict[str, Any]] = {}
        if benchmark_key in selected_arms:
            curves[benchmark_key] = cur_bench_curve
            bench_ret_pct = round((cur_bench_nav - 1.0) * 100.0, 2)
            bench_max_dd = min((p["drawdown_pct"] for p in cur_bench_curve), default=0.0)
            summaries[benchmark_key] = {
                "final_equity": cur_bench_curve[-1]["equity"]
                if cur_bench_curve
                else float(args.initial_cash),
                "total_return_pct": bench_ret_pct,
                "excess_return_pct": 0.0,
                "max_drawdown_pct": round(bench_max_dd, 2),
                "sharpe": None,
                "filled_trades": 0,
                "buy_attempts": 0,
                "buy_filled": 0,
                "limit_fill_rate_pct": None,
                "closed_trades": 0,
                "win_rate_pct": None,
                "total_fees": 0.0,
                "ending_holdings": {},
            }

        for arm, sim in sims.items():
            curves[arm] = sim.equity_curve
            s_arm = sim.summarize(benchmark_nav_end=cur_bench_nav)
            if not in_progress:
                s_arm["decision_quality"] = _compute_decision_quality_metrics(
                    arm=arm,
                    weekly_logs=weekly_logs,
                    sim=sim,
                    bars=bars_cache,
                    bench_map=bench_map,
                    trading_days=trading_days,
                    summary=s_arm,
                )
            summaries[arm] = s_arm

        stats_out = {arm: st.to_dict() for arm, st in stats_map.items()}
        meta = {
            "start_date": args.start_date,
            "end_date": args.end_date,
            "benchmark": benchmark_key,
            "in_progress": in_progress,
            "current_trade_date": cur_td_iso or (active_days[-1].isoformat() if active_days else None),
            "completed_trading_days": len(active_days),
            "trading_days_count": len(trading_days),
            "rebalance_count": len(rebalance_days),
            "rebalance_days": [d.isoformat() for d in rebalance_days],
            "initial_cash": float(args.initial_cash),
            "max_holdings": args.max_holdings,
            "top_candidates": args.top_candidates,
            "arms": selected_arms,
            "screener_mode": screener_mode,
            "portfolio_manager": use_pm,
            "max_single_position_pct": max_single_pos,
            "price_adjust": "qfq",
            "seed_memory_db": str(seed_memory_db) if seed_memory_db else None,
            "warmup_until": warmup_until_raw,
            "planner_stats": planner_shared_stats.to_dict(),
            "shared_analysts_stats": analyst_shared_stats.to_dict(),
        }

        summary_payload = {
            "meta": meta,
            "summaries": summaries,
            "stats": stats_out,
            "weekly_logs": weekly_logs,
            "trades": {arm: [t.to_dict() for t in sim.trades] for arm, sim in sims.items()},
        }
        _atomic_write_text(
            run_dir / "summary.json",
            json.dumps(summary_payload, ensure_ascii=False, indent=2),
        )
        _write_equity_csv(run_dir / "equity_curves.csv", active_days, curves, selected_arms)
        return summary_payload

    try:
        for td in trading_days:
            # 1) 执行日先处理上一信号日生成的调仓订单（当周限价买单默认 GTC 有效），非执行日继续撮合未成交限价买单
            if td in exec_to_signal:
                for arm, sim in sims.items():
                    orders = pending_orders.pop(arm, [])
                    if orders:
                        sim.execute_rebalance_orders(td, orders, gtc=True)
                    else:
                        sim.expire_pending_buys(td)
                    for code, dec in pending_level_updates.get(arm, []):
                        _update_holding_levels(sim, code, dec)
                    pending_level_updates[arm] = []
            else:
                for sim in sims.values():
                    sim.process_pending_buys(td)

            # 2) 每个交易日检查活跃持仓止损/止盈
            for sim in sims.values():
                sim.check_intraday_exits(td)

            # 3) 每日收盘盯市并原子刷盘，供前端实时按天展示收益与对比曲线
            for sim in sims.values():
                sim.mark_end_of_day(td)
            _flush_snapshot(td, in_progress=True)

            # 4) 若当日为调仓信号日，生成下一交易日执行订单
            if td not in rebalance_to_exec:
                continue

            exec_day = rebalance_to_exec[td]
            as_of_str = td.isoformat()
            shifted_dt = resolve_shifted_datetime(td)
            logger.info("=== 信号日 %s (执行日 %s) ===", as_of_str, exec_day.isoformat())

            # 各臂当前持仓并集
            all_held: set[str] = set()
            llm_held: set[str] = set()
            for arm_name, sim in sims.items():
                all_held.update(sim.holdings.keys())
                if arm_name != "quant_only":
                    llm_held.update(sim.holdings.keys())

            has_strategy_arms = any(a not in BENCHMARK_KEYS for a in selected_arms)
            static_candidates = []
            static_pool: list[str] = []
            dynamic_candidates = []
            dynamic_pool: list[str] = []
            dynamic_meta: dict[str, Any] | None = None
            if screener_mode == "dynamic" and has_strategy_arms:
                dynamic_candidates, dynamic_pool, dynamic_meta = screen_weekly_candidates_dynamic(
                    as_of_str,
                    top_n=None,
                    pool_size=15,
                    exclude_codes=set(),
                    cache_dir=cache_dir,
                )
                planner_shared_stats.add(
                    llm_calls=dynamic_meta["llm_calls"],
                    elapsed_seconds=dynamic_meta["elapsed_seconds"],
                )
                planner_shared_stats.add_token_summary(dynamic_meta.get("token_usage"))
                for arm_name in selected_arms:
                    if arm_name not in BENCHMARK_KEYS:
                        stats_map[arm_name].add(
                            llm_calls=dynamic_meta["llm_calls"],
                            elapsed_seconds=dynamic_meta["elapsed_seconds"],
                        )
                        stats_map[arm_name].add_token_summary(dynamic_meta.get("token_usage"))
            elif has_strategy_arms:
                static_candidates, static_pool = screen_weekly_candidates(
                    as_of_str,
                    top_n=args.top_candidates,
                    pool_size=15,
                    exclude_codes=set(),
                    cache_dir=cache_dir,
                )

            screener_candidates = (
                dynamic_candidates
                if (screener_mode == "dynamic" and has_strategy_arms)
                else static_candidates
            )
            top_pool = (
                dynamic_pool
                if (screener_mode == "dynamic" and has_strategy_arms)
                else static_pool
            )
            llm_candidates = screener_candidates
            cand_names = {c.stock_code: c.stock_name for c in screener_candidates}
            wlog: dict[str, Any] = {
                "signal_date": as_of_str,
                "exec_date": exec_day.isoformat(),
                "candidates": [c.stock_code for c in screener_candidates],
                "arm_actions": {},
                "pm_plans": {},
            }
            if dynamic_meta is not None:
                strat_meta = dynamic_meta.get("strategy") or {}
                wlog["dynamic_candidates"] = [c.stock_code for c in dynamic_candidates]
                wlog["dynamic_strategy_name"] = strat_meta.get("strategy_name", "")
                wlog["dynamic_factor_weights"] = strat_meta.get("factor_weights")
                wlog["dynamic_sentiment"] = strat_meta.get("market_sentiment", "")
                wlog["dynamic_adjusted_action"] = dynamic_meta.get("adjusted_action")
                wlog["dynamic_fallback_used"] = dynamic_meta.get("fallback_used", False)
                wlog["dynamic_llm_calls"] = dynamic_meta.get("llm_calls", 0)

            # 收集本期涉及的所有标的前复权（qfq）行情并同步给各模拟器
            need_codes_bars = sorted(
                all_held | {c.stock_code for c in screener_candidates}
            )
            new_codes = [c for c in need_codes_bars if c not in bars_cache]
            if new_codes:
                loaded = load_qfq_bars(new_codes, start_date, end_date, cache_dir=cache_dir)
                bars_cache.update(loaded)
                for sim in sims.values():
                    sim.update_bars(loaded)

            # 仅对 LLM 臂涉及的持仓与候选采集 PIT 事实并运行脱敏分析师，避免浪费调用
            llm_need_codes = sorted(llm_held | {c.stock_code for c in llm_candidates}) if has_llm_arms else []

            # 预先注册匿名代号
            for c in llm_need_codes:
                alias = _alias_for(c, code_to_alias)
                alias_to_code[alias] = c

            # 并发预取本期 LLM 标的 PIT 事实（严格脱敏，限制 2 线程防行情限流）
            masked_facts_map: dict[str, dict[str, dict[str, Any]]] = {}
            valid_codes: list[str] = []

            def _load_fact(
                code: str,
                *,
                _as_of: str = as_of_str,
                _cand_names: dict[str, str] = cand_names,
            ) -> tuple[str, dict[str, dict[str, Any]]]:
                _, masked = fetch_pit_facts(
                    code,
                    _as_of,
                    cache_dir=cache_dir,
                    stock_name=_cand_names.get(code),
                    mask=True,
                    alias=code_to_alias[code],
                )
                return code, masked

            if llm_need_codes:
                with ThreadPoolExecutor(max_workers=min(4, len(llm_need_codes))) as pool:
                    futs = {
                        code: pool.submit(contextvars.copy_context().run, _load_fact, code)
                        for code in llm_need_codes
                    }
                    for code in llm_need_codes:
                        try:
                            _, masked = futs[code].result()
                            masked_facts_map[code] = masked
                            valid_codes.append(code)
                        except Exception as exc:
                            logger.warning("采集 %s (%s) PIT 事实失败，跳过: %s", code, as_of_str, exc)

            # 先结算 full_memory_on 到期记忆并按生产门控触发深度复盘与 Playbook 蒸馏
            if mem_store is not None:
                bench_bars_map = {d: {"close": px} for d, px in bench_map.items()}
                settled, new_rules = mem_store.settle_due_before(
                    current_date=td,
                    shifted_now_dt=shifted_dt,
                    alias_to_code=alias_to_code,
                    bars=bars_cache,
                    benchmark_bars=bench_bars_map,
                    enable_deep_reflection=True,
                    stats=stats_map["full_memory_on"],
                    cache_dir=cache_dir,
                )
                stats_map["full_memory_on"].add(memory_settled=settled, playbook_rules_created=new_rules)
                if settled:
                    logger.info("Memory ON 在 %s 结算 %d 条记忆，新增 %d 条规则", as_of_str, settled, new_rules)

            # 共享脱敏四维分析师层并发推理（供 B / Full OFF / Full ON 共用）
            analyst_bundles = {}
            if valid_codes and any(
                a in selected_arms for a in ("baseline_b_analysts_only", "full_memory_off", "full_memory_on")
            ):
                def _run_analyst(
                    code: str,
                    *,
                    _as_of: str = as_of_str,
                    _facts: dict[str, dict[str, dict[str, Any]]] = masked_facts_map,
                ):
                    return get_or_run_masked_analysts(
                        as_of_date=_as_of,
                        real_code=code,
                        alias=code_to_alias[code],
                        masked_facts=_facts[code],
                        cache_dir=cache_dir,
                        stats=analyst_shared_stats,
                    )

                with ThreadPoolExecutor(max_workers=min(8, len(valid_codes))) as pool:
                    futs = {
                        code: pool.submit(contextvars.copy_context().run, _run_analyst, code)
                        for code in valid_codes
                    }
                    for code in valid_codes:
                        try:
                            analyst_bundles[code] = futs[code].result()
                        except Exception as exc:
                            logger.warning("脱敏四维分析师推理 %s (%s) 失败: %s", code, as_of_str, exc)

            # 先处理纯选股基线 quant_only（复用同套选股打分，无单股 AI 研判），再并行执行各独立 LLM 臂
            if "quant_only" in selected_arms:
                q_sim = sims["quant_only"]
                q_orders: list[dict[str, Any]] = []
                q_actions: list[dict[str, str]] = []
                equal_weight_pct = round(100.0 / max(args.max_holdings, 1), 2)
                for held_code in list(q_sim.holdings.keys()):
                    if held_code not in top_pool:
                        q_orders.append(
                            {"side": "SELL", "stock_code": held_code, "liquidate": True, "reason": "DROPPED_TOP_POOL"}
                        )
                        q_actions.append({"code": held_code, "rating": "SELL", "status": "QUEUED"})
                fresh_quant = [c for c in screener_candidates if c.stock_code not in q_sim.holdings][: args.top_candidates]
                for cand in fresh_quant:
                    bar = bars_cache.get(cand.stock_code, {}).get(td)
                    ref_px = bar["close"] if bar else float(cand.current_price)
                    q_orders.append(
                        {
                            "side": "BUY",
                            "stock_code": cand.stock_code,
                            "target_position_pct": equal_weight_pct,
                            "entry_price_high": None,
                            "stop_loss_price": round(ref_px * 0.92, 2),
                            "target_profit_price": round(ref_px * 1.15, 2),
                            "reason": "SCREENER_TOP",
                        }
                    )
                    q_actions.append({"code": cand.stock_code, "rating": "BUY", "status": "QUEUED"})
                pending_orders["quant_only"] = q_orders
                wlog["arm_actions"]["quant_only"] = q_actions

            llm_arms = [a for a in selected_arms if a not in BENCHMARK_KEYS and a != "quant_only"]
            shared_regime: dict[str, Any] | None = None
            if pm_agent is not None and llm_arms:
                shared_regime = (
                    dynamic_meta.get("regime")
                    if (dynamic_meta is not None and dynamic_meta.get("regime"))
                    else evaluate_pit_market_regime(as_of_str, cache_dir=cache_dir)
                )

            off_pm_ref: dict[str, Any] = {}

            def _run_llm_arm(
                arm: str,
                *,
                _td: date = td,
                _exec_day: date = exec_day,
                _as_of: str = as_of_str,
                _shifted=shifted_dt,
                _facts: dict[str, dict[str, dict[str, Any]]] = masked_facts_map,
                _bundles=analyst_bundles,
                _regime: dict[str, Any] | None = shared_regime,
                _llm_cands=llm_candidates,
                _off_pm_ref: dict[str, Any] = off_pm_ref,
            ) -> tuple[
                str,
                list[dict[str, Any]],
                list[dict[str, str]],
                dict[str, Any] | None,
                list[tuple[str, FinalArbitrationDecision]],
                list[dict[str, Any]],
            ]:
                sim = sims[arm]
                st = stats_map[arm]
                arm_orders: list[dict[str, Any]] = []
                arm_actions: list[dict[str, str]] = []
                level_updates: list[tuple[str, FinalArbitrationDecision]] = []
                pm_plan_summary: dict[str, Any] | None = None
                mem_records: list[dict[str, Any]] = []

                targets = [
                    code
                    for code in dict.fromkeys([*sim.holdings.keys(), *[c.stock_code for c in _llm_cands]])
                    if code in _facts and (arm == "baseline_a_single_llm" or code in _bundles)
                ]
                snapshot = sim.build_account_snapshot(_td, sell_td=_exec_day)
                reuse_source = (
                    "full_memory_off"
                    if (arm == "full_memory_on" and "full_memory_off" in selected_arms)
                    else None
                )

                def _eval_one(
                    code: str,
                    *,
                    _arm: str = arm,
                    _sim: PortfolioSimulator = sim,
                    _st: ArmStats = st,
                    _snap=snapshot,
                    _reuse: str | None = reuse_source,
                ) -> tuple[str, float, bool, FinalArbitrationDecision, bool, dict[str, Any], dict[str, Any]]:
                    alias = code_to_alias[code]
                    bar = bars_cache.get(code, {}).get(_td)
                    cur_px = bar["close"] if bar else float(_facts[code]["technical"]["current_price"])
                    hold_masked = _sim.get_holding_context(code, cur_px, td=_td, sell_td=_exec_day, alias=alias)
                    hold_real = _sim.get_holding_context(code, cur_px, td=_td, sell_td=_exec_day, alias=None)
                    prov: dict[str, Any] = {}
                    debate_rec: dict[str, Any] = {}

                    if _arm == "baseline_a_single_llm":
                        dec, passed = run_baseline_a_single_llm(
                            as_of_date=_as_of,
                            real_code=code,
                            alias=alias,
                            masked_facts=_facts[code],
                            holding_ctx_masked=hold_masked,
                            holding_ctx_real=hold_real,
                            snapshot=_snap,
                            cache_dir=cache_dir,
                            stats=_st,
                        )
                    elif _arm == "baseline_b_analysts_only":
                        dec, passed = run_baseline_b_analysts_only(
                            as_of_date=_as_of,
                            real_code=code,
                            alias=alias,
                            bundle=_bundles[code],
                            holding_ctx_masked=hold_masked,
                            holding_ctx_real=hold_real,
                            snapshot=_snap,
                            cache_dir=cache_dir,
                            stats=_st,
                        )
                    elif _arm == "full_memory_off":
                        dec, passed = run_full_finarbiter_arm(
                            arm_name=_arm,
                            as_of_date=_as_of,
                            real_code=code,
                            alias=alias,
                            bundle=_bundles[code],
                            holding_ctx_masked=hold_masked,
                            holding_ctx_real=hold_real,
                            snapshot=_snap,
                            cache_dir=cache_dir,
                            stats=_st,
                            market_regime=_regime,
                        )
                    else:  # full_memory_on
                        dec, passed = run_full_finarbiter_arm(
                            arm_name=_arm,
                            as_of_date=_as_of,
                            real_code=code,
                            alias=alias,
                            bundle=_bundles[code],
                            holding_ctx_masked=hold_masked,
                            holding_ctx_real=hold_real,
                            snapshot=_snap,
                            cache_dir=cache_dir,
                            stats=_st,
                            memory_store=mem_store,
                            shifted_as_of_dt=_shifted,
                            reuse_arm_name=_reuse,
                            market_regime=_regime,
                            provenance_out=prov,
                            debate_record_out=debate_rec,
                            shadow_only=(warmup_until_date is not None and _td <= warmup_until_date),
                        )
                    return code, cur_px, hold_real.is_holding, dec, passed, prov, debate_rec

                arm_verdicts: list[tuple[str, float, bool, FinalArbitrationDecision, bool]] = []
                if targets:
                    with ThreadPoolExecutor(max_workers=min(6, len(targets))) as pool:
                        futs = {
                            code: pool.submit(contextvars.copy_context().run, _eval_one, code)
                            for code in targets
                        }
                        for code in targets:
                            try:
                                item_code, cur_px, is_holding, dec, passed, prov, debate_rec = futs[code].result()
                            except Exception as exc:
                                st.add(failures=1)
                                logger.warning("[%s] %s (%s) 决策失败: %s", arm, code, _as_of, exc)
                                arm_actions.append({"code": code, "rating": "ERROR", "status": "FAILED"})
                                continue
                            arm_verdicts.append((item_code, cur_px, is_holding, dec, passed))
                            if arm == "full_memory_on" and mem_store is not None:
                                atr_pct = (_facts[code].get("technical") or {}).get("atr_14_pct")
                                mem_sl = apply_volatility_stop_loss_floor(
                                    cur_px, dec.stop_loss_price, atr_14_pct=atr_pct
                                )
                                bundle_obj = _bundles.get(code)
                                analyst_sums = (
                                    {
                                        "technical": getattr(bundle_obj.technical_report, "summary", "") or "",
                                        "fundamental": getattr(bundle_obj.fundamental_report, "summary", "") or "",
                                        "sentiment": getattr(bundle_obj.sentiment_report, "summary", "") or "",
                                        "news": getattr(bundle_obj.news_report, "summary", "") or "",
                                    }
                                    if bundle_obj is not None
                                    else None
                                )
                                mem_records.append(
                                    {
                                        "alias": code_to_alias[code],
                                        "rating": dec.rating.value,
                                        "signal_date": _td,
                                        "shifted_signal_dt": _shifted,
                                        "entry_price": cur_px,
                                        "stop_loss": dec.stop_loss_price,
                                        "effective_stop_loss": mem_sl,
                                        "target_profit": dec.target_profit_price,
                                        "recommended_position_pct": dec.recommended_position_pct,
                                        "executive_summary": dec.executive_summary,
                                        "review_conditions": list(dec.review_conditions),
                                        "atr_14_pct": atr_pct,
                                        "analyst_summaries": analyst_sums,
                                        "memory_provenance": prov or None,
                                        "market_regime_label": resolve_regime_label(_regime),
                                        "debate_record": debate_rec or None,
                                    }
                                )

                if pm_agent is not None and arm_verdicts:
                    eq_val = float(snapshot.total_equity)
                    cash_pct = round(float(snapshot.cash) / eq_val * 100.0, 2) if eq_val > 0 else 0.0
                    pos_pct = round(max(0.0, 100.0 - cash_pct), 2)
                    account_summary = {
                        "total_equity": round(eq_val, 2),
                        "holdings_count": len(sim.holdings),
                        "total_position_pct": pos_pct,
                        "available_cash_pct": cash_pct,
                    }
                    pm_inputs: list[StockVerdictInput] = []
                    by_alias: dict[str, tuple[str, float, bool, FinalArbitrationDecision, bool]] = {}
                    for code, cur_px, is_holding, dec, passed in arm_verdicts:
                        alias = code_to_alias[code]
                        by_alias[alias] = (code, cur_px, is_holding, dec, passed)
                        hold_ctx = sim.get_holding_context(code, cur_px, td=_td, alias=alias)
                        atr_pct = (_facts[code].get("technical") or {}).get("atr_14_pct")
                        pnl_pct = (
                            round((cur_px / hold_ctx.cost_price - 1.0) * 100.0, 2)
                            if (is_holding and hold_ctx.cost_price > 0)
                            else None
                        )
                        pm_inputs.append(
                            StockVerdictInput(
                                stock_code=alias,
                                current_price=round(cur_px, 4),
                                rating=dec.rating.value,
                                confidence_score=int(dec.confidence_score),
                                is_holding=is_holding,
                                current_position_pct=float(hold_ctx.current_position_pct or 0.0),
                                unrealized_pnl_pct=pnl_pct,
                                atr_14_pct=float(atr_pct) if atr_pct is not None else None,
                                stop_loss_price=dec.stop_loss_price,
                                target_profit_price=dec.target_profit_price,
                                entry_price_low=dec.entry_price_low,
                                entry_price_high=dec.entry_price_high,
                                executive_summary=dec.executive_summary[:400],
                                risk_warnings=list(dec.review_conditions[:3]),
                            )
                        )

                    rating_sig = {
                        (alias, is_holding): dec.rating.value
                        for alias, (_c, _px, is_holding, dec, _p) in by_alias.items()
                    }
                    holding_weights = {
                        v.stock_code: float(v.current_position_pct)
                        for v in pm_inputs
                        if v.is_holding
                    }
                    is_shadow_week = warmup_until_date is not None and _td <= warmup_until_date
                    pm_playbook_text: str | None = None
                    pm_recent_feedback: dict[str, Any] | None = None
                    if arm == "full_memory_on" and mem_store is not None and not is_shadow_week:
                        pm_playbook_text, pm_recent_feedback = mem_store.get_pm_memory_context(
                            _shifted,
                            current_regime=resolve_regime_label(_regime),
                        )

                    reused_off_plan: PortfolioAllocationPlan | None = None
                    locked_regime_view = None
                    if arm == "full_memory_on" and _off_pm_ref.get("plan") is not None:
                        off_plan_obj: PortfolioAllocationPlan = _off_pm_ref["plan"]
                        locked_regime_view = off_plan_obj.market_regime_view
                        off_weights: dict[str, float] = _off_pm_ref.get("holding_weights") or {}
                        weights_aligned = all(
                            abs(holding_weights.get(a, 0.0) - off_weights.get(a, 0.0)) <= 2.0
                            for a in (set(holding_weights) | set(off_weights))
                        )
                        if (
                            not pm_playbook_text
                            and not pm_recent_feedback
                            and _off_pm_ref.get("rating_sig") == rating_sig
                            and weights_aligned
                        ):
                            reused_off_plan = enforce_portfolio_constraints(
                                off_plan_obj,
                                pm_inputs,
                                max_holdings=args.max_holdings,
                                max_single_position_pct=max_single_pos,
                                max_total_position_pct=95.0,
                            )

                    pm_cost_meta: dict[str, Any] = {}
                    if reused_off_plan is not None:
                        plan = reused_off_plan
                        off_cost = _off_pm_ref.get("pm_cost") or {}
                        if off_cost:
                            st.add(
                                llm_calls=int(off_cost.get("llm_calls", 1)),
                                elapsed_seconds=float(off_cost.get("elapsed_seconds", 0.0)),
                            )
                            st.add_token_summary(off_cost.get("token_usage"))
                    else:
                        pm_sig_payload: dict[str, Any] = {
                            "account": account_summary,
                            "locked_regime_view": locked_regime_view,
                            "verdicts": [v.model_dump() for v in pm_inputs],
                        }
                        if pm_playbook_text:
                            pm_sig_payload["playbook_text"] = pm_playbook_text
                        if pm_recent_feedback:
                            pm_sig_payload["recent_feedback"] = pm_recent_feedback
                        pm_sig = hashlib.sha256(
                            json.dumps(
                                pm_sig_payload,
                                ensure_ascii=False,
                                sort_keys=True,
                            ).encode()
                        ).hexdigest()[:10]
                        pm_cache = cache_dir / "decisions_cache" / f"pm_{arm}_{_as_of}_{pm_sig}.json"
                        legacy_pm_cache = (
                            cache_dir / "decisions_cache" / f"pm_{arm}_{_as_of}.json"
                            if arm != "full_memory_on"
                            else None
                        )
                        loaded_plan: PortfolioAllocationPlan | None = None
                        loaded_raw: dict[str, Any] | None = None
                        if pm_cache.exists():
                            loaded_raw = json.loads(pm_cache.read_text(encoding="utf-8"))
                            loaded_plan = PortfolioAllocationPlan.model_validate(loaded_raw["plan"])
                        elif legacy_pm_cache is not None and legacy_pm_cache.exists():
                            cand_raw = json.loads(legacy_pm_cache.read_text(encoding="utf-8"))
                            cand_plan = _validate_legacy_pm_cache(cand_raw.get("plan") or {}, pm_inputs)
                            if cand_plan is not None:
                                loaded_raw = cand_raw
                                loaded_plan = cand_plan

                        if loaded_plan is not None and loaded_raw is not None:
                            plan = loaded_plan
                            pm_cost_meta = {
                                "llm_calls": int(loaded_raw.get("llm_calls", 1)),
                                "elapsed_seconds": float(loaded_raw.get("elapsed_seconds", 0.0)),
                                "token_usage": loaded_raw.get("token_usage"),
                            }
                            st.add(
                                llm_calls=pm_cost_meta["llm_calls"],
                                elapsed_seconds=pm_cost_meta["elapsed_seconds"],
                            )
                            st.add_token_summary(pm_cost_meta["token_usage"])
                        else:
                            t_pm = time.perf_counter()
                            pm_ctx = ExecutionContext(
                                task_id=f"eval-pm-{arm}-{_as_of}",
                                enforce_budget=False,
                            )
                            with execution_context_scope(pm_ctx), execution_stage_scope("portfolio_manager"):
                                plan = None
                                for _pm_try in range(3):
                                    try:
                                        plan = pm_agent.allocate(
                                            market_regime=_regime or {},
                                            account_summary=account_summary,
                                            verdicts=pm_inputs,
                                            max_holdings=args.max_holdings,
                                            max_single_position_pct=max_single_pos,
                                            max_total_position_pct=95.0,
                                            locked_regime_view=locked_regime_view,
                                            playbook_text=pm_playbook_text,
                                            recent_feedback=pm_recent_feedback,
                                        )
                                        break
                                    except ValueError as exc:
                                        if _pm_try >= 2:
                                            raise
                                        logger.warning(
                                            "PM 分配校验失败 (%s %s, try %d/3)，重试: %s",
                                            arm,
                                            _as_of,
                                            _pm_try + 1,
                                            exc,
                                        )
                                assert plan is not None
                            pm_tok = pm_ctx.export_token_usage()
                            pm_elapsed = time.perf_counter() - t_pm
                            pm_cost_meta = {
                                "llm_calls": pm_tok.total_calls or 1,
                                "elapsed_seconds": round(pm_elapsed, 2),
                                "token_usage": pm_tok.model_dump(mode="json"),
                            }
                            st.add(llm_calls=pm_cost_meta["llm_calls"], elapsed_seconds=pm_elapsed)
                            st.add_token_summary(pm_tok)
                            pm_cache.parent.mkdir(parents=True, exist_ok=True)
                            pm_cache.write_text(
                                json.dumps(
                                    {
                                        "plan": plan.model_dump(mode="json"),
                                        **pm_cost_meta,
                                    },
                                    ensure_ascii=False,
                                    indent=2,
                                ),
                                encoding="utf-8",
                            )

                    if arm == "full_memory_off":
                        _off_pm_ref["plan"] = plan
                        _off_pm_ref["rating_sig"] = rating_sig
                        _off_pm_ref["holding_weights"] = holding_weights
                        _off_pm_ref["pm_cost"] = pm_cost_meta

                    pm_plan_summary = {
                        "market_regime_view": plan.market_regime_view,
                        "target_total_position_pct": plan.target_total_position_pct,
                        "allocation_rationale": plan.allocation_rationale,
                    }
                    sell_orders: list[dict[str, Any]] = []
                    buy_orders: list[dict[str, Any]] = []
                    alias_exec_action: dict[str, str] = {}
                    for po in plan.orders:
                        entry = by_alias.get(po.stock_code)
                        if entry is None:
                            continue
                        code, cur_px, is_holding, dec, passed = entry
                        alias_exec_action[po.stock_code] = po.action if passed else "BLOCKED"
                        atr_pct = (_facts[code].get("technical") or {}).get("atr_14_pct")
                        if passed:
                            if po.action == "SELL" and is_holding:
                                sell_orders.append(
                                    {"side": "SELL", "stock_code": code, "liquidate": True, "reason": "PM_SELL"}
                                )
                            elif po.action == "REDUCE" and is_holding:
                                sell_orders.append(
                                    {
                                        "side": "SELL",
                                        "stock_code": code,
                                        "target_position_pct": po.target_position_pct,
                                        "liquidate": False,
                                        "reason": "PM_REDUCE",
                                    }
                                )
                                if po.target_position_pct > 0:
                                    safe_sl = apply_volatility_stop_loss_floor(
                                        cur_px, dec.stop_loss_price, atr_14_pct=atr_pct
                                    )
                                    level_updates.append(
                                        (code, dec.model_copy(update={"stop_loss_price": safe_sl}))
                                    )
                            elif po.action == "HOLD" and is_holding:
                                safe_sl = apply_volatility_stop_loss_floor(
                                    cur_px, dec.stop_loss_price, atr_14_pct=atr_pct
                                )
                                level_updates.append((code, dec.model_copy(update={"stop_loss_price": safe_sl})))
                            elif po.action == "BUY" and po.target_position_pct > 0 and dec.rating != RatingAction.HIGH_RISK_AVOID:
                                buy_orders.extend(
                                    build_limit_buy_orders(
                                        stock_code=code,
                                        signal_price=cur_px,
                                        target_position_pct=po.target_position_pct,
                                        entry_price_high=dec.entry_price_high,
                                        entry_price_low=dec.entry_price_low,
                                        stop_loss_price=dec.stop_loss_price,
                                        target_profit_price=dec.target_profit_price,
                                        atr_14_pct=atr_pct,
                                        reason=f"PM_BUY({dec.rating.value})",
                                    )
                                )
                        arm_actions.append(
                            {
                                "code": code,
                                "rating": f"{dec.rating.value}->PM:{po.action}({po.target_position_pct:.0f}%)",
                                "status": "PASSED" if passed else "BLOCKED",
                            }
                        )
                    for rec in mem_records:
                        rec["executed_action"] = alias_exec_action.get(rec["alias"])
                    arm_orders.extend(sell_orders)
                    arm_orders.extend(buy_orders)
                else:
                    for code, cur_px, is_holding, dec, passed in arm_verdicts:
                        atr_pct = (_facts[code].get("technical") or {}).get("atr_14_pct")
                        if is_holding and dec.rating == RatingAction.HOLD:
                            safe_sl = apply_volatility_stop_loss_floor(
                                cur_px, dec.stop_loss_price, atr_14_pct=atr_pct
                            )
                            level_updates.append((code, dec.model_copy(update={"stop_loss_price": safe_sl})))

                        order = _decision_to_order(
                            code,
                            dec,
                            is_holding,
                            entry_ref_price=cur_px,
                            atr_14_pct=atr_pct,
                        )
                        status_tag = "PASSED" if passed else "BLOCKED"
                        if order is not None and passed:
                            arm_orders.append(order)
                        elif order is not None and not passed:
                            status_tag = "BLOCKED"
                        arm_actions.append({"code": code, "rating": dec.rating.value, "status": status_tag})

                return arm, arm_orders, arm_actions, pm_plan_summary, level_updates, mem_records

            arm_results_map: dict[str, Any] = {}
            need_serial_mem_on = (
                "full_memory_on" in llm_arms and "full_memory_off" in llm_arms
            )
            batch1 = [a for a in llm_arms if not (need_serial_mem_on and a == "full_memory_on")]
            if batch1:
                with ThreadPoolExecutor(max_workers=len(batch1)) as pool:
                    futs = {
                        a: pool.submit(contextvars.copy_context().run, _run_llm_arm, a)
                        for a in batch1
                    }
                    for a in batch1:
                        arm_results_map[a] = futs[a].result()
            if need_serial_mem_on:
                arm_results_map["full_memory_on"] = _run_llm_arm("full_memory_on")

            for arm in llm_arms:
                _, arm_orders, arm_actions, pm_plan_summary, level_updates, mem_records = arm_results_map[arm]
                pending_orders[arm] = arm_orders
                wlog["arm_actions"][arm] = arm_actions
                if pm_plan_summary is not None:
                    wlog["pm_plans"][arm] = pm_plan_summary
                if level_updates:
                    pending_level_updates.setdefault(arm, []).extend(level_updates)
                if mem_records and mem_store is not None:
                    for rec in mem_records:
                        mem_store.record_decision(**rec)

            weekly_logs.append(wlog)
            _flush_snapshot(td, in_progress=True)
    finally:
        if mem_store is not None:
            mem_store.close()

    # 汇总绩效与导出最终文件
    td_index = {d: i for i, d in enumerate(trading_days)}
    for wlog in weekly_logs:
        dyn_codes = wlog.get("dynamic_candidates") or []
        sig_str = wlog.get("signal_date")
        if not dyn_codes or not sig_str:
            continue
        sig_idx = td_index.get(date.fromisoformat(sig_str))
        if sig_idx is None or sig_idx + 1 >= len(trading_days):
            continue
        start_td = trading_days[sig_idx + 1]
        end_td = trading_days[min(sig_idx + 5, len(trading_days) - 1)]
        rets: list[float] = []
        for code in dyn_codes:
            code_bars = bars_cache.get(str(code)) or {}
            bar0 = code_bars.get(start_td)
            bar1 = code_bars.get(end_td)
            if bar0 and bar1 and bar0.get("open", 0) > 0:
                rets.append((float(bar1["close"]) / float(bar0["open"]) - 1.0) * 100.0)
        if rets:
            wlog["dynamic_eq_ret_5d_pct"] = round(sum(rets) / len(rets), 2)

    if code_to_alias:
        _atomic_write_text(
            run_dir / "alias_map.json",
            json.dumps(code_to_alias, ensure_ascii=False, indent=2, sort_keys=True),
        )

    summary_payload = _flush_snapshot(None, in_progress=False)
    _write_markdown_report(
        output_path=run_dir / "report.md",
        meta=summary_payload["meta"],
        summaries=summary_payload["summaries"],
        stats_map=summary_payload["stats"],
        weekly_logs=weekly_logs,
    )
    logger.info("回测完成，报告已输出至 %s", run_dir.resolve())
    return summary_payload


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="历史 PIT 脱敏全市场周频回测")
    parser.add_argument("--start-date", default="2026-07-01")
    parser.add_argument("--end-date", default="2026-07-31")
    parser.add_argument("--rebalance-every", type=int, default=5)
    parser.add_argument("--initial-cash", type=float, default=1000000.0)
    parser.add_argument("--max-holdings", type=int, default=5)
    parser.add_argument("--top-candidates", type=int, default=3)
    parser.add_argument("--arms", default="all")
    parser.add_argument(
        "--benchmark",
        choices=("csi300", "sse", "szse", "chinext", "csi500", "star50"),
        default="csi300",
    )
    parser.add_argument("--screener-mode", choices=("static", "dynamic"), default="static")
    parser.add_argument("--portfolio-manager", action="store_true", default=False)
    parser.add_argument("--max-single-position-pct", type=float, default=30.0)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--seed-memory-db", default=None)
    parser.add_argument("--alias-map", default=None)
    parser.add_argument("--warmup-until", default=None)
    args = parser.parse_args()
    run_eval(args)


if __name__ == "__main__":
    main()
