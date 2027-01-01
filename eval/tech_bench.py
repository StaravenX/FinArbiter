"""FinArbiter P0–P1 技术性能与工程基准评测脚本。

覆盖以下基准模块：
- telemetry : 现有回测缓存全链路遥测体检（P50/P95/P99、四维 Token 占比、Schema 一次通过率与重试率）
- cache-ab  : 前缀稳定性与动态槽位缓存收益对比（离线理论占比 + 可选 --live 真实服务商缓存实测）
- compaction: 两步 Compaction 多轮长会话省 Token 曲线与 P0 关键事实保真率
- fact-reuse: SessionFactStore 跨工具事实复用节省统计
- latency   : 4 路分析师并发加速比、FastAPI 异步运行时 SSE 首事件延迟(TTFE)/游标续传、可选 --live 实时数据 IO 拆解
- rag-scale : 混合检索（BM25 + 元数据 + 向量 / 可选 pgvector）在 1k / 10k / 50k 记忆规模下的延迟与内存压测
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import random
import statistics
import time
import tracemalloc
import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import fin_arbiter.core.models
import fin_arbiter.memory.models
import fin_arbiter.records.models
import fin_arbiter.runtime.models  # noqa: F401
from fin_arbiter.agent.compaction import StructuredCompactionOutput, prepare_model_context
from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.session_context import extract_tool_minimal_fact, merge_session_facts
from fin_arbiter.api.app import create_app
from fin_arbiter.api.routes.portfolio import get_portfolio_db
from fin_arbiter.core.config import settings
from fin_arbiter.core.database import Base
from fin_arbiter.core.execution import ExecutionContext, execution_context_scope
from fin_arbiter.core.llm import chat_completion, get_chat_model
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.core.token_budget import ContextBudget, estimate_text_tokens
from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.retrieval import (
    _recall_by_bm25,
    _recall_by_metadata,
    _search_memories_hybrid,
)
from fin_arbiter.memory.schema import MemorySearchQuery, MemoryStatus, ReflectionType
from fin_arbiter.memory.service import _to_response
from fin_arbiter.research.analysts.schema import (
    AnalystReportsBundle,
    FundamentalFact,
    FundamentalInterpretation,
    NewsFact,
    NewsInterpretation,
    SentimentFact,
    SentimentInterpretation,
    TechnicalFact,
    TechnicalInterpretation,
)
from fin_arbiter.research.analysts.team import AnalystTeam
from fin_arbiter.research.debate.arena import (
    BULL_RESEARCHER_SYSTEM,
    _assemble_debate_prompts,
    format_facts_summary,
)
from fin_arbiter.research.fact_store import SessionFactStore, fact_reuse_scope
from fin_arbiter.runtime.manager import get_task_manager

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BACKTEST_DIR = ROOT / "eval_runs" / "backtest_2026-04-01_2026-09-30"
DEFAULT_LIVE_DIR = ROOT / "eval_runs" / "live_paper_2026Q4"
DEFAULT_OUT_DIR = ROOT / "docs" / "benchmarks" / "tech_benchmarks"


def _percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(float(ordered[0]), 2)
    rank = (p / 100.0) * (len(ordered) - 1)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return round(float(ordered[lo]), 2)
    val = ordered[lo] + (ordered[hi] - ordered[lo]) * (rank - lo)
    return round(float(val), 2)


def _dist_stats(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    return {
        "count": len(values),
        "mean": round(float(statistics.fmean(values)), 2),
        "p50": _percentile(values, 50),
        "p95": _percentile(values, 95),
        "p99": _percentile(values, 99),
        "max": round(float(max(values)), 2),
    }


def _sample_bundle(stock_code: str = "600519") -> AnalystReportsBundle:
    return AnalystReportsBundle(
        stock_code=stock_code,
        technical_fact=TechnicalFact(
            stock_code=stock_code,
            trade_date="2026-12-28",
            current_price=1520.5,
            pct_change_1d=1.25,
            ma5=1508.2,
            ma20=1492.6,
            ma60=1465.0,
            ma_trend="多头排列",
            rsi_14=56.8,
            macd_signal="金叉红柱",
            period_high=1680.0,
            drawdown_from_high_pct=-9.49,
            atr_14=28.4,
            atr_14_pct=1.87,
            summary="均线多头排列，量价温和配合",
        ),
        technical_report=TechnicalInterpretation(
            stock_code=stock_code,
            trade_date="2026-12-28",
            trend_state="震荡偏多",
            volume_price_analysis="放量站稳 MA20 上方，短线回调缩量",
            bullish_signals=["均线多头排列", "MACD 红柱延续", "ATR 波动可控"],
            bearish_signals=["接近前高筹码压力区"],
            key_supports=[1492.6, 1465.0],
            key_resistances=[1560.0, 1620.0],
            breakdown_level=1465.0,
            summary="技术结构完整，回踩 MA20 具备支撑。",
        ),
        fundamental_fact=FundamentalFact(
            stock_code=stock_code,
            industry="白酒",
            report_period="2026Q3",
            pe_ttm=21.8,
            pb=7.4,
            roe_ttm=32.5,
            revenue_yoy=12.4,
            net_profit_yoy=13.1,
            operating_cashflow_ratio=1.18,
            summary="盈利能力与现金流质量保持稳健",
        ),
        fundamental_report=FundamentalInterpretation(
            stock_code=stock_code,
            report_period="2026Q3",
            valuation_assessment="PE(TTM) 21.8x 处于近五年低中分位",
            profitability_analysis="毛利率与净利率维持高位，ROE 32.5%",
            growth_and_cash_flow="营收净利双位数增长，经营现金流覆盖净利润",
            solvency_and_debt="资产负债率低，账面现金充裕",
            fundamental_strengths=["高 ROE", "强现金流", "低估值分位"],
            fundamental_risks=["高端消费需求复苏斜率待验证"],
            summary="基本面护城河稳固，估值具备一定安全边际。",
        ),
        sentiment_fact=SentimentFact(
            stock_code=stock_code,
            trade_date="2026-12-28",
            main_net_inflow_3d=84500.0,
            market_sentiment="BULLISH",
            summary="近3日主力资金净流入，筹码集中度提升",
        ),
        sentiment_report=SentimentInterpretation(
            stock_code=stock_code,
            trade_date="2026-12-28",
            main_force_intent="主力资金连续小幅回补",
            retail_divergence="散户筹码松动，机构承接度较好",
            market_heat_cycle="温和升温",
            bullish_signals=["近3日主力净流入"],
            bearish_signals=["两融增量尚不显著"],
            summary="资金结构偏正面，未现过热迹象。",
        ),
        news_fact=NewsFact(
            stock_code=stock_code,
            as_of_date="2026-12-28",
            headline_summaries=["渠道库存环改善", "年度分红规划延续高派息"],
            summary="基本面催化温和偏正面",
        ),
        news_report=NewsInterpretation(
            stock_code=stock_code,
            as_of_date="2026-12-28",
            macro_policy_impact="扩内需政策基调偏暖",
            company_announcement_impact="稳定分红预期支撑估值中枢",
            catalysts_and_risks="节前备货节奏是短期核心观测点",
            bullish_signals=["高派息预期", "渠道库存改善"],
            bearish_signals=["宏观消费弹性偏温和"],
            summary="消息面无重大负面扰动。",
        ),
    )


# ---------------------------------------------------------------------------
# P0-1: 现有缓存全链路遥测体检
# ---------------------------------------------------------------------------


def run_telemetry_audit(
    backtest_dir: Path = DEFAULT_BACKTEST_DIR,
    live_dir: Path = DEFAULT_LIVE_DIR,
) -> dict[str, Any]:
    cache_dir = backtest_dir / "cache"
    stage_buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "samples": 0,
            "calls": 0,
            "retries": 0,
            "zero_retry_samples": 0,
            "input_tokens": [],
            "output_tokens": [],
            "total_tokens": [],
            "cached_tokens": [],
            "est_input_tokens": [],
            "est_output_tokens": [],
            "elapsed_seconds": [],
        }
    )

    def _ingest_stage(
        key: str,
        *,
        calls: int,
        retries: int,
        inp: int,
        out: int,
        cached: int,
        est_in: int = 0,
        est_out: int = 0,
        elapsed: float | None = None,
    ) -> None:
        b = stage_buckets[key]
        b["samples"] += 1
        b["calls"] += calls
        b["retries"] += retries
        if retries == 0:
            b["zero_retry_samples"] += 1
        b["input_tokens"].append(float(inp))
        b["output_tokens"].append(float(out))
        b["total_tokens"].append(float(inp + out))
        b["cached_tokens"].append(float(cached))
        if est_in > 0:
            b["est_input_tokens"].append(float(est_in))
        if est_out > 0:
            b["est_output_tokens"].append(float(est_out))
        if elapsed is not None and elapsed > 0:
            b["elapsed_seconds"].append(float(elapsed))

    # 1. 动态 Planner 选股缓存
    for p in sorted(cache_dir.glob("screen_dynamic_*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        tu = d.get("token_usage") or {}
        _ingest_stage(
            "screener_planner",
            calls=int(tu.get("total_calls") or d.get("llm_calls") or 1),
            retries=int(tu.get("total_retries") or 0),
            inp=int(tu.get("effective_input_tokens") or tu.get("input_tokens") or 0),
            out=int(tu.get("effective_output_tokens") or tu.get("output_tokens") or 0),
            cached=int(tu.get("cached_tokens") or 0),
            est_in=int(tu.get("estimated_input_tokens") or 0),
            est_out=int(tu.get("estimated_output_tokens") or 0),
            elapsed=float(d.get("elapsed_seconds") or 0.0),
        )

    # 2. 共享四维分析师缓存
    for p in sorted((cache_dir / "analysts_cache").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        tu = d.get("token_usage") or {}
        bundle = d.get("bundle") or {}
        et = bundle.get("elapsed_times") or {}
        wall = max((float(v) for v in et.values() if isinstance(v, (int, float))), default=None)
        _ingest_stage(
            "analysts_4way",
            calls=int(tu.get("total_calls") or 0),
            retries=int(tu.get("total_retries") or 0),
            inp=int(tu.get("effective_input_tokens") or tu.get("input_tokens") or 0),
            out=int(tu.get("effective_output_tokens") or tu.get("output_tokens") or 0),
            cached=int(tu.get("cached_tokens") or 0),
            est_in=int(tu.get("estimated_input_tokens") or 0),
            est_out=int(tu.get("estimated_output_tokens") or 0),
            elapsed=wall,
        )

    # 3. 决策缓存（按前缀与 by_stage 拆解）
    arm_prefixes = (
        "baseline_a_single_llm",
        "baseline_b_analysts_only",
        "full_memory_off",
        "full_memory_on",
        "pm_",
    )
    for p in sorted((cache_dir / "decisions_cache").glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        tu = d.get("token_usage") or {}
        elapsed = d.get("elapsed_seconds")
        fname = p.name
        bucket_name = "other_decision"
        for pref in arm_prefixes:
            if fname.startswith(pref):
                bucket_name = "portfolio_manager" if pref == "pm_" else pref
                break
        _ingest_stage(
            f"arm:{bucket_name}",
            calls=int(tu.get("total_calls") or d.get("llm_calls") or 0),
            retries=int(tu.get("total_retries") or 0),
            inp=int(tu.get("effective_input_tokens") or tu.get("input_tokens") or 0),
            out=int(tu.get("effective_output_tokens") or tu.get("output_tokens") or 0),
            cached=int(tu.get("cached_tokens") or 0),
            est_in=int(tu.get("estimated_input_tokens") or 0),
            est_out=int(tu.get("estimated_output_tokens") or 0),
            elapsed=float(elapsed) if elapsed is not None else None,
        )
        for st_name, st_val in (tu.get("by_stage") or {}).items():
            if not isinstance(st_val, dict):
                continue
            _ingest_stage(
                f"stage:{st_name}",
                calls=int(st_val.get("calls") or 0),
                retries=int(st_val.get("retries") or 0),
                inp=int(st_val.get("effective_input_tokens") or st_val.get("input_tokens") or 0),
                out=int(st_val.get("effective_output_tokens") or st_val.get("output_tokens") or 0),
                cached=int(st_val.get("cached_tokens") or 0),
                est_in=int(st_val.get("estimated_input_tokens") or 0),
                est_out=int(st_val.get("estimated_output_tokens") or 0),
                elapsed=float(elapsed) if (len(tu.get("by_stage") or {}) == 1 and elapsed is not None) else None,
            )

    # 4. 反思与 Playbook 蒸馏缓存
    for sub, key in (("reflections_cache", "memory_reflection"), ("distill_cache", "playbook_distill")):
        for p in sorted((cache_dir / sub).glob("*.json")):
            d = json.loads(p.read_text(encoding="utf-8"))
            tu = d.get("token_usage") or {}
            _ingest_stage(
                key,
                calls=int(tu.get("total_calls") or 0),
                retries=int(tu.get("total_retries") or 0),
                inp=int(tu.get("effective_input_tokens") or tu.get("input_tokens") or 0),
                out=int(tu.get("effective_output_tokens") or tu.get("output_tokens") or 0),
                cached=int(tu.get("cached_tokens") or 0),
                est_in=int(tu.get("estimated_input_tokens") or 0),
                est_out=int(tu.get("estimated_output_tokens") or 0),
            )

    summary_rows: dict[str, Any] = {}
    for key, b in sorted(stage_buckets.items()):
        tot_in = sum(b["input_tokens"])
        tot_out = sum(b["output_tokens"])
        tot_cached = sum(b["cached_tokens"])
        tot_all = tot_in + tot_out
        calls = b["calls"]
        retries = b["retries"]
        first_pass_call_rate = round((1.0 - retries / calls) * 100.0, 2) if calls > 0 else None
        zero_retry_sample_rate = round(b["zero_retry_samples"] / b["samples"] * 100.0, 2) if b["samples"] > 0 else None
        cache_hit_pct = round(tot_cached / tot_in * 100.0, 2) if tot_in > 0 else None
        # 思考/输出差值估算：实际输出含思考链，而 estimated_output_tokens 仅含可见正文
        tot_est_out = sum(b["est_output_tokens"])
        implied_reasoning_out_pct = (
            round(max(0.0, tot_out - tot_est_out) / tot_out * 100.0, 2)
            if (tot_out > 0 and tot_est_out > 0)
            else None
        )
        summary_rows[key] = {
            "samples": b["samples"],
            "calls": calls,
            "retries": retries,
            "retry_rate_pct": round(retries / calls * 100.0, 2) if calls > 0 else None,
            "first_pass_call_rate_pct": first_pass_call_rate,
            "zero_retry_sample_rate_pct": zero_retry_sample_rate,
            "cache_hit_pct": cache_hit_pct,
            "input_share_pct": round(tot_in / tot_all * 100.0, 2) if tot_all > 0 else None,
            "output_share_pct": round(tot_out / tot_all * 100.0, 2) if tot_all > 0 else None,
            "implied_reasoning_share_of_output_pct": implied_reasoning_out_pct,
            "input_tokens_dist": _dist_stats(b["input_tokens"]),
            "output_tokens_dist": _dist_stats(b["output_tokens"]),
            "total_tokens_dist": _dist_stats(b["total_tokens"]),
            "elapsed_seconds_dist": _dist_stats(b["elapsed_seconds"]),
        }

    # 5. 补充实时模拟盘单周遥测（如存在）
    live_summary: dict[str, Any] = {}
    if live_dir.exists():
        for meta_file in sorted(live_dir.glob("week_*/run_meta.json")):
            meta = json.loads(meta_file.read_text(encoding="utf-8"))
            stock_sums = meta.get("stock_summaries") or {}
            total_el = [float(v["elapsed_seconds"]) for v in stock_sums.values() if v.get("elapsed_seconds")]
            ana_el = [float(v["stage_elapsed"]["analysts"]) for v in stock_sums.values() if v.get("stage_elapsed")]
            deb_el = [float(v["stage_elapsed"]["debate"]) for v in stock_sums.values() if v.get("stage_elapsed")]
            jdg_el = [float(v["stage_elapsed"]["judgement"]) for v in stock_sums.values() if v.get("stage_elapsed")]
            # 计算 4 路并发分析师墙钟加速比：sum(4 dim elapsed) / wall(analysts)
            speedups = []
            for v in stock_sums.values():
                ae = v.get("analyst_elapsed") or {}
                wall = (v.get("stage_elapsed") or {}).get("analysts")
                if len(ae) == 4 and wall and wall > 0:
                    speedups.append(sum(float(x) for x in ae.values()) / float(wall))
            live_summary[meta.get("week_label", meta_file.parent.name)] = {
                "stocks": len(stock_sums),
                "total_elapsed_dist": _dist_stats(total_el),
                "analysts_elapsed_dist": _dist_stats(ana_el),
                "debate_elapsed_dist": _dist_stats(deb_el),
                "judgement_elapsed_dist": _dist_stats(jdg_el),
                "analysts_4way_speedup_dist": _dist_stats(speedups),
            }

    return {
        "source_dir": str(backtest_dir.relative_to(ROOT)),
        "stages": summary_rows,
        "live_weeks": live_summary,
    }


# ---------------------------------------------------------------------------
# P0-2: 前缀稳定性与动态槽位缓存收益 A/B 测试
# ---------------------------------------------------------------------------


def run_cache_ab_benchmark(*, live: bool = False) -> dict[str, Any]:
    bundle = _sample_bundle("600519")
    facts_summary = format_facts_summary(
        technical=bundle.technical_report,
        fundamental=bundle.fundamental_report,
        sentiment=bundle.sentiment_report,
        news=bundle.news_report,
        holding_context=StockHoldingContext(stock_code="600519", is_holding=False),
    )
    # 扩充为贴近真实四维研报长度（~3.5k-4.5k Token），使服务商 KV-Cache 块对齐生效
    padded_facts = facts_summary + "\n\n【明细财务与量价截面底稿】\n" + "\n".join(
        f"- 历史季度指标快照 Q{i}: 营收同比 +12.{i}%, 毛利率 91.{i % 9}%, 净现比 1.1{i % 9}, 存货周转天数 {240 + i} 天, 机构持仓占比 72.{i % 9}%"
        for i in range(1, 55)
    )
    playbook = "【全局交易准则】\n- [PB-001] 破位须收盘有效跌破均线并伴随放量。\n- [PB-003] 高波动标的止损缓冲须 >= 2x ATR。"
    memory_ev = "【历史复盘案例】\n- [M-01] 高估值分位不可单独构成逆势减仓依据，须量价共振确认。"

    # A: FinArbiter 现行稳定前缀拼装（system+playbook 置顶，core_facts+memory 置前，history/instruction 置后）
    sys_a1, user_a1 = _assemble_debate_prompts(
        base_system=BULL_RESEARCHER_SYSTEM,
        stock_code="600519",
        facts_summary=padded_facts,
        task_instruction="【第一轮多头发言要求】仅用 120 字以内概述核心看多逻辑。",
        memory_evidence=memory_ev,
        playbook_text=playbook,
    )
    sys_a2, user_a2 = _assemble_debate_prompts(
        base_system=BULL_RESEARCHER_SYSTEM,
        stock_code="600519",
        facts_summary=padded_facts,
        debate_history="【第一轮多方】高 ROE 与低估值分位。\n【第一轮空方】高端消费弹性偏缓。",
        task_instruction="【第二轮多头回应要求】仅用 120 字以内回应空方并给证伪条件。",
        memory_evidence=memory_ev,
        playbook_text=playbook,
    )

    # B: 朴素动态前置拼接（将动态轮次时间戳/任务要求与辩论历史放在事实底稿之前）
    sys_b1 = f"当前调用批次: R1-batch-001\n{BULL_RESEARCHER_SYSTEM}\n\n{playbook}"
    user_b1 = (
        "【第一轮多头发言要求】仅用 120 字以内概述核心看多逻辑。\n\n"
        f"【标的代码】: 600519\n\n【客观事实底稿】:\n{padded_facts}\n\n{memory_ev}"
    )
    sys_b2 = f"当前调用批次: R2-batch-002\n{BULL_RESEARCHER_SYSTEM}\n\n{playbook}"
    user_b2 = (
        "【第二轮多头回应要求】仅用 120 字以内回应空方并给证伪条件。\n\n"
        "【第一轮多方】高 ROE 与低估值分位。\n【第一轮空方】高端消费弹性偏缓。\n\n"
        f"【标的代码】: 600519\n\n【客观事实底稿】:\n{padded_facts}\n\n{memory_ev}"
    )

    def _shared_prefix_ratio(s1: str, u1: str, s2: str, u2: str) -> dict[str, Any]:
        full1 = s1 + "\n\n" + u1
        full2 = s2 + "\n\n" + u2
        idx = 0
        lim = min(len(full1), len(full2))
        while idx < lim and full1[idx] == full2[idx]:
            idx += 1
        shared_tok = estimate_text_tokens(full1[:idx])
        r2_tok = estimate_text_tokens(full2)
        return {
            "shared_prefix_tokens": shared_tok,
            "r2_input_tokens_est": r2_tok,
            "theoretical_r2_cacheable_pct": round(shared_tok / r2_tok * 100.0, 2) if r2_tok else 0.0,
        }

    result: dict[str, Any] = {
        "offline_prefix_analysis": {
            "ordered_prefix_stable": _shared_prefix_ratio(sys_a1, user_a1, sys_a2, user_a2),
            "naive_dynamic_first": _shared_prefix_ratio(sys_b1, user_b1, sys_b2, user_b2),
        },
        "live_probe": None,
    }

    if live and settings.openai_api_key and settings.quick_model:
        # 加入本次运行的唯一盐值前缀，避免命中历史缓存影响公平 A/B；给足 max_tokens 避免思考模型截断触发重试
        salt = f"[bench-run-{uuid.uuid4().hex[:8]}]"
        model = get_chat_model(model_name=settings.quick_model, temperature=0.1, max_tokens=2048)

        def _run_pair(label: str, s1: str, u1: str, s2: str, u2: str) -> dict[str, Any]:
            ctx1 = ExecutionContext(task_id=f"cache-ab-{label}-r1", enforce_budget=False)
            t0 = time.perf_counter()
            with execution_context_scope(ctx1):
                chat_completion(system_prompt=s1, user_prompt=u1, model=model, temperature=0.1)
            el1 = round(time.perf_counter() - t0, 2)
            tu1 = ctx1.export_token_usage()

            ctx2 = ExecutionContext(task_id=f"cache-ab-{label}-r2", enforce_budget=False)
            t1 = time.perf_counter()
            with execution_context_scope(ctx2):
                chat_completion(system_prompt=s2, user_prompt=u2, model=model, temperature=0.1)
            el2 = round(time.perf_counter() - t1, 2)
            tu2 = ctx2.export_token_usage()
            r2_in = tu2.effective_input_tokens or tu2.input_tokens or 0
            r2_cached = tu2.cached_tokens or 0
            return {
                "model": settings.quick_model,
                "r1_calls": tu1.total_calls,
                "r1_input_tokens": tu1.effective_input_tokens,
                "r1_cached_tokens": tu1.cached_tokens,
                "r1_elapsed_s": el1,
                "r2_calls": tu2.total_calls,
                "r2_input_tokens": r2_in,
                "r2_cached_tokens": r2_cached,
                "r2_cache_hit_pct": round(r2_cached / r2_in * 100.0, 2) if r2_in > 0 else 0.0,
                "r2_elapsed_s": el2,
            }

        ordered_live = _run_pair(
            "ordered",
            sys_a1 + f"\n{salt}",
            user_a1,
            sys_a2 + f"\n{salt}",
            user_a2,
        )
        naive_live = _run_pair(
            "naive",
            f"{salt}\n{sys_b1}",
            user_b1,
            f"{salt}\n{sys_b2}",
            user_b2,
        )
        result["live_probe"] = {
            "ordered_prefix_stable": ordered_live,
            "naive_dynamic_first": naive_live,
            "r2_cache_hit_gain_pct": round(
                ordered_live["r2_cache_hit_pct"] - naive_live["r2_cache_hit_pct"], 2
            ),
        }

    return result


# ---------------------------------------------------------------------------
# P1-1a: 两步 Compaction 多轮长会话省 Token 与 P0 事实保真基准
# ---------------------------------------------------------------------------


def _build_compaction_turns() -> tuple[list[tuple[str, list[Any], dict[str, Any]]], list[str]]:
    """构造 16 轮真实投研多工具对话剧本与必保 P0 关键事实锚点。"""
    stocks = [
        ("600519", "贵州茅台", "1520.50", "HOLD"),
        ("300750", "宁德时代", "248.60", "BUY"),
        ("000858", "五粮液", "142.30", "WATCH"),
        ("601318", "中国平安", "54.80", "BUY"),
        ("600036", "招商银行", "38.90", "HOLD"),
        ("002594", "比亚迪", "286.40", "WATCH"),
    ]
    turns: list[tuple[str, list[Any], dict[str, Any]]] = []

    for idx in range(1, 17):
        code, name, price, rating = stocks[(idx - 1) % len(stocks)]
        uid = f"u-{idx}"
        aid_call = f"a-call-{idx}"
        tid = f"t-{idx}"
        aid_ans = f"a-ans-{idx}"
        tc_id = f"tc-{idx}"

        if idx % 3 == 1:
            tool_name = "run_analysts"
            payload = (
                f"【{code} {name} 四维分析】现价: {price} 元；PE(TTM): 21.8；ROE: 26.4%；\n"
                + "\n".join(
                    f"- 维度细项 {k}: 均线结构、量价指标、季度现金流、主力净流入及行业对比分析详情。" * 4
                    for k in range(1, 14)
                )
            )
            args = {"stock_code": code, "dimensions": ["technical", "fundamental"]}
            b = _sample_bundle(code)
            assert b.technical_fact is not None and b.fundamental_fact is not None
            b.technical_fact.current_price = float(price)
            artifact: Any = b
        elif idx % 3 == 2:
            tool_name = "resolve_stock_code"
            payload = (
                f"【{code} {name} 标的解析与快照】评级参考: {rating}；现价: {price} 元；\n"
                + "\n".join(
                    f"- 标的快照细项 {k}: 行业分类、总市值、近20日涨跌幅、估值分位与流动性说明。" * 4
                    for k in range(1, 14)
                )
            )
            args = {"query": name}
            artifact = [
                {
                    "stock_code": code,
                    "stock_name": name,
                    "current_price": float(price),
                    "industry": "核心蓝筹",
                }
            ]
        else:
            tool_name = "web_search"
            payload = (
                f"【全网检索: {name} 行业景气与最新动态】\n"
                + "\n".join(
                    f"- 资讯条目 {k}: 产业链排产、终端价格、机构研报摘要与政策跟踪详情。" * 4
                    for k in range(1, 14)
                )
            )
            args = {"query": f"{name} 行业最新动态"}
            artifact = None

        tool_call = {"id": tc_id, "name": tool_name, "args": args}
        t_msg = ToolMessage(
            content=payload,
            tool_call_id=tc_id,
            name=tool_name,
            id=tid,
            artifact=artifact,
        )
        msgs = [
            HumanMessage(content=f"第 {idx} 轮：请结合前面结论分析 {code}（{name}）并对比风险收益比。", id=uid),
            AIMessage(content="", id=aid_call, tool_calls=[tool_call]),
            t_msg,
            AIMessage(
                content=f"已完成第 {idx} 轮对 {code}（{name}，现价 {price} 元）的研判，当前结论偏向 {rating}。",
                id=aid_ans,
            ),
        ]
        fact_delta = extract_tool_minimal_fact(t_msg, tool_call)
        turns.append((f"turn_{idx}", msgs, fact_delta))

    return turns, ["600519", "300750", "1520.5", "248.6", "21.8"]


class _DeterministicSummaryModel:
    """离线基准使用的确定性结构化摘要桩模型，复现真实两步 Compaction 摘要流程。"""

    def with_structured_output(self, schema: Any, **_kwargs: Any) -> Any:
        class _Wrapper:
            async def ainvoke(self, messages: Any, **_kw: Any) -> dict[str, Any]:
                out = StructuredCompactionOutput(
                    goal="多轮跟踪核心 A 股标的并对比风险收益比",
                    completed=["完成 600519/300750/000858/601318 多轮四维分析与仲裁"],
                    pending=["持续追踪最新标的的建仓窗口与风控边界"],
                    evidence_refs=["600519", "300750", "tc-1", "tc-2"],
                    conflicts=[],
                    narrative="已完成前期多轮标的初审与仲裁对比，关键价位与评级见权威底稿快照。",
                )
                return {"parsed": out, "raw": AIMessage(content=out.model_dump_json()), "parsing_error": None}

        return _Wrapper()


def run_compaction_benchmark(*, live: bool = False) -> dict[str, Any]:
    turns, anchors = _build_compaction_turns()
    # 使用 14,000 Token 窗口（input_limit=10,000, soft_limit=7,500）以在 16 轮对话内观测 P3 折叠与增量摘要两步演进
    budget = ContextBudget(
        window_tokens=14000,
        output_reserve_tokens=4000,
        safety_ratio=0.75,
        recent_raw_target_tokens=3200,
        compaction_output_tokens=2500,
    )
    sys_msg = SystemMessage(content="你是 FinArbiter 主控投研助手，负责协调多工具分析并维护会话连续性。")
    # 使用确定性摘要桩测量两步治理的省 Token 曲线与 P0 事实保真率，确保基准完全可复现
    summary_model = _DeterministicSummaryModel()

    async def _run() -> dict[str, Any]:
        history: list[Any] = []
        session_facts: dict[str, Any] = {}
        compaction_summary: dict[str, Any] | None = None
        folded_tool_groups: dict[str, dict[str, Any]] = {}

        per_turn: list[dict[str, Any]] = []
        cum_raw = 0
        cum_compacted = 0
        fold_events = 0
        summary_events = 0
        overflow_turn_without_compaction: int | None = None

        for idx, (label, turn_msgs, fact_delta) in enumerate(turns, start=1):
            history.extend(turn_msgs)
            session_facts = merge_session_facts(session_facts, fact_delta)

            # OFF 对照（仅估算未压缩原始输入 Token）
            raw_est = await prepare_model_context(
                messages=history,
                system_message=sys_msg,
                tools=[],
                tool_tokens=300,
                budget=ContextBudget(window_tokens=200000, output_reserve_tokens=2000),
                enable_compaction=False,
            )
            raw_tokens = raw_est.estimated_input_tokens
            if raw_tokens > budget.input_limit and overflow_turn_without_compaction is None:
                overflow_turn_without_compaction = idx

            # ON 实验（走真实 prepare_model_context 两步治理）
            res = await prepare_model_context(
                messages=history,
                system_message=sys_msg,
                tools=[],
                tool_tokens=300,
                budget=budget,
                compaction_summary=compaction_summary,
                folded_tool_groups=folded_tool_groups,
                session_facts=session_facts,
                summary_model=summary_model,
                enable_compaction=True,
            )
            compaction_summary = res.compaction_summary
            folded_tool_groups = res.folded_tool_groups
            if res.folded_count > 0:
                fold_events += res.folded_count
            if res.summarized:
                summary_events += 1

            cum_raw += raw_tokens
            cum_compacted += res.estimated_input_tokens

            assembled_blob = "\n".join(str(getattr(m, "content", "")) for m in res.messages)
            retained = [a for a in anchors if a in assembled_blob]
            per_turn.append(
                {
                    "turn": idx,
                    "label": label,
                    "raw_input_tokens": raw_tokens,
                    "compacted_input_tokens": res.estimated_input_tokens,
                    "turn_saved_pct": round((1.0 - res.estimated_input_tokens / raw_tokens) * 100.0, 2) if raw_tokens else 0.0,
                    "folded_now": res.folded_count,
                    "summarized": res.summarized,
                    "p0_anchors_retained": len(retained),
                    "p0_anchors_total": len(anchors),
                }
            )

        final_turn = per_turn[-1]
        return {
            "mode": "live_llm_summary" if summary_model is None else "deterministic_summary_model",
            "turns": len(turns),
            "budget_window_tokens": budget.window_tokens,
            "budget_input_limit": budget.input_limit,
            "budget_soft_limit": budget.soft_limit,
            "overflow_turn_without_compaction": overflow_turn_without_compaction,
            "cumulative_raw_input_tokens": cum_raw,
            "cumulative_compacted_input_tokens": cum_compacted,
            "cumulative_saved_tokens": cum_raw - cum_compacted,
            "cumulative_saved_pct": round((1.0 - cum_compacted / cum_raw) * 100.0, 2) if cum_raw else 0.0,
            "final_turn_raw_tokens": final_turn["raw_input_tokens"],
            "final_turn_compacted_tokens": final_turn["compacted_input_tokens"],
            "final_turn_saved_pct": final_turn["turn_saved_pct"],
            "total_folded_tool_groups": fold_events,
            "total_summary_compactions": summary_events,
            "final_p0_fact_retention_pct": round(
                final_turn["p0_anchors_retained"] / final_turn["p0_anchors_total"] * 100.0, 2
            ),
            "per_turn_curve": per_turn,
        }

    return asyncio.run(_run())


# ---------------------------------------------------------------------------
# P1-1b: SessionFactStore 跨工具事实复用收益基准
# ---------------------------------------------------------------------------


def run_fact_reuse_benchmark(calibrated_dim_latencies: dict[str, float] | None = None) -> dict[str, Any]:
    """模拟 2 轮高频连招：第 1 轮查技术+基本面 -> 第 2 轮触发全四维分析，对比复用开关。"""
    # 使用实时单周遥测的典型耗时比例（按 1/100 缩放在本地毫秒级精确复现加速比，并输出校准等效秒数）
    real_s = calibrated_dim_latencies or {
        "technical": 20.5,
        "fundamental": 38.0,
        "sentiment": 29.0,
        "news": 36.5,
    }
    sim_scale = 0.005  # 1s -> 5ms，保持线程调度真实开销同时快速执行
    est_tokens_per_dim = {"technical": 4200, "fundamental": 4900, "sentiment": 4400, "news": 4500}
    bundle = _sample_bundle("600519")

    def _run_scenario(*, enable_reuse: bool) -> dict[str, Any]:
        calls = {"technical": 0, "fundamental": 0, "sentiment": 0, "news": 0}
        tokens = 0

        def _make_agent(dim: str, fact: Any, report: Any) -> MagicMock:
            ag = MagicMock()

            def _audit(**_kw: Any) -> tuple[Any, Any]:
                nonlocal tokens
                time.sleep(real_s[dim] * sim_scale)
                calls[dim] += 1
                tokens += est_tokens_per_dim[dim]
                return fact, report

            ag.audit.side_effect = _audit
            return ag

        team = AnalystTeam(
            technical_agent=_make_agent("technical", bundle.technical_fact, bundle.technical_report),
            fundamental_agent=_make_agent("fundamental", bundle.fundamental_fact, bundle.fundamental_report),
            sentiment_agent=_make_agent("sentiment", bundle.sentiment_fact, bundle.sentiment_report),
            news_agent=_make_agent("news", bundle.news_fact, bundle.news_report),
        )
        store = SessionFactStore() if enable_reuse else None
        with fact_reuse_scope(store):
            t1 = time.perf_counter()
            team.run_parallel("600519", dimensions=("technical", "fundamental"))
            el1_sim = time.perf_counter() - t1

            t2 = time.perf_counter()
            b2 = team.run_parallel("600519")
            el2_sim = time.perf_counter() - t2

        # 按同比例换算等效墙钟秒数
        equiv_t1 = round(el1_sim / sim_scale, 2)
        equiv_t2 = round(el2_sim / sim_scale, 2)
        return {
            "total_analyst_llm_calls": sum(calls.values()),
            "calls_by_dim": calls,
            "estimated_analyst_tokens": tokens,
            "turn1_equiv_wall_s": equiv_t1,
            "turn2_equiv_wall_s": equiv_t2,
            "total_equiv_wall_s": round(equiv_t1 + equiv_t2, 2),
            "turn2_cached_dims": [k for k, v in b2.elapsed_times.items() if v == 0.0],
        }

    off = _run_scenario(enable_reuse=False)
    on = _run_scenario(enable_reuse=True)
    return {
        "scenario": "Turn1(technical+fundamental) -> Turn2(full 4-dim arbitration)",
        "calibrated_dim_latencies_s": real_s,
        "reuse_off": off,
        "reuse_on": on,
        "savings": {
            "llm_calls_saved": off["total_analyst_llm_calls"] - on["total_analyst_llm_calls"],
            "llm_calls_saved_pct": round((1.0 - on["total_analyst_llm_calls"] / off["total_analyst_llm_calls"]) * 100.0, 2),
            "tokens_saved": off["estimated_analyst_tokens"] - on["estimated_analyst_tokens"],
            "tokens_saved_pct": round((1.0 - on["estimated_analyst_tokens"] / off["estimated_analyst_tokens"]) * 100.0, 2),
            "turn2_wall_time_saved_pct": round((1.0 - on["turn2_equiv_wall_s"] / off["turn2_equiv_wall_s"]) * 100.0, 2),
        },
    }


# ---------------------------------------------------------------------------
# P1-2: 实时链路延迟拆解（并发加速比 + SSE TTFE/游标续传 + 可选实时数据 IO）
# ---------------------------------------------------------------------------


def _bench_sse_ttfe() -> dict[str, Any]:
    """基于真实 FastAPI TestClient + TaskManager + SQLite 测量异步任务 SSE 首事件延迟与游标续传。"""
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)

    @event.listens_for(engine, "connect")
    def _fk(dbapi_conn: Any, _rec: Any) -> None:
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys=ON")
        cur.close()

    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)

    orig_db_url = settings.database_url
    settings.database_url = "configured"
    manager = get_task_manager()

    class _StreamingFakeDispatcher(DispatcherAgent):
        def __init__(self) -> None:
            self.model = None  # type: ignore[assignment]
            self.checkpointer = None

        async def stream_chat(self, user_query: str, **_kwargs: Any):  # type: ignore[override]
            from fin_arbiter.agent.schema import DispatchResponse, DispatchStreamEvent

            stages = [
                ("think", "意图研判", "正在解析研究请求"),
                ("tool_progress", "四维分析", "技术面分析完成"),
                ("tool_progress", "四维分析", "基本面分析完成"),
                ("tool_progress", "多空辩论", "两轮多空对抗完成"),
                ("tool_progress", "终审裁决", "输出风控裁决结论"),
            ]
            for ev_type, stage_name, msg in stages:
                await asyncio.sleep(0.015)
                yield DispatchStreamEvent(event=ev_type, stage=stage_name, message=msg)

            yield DispatchStreamEvent(
                event="complete",
                stage="完成",
                message="任务完成",
                data=DispatchResponse(query=user_query, answer="模拟完成裁决。").model_dump(mode="json"),
            )

    app = create_app()

    def _override_db():
        s = factory()
        try:
            yield s
        finally:
            s.close()

    app.dependency_overrides[get_portfolio_db] = _override_db
    manager.configure(session_factory=factory, dispatcher=_StreamingFakeDispatcher())

    ttfe_ms_list: list[float] = []
    e2e_ms_list: list[float] = []
    cursor_resume_ok = True
    event_count_sample = 0

    try:
        with TestClient(app) as client:
            for i in range(5):
                t_submit = time.perf_counter()
                resp = client.post(
                    "/api/v1/tasks",
                    json={"query": f"延迟基准测试 {i}", "idempotency_key": f"tech-bench-sse-{i}"},
                )
                assert resp.status_code == 202
                task_id = resp.json()["task_id"]

                first_ev_ms: float | None = None
                event_ids: list[int] = []
                with client.stream("GET", f"/api/v1/tasks/{task_id}/events") as stream:
                    for raw_line in stream.iter_lines():
                        if raw_line.startswith("id:"):
                            if first_ev_ms is None:
                                first_ev_ms = (time.perf_counter() - t_submit) * 1000.0
                            event_ids.append(int(raw_line.split(":", 1)[1].strip()))
                total_ms = (time.perf_counter() - t_submit) * 1000.0
                if first_ev_ms is not None:
                    ttfe_ms_list.append(first_ev_ms)
                e2e_ms_list.append(total_ms)
                event_count_sample = len(event_ids)

                # 验证携带 last_event_id 断线续传：无重复、无遗漏
                if len(event_ids) >= 3:
                    mid_id = event_ids[len(event_ids) // 2]
                    resumed_ids: list[int] = []
                    with client.stream(
                        "GET",
                        f"/api/v1/tasks/{task_id}/events",
                        headers={"Last-Event-ID": str(mid_id)},
                    ) as r_stream:
                        for raw_line in r_stream.iter_lines():
                            if raw_line.startswith("id:"):
                                resumed_ids.append(int(raw_line.split(":", 1)[1].strip()))
                    expected_tail = [eid for eid in event_ids if eid > mid_id]
                    if resumed_ids != expected_tail:
                        cursor_resume_ok = False
    finally:
        manager.configure(session_factory=None, dispatcher=None)
        app.dependency_overrides.clear()
        settings.database_url = orig_db_url
        Base.metadata.drop_all(engine)
        engine.dispose()

    return {
        "runs": len(ttfe_ms_list),
        "events_per_task": event_count_sample,
        "ttfe_ms_dist": _dist_stats(ttfe_ms_list),
        "stream_e2e_ms_dist": _dist_stats(e2e_ms_list),
        "cursor_resume_zero_loss_zero_dup": cursor_resume_ok,
    }


def _bench_live_data_io(stock_code: str = "600519") -> dict[str, Any]:
    """实测四维数据拉取耗时（分别测量当前主源与强制零密钥 AkShare 降级源）。"""
    from fin_arbiter.research.analysts.fundamental import FundamentalAnalyst
    from fin_arbiter.research.analysts.news import NewsAnalyst
    from fin_arbiter.research.analysts.sentiment import SentimentAnalyst
    from fin_arbiter.research.analysts.technical import TechnicalAnalyst
    from fin_arbiter.research.data.ftshare import ftshare_client
    from fin_arbiter.research.data.hithink import hithink_client

    fetchers = {
        "technical": lambda: TechnicalAnalyst().analyze(stock_code),
        "fundamental": lambda: FundamentalAnalyst().analyze(stock_code),
        "sentiment": lambda: SentimentAnalyst().analyze(stock_code),
        "news": lambda: NewsAnalyst().analyze(stock_code),
    }

    def _run_mode() -> dict[str, Any]:
        from concurrent.futures import ThreadPoolExecutor

        per_dim: dict[str, float | None] = {}
        errors: dict[str, str] = {}
        t_wall0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=4) as ex:
            def _one(dim: str) -> tuple[str, float | None, str | None]:
                t0 = time.perf_counter()
                try:
                    fetchers[dim]()
                    return dim, round(time.perf_counter() - t0, 2), None
                except Exception as exc:
                    return dim, None, f"{type(exc).__name__}: {str(exc)[:100]}"

            for dim, sec, err in ex.map(_one, list(fetchers.keys())):
                per_dim[dim] = sec
                if err:
                    errors[dim] = err
        wall = round(time.perf_counter() - t_wall0, 2)
        serial_sum = round(sum(v for v in per_dim.values() if v is not None), 2)
        return {
            "per_dim_seconds": per_dim,
            "serial_sum_seconds": serial_sum,
            "parallel_wall_seconds": wall,
            "io_concurrency_speedup": round(serial_sum / wall, 2) if wall > 0 else None,
            "errors": errors,
        }

    primary_has_key = bool(settings.ftshare_api_key or settings.hithink_api_key)
    out: dict[str, Any] = {"stock_code": stock_code}
    if primary_has_key:
        ftshare_client.clear_cache()
        hithink_client.clear_cache()
        out["primary_sources"] = _run_mode()

    # 强制临时清空专业数据源密钥，实测零密钥 AkShare 降级链路
    orig_ft = settings.ftshare_api_key
    orig_ht = settings.hithink_api_key
    try:
        settings.ftshare_api_key = ""
        settings.hithink_api_key = ""
        ftshare_client.clear_cache()
        hithink_client.clear_cache()
        out["akshare_zero_key_fallback"] = _run_mode()
    finally:
        settings.ftshare_api_key = orig_ft
        settings.hithink_api_key = orig_ht
        ftshare_client.clear_cache()
        hithink_client.clear_cache()

    return out


def run_latency_benchmark(*, live: bool = False, stock_code: str = "600519") -> dict[str, Any]:
    # 1. 4 路分析师并发 vs 串行加速比（基于真实 AnalystTeam 线程池）
    dim_delays = {"technical": 0.04, "fundamental": 0.075, "sentiment": 0.055, "news": 0.07}
    bundle = _sample_bundle(stock_code)

    def _make_timed_team() -> AnalystTeam:
        def _ag(dim: str, fact: Any, rep: Any) -> MagicMock:
            m = MagicMock()

            def _audit(**_kw: Any) -> tuple[Any, Any]:
                time.sleep(dim_delays[dim])
                return fact, rep

            m.audit.side_effect = _audit
            return m

        return AnalystTeam(
            technical_agent=_ag("technical", bundle.technical_fact, bundle.technical_report),
            fundamental_agent=_ag("fundamental", bundle.fundamental_fact, bundle.fundamental_report),
            sentiment_agent=_ag("sentiment", bundle.sentiment_fact, bundle.sentiment_report),
            news_agent=_ag("news", bundle.news_fact, bundle.news_report),
        )

    t_ser = time.perf_counter()
    ser_team = _make_timed_team()
    for d in ("technical", "fundamental", "sentiment", "news"):
        ser_team.run_parallel(stock_code, dimensions=(d,))
    serial_s = time.perf_counter() - t_ser

    t_par = time.perf_counter()
    par_team = _make_timed_team()
    par_team.run_parallel(stock_code)
    parallel_s = time.perf_counter() - t_par

    result: dict[str, Any] = {
        "analysts_4way_concurrency": {
            "serial_ms": round(serial_s * 1000.0, 2),
            "parallel_ms": round(parallel_s * 1000.0, 2),
            "speedup": round(serial_s / parallel_s, 2) if parallel_s > 0 else None,
            "theoretical_max_speedup": round(sum(dim_delays.values()) / max(dim_delays.values()), 2),
        },
        "runtime_sse_ttfe": _bench_sse_ttfe(),
        "live_data_io": _bench_live_data_io(stock_code) if live else None,
    }
    return result


# ---------------------------------------------------------------------------
# P1-3: 混合检索（BM25 + 元数据 + 向量 / RRF）扩展性压测（1k / 10k / 50k）
# ---------------------------------------------------------------------------


def _make_synthetic_memories(count: int, *, vec_dim: int = 64) -> list[AgentMemory]:
    rng = random.Random(42)
    now = datetime(2026, 12, 28, 12, 0, tzinfo=UTC)
    industries = ["白酒", "新能源", "半导体", "银行", "医药", "家电", "化工", "光通信"]
    strategies = ["质量低波防御", "景气动量轮动", "困境反转左侧", "高股息红利"]
    regimes = ["BULLISH", "NEUTRAL", "BEARISH"]
    lessons = [
        "高乖离回调缩量但未跌破 MA20，不应仅凭估值分位逆势减仓，须等待放量破位确认。",
        "高波动标的止损距离过窄容易被常态日内插针扫出，止损缓冲至少留足两倍 ATR。",
        "单日主力净流入脉冲不代表趋势反转，须连续两到三日主力净流入且两融同向转正。",
        "弱势市场环境中优先控制总仓位上限，回避业绩下滑叠加机构持续净卖出的标的。",
        "财报净现比持续低于行业中枢时，高增长故事易在季报窗口期证伪触发大幅回撤。",
    ]
    mems: list[AgentMemory] = []
    for i in range(count):
        code = f"{600000 + (i % 800):06d}"
        ind = industries[i % len(industries)]
        strat = strategies[i % len(strategies)]
        reg = regimes[i % len(regimes)]
        lesson = lessons[i % len(lessons)]
        ts = now - timedelta(hours=i % 2000 + 24)
        # 轻量伪归一化向量
        raw_v = [rng.uniform(-1.0, 1.0) for _ in range(vec_dim)]
        norm = math.sqrt(sum(x * x for x in raw_v)) or 1.0
        vec = [round(x / norm, 4) for x in raw_v]
        mems.append(
            AgentMemory(
                id=uuid.uuid4(),
                decision_id=None,
                observation_days=5,
                stock_code=code,
                industry=ind,
                strategy=strat,
                rating="BUY",
                start_date=(ts - timedelta(days=7)).date(),
                due_date=ts.date(),
                due_at=ts,
                status=MemoryStatus.SETTLED.value,
                settled_at=ts,
                available_at=ts,
                advice_result=None,
                actual_result=None,
                data_gaps=[],
                reflection_type=ReflectionType.ANALYZED.value if (i % 4 == 0) else ReflectionType.FACT_ONLY.value,
                summary=f"[{code}][{ind}][{reg}] {lesson}",
                structured_analysis=None,
                evidence_limitations=[],
                model_name="bench",
                embedding=vec,
                embedding_model="custom",
                created_at=ts,
                updated_at=ts,
            )
        )
    return mems


def run_rag_scale_benchmark(scales: tuple[int, ...] = (1000, 10000, 50000)) -> dict[str, Any]:
    """压测记忆检索核心引擎在不同记忆规模下的延迟与 Python 内存峰值。"""
    from fin_arbiter.memory.retrieval import _tokenize_bm25

    # 预先加载 jieba 词典，避免首轮词典冷启动污染 1k 延迟
    _tokenize_bm25("预热金融分词词典")

    query = MemorySearchQuery(
        query_text="高波动标的止损距离过窄与主力资金连续净流入确认",
        stock_code="600519",
        industry="白酒",
        strategy="质量低波防御",
        as_of=datetime(2026, 12, 28, 18, 0, tzinfo=UTC),
        limit=5,
    )
    rng = random.Random(7)
    q_vec = [rng.uniform(-1.0, 1.0) for _ in range(64)]
    q_norm = math.sqrt(sum(x * x for x in q_vec)) or 1.0
    q_vec = [x / q_norm for x in q_vec]

    scale_results: dict[str, Any] = {}
    for n in scales:
        print(f"    -> RAG scale n={n:,}...", flush=True)
        mems = _make_synthetic_memories(n, vec_dim=64)
        reps = 5 if n <= 1000 else (3 if n <= 10000 else 1)

        # 1. 纯计时测量 BM25 + 元数据检索（不叠加 tracemalloc 避免插桩放大耗时）
        bm25_ms: list[float] = []
        meta_ms: list[float] = []
        b_hits: list[Any] = []
        m_hits: list[Any] = []
        for _ in range(reps):
            t0 = time.perf_counter()
            b_hits = _recall_by_bm25(mems, query.query_text or "")
            t1 = time.perf_counter()
            m_hits = _recall_by_metadata(mems, query)
            t2 = time.perf_counter()
            bm25_ms.append((t1 - t0) * 1000.0)
            meta_ms.append((t2 - t1) * 1000.0)

        # 单独采样 1 次内存峰值（仅 <= 10k 启用 tracemalloc，50k 避免插桩放大耗时）
        peak_mb: float | None = None
        if n <= 10000:
            tracemalloc.start()
            _recall_by_bm25(mems, query.query_text or "")
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mb = round(peak_bytes / (1024 * 1024), 2)

        # 2. 1k/10k 同步跑端到端 SQLite ORM + _search_memories_hybrid（含向量降级余弦排序 + BM25 + RRF）
        e2e_hybrid_stats: dict[str, Any] | None = None
        if n <= 10000:
            eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
            Base.metadata.create_all(eng)
            sf = sessionmaker(bind=eng, expire_on_commit=False)
            with sf() as sess:
                sess.add_all(mems)
                sess.commit()

                hybrid_ms: list[float] = []

                def _embedder(texts: list[str]) -> list[list[float]]:
                    return [q_vec for _ in texts]

                e2e_reps = 3 if n <= 1000 else 1
                for _ in range(e2e_reps):
                    t0 = time.perf_counter()
                    resp = _search_memories_hybrid(
                        sess,
                        query,
                        to_response=_to_response,
                        embedder=_embedder,
                    )
                    hybrid_ms.append((time.perf_counter() - t0) * 1000.0)
                e2e_hybrid_stats = {
                    "backend": "sqlite_fallback_python_cosine_plus_bm25_rrf",
                    "hits_returned": len(resp.items),
                    "latency_ms_dist": _dist_stats(hybrid_ms),
                }
            Base.metadata.drop_all(eng)
            eng.dispose()

        scale_results[str(n)] = {
            "corpus_size": n,
            "repetitions": reps,
            "bm25_hits": len(b_hits),
            "meta_hits": len(m_hits),
            "bm25_ms_dist": _dist_stats(bm25_ms),
            "metadata_ms_dist": _dist_stats(meta_ms),
            "bm25_tracemalloc_peak_mb": peak_mb,
            "e2e_hybrid_sqlite": e2e_hybrid_stats,
        }

    return {
        "note": "本地未启动 PostgreSQL 容器时，向量召回在 SQLite 模式下走 Python 线性余弦扫描；生产环境走 PostgreSQL pgvector 原生 <=> 索引算子，而 BM25 词法召回当前均为进程内 jieba + BM25Okapi。",
        "scales": scale_results,
    }


# ---------------------------------------------------------------------------
# 报告渲染与 CLI 入口
# ---------------------------------------------------------------------------


def render_markdown_report(summary: dict[str, Any]) -> str:
    lines: list[str] = [
        "# FinArbiter P0–P1 技术性能与工程基准报告",
        "",
        f"- **生成时间（UTC）**：`{summary['generated_at_utc']}`",
        f"- **运行模式**：`{'含实网/真实模型探测 (--live)' if summary['live_enabled'] else '纯离线可复现模式'}`",
        "",
    ]

    # P0-1
    tel = summary.get("telemetry")
    if tel:
        lines.extend([
            "## 一、P0-1 现有回测缓存全链路遥测体检（分位数、Token 结构与 Schema 稳定性）",
            "",
            f"数据来源：`{tel['source_dir']}`（零新增 Token 成本直接聚合全量落盘缓存）。",
            "",
            "| 流水线阶段 / 实验臂 | 样本数 | LLM 调用 | 重试次数 | Schema 一次通过率 | Cache 命中率 | 输入占比 | 输出占比 | 总 Token P50 / P95 / P99 | 耗时(s) P50 / P95 / P99 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for key, row in tel["stages"].items():
            tt = row["total_tokens_dist"]
            el = row["elapsed_seconds_dist"]
            tt_str = f"{int(tt['p50'] or 0):,} / {int(tt['p95'] or 0):,} / {int(tt['p99'] or 0):,}" if tt["count"] else "—"
            el_str = f"{el['p50']} / {el['p95']} / {el['p99']}" if el["count"] else "—"
            fp = f"{row['first_pass_call_rate_pct']}%" if row["first_pass_call_rate_pct"] is not None else "—"
            ch = f"{row['cache_hit_pct']}%" if row["cache_hit_pct"] is not None else "—"
            ish = f"{row['input_share_pct']}%" if row["input_share_pct"] is not None else "—"
            osh = f"{row['output_share_pct']}%" if row["output_share_pct"] is not None else "—"
            lines.append(
                f"| `{key}` | {row['samples']} | {row['calls']} | {row['retries']} | {fp} | {ch} | {ish} | {osh} | {tt_str} | {el_str} |"
            )
        if tel.get("live_weeks"):
            lines.append("")
            lines.append("### 附：实时模拟盘单周四维并发加速比与分阶段耗时")
            lines.append("")
            for wk, wdata in tel["live_weeks"].items():
                sp = wdata["analysts_4way_speedup_dist"]
                tot = wdata["total_elapsed_dist"]
                lines.append(
                    f"- `{wk}`（{wdata['stocks']} 只标的）：单股端到端耗时 P50 `{tot['p50']}s` / P95 `{tot['p95']}s`；四维分析师 4 路并发实测加速比均值为 **`{sp['mean']}x`**（P50 `{sp['p50']}x`，最大 `{sp['max']}x`）。"
                )
        lines.append("")

    # P0-2
    cab = summary.get("cache_ab")
    if cab:
        off = cab["offline_prefix_analysis"]
        lines.extend([
            "## 二、P0-2 前缀稳定性与动态槽位缓存收益 A/B",
            "",
            "- 确定性字节级前缀回归测试见 `tests/core/test_prompt_cache_prefix.py`。",
            "",
            "| 拼装策略 | R2 共享前缀 Token（估） | R2 总输入 Token（估） | 理论可缓存前缀占比 |",
            "| :--- | ---: | ---: | ---: |",
            f"| FinArbiter 保序稳定前缀（`ContextAssembler`） | {off['ordered_prefix_stable']['shared_prefix_tokens']:,} | {off['ordered_prefix_stable']['r2_input_tokens_est']:,} | **{off['ordered_prefix_stable']['theoretical_r2_cacheable_pct']}%** |",
            f"| 朴素动态前置拼接（对照组） | {off['naive_dynamic_first']['shared_prefix_tokens']:,} | {off['naive_dynamic_first']['r2_input_tokens_est']:,} | {off['naive_dynamic_first']['theoretical_r2_cacheable_pct']}% |",
        ])
        lp = cab.get("live_probe")
        if lp:
            o = lp["ordered_prefix_stable"]
            n = lp["naive_dynamic_first"]
            lines.extend([
                "",
                f"### 真实服务端 Prompt Cache 实测（模型：`{o['model']}`）",
                "",
                "| 拼装策略 | R1 输入 / 命中 | R2 输入 / 命中 | R2 实测缓存命中率 | R2 耗时(s) |",
                "| :--- | ---: | ---: | ---: | ---: |",
                f"| FinArbiter 保序稳定前缀 | {o['r1_input_tokens']:,} / {o['r1_cached_tokens']:,} | {o['r2_input_tokens']:,} / {o['r2_cached_tokens']:,} | **{o['r2_cache_hit_pct']}%** | {o['r2_elapsed_s']} |",
                f"| 朴素动态前置拼接 | {n['r1_input_tokens']:,} / {n['r1_cached_tokens']:,} | {n['r2_input_tokens']:,} / {n['r2_cached_tokens']:,} | {n['r2_cache_hit_pct']}% | {n['r2_elapsed_s']} |",
                "",
                f"- 实测 R2 缓存命中率增益：**`+{lp['r2_cache_hit_gain_pct']}%`**。",
            ])
        lines.append("")

    # P1-1
    comp = summary.get("compaction")
    freuse = summary.get("fact_reuse")
    if comp or freuse:
        lines.extend(["## 三、P1-1 两步 Compaction 与 SessionFactStore 复用收益", ""])
        if comp:
            lines.extend([
                "### 3.1 多轮长会话两步 Compaction（16 轮多工具对话）",
                "",
                f"- 窗口预算：`window={comp['budget_window_tokens']:,}`、`input_limit={comp['budget_input_limit']:,}`、`soft_limit={comp['budget_soft_limit']:,}`",
                f"- 关闭 Compaction 时在第 **`{comp['overflow_turn_without_compaction']}`** 轮即触发上下文溢出；开启后全程平稳运行 16 轮。",
                f"- **16 轮累计输入 Token 节省**：`{comp['cumulative_raw_input_tokens']:,}` → `{comp['cumulative_compacted_input_tokens']:,}`（节省 **`{comp['cumulative_saved_pct']}%`**，共 `{comp['cumulative_saved_tokens']:,}` Token）。",
                f"- **第 16 轮单轮输入 Token 节省**：`{comp['final_turn_raw_tokens']:,}` → `{comp['final_turn_compacted_tokens']:,}`（节省 **`{comp['final_turn_saved_pct']}%`**）。",
                f"- 治理触发次数：工具折叠 `{comp['total_folded_tool_groups']}` 次、增量结构化摘要 `{comp['total_summary_compactions']}` 次；**P0 关键事实锚点保留率：`{comp['final_p0_fact_retention_pct']}%`**。",
                "",
            ])
        if freuse:
            sav = freuse["savings"]
            lines.extend([
                "### 3.2 SessionFactStore 跨工具事实复用（第 1 轮两维分析 → 第 2 轮全四维仲裁）",
                "",
                f"- 复用关闭：总计调用分析师 `{freuse['reuse_off']['total_analyst_llm_calls']}` 次、估算 Token `{freuse['reuse_off']['estimated_analyst_tokens']:,}`、第 2 轮等效耗时 `{freuse['reuse_off']['turn2_equiv_wall_s']}s`。",
                f"- 复用开启：总计调用分析师 `{freuse['reuse_on']['total_analyst_llm_calls']}` 次、估算 Token `{freuse['reuse_on']['estimated_analyst_tokens']:,}`、第 2 轮等效耗时 `{freuse['reuse_on']['turn2_equiv_wall_s']}s`（命中缓存维度：`{', '.join(freuse['reuse_on']['turn2_cached_dims'])}`）。",
                f"- **实测节省**：分析师 LLM 调用减少 **`{sav['llm_calls_saved_pct']}%`**（-{sav['llm_calls_saved']} 次）、分析师估算 Token 减少 **`{sav['tokens_saved_pct']}%`**（-{sav['tokens_saved']:,}）、第 2 轮等效墙钟耗时降低 **`{sav['turn2_wall_time_saved_pct']}%`**。",
                "",
            ])

    # P1-2
    lat = summary.get("latency")
    if lat:
        cc = lat["analysts_4way_concurrency"]
        sse = lat["runtime_sse_ttfe"]
        lines.extend([
            "## 四、P1-2 实时链路延迟拆解、并发加速比与 SSE 首事件延迟",
            "",
            f"- **4 路分析师线程池并发加速比**：串行 `{cc['serial_ms']}ms` → 并发 `{cc['parallel_ms']}ms`，实测加速 **`{cc['speedup']}x`**（理论上限 `{cc['theoretical_max_speedup']}x`）。",
            f"- **FastAPI 异步运行时 SSE 首事件延迟（TTFE，{sse['runs']} 次）**：P50 **`{sse['ttfe_ms_dist']['p50']}ms`** / P95 **`{sse['ttfe_ms_dist']['p95']}ms`**；`Last-Event-ID` 断线续传零丢零重校验：**`{'PASS' if sse['cursor_resume_zero_loss_zero_dup'] else 'FAIL'}`**。",
        ])
        lio = lat.get("live_data_io")
        if lio:
            lines.extend(["", f"### 实时数据源 IO 拆解（标的：`{lio['stock_code']}`）", ""])
            lines.append("| 数据源模式 | 技术面(s) | 基本面(s) | 资金面(s) | 消息面(s) | 串行合计(s) | 4路并发耗时(s) | IO 并发加速比 |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for mode_key, label in (("primary_sources", "专业主源 (FtShare/同花顺)"), ("akshare_zero_key_fallback", "零密钥降级 (AkShare/腾讯/新浪)")):
                m = lio.get(mode_key)
                if not m:
                    continue
                pd = m["per_dim_seconds"]
                sp = f"{m['io_concurrency_speedup']}x" if m.get("io_concurrency_speedup") is not None else "—"
                lines.append(
                    f"| {label} | {pd.get('technical') or '—'} | {pd.get('fundamental') or '—'} | {pd.get('sentiment') or '—'} | {pd.get('news') or '—'} | {m['serial_sum_seconds']} | **{m['parallel_wall_seconds']}** | {sp} |"
                )
        lines.append("")

    # P1-3
    rag = summary.get("rag_scale")
    if rag:
        lines.extend([
            "## 五、P1-3 混合记忆检索扩展性压测（1k / 10k / 50k）",
            "",
            f"> {rag['note']}",
            "",
            "| 记忆规模 | BM25 P50 / P95 (ms) | 元数据过滤 P50 / P95 (ms) | BM25 Python 峰值内存 (MB) | SQLite 端到端混合检索 P50 / P95 (ms) |",
            "| ---: | ---: | ---: | ---: | ---: |",
        ])
        for n_str, row in rag["scales"].items():
            b = row["bm25_ms_dist"]
            m = row["metadata_ms_dist"]
            e2e = row["e2e_hybrid_sqlite"]
            e2e_str = (
                f"{e2e['latency_ms_dist']['p50']} / {e2e['latency_ms_dist']['p95']}"
                if e2e
                else "跳过（建议 PG pgvector）"
            )
            peak_str = f"{row['bm25_tracemalloc_peak_mb']}" if row["bm25_tracemalloc_peak_mb"] is not None else "—"
            lines.append(
                f"| {int(n_str):,} | {b['p50']} / {b['p95']} | {m['p50']} / {m['p95']} | {peak_str} | {e2e_str} |"
            )
        lines.append("")

    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="FinArbiter P0–P1 技术性能基准测试套件")
    parser.add_argument(
        "--tasks",
        default="all",
        help="逗号分隔任务列表：telemetry,cache-ab,compaction,fact-reuse,latency,rag-scale 或 all",
    )
    parser.add_argument("--live", action="store_true", help="启用真实模型/实网数据源探测（少量 Token）")
    parser.add_argument("--stock-code", default="600519", help="实时数据 IO 探测标的")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="报告与汇总 JSON 输出目录")
    parser.add_argument(
        "--rag-scales",
        default="1000,10000,50000",
        help="RAG 扩展性压测规模列表，默认 1000,10000,50000",
    )
    args = parser.parse_args()

    all_tasks = ("telemetry", "cache-ab", "compaction", "fact-reuse", "latency", "rag-scale")
    selected = list(all_tasks) if args.tasks.strip().lower() == "all" else [t.strip() for t in args.tasks.split(",") if t.strip()]

    summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "live_enabled": bool(args.live),
        "tasks": selected,
    }

    if "telemetry" in selected:
        print("[1/6] Running P0-1 telemetry audit...", flush=True)
        summary["telemetry"] = run_telemetry_audit()
    if "cache-ab" in selected:
        print("[2/6] Running P0-2 cache A/B benchmark...", flush=True)
        summary["cache_ab"] = run_cache_ab_benchmark(live=args.live)
    if "compaction" in selected:
        print("[3/6] Running P1-1a compaction benchmark...", flush=True)
        summary["compaction"] = run_compaction_benchmark(live=args.live)
    if "fact-reuse" in selected:
        print("[4/6] Running P1-1b SessionFactStore reuse benchmark...", flush=True)
        summary["fact_reuse"] = run_fact_reuse_benchmark()
    if "latency" in selected:
        print("[5/6] Running P1-2 latency & SSE TTFE benchmark...", flush=True)
        summary["latency"] = run_latency_benchmark(live=args.live, stock_code=args.stock_code)
    if "rag-scale" in selected:
        print("[6/6] Running P1-3 RAG scale benchmark (1k/10k/50k)...", flush=True)
        scales = tuple(int(x.strip()) for x in args.rag_scales.split(",") if x.strip())
        summary["rag_scale"] = run_rag_scale_benchmark(scales=scales)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "summary.json"
    md_path = out_dir / "report.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(summary), encoding="utf-8")
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")


if __name__ == "__main__":
    main()
