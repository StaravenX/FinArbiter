"""消融实验臂实现、分析师缓存与独立 SQLite 反思记忆闭环。"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as dt_time
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

import fin_arbiter.backtest.models
import fin_arbiter.memory.models
import fin_arbiter.records.models
import fin_arbiter.runtime.models  # noqa: F401
from fin_arbiter.core.config import settings
from fin_arbiter.core.context_assembler import ContextSlot, assemble_context
from fin_arbiter.core.database import Base
from fin_arbiter.core.execution import (
    ExecutionContext,
    execution_context_scope,
    execution_stage_scope,
)
from fin_arbiter.core.llm import generate_structured_output, get_chat_model
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.core.token_budget import TokenUsageSummary
from fin_arbiter.memory.generation import build_evidence_catalog, generate_structured_reflection
from fin_arbiter.memory.models import AgentMemory, AgentPlaybookRule
from fin_arbiter.memory.playbook import (
    distill_playbook,
    render_active_playbook_prompt,
    select_distillable_memories,
)
from fin_arbiter.memory.retrieval import _compute_embeddings, refresh_memory_embedding
from fin_arbiter.memory.schema import (
    ActualExecutionResult,
    ActualExecutionStatus,
    AdviceEvaluationResult,
    AdviceOutcome,
    AdviceSettlementStatus,
    MemoryStatus,
    PlaybookDistillRequest,
    PlaybookStatus,
    ReflectionType,
    SettlementTrigger,
    StructuredReflectionAnalysis,
)
from fin_arbiter.memory.service import (
    MemoryContext,
    apply_playbook_feedback_for_decision,
    evaluate_playbook_circuit_breakers,
    fetch_memory_evidence_for_judge,
    memory_context_scope,
)
from fin_arbiter.memory.settlement import classify_advice_outcome, evaluate_reflection_gate
from fin_arbiter.records.advice import check_execution_constraints
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive, ResearchArchive
from fin_arbiter.records.schema import AccountPositionsSnapshot
from fin_arbiter.research.analysts.fundamental import FundamentalAnalystAgent
from fin_arbiter.research.analysts.news import NewsAnalystAgent
from fin_arbiter.research.analysts.schema import (
    AnalystReportsBundle,
    FundamentalFact,
    NewsFact,
    SentimentFact,
    TechnicalFact,
)
from fin_arbiter.research.analysts.sentiment import SentimentAnalystAgent
from fin_arbiter.research.analysts.technical import TechnicalAnalystAgent
from fin_arbiter.research.debate.arena import DebateArena, format_facts_summary
from fin_arbiter.research.debate.schema import FullDebateRecord
from fin_arbiter.research.judgement.judge import JUDGEMENT_JUDGE_SYSTEM, JudgementJudge
from fin_arbiter.research.judgement.schema import FinalArbitrationDecision
from fin_arbiter.research.workflow import build_memory_query_context, resolve_regime_label

logger = logging.getLogger(__name__)

ALL_ARMS: tuple[str, ...] = (
    "csi300",
    "quant_only",
    "baseline_a_single_llm",
    "baseline_b_analysts_only",
    "full_memory_off",
    "full_memory_on",
)


class _DiskCachedEmbedder:
    """线程安全且落盘缓存的 Embedding 调用器，不可用时返回空列表触发 BM25 降级。"""

    def __init__(self, cache_path: Path) -> None:
        self._cache_path = cache_path
        self._lock = threading.Lock()
        self._cache: dict[str, list[float]] = {}
        if cache_path.exists():
            try:
                raw = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._cache = {
                        str(k): [float(x) for x in v]
                        for k, v in raw.items()
                        if isinstance(v, list) and v
                    }
            except Exception as exc:
                logger.warning("读取向量缓存失败，忽略旧缓存: %s", exc)

    def __call__(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest()[:24] for t in texts]
        with self._lock:
            missing_pairs: list[tuple[str, str]] = []
            seen_missing: set[str] = set()
            for h, txt in zip(hashes, texts, strict=True):
                if h not in self._cache and h not in seen_missing:
                    missing_pairs.append((h, txt))
                    seen_missing.add(h)

        if missing_pairs:
            vecs, _ = _compute_embeddings([txt for _, txt in missing_pairs])
            if not vecs or len(vecs) != len(missing_pairs):
                return []
            with self._lock:
                for (h, _), vec in zip(missing_pairs, vecs, strict=True):
                    self._cache[h] = [float(x) for x in vec]
                self._cache_path.parent.mkdir(parents=True, exist_ok=True)
                self._cache_path.write_text(
                    json.dumps(self._cache, ensure_ascii=False),
                    encoding="utf-8",
                )

        with self._lock:
            if any(h not in self._cache for h in hashes):
                return []
            return [self._cache[h] for h in hashes]


_EMBEDDER_POOL_LOCK = threading.Lock()
_EMBEDDER_POOL: dict[Path, _DiskCachedEmbedder] = {}


def get_cached_embedder(cache_dir: Path | None) -> _DiskCachedEmbedder | None:
    if cache_dir is None:
        return None
    key = cache_dir.resolve()
    with _EMBEDDER_POOL_LOCK:
        inst = _EMBEDDER_POOL.get(key)
        if inst is None:
            inst = _DiskCachedEmbedder(key / "embeddings_cache.json")
            _EMBEDDER_POOL[key] = inst
        return inst


@dataclass
class ArmStats:
    llm_calls: int = 0
    elapsed_seconds: float = 0.0
    failures: int = 0
    blocked_by_check: int = 0
    memory_hits: int = 0
    memory_settled: int = 0
    playbook_rules_created: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cached_tokens: int = 0
    extra_notes: list[str] = field(default_factory=list)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add(
        self,
        *,
        llm_calls: int = 0,
        elapsed_seconds: float = 0.0,
        failures: int = 0,
        blocked_by_check: int = 0,
        memory_hits: int = 0,
        memory_settled: int = 0,
        playbook_rules_created: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_tokens: int = 0,
    ) -> None:
        with self._lock:
            self.llm_calls += llm_calls
            self.elapsed_seconds += elapsed_seconds
            self.failures += failures
            self.blocked_by_check += blocked_by_check
            self.memory_hits += memory_hits
            self.memory_settled += memory_settled
            self.playbook_rules_created += playbook_rules_created
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.cached_tokens += cached_tokens

    def add_token_summary(self, summary: TokenUsageSummary | dict[str, Any] | None) -> None:
        if summary is None:
            return
        if isinstance(summary, dict):
            in_tok = summary.get("effective_input_tokens")
            if in_tok is None:
                in_tok = summary.get("input_tokens") or 0
            out_tok = summary.get("effective_output_tokens")
            if out_tok is None:
                out_tok = summary.get("output_tokens") or 0
            cached_tok = summary.get("cached_tokens") or 0
        else:
            in_tok = summary.effective_input_tokens or summary.input_tokens or 0
            out_tok = summary.effective_output_tokens or summary.output_tokens or 0
            cached_tok = summary.cached_tokens or 0
        self.add(
            input_tokens=int(in_tok),
            output_tokens=int(out_tok),
            cached_tokens=int(cached_tok),
        )

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "llm_calls": self.llm_calls,
                "elapsed_seconds": round(self.elapsed_seconds, 2),
                "failures": self.failures,
                "blocked_by_check": self.blocked_by_check,
                "memory_hits": self.memory_hits,
                "memory_settled": self.memory_settled,
                "playbook_rules_created": self.playbook_rules_created,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "cached_tokens": self.cached_tokens,
                "total_tokens": self.input_tokens + self.output_tokens,
            }


def _restore_decision(
    decision: FinalArbitrationDecision,
    real_code: str,
) -> FinalArbitrationDecision:
    return decision.model_copy(update={"stock_code": real_code})


def _build_risk_anchor_text(bundle: AnalystReportsBundle, current_price: float) -> str:
    tech = bundle.technical_fact
    lines = [f"当前基准价格: {current_price} 元"]
    if tech is not None:
        if tech.ma60 is not None:
            lines.append(f"中期均线 MA60: {tech.ma60} 元")
        if tech.period_high is not None and tech.drawdown_from_high_pct is not None:
            lines.append(f"统计窗口高点: {tech.period_high} 元（现价回撤 {tech.drawdown_from_high_pct:+.2f}%）")
        if tech.atr_14_pct is not None and tech.atr_14_pct > 0:
            atr_yuan = (
                tech.atr_14
                if tech.atr_14 is not None and tech.atr_14 > 0
                else round(current_price * tech.atr_14_pct / 100.0, 2)
            )
            min_stop = round(0.8 * atr_yuan, 2)
            lines.append(
                f"ATR(14) 波动幅度: {atr_yuan} 元（{tech.atr_14_pct}%），买入止损距建仓均价须 >= {min_stop} 元（0.8x ATR14）"
            )
    return "\n".join(lines) + "\n"


def _validation_context(
    alias: str,
    holding_ctx: StockHoldingContext,
    current_price: float,
    tech_fact: TechnicalFact | None,
) -> dict[str, Any]:
    ctx: dict[str, Any] = {
        "stock_code": alias,
        "is_holding": holding_ctx.is_holding,
        "current_price": current_price,
    }
    if tech_fact is not None and tech_fact.atr_14_pct is not None and tech_fact.atr_14_pct > 0:
        ctx["atr_14_pct"] = tech_fact.atr_14_pct
    if holding_ctx.current_position_pct is not None:
        ctx["current_position_pct"] = holding_ctx.current_position_pct
    return ctx


def get_or_run_masked_analysts(
    *,
    as_of_date: str,
    real_code: str,
    alias: str,
    masked_facts: dict[str, dict[str, Any]],
    cache_dir: Path,
    stats: ArmStats | None = None,
) -> AnalystReportsBundle:
    """对同一 (as_of_date, stock_code) 仅推理一次脱敏四维分析师并缓存到磁盘。"""
    cache_file = cache_dir / "analysts_cache" / f"{as_of_date}_{real_code}.json"
    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        bundle_payload = raw["bundle"] if isinstance(raw, dict) and "bundle" in raw else raw
        bundle = AnalystReportsBundle.model_validate(bundle_payload)
        if bundle.stock_code == alias:
            if stats is not None:
                tok_data = raw.get("token_usage") if isinstance(raw, dict) else None
                stats.add(llm_calls=4, elapsed_seconds=float(bundle.total_elapsed or 0.0))
                stats.add_token_summary(tok_data)
            return bundle

    t0 = time.perf_counter()
    tech_fact = TechnicalFact.model_validate(masked_facts["technical"])
    fund_fact = FundamentalFact.model_validate(masked_facts["fundamental"])
    sent_fact = SentimentFact.model_validate(masked_facts["sentiment"])
    news_fact = NewsFact.model_validate(masked_facts["news"])

    tech_agent = TechnicalAnalystAgent()
    fund_agent = FundamentalAnalystAgent()
    sent_agent = SentimentAnalystAgent()
    news_agent = NewsAnalystAgent()

    ctx = ExecutionContext(task_id=f"eval-analysts-{as_of_date}-{real_code}", enforce_budget=False)
    with (
        execution_context_scope(ctx),
        execution_stage_scope("analysts"),
        ThreadPoolExecutor(max_workers=4) as pool,
    ):
        futs = {
            "technical": pool.submit(contextvars.copy_context().run, tech_agent.reason, tech_fact),
            "fundamental": pool.submit(contextvars.copy_context().run, fund_agent.reason, fund_fact),
            "sentiment": pool.submit(contextvars.copy_context().run, sent_agent.reason, sent_fact),
            "news": pool.submit(contextvars.copy_context().run, news_agent.reason, news_fact),
        }
        reports = {dim: fut.result() for dim, fut in futs.items()}
    tok = ctx.export_token_usage()

    elapsed = round(time.perf_counter() - t0, 2)
    bundle = AnalystReportsBundle(
        stock_code=alias,
        technical_fact=tech_fact,
        technical_report=reports["technical"],
        fundamental_fact=fund_fact,
        fundamental_report=reports["fundamental"],
        sentiment_fact=sent_fact,
        sentiment_report=reports["sentiment"],
        news_fact=news_fact,
        news_report=reports["news"],
        elapsed_times={dim: elapsed for dim in reports},
        total_elapsed=elapsed,
    )
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(
            {
                "bundle": bundle.model_dump(mode="json"),
                "token_usage": tok.model_dump(mode="json"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    if stats is not None:
        stats.add(llm_calls=tok.total_calls or 4, elapsed_seconds=elapsed)
        stats.add_token_summary(tok)
    return bundle


def run_baseline_a_single_llm(
    *,
    as_of_date: str,
    real_code: str,
    alias: str,
    masked_facts: dict[str, dict[str, Any]],
    holding_ctx_masked: StockHoldingContext,
    holding_ctx_real: StockHoldingContext,
    snapshot: AccountPositionsSnapshot,
    cache_dir: Path,
    stats: ArmStats,
) -> tuple[FinalArbitrationDecision, bool]:
    """Baseline A：将脱敏 4D 客观事实直接交给单一深度模型输出决策。"""
    cache_file = cache_dir / "decisions_cache" / f"baseline_a_{as_of_date}_{real_code}_{int(holding_ctx_masked.is_holding)}.json"
    tech_fact = TechnicalFact.model_validate(masked_facts["technical"])
    current_price = tech_fact.current_price

    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        dec_payload = raw["decision"] if isinstance(raw, dict) and "decision" in raw else raw
        decision = FinalArbitrationDecision.model_validate(dec_payload)
        if isinstance(raw, dict) and "llm_calls" in raw:
            stats.add(llm_calls=int(raw["llm_calls"]), elapsed_seconds=float(raw.get("elapsed_seconds", 0.0)))
        if isinstance(raw, dict):
            stats.add_token_summary(raw.get("token_usage"))
    else:
        t0 = time.perf_counter()
        model = get_chat_model(model_name=settings.deep_model, temperature=0.1)
        facts_json = json.dumps(masked_facts, ensure_ascii=False, indent=2)
        hold_json = holding_ctx_masked.model_dump_json(indent=2)
        user_prompt = (
            f"【标的代码】: {alias}\n"
            f"【当前基准价格】: {current_price} 元\n"
            f"【当前持仓上下文】:\n{hold_json}\n\n"
            f"【四维客观数据】:\n{facts_json}\n\n"
            "请直接基于上述客观事实与持仓上下文，输出符合 Schema 契约的结构化投资决议。"
            "若空仓仅选 BUY/STRONG_BUY/WATCH/HIGH_RISK_AVOID，若持仓可选 HOLD/REDUCE/BUY/STRONG_BUY/HIGH_RISK_AVOID。"
        )
        ctx = ExecutionContext(task_id=f"eval-baseline-a-{as_of_date}-{real_code}", enforce_budget=False)
        with execution_context_scope(ctx), execution_stage_scope("baseline_a_single_llm"):
            decision = generate_structured_output(
                system_prompt=JUDGEMENT_JUDGE_SYSTEM,
                user_prompt=user_prompt,
                response_model=FinalArbitrationDecision,
                model=model,
                validation_context=_validation_context(alias, holding_ctx_masked, current_price, tech_fact),
            )
        tok = ctx.export_token_usage()
        elapsed = time.perf_counter() - t0
        stats.add(llm_calls=tok.total_calls or 1, elapsed_seconds=elapsed)
        stats.add_token_summary(tok)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "decision": decision.model_dump(mode="json"),
                    "token_usage": tok.model_dump(mode="json"),
                    "llm_calls": tok.total_calls or 1,
                    "elapsed_seconds": round(elapsed, 2),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    real_dec = _restore_decision(decision, real_code)
    check = check_execution_constraints(real_dec, holding_ctx_real, snapshot)
    passed = check.status.value == "PASSED"
    if not passed:
        stats.add(blocked_by_check=1)
    return real_dec, passed


def run_baseline_b_analysts_only(
    *,
    as_of_date: str,
    real_code: str,
    alias: str,
    bundle: AnalystReportsBundle,
    holding_ctx_masked: StockHoldingContext,
    holding_ctx_real: StockHoldingContext,
    snapshot: AccountPositionsSnapshot,
    cache_dir: Path,
    stats: ArmStats,
) -> tuple[FinalArbitrationDecision, bool]:
    """Baseline B：复用脱敏四维研报，跳过多空辩论直接终审输出决议。"""
    cache_file = cache_dir / "decisions_cache" / f"baseline_b_{as_of_date}_{real_code}_{int(holding_ctx_masked.is_holding)}.json"
    current_price = bundle.technical_fact.current_price if bundle.technical_fact else 0.0

    if cache_file.exists():
        raw = json.loads(cache_file.read_text(encoding="utf-8"))
        dec_payload = raw["decision"] if isinstance(raw, dict) and "decision" in raw else raw
        decision = FinalArbitrationDecision.model_validate(dec_payload)
        if isinstance(raw, dict) and "llm_calls" in raw:
            stats.add(llm_calls=int(raw["llm_calls"]), elapsed_seconds=float(raw.get("elapsed_seconds", 0.0)))
        if isinstance(raw, dict):
            stats.add_token_summary(raw.get("token_usage"))
    else:
        t0 = time.perf_counter()
        core_facts = format_facts_summary(
            technical=bundle.technical_report,  # type: ignore[arg-type]
            fundamental=bundle.fundamental_report,  # type: ignore[arg-type]
            sentiment=bundle.sentiment_report,  # type: ignore[arg-type]
            news=bundle.news_report,  # type: ignore[arg-type]
            holding_context=holding_ctx_masked,
        )
        price_hint = _build_risk_anchor_text(bundle, current_price)
        slots = [
            ContextSlot(
                name="core_facts",
                priority="P0",
                content=f"【标的代码】: {alias}\n{price_hint}\n【四大分析师客观研报底稿】:\n{core_facts}",
            ),
            ContextSlot(
                name="task_instruction",
                priority="P0",
                content=(
                    "【评估决议任务】:\n"
                    "请依据四大分析师客观研报底稿与持仓上下文，做出最终投资决议，"
                    "制定完整交易价格、止损缓冲与目标仓位百分比，各字段严格遵守 Schema 契约。"
                ),
            ),
        ]
        assembled = assemble_context(system_prompt=JUDGEMENT_JUDGE_SYSTEM, slots=slots)
        model = get_chat_model(model_name=settings.deep_model, temperature=0.1)
        ctx = ExecutionContext(task_id=f"eval-baseline-b-{as_of_date}-{real_code}", enforce_budget=False)
        with execution_context_scope(ctx), execution_stage_scope("baseline_b_analysts_only"):
            decision = generate_structured_output(
                system_prompt=assembled.system_prompt,
                user_prompt=assembled.user_prompt,
                response_model=FinalArbitrationDecision,
                model=model,
                validation_context=_validation_context(alias, holding_ctx_masked, current_price, bundle.technical_fact),
            )
        tok = ctx.export_token_usage()
        elapsed = time.perf_counter() - t0
        stats.add(llm_calls=tok.total_calls or 1, elapsed_seconds=elapsed)
        stats.add_token_summary(tok)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "decision": decision.model_dump(mode="json"),
                    "token_usage": tok.model_dump(mode="json"),
                    "llm_calls": tok.total_calls or 1,
                    "elapsed_seconds": round(elapsed, 2),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    real_dec = _restore_decision(decision, real_code)
    check = check_execution_constraints(real_dec, holding_ctx_real, snapshot)
    passed = check.status.value == "PASSED"
    if not passed:
        stats.add(blocked_by_check=1)
    return real_dec, passed


class EvalMemoryStore:
    """隔离于主业务库的独立 SQLite 反思记忆存储，用于 Memory ON 实验臂。"""

    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(
            f"sqlite:///{db_path.as_posix()}",
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(self.engine, "connect")
        def _enable_fk(dbapi_conn: Any, _conn_record: Any) -> None:
            cursor = dbapi_conn.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(self.engine)
        self._factory = sessionmaker(bind=self.engine, expire_on_commit=False)

    def session_generator(self):
        session: Session = self._factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def close(self) -> None:
        self.engine.dispose()

    def get_pm_memory_context(
        self,
        shifted_as_of_dt: datetime,
        *,
        current_regime: str | None = None,
        recent_limit: int = 15,
    ) -> tuple[str | None, dict[str, Any] | None]:
        """按 PIT 时点为组合管理师提供当前体制生效的 Playbook 与近期滚动结算反馈。"""
        as_of_utc = ensure_utc(shifted_as_of_dt) or shifted_as_of_dt
        with self._factory() as session:
            playbook_text, _ = render_active_playbook_prompt(
                session,
                as_of=as_of_utc,
                current_regime=current_regime,
            )
            recent_rows = list(
                session.execute(
                    select(AgentMemory)
                    .where(
                        AgentMemory.status == MemoryStatus.SETTLED.value,
                        AgentMemory.available_at.is_not(None),
                        AgentMemory.available_at <= as_of_utc,
                        AgentMemory.rating.in_(("BUY", "STRONG_BUY", "HOLD", "REDUCE")),
                    )
                    .order_by(AgentMemory.settled_at.desc(), AgentMemory.id.desc())
                    .limit(recent_limit)
                )
                .scalars()
                .all()
            )
            scored: list[tuple[str, float, bool]] = []
            for m in recent_rows:
                adv = m.advice_result or {}
                out = str(adv.get("outcome") or "")
                if out not in {"PROFIT", "LOSS", "BREAK_EVEN"}:
                    continue
                ret_v = adv.get("simulated_return_pct")
                if ret_v is None:
                    ret_v = adv.get("stock_return_pct")
                if ret_v is None:
                    continue
                ret_f = float(ret_v)
                if m.rating == "REDUCE":
                    ret_f = -ret_f
                is_sl = str(adv.get("settlement_trigger") or "") == SettlementTrigger.STOP_LOSS_HIT.value
                scored.append((out, ret_f, is_sl))

            recent_feedback: dict[str, Any] | None = None
            if len(scored) >= 4:
                profits = sum(1 for out, _, _ in scored if out == "PROFIT")
                losses = sum(1 for out, _, _ in scored if out == "LOSS")
                sl_cnt = sum(1 for _, _, is_sl in scored if is_sl)
                decisive = profits + losses
                recent_feedback = {
                    "window_decisions": len(scored),
                    "profit_count": profits,
                    "loss_count": losses,
                    "stop_loss_count": sl_cnt,
                    "win_rate_pct": round(profits / decisive * 100.0, 1) if decisive > 0 else None,
                    "stop_loss_rate_pct": round(sl_cnt / len(scored) * 100.0, 1),
                    "avg_simulated_return_pct": round(sum(r for _, r, _ in scored) / len(scored), 2),
                }
            return playbook_text, recent_feedback

    def record_decision(
        self,
        *,
        alias: str,
        rating: str,
        signal_date: date,
        shifted_signal_dt: datetime,
        entry_price: float,
        stop_loss: float | None,
        target_profit: float | None,
        recommended_position_pct: float | None,
        executive_summary: str,
        review_conditions: list[str] | None = None,
        atr_14_pct: float | None = None,
        analyst_summaries: dict[str, str] | None = None,
        memory_provenance: dict[str, Any] | None = None,
        market_regime_label: str | None = None,
        debate_record: dict[str, Any] | None = None,
        effective_stop_loss: float | None = None,
        executed_action: str | None = None,
    ) -> uuid.UUID:
        """将脱敏决策落库并创建 PENDING 观察记忆计划（观察期 5 个交易日）。"""
        bundle_payload: dict[str, Any] = {}
        if atr_14_pct is not None and atr_14_pct > 0:
            bundle_payload["technical_fact"] = {
                "current_price": entry_price,
                "atr_14": round(entry_price * atr_14_pct / 100.0, 4),
                "atr_14_pct": atr_14_pct,
            }
        for dim, summary_text in (analyst_summaries or {}).items():
            if summary_text:
                bundle_payload[f"{dim}_report"] = {"summary": summary_text}

        report_payload: dict[str, Any] = {
            "decision": {
                "rating": rating,
                "current_price": entry_price,
                "stop_loss_price": stop_loss,
                "target_profit_price": target_profit,
                "recommended_position_pct": recommended_position_pct,
                "executive_summary": executive_summary,
                "review_conditions": list(review_conditions or []),
            },
            "bundle": bundle_payload,
        }
        if debate_record:
            report_payload["debate_record"] = debate_record
        if memory_provenance:
            report_payload["memory_provenance"] = memory_provenance
        if market_regime_label:
            report_payload["market_regime_label"] = market_regime_label

        exec_sl = effective_stop_loss if effective_stop_loss is not None else stop_loss
        with self._factory() as session:
            research = ResearchArchive(
                id=uuid.uuid4(),
                query=f"EVAL {alias} {shifted_signal_dt.date().isoformat()}",
                stock_codes=[alias],
                started_at=shifted_signal_dt,
                completed_at=shifted_signal_dt,
                request_payload={"real_signal_date": signal_date.isoformat()},
                response_payload={},
                model_info={"mode": "eval_backtest"},
            )
            decision = DecisionArchive(
                id=uuid.uuid4(),
                research_id=research.id,
                ordinal=0,
                stock_code=alias,
                rating=rating,
                dates={"trade_date": shifted_signal_dt.date().isoformat()},
                report_payload=report_payload,
            )
            due_dt = shifted_signal_dt + timedelta(days=7)
            mem = AgentMemory(
                id=uuid.uuid4(),
                decision_id=decision.id,
                observation_days=5,
                industry="UNKNOWN",
                strategy="eval_weekly",
                start_date=shifted_signal_dt.date(),
                due_date=due_dt.date(),
                due_at=due_dt,
                status=MemoryStatus.PENDING.value,
                stock_code=alias,
                rating=rating,
                evidence_snapshot={
                    "real_start_date": signal_date.isoformat(),
                    "entry_price": entry_price,
                    "stop_loss_price": exec_sl,
                    "target_profit_price": target_profit,
                    "atr_14_pct": atr_14_pct,
                    **({"executed_action": executed_action} if executed_action else {}),
                },
                created_at=shifted_signal_dt,
                updated_at=shifted_signal_dt,
            )
            session.add(research)
            session.flush()
            session.add(decision)
            session.flush()
            session.add(mem)
            session.commit()
            return mem.id

    def settle_due_before(
        self,
        *,
        current_date: date,
        shifted_now_dt: datetime,
        alias_to_code: dict[str, str],
        bars: dict[str, dict[date, dict[str, float]]],
        benchmark_bars: dict[date, dict[str, float]] | None = None,
        enable_deep_reflection: bool = True,
        stats: ArmStats | None = None,
        reflection_model: Any = None,
        distill_model: Any = None,
        cache_dir: Path | None = None,
        embedder: Any = None,
    ) -> tuple[int, int]:
        """按真实区间行情结算已到期的脱敏记忆，并按生产门控触发深度复盘与 Playbook 蒸馏。"""
        settled_count = 0
        new_rules = 0
        now_utc = ensure_utc(shifted_now_dt) or shifted_now_dt
        eff_embedder = embedder if embedder is not None else get_cached_embedder(cache_dir)
        deep_tasks: list[tuple[AgentMemory, Any, int]] = []
        with self._factory() as session:
            pending = (
                session.execute(
                    select(AgentMemory).where(AgentMemory.status == MemoryStatus.PENDING.value)
                )
                .scalars()
                .all()
            )
            for mem in pending:
                prev_snap = dict(mem.evidence_snapshot or {})
                snap = dict(prev_snap)
                real_start_str = snap.get("real_start_date")
                if not real_start_str:
                    continue
                real_start = date.fromisoformat(real_start_str)
                if real_start >= current_date:
                    continue
                real_code = alias_to_code.get(mem.stock_code)
                if not real_code:
                    continue
                code_bars = bars.get(real_code) or {}
                window = [
                    (d, b) for d, b in sorted(code_bars.items()) if real_start < d <= current_date
                ]
                if not window:
                    continue

                entry_px = float(snap.get("entry_price") or window[0][1]["open"])
                end_px = window[-1][1]["close"]
                high_px = max(b["high"] for _, b in window)
                low_px = min(b["low"] for _, b in window)
                ret_pct = ((end_px - entry_px) / entry_px * 100.0) if entry_px > 0 else 0.0
                max_dd_pct = ((low_px - entry_px) / entry_px * 100.0) if entry_px > 0 else 0.0
                max_up_pct = ((high_px - entry_px) / entry_px * 100.0) if entry_px > 0 else 0.0

                bench_ret_pct: float | None = None
                excess_ret_pct: float | None = None
                if benchmark_bars:
                    start_bench = benchmark_bars.get(real_start) or benchmark_bars.get(window[0][0])
                    end_bench = benchmark_bars.get(window[-1][0]) or benchmark_bars.get(current_date)
                    if start_bench and end_bench and float(start_bench.get("close") or 0.0) > 0:
                        b0 = float(start_bench["close"])
                        b1 = float(end_bench["close"])
                        bench_ret_pct = round(((b1 - b0) / b0) * 100.0, 2)
                        excess_ret_pct = round(ret_pct - bench_ret_pct, 2)

                atr_raw = snap.get("atr_14_pct")
                atr_base = Decimal(str(round(float(atr_raw), 2))) if (atr_raw is not None and float(atr_raw) > 0) else None
                vol_mult = (
                    Decimal(str(round(abs(ret_pct) / float(atr_base), 2)))
                    if (atr_base is not None and float(atr_base) > 0)
                    else None
                )

                ret_dec = Decimal(str(round(ret_pct, 2)))
                max_dd_dec = Decimal(str(round(max_dd_pct, 2)))
                excess_dec = Decimal(str(excess_ret_pct)) if excess_ret_pct is not None else None
                sim_ret_dec = ret_dec

                bullish = mem.rating in {"BUY", "STRONG_BUY", "HOLD"}
                unfilled_reason = (
                    "PM_SKIP"
                    if (mem.rating in {"BUY", "STRONG_BUY"} and snap.get("executed_action") == "SKIP")
                    else None
                )
                sl_px_val = float(snap["stop_loss_price"]) if snap.get("stop_loss_price") is not None else None
                tp_px_val = float(snap["target_profit_price"]) if snap.get("target_profit_price") is not None else None
                sl_window = window[1:] if mem.rating in {"BUY", "STRONG_BUY"} else window
                sl_hit_bar = (
                    next((b for _, b in sl_window if b["low"] <= sl_px_val), None)
                    if (sl_px_val is not None and sl_window)
                    else None
                )
                hit_sl = sl_hit_bar is not None
                hit_tp = tp_px_val is not None and high_px >= tp_px_val

                if unfilled_reason:
                    event_note = "组合管理师未分配仓位（SKIP），按未执行处理。"
                    trigger = SettlementTrigger.MATURITY
                elif bullish:
                    if hit_sl and sl_hit_bar is not None and sl_px_val is not None:
                        event_note = "期间触及止损价。"
                        trigger = SettlementTrigger.STOP_LOSS_HIT
                        if entry_px > 0:
                            exit_px = min(float(sl_hit_bar["open"]), sl_px_val)
                            sim_ret_dec = Decimal(str(round((exit_px - entry_px) / entry_px * 100.0, 2)))
                    elif hit_tp:
                        event_note = "期间触及目标价。"
                        trigger = SettlementTrigger.TARGET_PROFIT_HIT
                    else:
                        event_note = "期间未触及止损或目标价。"
                        trigger = SettlementTrigger.MATURITY
                else:
                    event_note = (
                        "期间未发生买入持仓。"
                        if mem.rating in {"WATCH", "HIGH_RISK_AVOID"}
                        else "期间按减仓口径跟踪基准。"
                    )
                    trigger = SettlementTrigger.MATURITY

                outcome, _ = classify_advice_outcome(
                    mem.rating,
                    sim_ret_dec,
                    max_dd_dec,
                    unfilled_reason=unfilled_reason,
                    stock_return_pct=ret_dec,
                    excess_return_pct=excess_dec,
                    volatility_multiple=vol_mult,
                )
                verdict = {
                    AdviceOutcome.PROFIT: "有利",
                    AdviceOutcome.LOSS: "承压",
                    AdviceOutcome.BREAK_EVEN: "持平",
                    AdviceOutcome.WATCH_OBSERVED: "观望达标",
                    AdviceOutcome.MISSED_OPPORTUNITY: "错失上涨",
                    AdviceOutcome.UNEXECUTED: "未执行",
                }.get(outcome, outcome.value)

                summary_text = (
                    f"{mem.stock_code} 评级 {mem.rating}，观察 {len(window)} 个交易日：{verdict}；"
                    f"区间涨跌 {ret_pct:+.2f}%（最高 {max_up_pct:+.2f}% / 最低 {max_dd_pct:+.2f}%）。{event_note}"
                )
                shift_delta = mem.start_date - real_start
                shifted_bars = [
                    {
                        "trade_date": (d + shift_delta).isoformat(),
                        "open_price": round(float(b["open"]), 4),
                        "high_price": round(float(b["high"]), 4),
                        "low_price": round(float(b["low"]), 4),
                        "close_price": round(float(b["close"]), 4),
                        **(
                            {"volume": round(float(b["volume"]), 2)}
                            if b.get("volume") is not None
                            else {}
                        ),
                    }
                    for d, b in window
                ]
                market_summary = (
                    f"同期标的涨跌 {ret_pct:+.2f}%"
                    + (f"，沪深300 {bench_ret_pct:+.2f}%，相对超额 {excess_ret_pct:+.2f}%" if bench_ret_pct is not None else "")
                    + (f"，波动倍数 {float(vol_mult):.2f}x ATR" if vol_mult is not None else "")
                    + "。"
                )
                snap["observation_bars"] = shifted_bars
                snap["subsequent_pack"] = {
                    "window_start": shifted_bars[0]["trade_date"],
                    "window_end": shifted_bars[-1]["trade_date"],
                    "market_summary": market_summary,
                    "unavailable_dimensions": ["公告与自由文本新闻（脱敏回测口径）"],
                }

                advice_res = AdviceEvaluationResult(
                    status=AdviceSettlementStatus.SETTLED,
                    outcome=outcome,
                    simulated_return_pct=sim_ret_dec,
                    max_drawdown_pct=max_dd_dec,
                    stock_return_pct=ret_dec,
                    benchmark_return_pct=Decimal(str(bench_ret_pct)) if bench_ret_pct is not None else None,
                    excess_return_pct=excess_dec,
                    atr_pct_baseline=atr_base,
                    volatility_multiple=vol_mult,
                    settlement_trigger=trigger,
                    effective_end_date=now_utc.date(),
                    narrative=summary_text,
                )
                actual_res = ActualExecutionResult(
                    status=ActualExecutionStatus.NOT_EXECUTED,
                    has_linked_trades=False,
                    narrative="评估侧按模拟建议口径核验。",
                )
                decision = session.execute(
                    select(DecisionArchive).where(DecisionArchive.id == mem.decision_id)
                ).scalar_one_or_none()
                research = (
                    session.execute(
                        select(ResearchArchive).where(ResearchArchive.id == decision.research_id)
                    ).scalar_one_or_none()
                    if decision is not None
                    else None
                )
                if decision is not None:
                    needs_deep, gate_reasons = evaluate_reflection_gate(decision, advice_res, actual_res)
                    advice_res = advice_res.model_copy(
                        update={
                            "needs_deep_reflection": needs_deep,
                            "reflection_gate_reasons": gate_reasons,
                        }
                    )
                else:
                    needs_deep = False

                if decision is not None:
                    apply_playbook_feedback_for_decision(
                        session=session,
                        decision=decision,
                        outcome=outcome,
                        stock_return_pct=advice_res.stock_return_pct,
                        prev_snapshot=prev_snap,
                        snapshot_payload=snap,
                        now=now_utc,
                        defer_circuit_breaker=True,
                    )

                mem.status = MemoryStatus.SETTLED.value
                mem.reflection_type = ReflectionType.FACT_ONLY.value
                mem.due_at = min(ensure_utc(mem.due_at) or now_utc, now_utc)
                mem.settled_at = now_utc
                mem.available_at = now_utc
                mem.summary = summary_text
                mem.evidence_snapshot = snap
                mem.advice_result = advice_res.model_dump(mode="json")
                mem.actual_result = actual_res.model_dump(mode="json")
                mem.updated_at = now_utc
                if eff_embedder is not None:
                    refresh_memory_embedding(mem, embedder=eff_embedder)

                if enable_deep_reflection and needs_deep and decision is not None and research is not None:
                    catalog = build_evidence_catalog(mem, decision, research, now=now_utc)
                    deep_tasks.append((mem, catalog, len(window)))

                settled_count += 1

            if settled_count > 0:
                session.flush()
                evaluate_playbook_circuit_breakers(session, now=now_utc)

            if deep_tasks:
                eff_reflection_model = reflection_model or get_chat_model(
                    model_name=settings.deep_model or settings.quick_model,
                    temperature=0.2,
                    timeout=90.0,
                    max_retries=0,
                )
                refl_cache_dir = (cache_dir / "reflections_cache") if cache_dir is not None else None

                def _run_deep(task: tuple[AgentMemory, Any, int]):
                    m_obj, cat, obs_days = task
                    cache_file: Path | None = None
                    if refl_cache_dir is not None:
                        cache_key = hashlib.sha256(
                            f"{m_obj.stock_code}|{m_obj.rating}|{obs_days}|{cat.format_for_prompt()}".encode()
                        ).hexdigest()[:16]
                        cache_file = refl_cache_dir / f"{current_date.isoformat()}_{m_obj.stock_code}_{cache_key}.json"
                        if cache_file.exists():
                            saved = json.loads(cache_file.read_text(encoding="utf-8"))
                            if saved.get("failed"):
                                raise RuntimeError(str(saved.get("reason") or "cached reflection failure"))
                            analysis = StructuredReflectionAnalysis.model_validate(saved["analysis"])
                            tok = TokenUsageSummary.model_validate(saved.get("token_usage") or {})
                            return (analysis, str(saved["summary"]), str(saved["model_name"])), tok

                    refl_ctx = ExecutionContext(
                        task_id=f"eval-reflect-{m_obj.stock_code}-{current_date.isoformat()}",
                        enforce_budget=False,
                    )
                    with execution_context_scope(refl_ctx), execution_stage_scope("memory_reflection"):
                        res = generate_structured_reflection(
                            catalog=cat,
                            stock_code=m_obj.stock_code,
                            rating=m_obj.rating,
                            observation_days=obs_days,
                            model=eff_reflection_model,
                        )
                    tok = refl_ctx.export_token_usage()
                    if cache_file is not None:
                        analysis, deep_summary, model_name = res
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(
                            json.dumps(
                                {
                                    "analysis": analysis.model_dump(mode="json"),
                                    "summary": deep_summary,
                                    "model_name": model_name,
                                    "token_usage": tok.model_dump(mode="json"),
                                },
                                ensure_ascii=False,
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                    return res, tok

                with ThreadPoolExecutor(max_workers=min(5, len(deep_tasks))) as pool:
                    futs = [
                        (task[0], pool.submit(contextvars.copy_context().run, _run_deep, task))
                        for task in deep_tasks
                    ]
                    for m_obj, fut in futs:
                        try:
                            (analysis, deep_summary, model_name), refl_tok = fut.result()
                            m_obj.reflection_type = ReflectionType.ANALYZED.value
                            m_obj.structured_analysis = analysis.model_dump(mode="json")
                            m_obj.summary = deep_summary
                            m_obj.evidence_limitations = list(analysis.evidence_limitations)
                            m_obj.model_name = model_name
                            if eff_embedder is not None:
                                refresh_memory_embedding(m_obj, embedder=eff_embedder)
                            if stats is not None:
                                stats.add(llm_calls=refl_tok.total_calls or 1)
                                stats.add_token_summary(refl_tok)
                        except Exception as exc:
                            logger.warning("深度复盘失败，保留 FACT_ONLY (%s): %s", m_obj.stock_code, exc)

            session.flush()
            if enable_deep_reflection and settled_count > 0:
                try:
                    distill_cache_file: Path | None = None
                    distill_key_to_id: dict[tuple[str, str, str], str] = {}
                    distill_id_to_key: dict[str, list[str]] = {}
                    distill_cache_hit = False
                    cached_distill_tok: dict[str, Any] | None = None

                    if cache_dir is not None and distill_model is None:
                        cand_selected = select_distillable_memories(session, as_of=now_utc)
                        if len(cand_selected) >= settings.playbook_distill_min_memories:
                            active_rules_now = list(
                                session.execute(
                                    select(AgentPlaybookRule)
                                    .where(AgentPlaybookRule.status == PlaybookStatus.ACTIVE.value)
                                    .order_by(AgentPlaybookRule.rule_id.asc())
                                )
                                .scalars()
                                .all()
                            )
                            retired_rules_now = list(
                                session.execute(
                                    select(AgentPlaybookRule)
                                    .where(AgentPlaybookRule.status == PlaybookStatus.RETIRED.value)
                                    .order_by(AgentPlaybookRule.updated_at.desc())
                                    .limit(6)
                                )
                                .scalars()
                                .all()
                            )
                            sel_keys: list[list[str]] = []
                            for m_sel, _ in cand_selected:
                                k_tuple = (m_sel.stock_code, m_sel.start_date.isoformat(), m_sel.rating)
                                k_list = list(k_tuple)
                                sel_keys.append(k_list)
                                distill_key_to_id[k_tuple] = str(m_sel.id)
                                distill_id_to_key[str(m_sel.id)] = k_list
                            act_keys = [[r.rule_id, int(r.version)] for r in active_rules_now]
                            ret_keys = [[r.rule_id, int(r.version)] for r in retired_rules_now]
                            distill_sig = hashlib.sha256(
                                json.dumps(
                                    {
                                        "selected": sorted(sel_keys),
                                        "active": sorted(act_keys),
                                        "retired": sorted(ret_keys),
                                    },
                                    ensure_ascii=False,
                                ).encode()
                            ).hexdigest()[:12]
                            distill_cache_file = (
                                cache_dir / "distill_cache" / f"{current_date.isoformat()}_{distill_sig}.json"
                            )

                    if distill_cache_file is not None and distill_cache_file.exists():
                        saved_distill = json.loads(distill_cache_file.read_text(encoding="utf-8"))
                        remapped_actions: list[dict[str, Any]] = []
                        for act in saved_distill.get("actions") or []:
                            act_copy = dict(act)
                            src_keys = act_copy.pop("source_memory_keys", None)
                            if isinstance(src_keys, list):
                                act_copy["source_memory_ids"] = [
                                    distill_key_to_id[tuple(sk)]
                                    for sk in src_keys
                                    if isinstance(sk, list) and len(sk) == 3 and tuple(sk) in distill_key_to_id
                                ]
                            remapped_actions.append(act_copy)
                        cached_distill_tok = saved_distill.get("token_usage")
                        distill_cache_hit = True

                        class _CachedPlanInvoker:
                            def invoke(self, _messages: Any, **_kwargs: Any) -> dict[str, Any]:
                                return {"actions": remapped_actions}

                        class _CachedDistillModel:
                            def with_structured_output(self, *_args: Any, **_kwargs: Any) -> _CachedPlanInvoker:
                                return _CachedPlanInvoker()

                        eff_distill_model: Any = _CachedDistillModel()
                    else:
                        base_distill_model = distill_model or get_chat_model(
                            model_name=settings.deep_model or settings.quick_model,
                            temperature=0.2,
                            timeout=90.0,
                            max_retries=0,
                        )
                        if distill_cache_file is not None:
                            captured_plan: list[dict[str, Any]] = []

                            class _RecordingInvoker:
                                def __init__(self, inner: Any, response_model: Any) -> None:
                                    self._inner = inner
                                    self._response_model = response_model

                                def invoke(self, messages: Any, **kwargs: Any) -> Any:
                                    res = self._inner.invoke(messages, **kwargs)
                                    parsed_obj = res.get("parsed") if isinstance(res, dict) else res
                                    if parsed_obj is None and isinstance(res, dict):
                                        raw_m = res.get("raw")
                                        tcalls = getattr(raw_m, "tool_calls", None) or []
                                        if tcalls and isinstance(tcalls[0], dict):
                                            parsed_obj = tcalls[0].get("args")
                                    if parsed_obj is not None:
                                        dump = (
                                            parsed_obj.model_dump(mode="json")
                                            if hasattr(parsed_obj, "model_dump")
                                            else dict(parsed_obj)
                                        )
                                        if isinstance(dump.get("actions"), list):
                                            captured_plan.clear()
                                            captured_plan.append(dump)
                                    return res

                            class _RecordingDistillModel:
                                def with_structured_output(self, response_model: Any, **kwargs: Any) -> Any:
                                    return _RecordingInvoker(
                                        base_distill_model.with_structured_output(response_model, **kwargs),
                                        response_model,
                                    )

                            eff_distill_model = _RecordingDistillModel()
                        else:
                            captured_plan = []
                            eff_distill_model = base_distill_model

                    dist_ctx = ExecutionContext(
                        task_id=f"eval-distill-{current_date.isoformat()}",
                        enforce_budget=False,
                    )
                    with execution_context_scope(dist_ctx), execution_stage_scope("playbook_distill"):
                        distill_res = distill_playbook(
                            session,
                            PlaybookDistillRequest(auto_approve=True, as_of=now_utc),
                            model=eff_distill_model,
                        )
                    dist_tok = dist_ctx.export_token_usage()
                    if (
                        not distill_cache_hit
                        and distill_cache_file is not None
                        and distill_res.triggered
                        and captured_plan
                    ):
                        cached_actions: list[dict[str, Any]] = []
                        for act in captured_plan[0].get("actions") or []:
                            act_copy = dict(act)
                            raw_ids = act_copy.pop("source_memory_ids", []) or []
                            act_copy["source_memory_keys"] = [
                                distill_id_to_key[sid] for sid in raw_ids if sid in distill_id_to_key
                            ]
                            cached_actions.append(act_copy)
                        distill_cache_file.parent.mkdir(parents=True, exist_ok=True)
                        distill_cache_file.write_text(
                            json.dumps(
                                {
                                    "actions": cached_actions,
                                    "token_usage": dist_tok.model_dump(mode="json"),
                                },
                                ensure_ascii=False,
                                indent=2,
                            ),
                            encoding="utf-8",
                        )
                    if distill_res.triggered:
                        new_rules = len(distill_res.activated_rules) + len(distill_res.draft_rules)
                        if stats is not None:
                            stats.add(llm_calls=dist_tok.total_calls or 1)
                            stats.add_token_summary(cached_distill_tok if distill_cache_hit else dist_tok)
                except Exception as exc:
                    logger.warning("Playbook 蒸馏失败: %s", exc)

            session.commit()
        return settled_count, new_rules


def export_pit_memory_snapshot(
    src_db: Path,
    dst_db: Path,
    cutoff_date: date,
    *,
    year_shift: int = -4,
) -> dict[str, int]:
    """按严格 PIT 截断日期导出独立预热记忆库，去除截断日后的未来记忆、规则与反馈。"""
    from eval.pit_data import shift_date_years

    dst_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src_db, dst_db)
    shifted_cutoff = datetime.combine(
        shift_date_years(cutoff_date, year_shift),
        dt_time(23, 59, 59),
        tzinfo=UTC,
    )
    store = EvalMemoryStore(dst_db)
    try:
        with store._factory() as session:
            all_mems = list(session.execute(select(AgentMemory)).scalars().all())
            keep_dec_ids: set[uuid.UUID] = set()
            for mem in all_mems:
                settled_utc = ensure_utc(mem.settled_at) if mem.settled_at is not None else None
                avail_utc = ensure_utc(mem.available_at) if mem.available_at is not None else None
                if (
                    mem.status != MemoryStatus.SETTLED.value
                    or settled_utc is None
                    or settled_utc > shifted_cutoff
                    or avail_utc is None
                    or avail_utc > shifted_cutoff
                ):
                    session.delete(mem)
                else:
                    keep_dec_ids.add(mem.decision_id)

            session.flush()
            keep_res_ids: set[uuid.UUID] = set()
            for dec in session.execute(select(DecisionArchive)).scalars().all():
                if dec.id not in keep_dec_ids:
                    session.delete(dec)
                else:
                    keep_res_ids.add(dec.research_id)

            session.flush()
            for res in session.execute(select(ResearchArchive)).scalars().all():
                if res.id not in keep_res_ids:
                    session.delete(res)

            restored_active_keys: set[tuple[str, int]] = set()
            for rule in session.execute(select(AgentPlaybookRule)).scalars().all():
                created_utc = ensure_utc(rule.created_at)
                if created_utc is not None and created_utc > shifted_cutoff:
                    session.delete(rule)
                    continue
                eff_utc = ensure_utc(rule.effective_at) if rule.effective_at is not None else None
                ret_utc = ensure_utc(rule.retired_at) if rule.retired_at is not None else None
                if eff_utc is not None and eff_utc <= shifted_cutoff and (ret_utc is None or ret_utc > shifted_cutoff):
                    rule.status = PlaybookStatus.ACTIVE.value
                    rule.retired_at = None
                    rule.helpful_count = 0
                    rule.contradicted_count = 0
                    rule.updated_at = shifted_cutoff
                    restored_active_keys.add((rule.rule_id, int(rule.version)))

            session.flush()
            # 按截断日前已结算决策精准回放仍在役规则的反馈计数（仅统计截断日前的因果反馈）
            if restored_active_keys:
                dec_map = {
                    d.id: d for d in session.execute(select(DecisionArchive)).scalars().all()
                }
                surviving_mems = list(
                    session.execute(
                        select(AgentMemory).order_by(AgentMemory.settled_at.asc(), AgentMemory.id.asc())
                    )
                    .scalars()
                    .all()
                )
                for mem in surviving_mems:
                    dec = dec_map.get(mem.decision_id)
                    if dec is None:
                        continue
                    outcome_str = (mem.advice_result or {}).get("outcome")
                    if not outcome_str:
                        continue
                    try:
                        outcome_enum = AdviceOutcome(outcome_str)
                    except ValueError:
                        continue
                    settled_utc = ensure_utc(mem.settled_at) or shifted_cutoff
                    snap_copy = dict(mem.evidence_snapshot or {})
                    snap_copy.pop("playbook_feedback_applied", None)
                    apply_playbook_feedback_for_decision(
                        session=session,
                        decision=dec,
                        outcome=outcome_enum,
                        stock_return_pct=(mem.advice_result or {}).get("stock_return_pct"),
                        prev_snapshot={},
                        snapshot_payload=snap_copy,
                        now=settled_utc,
                        defer_circuit_breaker=True,
                    )

            session.commit()
            mems_left = session.execute(select(AgentMemory)).scalars().all()
            analyzed_left = sum(1 for m in mems_left if m.reflection_type == ReflectionType.ANALYZED.value)
            rules_left = session.execute(select(AgentPlaybookRule)).scalars().all()
            active_left = sum(1 for r in rules_left if r.status == PlaybookStatus.ACTIVE.value)
            return {
                "settled_memories": len(mems_left),
                "analyzed_memories": analyzed_left,
                "active_rules": active_left,
                "retired_rules": len(rules_left) - active_left,
            }
    finally:
        store.close()


def run_full_finarbiter_arm(
    *,
    arm_name: str,
    as_of_date: str,
    real_code: str,
    alias: str,
    bundle: AnalystReportsBundle,
    holding_ctx_masked: StockHoldingContext,
    holding_ctx_real: StockHoldingContext,
    snapshot: AccountPositionsSnapshot,
    cache_dir: Path,
    stats: ArmStats,
    memory_store: EvalMemoryStore | None = None,
    shifted_as_of_dt: datetime | None = None,
    reuse_arm_name: str | None = None,
    market_regime: dict[str, Any] | None = None,
    provenance_out: dict[str, Any] | None = None,
    debate_record_out: dict[str, Any] | None = None,
    shadow_only: bool = False,
) -> tuple[FinalArbitrationDecision, bool]:
    """完整 FinArbiter 推理：四维研报 -> 两轮多空辩论 -> 综合评估 -> 硬风控。"""
    def _fill_provenance(prov: dict[str, Any] | None) -> None:
        if provenance_out is not None:
            provenance_out.clear()
            if isinstance(prov, dict):
                provenance_out.update(prov)

    def _fill_debate(rec: dict[str, Any] | None) -> None:
        if debate_record_out is not None:
            debate_record_out.clear()
            if isinstance(rec, dict):
                debate_record_out.update(rec)

    dec_dir = cache_dir / "decisions_cache"
    base_key = f"{arm_name}_{as_of_date}_{real_code}_{int(holding_ctx_masked.is_holding)}"
    reuse_file = (
        dec_dir / f"{reuse_arm_name}_{as_of_date}_{real_code}_{int(holding_ctx_masked.is_holding)}.json"
        if reuse_arm_name
        else None
    )

    memory_text: str | None = None
    playbook_text: str | None = None
    memory_provenance: dict[str, Any] | None = None
    memory_hit = False

    if memory_store is not None and shifted_as_of_dt is not None:
        if shadow_only:
            memory_provenance = {
                "use_memory": True,
                "as_of": shifted_as_of_dt.isoformat(),
                "hit_memory_ids": [],
                "playbook_rule_ids": [],
                "playbook_rule_versions": {},
                "status": "WARMUP_SHADOW",
            }
            _fill_provenance(memory_provenance)
        else:
            ctx = MemoryContext(
                as_of=shifted_as_of_dt,
                use_memory=True,
                max_memories=3,
                max_chars=1500,
                lazy_settle=False,
                session_factory=memory_store.session_generator,
            )
            _, query_text = build_memory_query_context(bundle)
            eff_embedder = get_cached_embedder(cache_dir)
            with memory_context_scope(ctx):
                mem_ev = fetch_memory_evidence_for_judge(
                    alias,
                    industry=None,
                    query_text=query_text or f"{alias} 周频趋势与估值评估",
                    current_regime=resolve_regime_label(market_regime),
                    embedder=eff_embedder,
                )
            memory_text = mem_ev.rag_text
            playbook_text = mem_ev.playbook_text
            memory_provenance = mem_ev.provenance.model_dump(mode="json")
            _fill_provenance(memory_provenance)
            memory_hit = bool(memory_text or playbook_text)

    if memory_store is not None and memory_hit:
        mem_sig = hashlib.sha256(
            f"{playbook_text or ''}\n---\n{memory_text or ''}".encode()
        ).hexdigest()[:10]
        cache_file = dec_dir / f"{base_key}_m{mem_sig}.json"
    else:
        cache_file = dec_dir / f"{base_key}.json"

    if memory_store is not None and not memory_hit and reuse_file is not None and reuse_file.exists():
        saved = json.loads(reuse_file.read_text(encoding="utf-8"))
        decision = FinalArbitrationDecision.model_validate(saved["decision"])
        _fill_provenance(memory_provenance or saved.get("memory_provenance"))
        _fill_debate(saved.get("debate_record"))
        stats.add(
            llm_calls=int(saved.get("llm_calls", 0)),
            elapsed_seconds=float(saved.get("elapsed_seconds", 0.0)),
        )
        stats.add_token_summary(saved.get("token_usage"))
        real_dec = _restore_decision(decision, real_code)
        check = check_execution_constraints(real_dec, holding_ctx_real, snapshot)
        passed = check.status.value == "PASSED"
        if not passed:
            stats.add(blocked_by_check=1)
        return real_dec, passed

    if cache_file.exists():
        saved = json.loads(cache_file.read_text(encoding="utf-8"))
        decision = FinalArbitrationDecision.model_validate(saved["decision"])
        _fill_provenance(memory_provenance or saved.get("memory_provenance"))
        _fill_debate(saved.get("debate_record"))
        stats.add(
            llm_calls=int(saved.get("llm_calls", 0)) + int(saved.get("reused_debate_calls", 0)),
            elapsed_seconds=float(saved.get("elapsed_seconds", 0.0)),
            memory_hits=1 if (memory_hit or saved.get("memory_hit")) else 0,
        )
        stats.add_token_summary(saved.get("token_usage"))
        stats.add_token_summary(saved.get("reused_debate_token_usage"))
    else:
        t0 = time.perf_counter()
        if memory_hit:
            stats.add(memory_hits=1)

        reused_debate: FullDebateRecord | None = None
        reused_debate_stage: dict[str, Any] | None = None
        reused_debate_calls = 0
        if memory_store is not None and reuse_file is not None and reuse_file.exists():
            saved_off = json.loads(reuse_file.read_text(encoding="utf-8"))
            if isinstance(saved_off.get("debate_record"), dict):
                reused_debate = FullDebateRecord.model_validate(saved_off["debate_record"])
                off_tok = saved_off.get("token_usage") or {}
                by_stage = off_tok.get("by_stage") if isinstance(off_tok, dict) else None
                if isinstance(by_stage, dict) and isinstance(by_stage.get("debate"), dict):
                    reused_debate_stage = by_stage["debate"]
                    reused_debate_calls = int(reused_debate_stage.get("calls") or 5)
                else:
                    reused_debate_calls = 5

        arena = DebateArena()
        debate_kwargs: dict[str, Any] = {}
        if memory_text:
            debate_kwargs["memory_evidence"] = memory_text
        if playbook_text:
            debate_kwargs["playbook_text"] = playbook_text
        if market_regime:
            debate_kwargs["market_regime"] = market_regime

        judge = JudgementJudge()
        judge_kwargs: dict[str, Any] = {}
        if memory_text:
            judge_kwargs["memory_evidence"] = memory_text
        if playbook_text:
            judge_kwargs["playbook_text"] = playbook_text
        if market_regime:
            judge_kwargs["market_regime"] = market_regime

        exec_ctx = ExecutionContext(
            task_id=f"eval-{arm_name}-{as_of_date}-{real_code}",
            enforce_budget=False,
        )
        with execution_context_scope(exec_ctx):
            if reused_debate is not None:
                debate_record = reused_debate
            else:
                with execution_stage_scope("debate"):
                    debate_record = arena.conduct_debate(
                        stock_code=alias,
                        bundle=bundle,
                        holding_context=holding_ctx_masked,
                        **debate_kwargs,
                    )
            with execution_stage_scope("judgement"):
                decision = judge.judge(
                    stock_code=alias,
                    bundle=bundle,
                    debate_record=debate_record,
                    holding_context=holding_ctx_masked,
                    **judge_kwargs,
                )
        tok = exec_ctx.export_token_usage()
        elapsed = time.perf_counter() - t0
        llm_calls = tok.total_calls or (1 if reused_debate is not None else 6)
        stats.add(llm_calls=llm_calls + reused_debate_calls, elapsed_seconds=elapsed)
        stats.add_token_summary(tok)
        if reused_debate_stage is not None:
            stats.add_token_summary(reused_debate_stage)
        debate_dump = debate_record.model_dump(mode="json")
        _fill_debate(debate_dump)
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(
            json.dumps(
                {
                    "decision": decision.model_dump(mode="json"),
                    "debate_record": debate_dump,
                    "memory_provenance": memory_provenance,
                    "memory_text": memory_text,
                    "playbook_text": playbook_text,
                    "memory_hit": memory_hit,
                    "reused_debate_from": reuse_arm_name if reused_debate is not None else None,
                    "reused_debate_calls": reused_debate_calls,
                    "reused_debate_token_usage": reused_debate_stage,
                    "token_usage": tok.model_dump(mode="json"),
                    "llm_calls": llm_calls,
                    "elapsed_seconds": round(elapsed, 2),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    real_dec = _restore_decision(decision, real_code)
    check = check_execution_constraints(real_dec, holding_ctx_real, snapshot)
    passed = check.status.value == "PASSED"
    if not passed:
        stats.add(blocked_by_check=1)
    return real_dec, passed
