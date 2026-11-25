"""证据目录边界核验、结构化模型复盘与防未来函数检索测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.orm import Session

from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.memory.generation import (
    EvidenceCatalog,
    EvidenceItem,
    EvidenceValidationError,
    build_evidence_catalog,
    validate_reflection_analysis,
)
from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.schema import (
    CausalCategory,
    CausalHypothesisItem,
    EvidenceStrength,
    JudgmentReviewItem,
    JudgmentVerdict,
    MemoryCreateRequest,
    MemorySearchQuery,
    MemoryStatus,
    OutcomeEvaluation,
    ProcessEvaluation,
    ProcessQuality,
    ReflectionGenerateRequest,
    ReflectionType,
    ReusableLessonItem,
    SettlementCreateRequest,
    StructuredReflectionAnalysis,
)
from fin_arbiter.memory.service import (
    MemoryContext,
    create_memory_observation,
    fetch_memory_evidence_for_judge,
    generate_memory_reflection,
    memory_context_scope,
    search_memories,
    settle_memory,
)
from fin_arbiter.records.models import DecisionArchive, ResearchArchive
from fin_arbiter.research.judgement.schema import FinalArbitrationDecision, RatingAction
from fin_arbiter.research.workflow import FinArbiter
from tests.agent.conftest import BindableFakeChatModel
from tests.archives.test_archives import _sample_report


def _valid_analysis(outcome_type: str = "PROFIT") -> StructuredReflectionAnalysis:
    return StructuredReflectionAnalysis(
        judgment_reviews=[
            JudgmentReviewItem(
                statement="技术面均线多头且基本面稳健",
                verdict=JudgmentVerdict.FULFILLED,
                original_evidence_ids=["ORIG_01", "ORIG_02"],
                subsequent_evidence_ids=["SUBS_01"],
                reasoning="观察期内上涨达成预期",
            )
        ],
        outcome_evaluation=OutcomeEvaluation(
            outcome_type=outcome_type,
            narrative="模拟收益率 8%",
        ),
        process_evaluation=ProcessEvaluation(
            process_quality=ProcessQuality.SOUND,
            narrative="推理完整且符合风控逻辑",
            evidence_ids=["ORIG_01"],
        ),
        causal_hypotheses=[
            CausalHypothesisItem(
                category=CausalCategory.ANALYTICAL_JUDGMENT,
                hypothesis="估值与趋势共振判断准确",
                evidence_strength=EvidenceStrength.HIGH,
                evidence_ids=["ORIG_02", "SUBS_01"],
            )
        ],
        reusable_lessons=[
            ReusableLessonItem(
                lesson="顺势且低估龙头胜率较优",
                applicability_conditions=["多头趋势"],
                invalidation_conditions=["基本面业绩滑坡"],
                confidence=EvidenceStrength.MEDIUM,
                evidence_ids=["ORIG_01", "SUBS_01"],
            )
        ],
        evidence_limitations=["样本期仅5日"],
    )


def _seed_settled_case(db_session: Session) -> tuple[AgentMemory, DecisionArchive, ResearchArchive]:
    t_res = datetime(2026, 4, 17, 16, 0, tzinfo=UTC)
    research = ResearchArchive(
        id=uuid.uuid4(),
        query="分析贵州茅台",
        stock_codes=["600519"],
        started_at=t_res - timedelta(minutes=2),
        completed_at=t_res,
        request_payload={"query": "分析贵州茅台"},
        response_payload={"answer": "建议买入"},
        model_info={"quick_model": "q", "deep_model": "d"},
    )
    decision = DecisionArchive(
        id=uuid.uuid4(),
        research_id=research.id,
        ordinal=0,
        stock_code="600519",
        rating="BUY",
        dates={"trade_date": "2026-04-17"},
        report_payload=_sample_report("600519").model_dump(mode="json"),
    )
    bt_run = BacktestRun(
        id=uuid.uuid4(),
        mode="DECISION_SIMULATION",
        frozen_input={
            "request": {
                "decision_ids": [str(decision.id)],
                "start_date": "2026-04-20",
                "end_date": "2026-04-24",
                "data_bundle": {
                    "bars": [
                        {
                            "stock_code": "600519",
                            "trade_date": "2026-04-24",
                            "open_price": "1680",
                            "close_price": "1814.4",
                            "high_price": "1820",
                            "low_price": "1670",
                            "close_available_at": "2026-04-24T07:05:00+00:00",
                        }
                    ]
                },
            }
        },
        result_payload={
            "performance": {"is_complete": True, "total_return": "0.08", "max_drawdown": "0.01", "total_fees": "5"},
            "daily_equity": [{"total_equity": "10000", "total_market_value": "3000"}],
            "orders": [],
        },
        created_at=datetime(2026, 4, 24, 8, 0, tzinfo=UTC),
    )
    db_session.add_all([research, decision, bt_run])
    db_session.flush()

    created = create_memory_observation(
        db_session,
        MemoryCreateRequest(
            decision_id=decision.id,
            observation_days=5,
            industry="白酒",
            strategy="价值趋势",
        ),
    )
    assert created.status == MemoryStatus.PENDING
    assert created.start_date == date(2026, 4, 20)
    assert created.due_date == date(2026, 4, 24)

    t_settle = datetime(2026, 4, 24, 9, 0, tzinfo=UTC)
    settled = settle_memory(
        db_session,
        created.id,
        SettlementCreateRequest(backtest_run_id=bt_run.id, as_of=t_settle),
    )
    assert settled.status == MemoryStatus.SETTLED
    assert settled.reflection_type == ReflectionType.FACT_ONLY
    mem_row = db_session.get(AgentMemory, created.id)
    assert mem_row is not None
    return mem_row, decision, research


def test_evidence_validation_rules():
    catalog = EvidenceCatalog(
        items=[
            EvidenceItem(id="ORIG_01", category="ORIGINAL", source="DECISION", title="t", content="c"),
            EvidenceItem(id="SUBS_01", category="SUBSEQUENT", source="ADVICE", title="t", content="c"),
        ],
        advice_outcome="LOSS",
    )
    with pytest.raises(EvidenceValidationError, match="相矛盾"):
        validate_reflection_analysis(_valid_analysis("PROFIT"), catalog)

    bad_order = _valid_analysis("LOSS")
    bad_order.judgment_reviews[0].original_evidence_ids = ["SUBS_01"]
    with pytest.raises(EvidenceValidationError, match="时序倒错"):
        validate_reflection_analysis(bad_order, catalog)

    missing_ref = _valid_analysis("LOSS")
    missing_ref.judgment_reviews[0].subsequent_evidence_ids = ["SUBS_99"]
    with pytest.raises(EvidenceValidationError, match="不存在"):
        validate_reflection_analysis(missing_ref, catalog)


def test_pit_guards_and_single_table_lifecycle(db_session: Session):
    """验证未到期禁止复盘、升级 ANALYZED 与 PIT 防未来检索。"""
    mem_row, decision, research = _seed_settled_case(db_session)

    # 在 due_at (07:00 UTC) 之前构建目录被拦截
    with pytest.raises(EvidenceValidationError, match="尚未到期"):
        build_evidence_catalog(mem_row, decision, research, now=datetime(2026, 4, 24, 6, 0, tzinfo=UTC))

    # 在 available_at (09:00 UTC) 之前检索不能看到未来经验
    before_avail = search_memories(
        db_session,
        MemorySearchQuery(stock_code="600519", as_of=datetime(2026, 4, 24, 8, 59, tzinfo=UTC)),
    )
    assert before_avail.total == 0

    after_avail = search_memories(
        db_session,
        MemorySearchQuery(stock_code="600519", as_of=datetime(2026, 4, 24, 9, 5, tzinfo=UTC)),
    )
    assert after_avail.total == 1
    assert after_avail.items[0].memory.reflection_type == ReflectionType.FACT_ONLY

    # 原地升级为 ANALYZED
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value.invoke.return_value = _valid_analysis("PROFIT")
    t_gen = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    upgraded = generate_memory_reflection(
        db_session,
        mem_row.id,
        ReflectionGenerateRequest(model_name="mock-reflect"),
        model=mock_llm,
        now=t_gen,
    )
    assert upgraded.reflection_type == ReflectionType.ANALYZED
    assert upgraded.model_name == "mock-reflect"

    # 在 t_gen 之前仍不可见刚生成的深度复盘（防未来穿越）
    mid_search = search_memories(
        db_session,
        MemorySearchQuery(stock_code="600519", as_of=datetime(2026, 4, 25, 9, 0, tzinfo=UTC)),
    )
    assert mid_search.total == 0

    final_search = search_memories(
        db_session,
        MemorySearchQuery(stock_code="600519", as_of=datetime(2026, 4, 25, 10, 1, tzinfo=UTC)),
    )
    assert final_search.total == 1
    assert final_search.items[0].memory.reflection_type == ReflectionType.ANALYZED


@pytest.mark.asyncio
async def test_judge_and_arbiter_consume_memory_scope(db_session: Session, sqlite_session_factory):
    """验证 MemoryContext 作用域将匹配经验注入 FinArbiter 裁决并记录凭据。"""
    _seed_settled_case(db_session)
    db_session.commit()

    sample = _sample_report("600519")
    arbiter = FinArbiter(model=BindableFakeChatModel(messages=iter([])))
    captured: dict[str, object] = {}

    def fake_judge(**kwargs):
        captured["memory_evidence"] = kwargs.get("memory_evidence")
        return FinalArbitrationDecision(
            stock_code="600519",
            current_price=1680.0,
            rating=RatingAction.WATCH,
            recommended_position_pct=0.0,
            executive_summary="结合历史记忆暂保持观望",
            review_conditions=["观察成交量变化"],
        )

    mem_ctx = MemoryContext(
        as_of=datetime(2026, 4, 26, 10, 0, tzinfo=UTC),
        use_memory=True,
        session_factory=lambda: iter([sqlite_session_factory()]),
    )
    with (
        patch.object(arbiter.analyst_team, "run_async", return_value=sample.bundle),
        patch.object(arbiter.debate_arena, "conduct_debate", return_value=sample.debate_record),
        patch.object(arbiter.judge, "judge", side_effect=fake_judge),
        memory_context_scope(mem_ctx),
    ):
        text_preview, prov = fetch_memory_evidence_for_judge("600519", session=db_session)
        assert prov.status == "HIT"
        assert text_preview is not None
        res = await arbiter.arbitrate_async(
            "600519",
            holding_context=StockHoldingContext(stock_code="600519", is_holding=False),
        )

    assert captured["memory_evidence"] is not None
    assert "600519" in str(captured["memory_evidence"])
    assert res.memory_provenance is not None
    assert res.memory_provenance["status"] == "HIT"
