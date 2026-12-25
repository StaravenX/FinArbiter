"""证据目录边界核验、结构化模型复盘与防未来函数检索测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy.orm import Session

from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.memory.evidence import collect_subsequent_evidence
from fin_arbiter.memory.generation import (
    REFLECTION_SYSTEM_PROMPT,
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
    SubsequentEvidencePack,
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
from fin_arbiter.research.data.web_search import ExtractedWebFact, WebSearchResult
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
        ReflectionGenerateRequest(model_name="mock-reflect", collect_evidence=False),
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
        mem_ev = fetch_memory_evidence_for_judge("600519", session=db_session)
        assert mem_ev.provenance.status == "HIT"
        assert mem_ev.combined_text is not None
        res = await arbiter.arbitrate_async(
            "600519",
            holding_context=StockHoldingContext(stock_code="600519", is_holding=False),
        )

    assert captured["memory_evidence"] is not None
    assert "600519" in str(captured["memory_evidence"])
    assert res.memory_provenance is not None
    assert res.memory_provenance["status"] == "HIT"


def test_collect_subsequent_evidence_pit_filtering_and_graceful_degradation(db_session: Session):
    """验证四维观察期增量事实严格按 PIT 时间窗过滤，单维异常不阻断且记入缺失维度。"""
    mem_row, decision, research = _seed_settled_case(db_session)

    # 资金流含早于起止日和晚于到期日的未来记录；公告含无日期、未来日及优先财报条目
    def fake_flows(_code: str, _days: int):
        return [
            {"opendate": "2026-04-16", "netamount": "9990000", "cate_na": "10000"},
            {"opendate": "2026-04-20", "netamount": "2000000", "cate_na": "500000"},
            {"opendate": "2026-04-24", "netamount": "-500000", "cate_na": "300000"},
            {"opendate": "2026-04-25", "netamount": "8880000", "cate_na": "900000"},
        ]

    def fake_notices(_code: str, _max: int, _days: int):
        return [
            {"date": "未知", "category": "公告", "title": "无日期干扰条目"},
            {"date": "2026-04-26", "category": "公告", "title": "超前未来公告"},
            {"date": "2026-04-23", "category": "其他", "title": "一般股东大会提示"},
            {"date": "2026-04-22", "category": "定期报告", "title": "2026年一季报业绩快报"},
        ]

    def failing_web(*_args, **_kwargs) -> WebSearchResult:
        raise RuntimeError("search timeout")

    # 默认关闭联网检索，不触发 web_search_fn 且记录离线提示
    pack_offline = collect_subsequent_evidence(
        mem_row,
        decision,
        research.completed_at,
        fund_flow_fetcher=fake_flows,
        notices_fetcher=fake_notices,
        web_search_fn=failing_web,
    )
    assert pack_offline.web_facts == []
    assert any("离线模式未启用联网事件检索" in dim for dim in pack_offline.unavailable_dimensions)

    pack = collect_subsequent_evidence(
        mem_row,
        decision,
        research.completed_at,
        fund_flow_fetcher=fake_flows,
        notices_fetcher=fake_notices,
        web_search_fn=failing_web,
        enable_web_search=True,
    )
    assert pack.window_start == date(2026, 4, 18)
    assert pack.window_end == date(2026, 4, 24)
    assert pack.fund_flow_summary is not None
    assert "2 个交易日" in pack.fund_flow_summary
    assert "+150.00 万元" in pack.fund_flow_summary
    assert [n["title"] for n in pack.notices] == ["2026年一季报业绩快报", "一般股东大会提示"]
    assert pack.web_facts == []
    assert any("联网突发事件" in dim for dim in pack.unavailable_dimensions)

    # 补充联网正常返回并做二次事件日期防穿越校验
    def ok_web(*_args, **_kwargs) -> WebSearchResult:
        return WebSearchResult(
            query="600519",
            provider="mock",
            facts=[
                ExtractedWebFact(event_date="2026-04-21", category="COMPANY_EVENT", fact="批价稳步回升", source="财经"),
                ExtractedWebFact(event_date="2026-04-28", category="COMPANY_EVENT", fact="未来越界事件", source="财经"),
            ],
        )

    pack_full = collect_subsequent_evidence(
        mem_row,
        decision,
        research.completed_at,
        fund_flow_fetcher=fake_flows,
        notices_fetcher=fake_notices,
        web_search_fn=ok_web,
        enable_web_search=True,
    )
    assert len(pack_full.web_facts) == 1
    assert pack_full.web_facts[0]["event_date"] == "2026-04-21"


def test_evidence_catalog_extracts_invalidation_triggers_and_four_dim_pack(db_session: Session):
    """验证证伪触发条件、超7日K线压缩、四维证据编号及 MISSED_OPPORTUNITY/UNVERIFIABLE 校验。"""
    mem_row, decision, research = _seed_settled_case(db_session)
    rep = dict(decision.report_payload or {})
    rep["decision"] = {**rep.get("decision", {}), "review_conditions": ["若批价跌破2400元需重评"]}
    rep["debate_record"] = {
        **rep.get("debate_record", {}),
        "memo": {
            **(rep.get("debate_record") or {}).get("memo", {}),
            "invalidation_triggers": ["一季度扣非增速低于5%"],
            "consensus_risk_factors": ["渠道库存消化节奏"],
        },
    }
    decision.report_payload = rep

    # 放入 9 根观察期 K 线触发压缩，并挂载四维后续证据包
    mem_row.advice_result = {**mem_row.advice_result, "outcome": "MISSED_OPPORTUNITY"}
    mem_row.evidence_snapshot = {
        "observation_bars": [
            {
                "stock_code": "600519",
                "trade_date": f"2026-04-{10 + i:02d}",
                "open_price": 1680 + i,
                "high_price": 1700 + i * 2,
                "low_price": 1670 + i,
                "close_price": 1690 + i,
            }
            for i in range(9)
        ],
        "subsequent_pack": SubsequentEvidencePack(
            window_start=date(2026, 4, 18),
            window_end=date(2026, 4, 24),
            market_summary="标的涨跌 +14.2%，沪深300 +1.1%",
            fund_flow_summary="5日主力净流入 +12000 万元",
            notices=[{"date": "2026-04-22", "category": "财报", "title": "一季报净利同比+18%"}],
            web_facts=[],
            unavailable_dimensions=["观察期联网突发事件未采集"],
        ).model_dump(mode="json"),
    }

    catalog = build_evidence_catalog(
        mem_row, decision, research, now=datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    )
    orig_sources = {it.source for it in catalog.get_by_category("ORIGINAL")}
    subs_sources = {it.source for it in catalog.get_by_category("SUBSEQUENT")}
    assert {"REVIEW_CONDITIONS", "INVALIDATION_TRIGGERS"} <= orig_sources
    assert {"OBSERVATION_BAR_SUMMARY", "SUBSEQUENT_MARKET", "SUBSEQUENT_FUND_FLOW", "SUBSEQUENT_NOTICES"} <= subs_sources
    assert "OBSERVATION_BAR" not in subs_sources
    assert "SETTLEMENT_ACTUAL" not in subs_sources
    assert catalog.missing_dimensions == ["观察期联网突发事件未采集"]

    rendered = catalog.format_for_prompt()
    assert "<MISSING_DIMENSIONS>" in rendered
    assert "一季度扣非增速低于5%" in rendered
    assert "NOT_EXECUTED" not in rendered

    analysis = StructuredReflectionAnalysis(
        judgment_reviews=[
            JudgmentReviewItem(
                statement="一季度扣非增速低于5%（证伪条件未触发）",
                verdict=JudgmentVerdict.UNVERIFIABLE,
                original_evidence_ids=["ORIG_04"],
                subsequent_evidence_ids=[],
                reasoning="缺失部分维度信息，保守记为不可验证",
            )
        ],
        outcome_evaluation=OutcomeEvaluation(outcome_type="MISSED_OPPORTUNITY", narrative="观望踏空"),
        process_evaluation=ProcessEvaluation(process_quality=ProcessQuality.FLAWED, narrative="低估业绩催化", evidence_ids=["ORIG_04", "SUBS_05"]),
        reusable_lessons=[],
    )
    validate_reflection_analysis(analysis, catalog)

    # 存在真实成交时应保留 SETTLEMENT_ACTUAL 证据条目
    mem_row.actual_result = {
        **(mem_row.actual_result or {}),
        "status": "SETTLED",
        "has_linked_trades": True,
        "executed_quantity": 100,
    }
    catalog_with_trade = build_evidence_catalog(
        mem_row, decision, research, now=datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    )
    assert "SETTLEMENT_ACTUAL" in {it.source for it in catalog_with_trade.get_by_category("SUBSEQUENT")}


def test_reflection_prompt_and_lesson_type_contract():
    """验证复盘提示词不包含趋向性引导词且 lesson_type 默认兼容。"""
    for word in ("避免", "防止", "建议", "警惕", "勿"):
        assert word not in REFLECTION_SYSTEM_PROMPT

    default_item = ReusableLessonItem(
        lesson="放量突破前高需配合板块资金流入",
        confidence=EvidenceStrength.MEDIUM,
    )
    assert default_item.lesson_type == "TRADING_RULE"
    note_item = ReusableLessonItem(
        lesson="本样本缺少公告维度，仅保留过程记录",
        lesson_type="PROCESS_OR_DATA_NOTE",
        confidence=EvidenceStrength.HIGH,
    )
    assert note_item.lesson_type == "PROCESS_OR_DATA_NOTE"


def test_generate_structured_reflection_retries_on_evidence_validation_error(monkeypatch):
    from decimal import Decimal

    from fin_arbiter.memory.generation import generate_structured_reflection

    catalog = EvidenceCatalog(
        items=[
            EvidenceItem(id="ORIG_01", category="ORIGINAL", source="DECISION_ARCHIVE", title="原评级", content="买入"),
            EvidenceItem(id="SUBS_01", category="SUBSEQUENT", source="SETTLEMENT_ADVICE", title="结算", content="亏损"),
        ],
        advice_outcome="LOSS",
        simulated_return_pct=Decimal("-5.0"),
    )
    bad = StructuredReflectionAnalysis(
        judgment_reviews=[
            JudgmentReviewItem(
                statement="支撑有效",
                verdict=JudgmentVerdict.FALSIFIED,
                original_evidence_ids=["ORIG_01"],
                subsequent_evidence_ids=[],
                reasoning="跌破支撑",
            )
        ],
        outcome_evaluation=OutcomeEvaluation(outcome_type="LOSS", narrative="亏损"),
        process_evaluation=ProcessEvaluation(process_quality=ProcessQuality.SOUND, narrative="合规", evidence_ids=["ORIG_01"]),
    )
    good = StructuredReflectionAnalysis(
        judgment_reviews=[
            JudgmentReviewItem(
                statement="支撑有效",
                verdict=JudgmentVerdict.FALSIFIED,
                original_evidence_ids=["ORIG_01"],
                subsequent_evidence_ids=["SUBS_01"],
                reasoning="跌破支撑",
            )
        ],
        outcome_evaluation=OutcomeEvaluation(outcome_type="LOSS", narrative="亏损"),
        process_evaluation=ProcessEvaluation(process_quality=ProcessQuality.SOUND, narrative="合规", evidence_ids=["ORIG_01"]),
    )
    calls: list[str] = []

    def _fake_gen(**kwargs):
        calls.append(kwargs["user_prompt"])
        return bad if len(calls) == 1 else good

    monkeypatch.setattr("fin_arbiter.memory.generation.generate_structured_output", _fake_gen)
    analysis, _, _ = generate_structured_reflection(
        catalog=catalog,
        stock_code="STK001",
        rating="BUY",
        observation_days=5,
        model=object(),
    )
    assert len(calls) == 2
    assert "必须同时引用原始与后续证据" in calls[1]
    assert "ORIG_01" in calls[0] and "SUBS_01" in calls[0]
    assert analysis.judgment_reviews[0].subsequent_evidence_ids == ["SUBS_01"]
