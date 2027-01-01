"""混合语义 RAG、情景记忆人工管理、工具检索及辩论终审注入集成测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.dialects import postgresql
from sqlalchemy.orm import Session

from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.core.config import settings
from fin_arbiter.core.schema import StockHoldingContext
from fin_arbiter.memory import apply_playbook_feedback_for_decision
from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.playbook import create_playbook_rule, list_playbook_rules
from fin_arbiter.memory.retrieval import (
    _build_vector_recall_stmt,
    _pit_conditions,
    _recall_by_bm25,
    refresh_memory_embedding,
)
from fin_arbiter.memory.schema import (
    MemoryCreateRequest,
    MemorySearchQuery,
    MemoryUpdateRequest,
    PlaybookCreateRequest,
    PlaybookStatus,
    ReflectionGenerateRequest,
    SettlementCreateRequest,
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
    update_memory_reflection,
)
from fin_arbiter.records.ledger import ensure_utc
from fin_arbiter.records.models import DecisionArchive, ResearchArchive
from fin_arbiter.research.judgement.schema import FinalArbitrationDecision, RatingAction
from fin_arbiter.research.workflow import FinArbiter
from tests.agent.conftest import BindableFakeChatModel
from tests.archives.test_archives import _sample_report
from tests.memory.test_generation_and_retrieval import _seed_settled_case, _valid_analysis
from tests.memory.test_playbook import _seed_analyzed_memory


def test_hybrid_rag_embedding_lexical_fallback_and_pit_guard(db_session: Session):
    """验证 jieba+BM25、持久化向量、RRF 融合、模型隔离及严格 PIT 防穿越。"""
    m_baijiu = _seed_analyzed_memory(
        db_session,
        stock_code="600519",
        industry="白酒",
        strategy="低吸回踩",
        lesson="白酒龙头缩量回踩60日均线企稳再介入",
        avail_offset_hours=0,
    )
    t_as_of = datetime(2026, 4, 24, 15, 0, tzinfo=UTC)

    # 1. 单文档极小语料库下，BM25 不应因原生 IDF 归零而漏召回
    single_hits = _recall_by_bm25([m_baijiu], "回踩60日均线")
    assert len(single_hits) == 1 and single_hits[0][0].id == m_baijiu.id and single_hits[0][1] > 0

    m_semi = _seed_analyzed_memory(
        db_session,
        stock_code="688981",
        industry="半导体",
        strategy="突破追涨",
        lesson="半导体板块高位放量滞涨切忌盲目追高",
        avail_offset_hours=1,
    )
    # 未来记忆：available_at 在查询时刻 as_of 之后，绝不可被召回
    m_future = _seed_analyzed_memory(
        db_session,
        stock_code="000858",
        industry="白酒",
        strategy="低吸回踩",
        lesson="未来时点白酒经验",
        avail_offset_hours=72,
    )

    # 2. 无 Embedding 配置时自动走 BM25 + 元数据两路 RRF
    res_bm25 = search_memories(
        db_session,
        MemorySearchQuery(
            query_text="芯片出现高位放量滞涨风险",
            stock_code="300750",
            industry="半导体",
            as_of=t_as_of,
            limit=5,
        ),
    )
    hit_ids = [it.memory.id for it in res_bm25.items]
    assert m_semi.id in hit_ids
    assert m_future.id not in hit_ids
    assert res_bm25.items[0].memory.id == m_semi.id
    assert res_bm25.items[0].score is not None and res_bm25.items[0].score > 0
    assert any("同行业匹配" in r for r in res_bm25.items[0].match_reasons)
    assert any("BM25召回" in r for r in res_bm25.items[0].match_reasons)

    # 3. 写时持久化向量：向量落库后，检索时仅编码 1 次 query（不再重算文档）
    call_counts = {"embed": 0}

    def fake_embedder(texts: list[str]) -> list[list[float]]:
        call_counts["embed"] += 1
        vecs: list[list[float]] = []
        for t in texts:
            if "消费防御" in t or "600519" in t:
                vecs.append([1.0, 0.0])
            elif "688981" in t:
                vecs.append([0.0, 1.0])
            else:
                vecs.append([0.1, 0.1])
        return vecs

    for mem in (m_baijiu, m_semi, m_future):
        assert refresh_memory_embedding(mem, embedder=fake_embedder) is True
    db_session.flush()
    assert m_baijiu.embedding == [1.0, 0.0]
    assert m_baijiu.embedding_model == "custom"

    # 若混入其他模型产出的向量，检索时绝不跨空间混算
    m_semi.embedding_model = "other-embedding-model"
    db_session.flush()

    call_counts["embed"] = 0
    res_vec = search_memories(
        db_session,
        MemorySearchQuery(query_text="消费防御型标的配置参考", as_of=t_as_of, limit=5),
        embedder=fake_embedder,
    )
    assert call_counts["embed"] == 1
    assert [it.memory.id for it in res_vec.items] == [m_baijiu.id]
    assert any("pgvector向量召回" in r for r in res_vec.items[0].match_reasons)

    # 4. 三路 RRF 融合排序：同时命中向量+BM25+元数据的 m_baijiu 应高于仅单路命中的 m_semi
    refresh_memory_embedding(m_semi, embedder=fake_embedder)
    m_semi.embedding = [0.6, 0.8]
    db_session.flush()
    res_rrf = search_memories(
        db_session,
        MemorySearchQuery(
            query_text="消费防御 缩量回踩60日均线",
            industry="白酒",
            as_of=t_as_of,
            limit=5,
        ),
        embedder=fake_embedder,
    )
    assert len(res_rrf.items) == 2
    assert res_rrf.items[0].memory.id == m_baijiu.id
    assert res_rrf.items[0].score > res_rrf.items[1].score
    assert any("pgvector向量召回" in r for r in res_rrf.items[0].match_reasons)
    assert any("BM25召回" in r for r in res_rrf.items[0].match_reasons)


def test_pgvector_native_sql_compilation_and_write_time_embedding(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证 PostgreSQL pgvector 原生 <=> SQL 编译结果及写入链路自动持久化向量。"""
    t_as_of = datetime(2026, 4, 25, 0, 0, tzinfo=UTC)
    stmt = _build_vector_recall_stmt(_pit_conditions(t_as_of), [0.1, 0.2, 0.3], "text-embedding-3-small", 10)
    compiled_sql = str(stmt.compile(dialect=postgresql.dialect()))
    assert "<=>" in compiled_sql
    assert "agent_memories.embedding IS NOT NULL" in compiled_sql
    assert "agent_memories.embedding_model" in compiled_sql
    assert "agent_memories.available_at <=" in compiled_sql
    assert "agent_memories.settled_at <=" in compiled_sql
    assert "agent_memories.due_at <=" in compiled_sql

    # 配置 Embedding 模型并 mock OpenAIEmbeddings，验证 settle -> reflect -> update 三阶段写时自动向量化
    monkeypatch.setattr(settings, "embedding_model", "mock-embed-v1")
    monkeypatch.setattr(settings, "embedding_api_key", "mock-key")

    class _FakeOpenAIEmbeddings:
        def __init__(self, **_kwargs):
            pass

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[round(len(t) / 100.0, 4), 1.0] for t in texts]

    monkeypatch.setattr("langchain_openai.OpenAIEmbeddings", _FakeOpenAIEmbeddings)
    monkeypatch.setattr(
        "fin_arbiter.memory.service.collect_subsequent_evidence",
        lambda mem, _dec, _comp, **_kw: SubsequentEvidencePack(
            window_start=mem.start_date, window_end=mem.due_date
        ),
    )

    mem_row, _, _ = _seed_settled_case(db_session)
    assert mem_row.embedding_model == "mock-embed-v1"
    vec_settled = list(mem_row.embedding or [])
    assert len(vec_settled) == 2

    from unittest.mock import MagicMock

    reflect_llm = MagicMock()
    reflect_llm.with_structured_output.return_value.invoke.return_value = _valid_analysis("PROFIT")
    generate_memory_reflection(
        db_session,
        mem_row.id,
        ReflectionGenerateRequest(auto_distill=False),
        model=reflect_llm,
        now=datetime(2026, 4, 25, 10, 0, tzinfo=UTC),
    )
    vec_analyzed = list(mem_row.embedding or [])
    assert len(vec_analyzed) == 2 and vec_analyzed != vec_settled

    update_memory_reflection(
        db_session,
        mem_row.id,
        MemoryUpdateRequest(summary="人工补充后的超长精修复盘摘要文本用于触发向量变更"),
    )
    vec_updated = list(mem_row.embedding or [])
    assert len(vec_updated) == 2 and vec_updated != vec_analyzed


def test_memory_patch_delete_and_http_hybrid_search(
    portfolio_client: TestClient,
    sqlite_session_factory,
    monkeypatch,
):
    """验证 /memories/{id} 人工纠偏、FACT_ONLY 拦截、物理删除及 ?q= 混合检索接口。"""
    monkeypatch.setattr("fin_arbiter.memory.retrieval._resolve_embedding_config", lambda: None)
    with sqlite_session_factory() as s, s.begin():
        fact_mem, _, _ = _seed_settled_case(s)
        analyzed_mem = _seed_analyzed_memory(
            s,
            stock_code="300750",
            industry="新能源",
            strategy="趋势突破",
            lesson="锂电板块放量突破颈线须配合成交持续放大",
        )
        fact_id = fact_mem.id
        analyzed_id = analyzed_mem.id
        orig_advice = dict(fact_mem.advice_result or {})
        orig_avail = fact_mem.available_at

    # 1. GET /api/v1/memories/search?q=...
    search_resp = portfolio_client.get(
        "/api/v1/memories/search",
        params={"q": "放量突破颈线", "as_of": "2026-04-26T00:00:00Z"},
    )
    assert search_resp.status_code == 200
    items = search_resp.json()["data"]["items"]
    assert len(items) == 1
    assert items[0]["memory"]["id"] == str(analyzed_id)
    assert items[0]["score"] > 0

    # 2. FACT_ONLY 修改 reusable_lessons 被拒绝 (400)，修改 summary 成功且客观事实零篡改
    bad_patch = portfolio_client.patch(
        f"/api/v1/memories/{fact_id}",
        json={
            "reusable_lessons": [
                {
                    "lesson": "不应写入的教训",
                    "applicability_conditions": [],
                    "invalidation_conditions": [],
                    "confidence": "HIGH",
                    "evidence_ids": [],
                }
            ]
        },
    )
    assert bad_patch.status_code == 400

    ok_patch_fact = portfolio_client.patch(
        f"/api/v1/memories/{fact_id}",
        json={"summary": "人工补充复盘注释：消费淡季量能平淡"},
    )
    assert ok_patch_fact.status_code == 200
    with sqlite_session_factory() as s:
        refreshed = s.get(AgentMemory, fact_id)
        assert refreshed is not None
        assert refreshed.summary == "人工补充复盘注释：消费淡季量能平淡"
        assert refreshed.advice_result == orig_advice
        assert ensure_utc(refreshed.available_at) == ensure_utc(orig_avail)

    # 3. ANALYZED 修改 reusable_lessons 与 evidence_limitations
    ok_patch_ana = portfolio_client.patch(
        f"/api/v1/memories/{analyzed_id}",
        json={
            "summary": "纠偏后的新能源突破经验",
            "reusable_lessons": [
                {
                    "lesson": "突破后三日不破5日线方可视为有效",
                    "applicability_conditions": ["新能源"],
                    "invalidation_conditions": ["板块整体资金净流出"],
                    "confidence": "HIGH",
                    "evidence_ids": [],
                }
            ],
            "evidence_limitations": ["人工核验补充提示"],
        },
    )
    assert ok_patch_ana.status_code == 200
    patched_data = ok_patch_ana.json()["data"]
    assert patched_data["summary"] == "纠偏后的新能源突破经验"
    assert patched_data["structured_analysis"]["reusable_lessons"][0]["lesson"] == "突破后三日不破5日线方可视为有效"

    # 4. 物理删除后不再可查
    del_resp = portfolio_client.delete(f"/api/v1/memories/{analyzed_id}")
    assert del_resp.status_code == 200
    after_del = portfolio_client.get(
        "/api/v1/memories/search",
        params={"q": "突破后三日不破5日线", "as_of": "2026-04-26T00:00:00Z"},
    )
    assert after_del.json()["data"]["total"] == 0


def test_settlement_auto_updates_playbook_feedback_idempotently(db_session: Session):
    """验证观察结算按决策 memory_provenance 自动回写 Playbook 正负反馈且幂等不重复累加。"""
    pb = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="买入须保留 0.8x ATR 止损缓冲并警惕财报前高波",
            as_of=datetime(2026, 4, 15, 0, 0, tzinfo=UTC),
        ),
    )

    def _create_decision_with_pb(rating: str, close_end: float) -> tuple[DecisionArchive, uuid.UUID]:
        res = ResearchArchive(
            id=uuid.uuid4(),
            query=f"评估600519-{rating}",
            stock_codes=["600519"],
            started_at=datetime(2026, 4, 17, 15, 50, tzinfo=UTC),
            completed_at=datetime(2026, 4, 17, 16, 0, tzinfo=UTC),
            request_payload={"query": "600519"},
            response_payload={"answer": rating},
            model_info={},
        )
        rep = _sample_report("600519").model_dump(mode="json")
        rep["execution_check"] = {"status": "PASSED", "reasons": []}
        rep["memory_provenance"] = {
            "use_memory": True,
            "playbook_rule_ids": [pb.rule_id],
            "hit_memory_ids": [],
        }
        rep["decision"].update(
            {
                "rating": rating,
                "holding_horizon": "SHORT_TERM",
                "current_price": 100.0,
                "entry_price_low": 98.0,
                "entry_price_high": 102.0,
                "stop_loss_price": 90.0 if rating == "BUY" else None,
                "target_profit_price": 120.0 if rating == "BUY" else None,
                "recommended_position_pct": 20.0 if rating == "BUY" else 0.0,
                "executive_summary": f"本次评估依据 {pb.rule_id} 执行。",
            }
        )
        dec = DecisionArchive(
            id=uuid.uuid4(),
            research_id=res.id,
            ordinal=0,
            stock_code="600519",
            rating=rating,
            dates={"trade_date": "2026-04-17"},
            report_payload=rep,
        )
        db_session.add_all([res, dec])
        db_session.flush()
        mem = create_memory_observation(
            db_session, MemoryCreateRequest(decision_id=dec.id, observation_days=5)
        )
        ret_ratio = str(round((close_end - 100.0) / 100.0, 4))
        sim = BacktestRun(
            id=uuid.uuid4(),
            mode="DECISION_SIMULATION",
            frozen_input={
                "request": {
                    "decision_ids": [str(dec.id)],
                    "start_date": "2026-04-20",
                    "end_date": "2026-04-24",
                    "data_bundle": {
                        "bars": [
                            {
                                "stock_code": "600519",
                                "trade_date": "2026-04-20",
                                "open_price": "100",
                                "close_price": "101",
                                "high_price": "102",
                                "low_price": "99",
                                "close_available_at": "2026-04-20T07:05:00+00:00",
                            },
                            {
                                "stock_code": "600519",
                                "trade_date": "2026-04-24",
                                "open_price": "105",
                                "close_price": str(close_end),
                                "high_price": str(close_end + 1),
                                "low_price": "99",
                                "close_available_at": "2026-04-24T07:05:00+00:00",
                            },
                        ]
                    },
                }
            },
            result_payload={
                "performance": {
                    "is_complete": True,
                    "total_return": ret_ratio,
                    "max_drawdown": "0.01",
                    "total_fees": "5",
                },
                "daily_equity": [{"total_equity": "10000", "total_market_value": "3000"}],
                "orders": [],
            },
            created_at=datetime(2026, 4, 24, 8, 0, tzinfo=UTC),
        )
        db_session.add(sim)
        db_session.flush()
        settle_memory(
            db_session,
            mem.id,
            SettlementCreateRequest(
                backtest_run_id=sim.id,
                as_of=datetime(2026, 4, 25, 0, 0, tzinfo=UTC),
            ),
        )
        return dec, mem.id

    _, mem_profit_id = _create_decision_with_pb("BUY", 108.0)
    # 重复结算同条 PROFIT 记忆，helpful_count 应仍保持为 1
    settle_memory(
        db_session,
        mem_profit_id,
        SettlementCreateRequest(as_of=datetime(2026, 4, 25, 1, 0, tzinfo=UTC)),
    )
    rule_after_profit = list_playbook_rules(db_session, status=PlaybookStatus.ACTIVE)[0]
    assert rule_after_profit.helpful_count == 1
    assert rule_after_profit.contradicted_count == 0

    # WATCH 踏空大涨 (+15%) 计入负反馈 contradicted_count += 1
    _create_decision_with_pb("WATCH", 115.0)
    rule_after_miss = list_playbook_rules(db_session, status=PlaybookStatus.ACTIVE)[0]
    assert rule_after_miss.helpful_count == 1
    assert rule_after_miss.contradicted_count == 1


@pytest.mark.asyncio
async def test_search_historical_memories_native_tool(
    db_session: Session, sqlite_session_factory
):
    """验证原生工具 search_historical_memories 按 PIT 召回 Playbook 与历史案例。"""
    create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="高位缩量滞涨阶段严禁追高",
            applicable_scope="全市场",
            as_of=datetime(2026, 4, 20, 0, 0, tzinfo=UTC),
        ),
    )
    visible = _seed_analyzed_memory(
        db_session,
        stock_code="600519",
        industry="白酒",
        lesson="茅台缩量滞涨后往往先回踩均线",
        avail_offset_hours=0,
    )
    _seed_analyzed_memory(
        db_session,
        stock_code="000858",
        industry="白酒",
        lesson="未来时间线的白酒复盘，不应提前看到",
        avail_offset_hours=96,
    )
    db_session.commit()

    executor = DispatchToolExecutor()
    tools = {t.name: t for t in executor.create_tools()}
    search_tool = tools["search_historical_memories"]

    mem_ctx = MemoryContext(
        as_of=datetime(2026, 4, 25, 0, 0, tzinfo=UTC),
        use_memory=True,
        session_factory=lambda: iter([sqlite_session_factory()]),
    )
    with memory_context_scope(mem_ctx):
        msg = await search_tool.ainvoke(
            {
                "name": "search_historical_memories",
                "args": {"query": "缩量滞涨 回踩", "industry": "白酒", "limit": 3},
                "id": "call_mem_1",
                "type": "tool_call",
            }
        )

    assert "高位缩量滞涨阶段严禁追高" in msg.content
    assert "600519" in msg.content
    assert "未来时间线的白酒复盘" not in msg.content
    assert msg.artifact["playbook_rule_ids"] == ["PB-001"]
    assert [it["memory"]["id"] for it in msg.artifact["items"]] == [str(visible.id)]


@pytest.mark.asyncio
async def test_fin_arbiter_injects_playbook_and_rag_into_both_debate_and_judge(
    db_session: Session, sqlite_session_factory
):
    """验证 FinArbiter 将同一份 Playbook + RAG 个案同时注入辩论和终审并落入凭据。"""
    pb = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="连续冲高放量但净流入衰减时优先防范假突破",
            applicable_scope="全市场",
            as_of=datetime(2026, 4, 20, 0, 0, tzinfo=UTC),
        ),
    )
    visible_mem = _seed_analyzed_memory(
        db_session,
        stock_code="600519",
        industry="白酒",
        lesson="前车之鉴：600519突破前高失败回落，须等放量确认",
        avail_offset_hours=0,
    )
    future_mem = _seed_analyzed_memory(
        db_session,
        stock_code="600519",
        industry="白酒",
        lesson="未来穿越记忆：不得注入",
        avail_offset_hours=96,
    )
    db_session.commit()

    sample = _sample_report("600519")
    arbiter = FinArbiter(model=BindableFakeChatModel(messages=iter([])))
    captured: dict[str, object] = {}

    def spy_conduct_debate(**kwargs):
        captured["debate_memory"] = kwargs.get("memory_evidence")
        captured["debate_playbook"] = kwargs.get("playbook_text")
        return sample.debate_record

    def spy_judge(**kwargs):
        captured["judge_memory"] = kwargs.get("memory_evidence")
        captured["judge_playbook"] = kwargs.get("playbook_text")
        return FinalArbitrationDecision(
            stock_code="600519",
            current_price=1680.0,
            rating=RatingAction.WATCH,
            recommended_position_pct=0.0,
            executive_summary="结合 Playbook 与历史案例保持观望",
            review_conditions=["观察成交量配合"],
        )

    mem_ctx = MemoryContext(
        as_of=datetime(2026, 4, 25, 10, 0, tzinfo=UTC),
        use_memory=True,
        session_factory=lambda: iter([sqlite_session_factory()]),
    )
    with (
        patch.object(arbiter.analyst_team, "run_async", return_value=sample.bundle),
        patch.object(arbiter.debate_arena, "conduct_debate", side_effect=spy_conduct_debate),
        patch.object(arbiter.judge, "judge", side_effect=spy_judge),
        memory_context_scope(mem_ctx),
    ):
        res = await arbiter.arbitrate_async(
            "600519",
            holding_context=StockHoldingContext(stock_code="600519", is_holding=False),
        )

    assert captured["debate_playbook"] == captured["judge_playbook"]
    assert captured["debate_memory"] == captured["judge_memory"]
    assert captured["judge_playbook"] is not None
    assert pb.rule_text in str(captured["judge_playbook"])

    assert captured["judge_memory"] is not None
    injected_rag = str(captured["judge_memory"])
    assert str(visible_mem.summary) in injected_rag
    assert pb.rule_text not in injected_rag
    assert "未来穿越记忆" not in injected_rag

    assert res.memory_provenance is not None
    assert res.memory_provenance["status"] == "HIT"
    assert res.memory_provenance["playbook_rule_ids"] == [pb.rule_id]
    assert res.memory_provenance["playbook_rule_versions"] == {pb.rule_id: pb.version}
    assert res.memory_provenance["hit_memory_ids"] == [str(visible_mem.id)]
    assert str(future_mem.id) not in res.memory_provenance["hit_memory_ids"]


def test_cross_stock_rag_contrastive_balance_and_regime_guard(db_session: Session):
    """验证跨标的 RAG 在非牛市过滤纯牛市上涨样板，并在多槽位下保持正反案例对照均衡。"""
    from fin_arbiter.records.models import DecisionArchive

    m_up1 = _seed_analyzed_memory(
        db_session, stock_code="300001", industry="科技", lesson="趋势突破放量加速高乖离延续1", avail_offset_hours=1
    )
    m_up2 = _seed_analyzed_memory(
        db_session, stock_code="300002", industry="科技", lesson="趋势突破放量加速高乖离延续2", avail_offset_hours=2
    )
    m_down = _seed_analyzed_memory(
        db_session, stock_code="300003", industry="科技", lesson="趋势突破高乖离后资金派发大跌止损", avail_offset_hours=3
    )
    for m_obj, reg, ret, outcome in (
        (m_up1, "BULLISH", "25.00", "PROFIT"),
        (m_up2, "BULLISH", "18.00", "PROFIT"),
        (m_down, "NEUTRAL", "-14.00", "LOSS"),
    ):
        adv = dict(m_obj.advice_result or {})
        adv["status"] = "SETTLED"
        adv["outcome"] = outcome
        adv["stock_return_pct"] = ret
        adv["simulated_return_pct"] = ret
        adv["narrative"] = f"test {outcome}"
        m_obj.advice_result = adv
        dec = db_session.get(DecisionArchive, m_obj.decision_id)
        assert dec is not None
        payload = dict(dec.report_payload or {})
        payload["market_regime_label"] = reg
        dec.report_payload = payload
    db_session.flush()

    as_of = datetime(2026, 4, 26, 0, 0, tzinfo=UTC)
    # 1) NEUTRAL 环境下过滤掉 BULLISH 上涨样板，仅召回下跌风控案例
    with memory_context_scope(MemoryContext(as_of=as_of, use_memory=True, max_memories=3)):
        ev_neutral = fetch_memory_evidence_for_judge(
            "600999",
            session=db_session,
            query_text="趋势突破放量加速高乖离",
            current_regime="NEUTRAL",
            embedder=lambda _: [],
        )
    assert ev_neutral.provenance.hit_memory_ids == [str(m_down.id)]
    assert "结果: LOSS -14.00%" in (ev_neutral.rag_text or "")

    # 2) BULLISH 环境下同时召回上涨案例与风险反例（正反对照均衡）
    with memory_context_scope(MemoryContext(as_of=as_of, use_memory=True, max_memories=2)):
        ev_bull = fetch_memory_evidence_for_judge(
            "600999",
            session=db_session,
            query_text="趋势突破放量加速高乖离",
            current_regime="BULLISH",
            embedder=lambda _: [],
        )
    assert str(m_down.id) in ev_bull.provenance.hit_memory_ids
    assert any(mid in ev_bull.provenance.hit_memory_ids for mid in (str(m_up1.id), str(m_up2.id)))


def test_auto_playbook_feedback_circuit_breaker(db_session: Session):
    """验证 AUTO 准则累计 4 次净负反馈自动 RETIRED，HUMAN 准则不触发自动熔断。"""
    from fin_arbiter.memory.models import AgentPlaybookRule
    from fin_arbiter.memory.schema import AdviceOutcome

    now = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    auto_rule = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-901",
        version=1,
        rule_text="自动规则测试",
        applicable_scope="ALL",
        applicable_regime="ALL",
        invalidation_conditions=[],
        source_memory_ids=[],
        operation="ADD",
        replaces_rule_ids=[],
        helpful_count=1,
        contradicted_count=2,
        status=PlaybookStatus.ACTIVE.value,
        effective_at=now,
        approved_by="AUTO",
        created_at=now,
        updated_at=now,
    )
    human_rule = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-902",
        version=1,
        rule_text="人工规则测试",
        applicable_scope="ALL",
        applicable_regime="ALL",
        invalidation_conditions=[],
        source_memory_ids=[],
        operation="ADD",
        replaces_rule_ids=[],
        helpful_count=1,
        contradicted_count=2,
        status=PlaybookStatus.ACTIVE.value,
        effective_at=now,
        approved_by="HUMAN",
        created_at=now,
        updated_at=now,
    )
    db_session.add_all([auto_rule, human_rule])
    db_session.flush()

    dec = DecisionArchive(
        id=uuid.uuid4(),
        research_id=uuid.uuid4(),
        ordinal=0,
        stock_code="600519",
        rating="BUY",
        dates={"trade_date": "2026-04-17"},
        report_payload={
            "decision": {"executive_summary": "本次裁决参考 PB-901 与 PB-902 执行。"},
            "memory_provenance": {"playbook_rule_ids": ["PB-901", "PB-902"]},
        },
    )
    snap: dict[str, object] = {}
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec,
        outcome=AdviceOutcome.LOSS,
        prev_snapshot=None,
        snapshot_payload=snap,
        now=now,
    )
    db_session.flush()
    assert snap["playbook_feedback_applied"] is True
    assert auto_rule.contradicted_count == 3
    assert auto_rule.status == PlaybookStatus.RETIRED.value
    assert auto_rule.retired_at == now
    assert human_rule.contradicted_count == 3
    assert human_rule.status == PlaybookStatus.ACTIVE.value


def test_cross_stock_rag_filtering_and_tagging(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证跨股 RAG 剔除他股 FACT_ONLY、保留他股 ANALYZED 并标注来源，无有效条目时返回 EMPTY。"""
    from datetime import date, timedelta

    monkeypatch.setattr(settings, "embedding_model", "")
    base_ts = datetime(2026, 4, 24, 9, 0, tzinfo=UTC)

    def _seed_fact(code: str, industry: str, summary: str) -> AgentMemory:
        res = ResearchArchive(
            id=uuid.uuid4(),
            query=f"评估{code}",
            stock_codes=[code],
            started_at=base_ts - timedelta(days=5),
            completed_at=base_ts - timedelta(days=4),
            request_payload={"query": code},
            response_payload={"answer": "BUY"},
            model_info={},
        )
        dec = DecisionArchive(
            id=uuid.uuid4(),
            research_id=res.id,
            ordinal=0,
            stock_code=code,
            rating="BUY",
            dates={"trade_date": "2026-04-17"},
            report_payload=_sample_report(code).model_dump(mode="json"),
        )
        db_session.add_all([res, dec])
        db_session.flush()
        mem = AgentMemory(
            id=uuid.uuid4(),
            decision_id=dec.id,
            observation_days=5,
            industry=industry,
            strategy="价值",
            start_date=date(2026, 4, 20),
            due_date=date(2026, 4, 24),
            due_at=base_ts - timedelta(hours=1),
            settled_at=base_ts,
            available_at=base_ts,
            status="SETTLED",
            reflection_type="FACT_ONLY",
            stock_code=code,
            rating="BUY",
            summary=summary,
            created_at=base_ts,
            updated_at=base_ts,
        )
        db_session.add(mem)
        db_session.flush()
        return mem

    same_fact = _seed_fact("600519", "白酒", "同标的客观事实")
    other_fact = _seed_fact("000858", "白酒", "独有哨兵词ZZQ事实摘要")
    other_analyzed = _seed_analyzed_memory(
        db_session,
        stock_code="000568",
        industry="白酒",
        lesson="他股深度复盘可供参考",
        avail_offset_hours=0,
    )

    mem_ctx = MemoryContext(as_of=datetime(2026, 4, 25, 10, 0, tzinfo=UTC), use_memory=True, max_memories=5)
    with memory_context_scope(mem_ctx):
        ev = fetch_memory_evidence_for_judge(
            "600519", session=db_session, industry="白酒", query_text="白酒"
        )
        assert ev.provenance.status == "HIT"
        assert ev.rag_text is not None
        assert "【同标的历史】" in ev.rag_text
        assert "【跨标的相似情景参考，非当前标的】" in ev.rag_text
        assert same_fact.summary in ev.rag_text
        assert other_analyzed.summary in ev.rag_text
        assert other_fact.summary not in ev.rag_text
        assert set(ev.provenance.hit_memory_ids) == {str(same_fact.id), str(other_analyzed.id)}

        # 若仅命中他股 FACT_ONLY 且无 Playbook，则过滤后状态为 EMPTY
        ev_empty = fetch_memory_evidence_for_judge(
            "300001", session=db_session, query_text="独有哨兵词ZZQ"
        )
        assert ev_empty.rag_text is None
        assert ev_empty.provenance.hit_memory_ids == []
        assert ev_empty.provenance.status == "EMPTY"


def test_watch_observed_neutral_and_version_bound_feedback(db_session: Session):
    """验证 WATCH_OBSERVED 不刷好评，且带版本号凭据的反馈不跨版本回写。"""
    from fin_arbiter.memory.models import AgentPlaybookRule
    from fin_arbiter.memory.schema import AdviceOutcome

    now = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    rule_v2 = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-999",
        version=2,
        rule_text="新版准则",
        applicable_scope="ALL",
        applicable_regime="ALL",
        invalidation_conditions=[],
        source_memory_ids=[],
        operation="REVISE",
        replaces_rule_ids=["PB-999"],
        helpful_count=0,
        contradicted_count=0,
        status="ACTIVE",
        effective_at=now,
        approved_by="AUTO",
        created_at=now,
        updated_at=now,
    )
    db_session.add(rule_v2)
    res = ResearchArchive(
        id=uuid.uuid4(),
        query="反馈版本隔离测试",
        stock_codes=["600519"],
        started_at=now,
        completed_at=now,
        request_payload={},
        response_payload={},
        model_info={},
    )
    dec_v2 = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res.id,
        ordinal=0,
        stock_code="600519",
        rating="WATCH",
        dates={"trade_date": "2026-04-20"},
        report_payload={
            "memory_provenance": {
                "playbook_rule_ids": ["PB-999"],
                "playbook_rule_versions": {"PB-999": 2},
            }
        },
    )
    dec_v1_stale = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res.id,
        ordinal=1,
        stock_code="600519",
        rating="BUY",
        dates={"trade_date": "2026-04-15"},
        report_payload={
            "memory_provenance": {
                "playbook_rule_ids": ["PB-999"],
                "playbook_rule_versions": {"PB-999": 1},
            }
        },
    )
    db_session.add_all([res, dec_v2, dec_v1_stale])
    db_session.flush()

    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec_v2,
        outcome=AdviceOutcome.WATCH_OBSERVED,
        prev_snapshot=None,
        snapshot_payload={},
        now=now,
    )
    assert rule_v2.helpful_count == 0
    assert rule_v2.contradicted_count == 0

    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec_v1_stale,
        outcome=AdviceOutcome.LOSS,
        prev_snapshot=None,
        snapshot_payload={},
        now=now,
    )
    assert rule_v2.contradicted_count == 0


def test_rag_preserves_reusable_lessons_on_long_summary(db_session: Session):
    """验证长篇 ANALYZED 复盘注入时优先保留核心教训而非被 1500 字截断吞掉。"""
    long_summary = "第一行客观结算结论。\n" + ("冗余过程叙述。" * 600)
    lesson_text = "放量滞涨叠加高乖离须优先兑现部分仓位"
    mem = _seed_analyzed_memory(
        db_session,
        stock_code="600519",
        industry="白酒",
        lesson=lesson_text,
        avail_offset_hours=0,
    )
    mem.summary = long_summary
    db_session.commit()

    ctx = MemoryContext(
        as_of=datetime(2026, 4, 25, 10, 0, tzinfo=UTC),
        use_memory=True,
        max_chars=800,
        session_factory=lambda: iter([db_session]),
    )
    with memory_context_scope(ctx):
        ev = fetch_memory_evidence_for_judge(
            "600519",
            industry="白酒",
            query_text="高乖离 放量滞涨",
            session=db_session,
        )
    assert ev.rag_text is not None
    assert lesson_text in ev.rag_text
    assert len(ev.rag_text) <= 800


def test_playbook_feedback_watch_drop_chinese_citation_and_debate_verdict(db_session: Session):
    """验证 WATCH_OBSERVED 显著下跌计正反馈、无空格中文引用与辩论裁决引用归因。"""
    from decimal import Decimal

    from fin_arbiter.memory.models import AgentPlaybookRule
    from fin_arbiter.memory.schema import AdviceOutcome

    now = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    r1 = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-101",
        version=1,
        rule_text="规则一",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="ADD",
        status=PlaybookStatus.ACTIVE.value,
        approved_by="AUTO",
        effective_at=now,
        created_at=now,
        updated_at=now,
    )
    r2 = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-102",
        version=2,
        rule_text="规则二",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="ADD",
        status=PlaybookStatus.ACTIVE.value,
        approved_by="AUTO",
        effective_at=now,
        created_at=now,
        updated_at=now,
    )
    res = ResearchArchive(
        id=uuid.uuid4(),
        query="引用归因与防守反馈测试",
        stock_codes=["600519"],
        started_at=now,
        completed_at=now,
        request_payload={},
        response_payload={},
        model_info={},
    )
    dec_zh = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res.id,
        ordinal=0,
        stock_code="600519",
        rating="WATCH",
        dates={"trade_date": "2026-04-20"},
        report_payload={
            "decision": {"executive_summary": "本次遵循PB-101规则保持观望。"},
            "memory_provenance": {
                "playbook_rule_ids": ["PB-101", "PB-102"],
                "playbook_rule_versions": {"PB-101": True},
            },
        },
    )
    dec_debate = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res.id,
        ordinal=1,
        stock_code="600519",
        rating="BUY",
        dates={"trade_date": "2026-04-21"},
        report_payload={
            "decision": {"executive_summary": "综合评估维持看多。"},
            "debate_record": {"memo": {"debate_verdict": "综合辩论采纳PB-102准则作为风控依据。"}},
            "memory_provenance": {
                "playbook_rule_ids": ["PB-101", "PB-102"],
                "playbook_rule_versions": {"PB-101": 1, "PB-102": 2},
            },
        },
    )
    db_session.add_all([r1, r2, res, dec_zh, dec_debate])
    db_session.flush()

    # WATCH_OBSERVED 标的跌幅不足 3% 不计正反馈
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec_zh,
        outcome=AdviceOutcome.WATCH_OBSERVED,
        stock_return_pct=Decimal("-1.50"),
        prev_snapshot=None,
        snapshot_payload={},
        now=now,
    )
    assert r1.helpful_count == 0
    assert r2.helpful_count == 0

    # WATCH_OBSERVED 标的跌超 3% 仅归因无空格中文引用的 PB-101（且 bool 版本号被忽略）
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec_zh,
        outcome=AdviceOutcome.WATCH_OBSERVED,
        stock_return_pct=Decimal("-4.50"),
        prev_snapshot=None,
        snapshot_payload={},
        now=now,
    )
    assert r1.helpful_count == 1
    assert r2.helpful_count == 0

    # 从 debate_record.memo.debate_verdict 提取 PB-102 引用归因
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec_debate,
        outcome=AdviceOutcome.LOSS,
        prev_snapshot=None,
        snapshot_payload={},
        now=now,
    )
    assert r1.contradicted_count == 0
    assert r2.contradicted_count == 1


def test_same_stock_rag_fills_capacity_when_no_cross_candidates(db_session: Session):
    """验证无跨标的候选时，同标的记忆填满 max_memories 上限。"""
    m1 = _seed_analyzed_memory(
        db_session, stock_code="600519", industry="白酒", lesson="白酒放量突破场景一", avail_offset_hours=1
    )
    m2 = _seed_analyzed_memory(
        db_session, stock_code="600519", industry="白酒", lesson="白酒放量突破场景二", avail_offset_hours=2
    )
    m3 = _seed_analyzed_memory(
        db_session, stock_code="600519", industry="白酒", lesson="白酒放量突破场景三", avail_offset_hours=3
    )
    db_session.flush()

    as_of = datetime(2026, 4, 26, 0, 0, tzinfo=UTC)
    with memory_context_scope(MemoryContext(as_of=as_of, use_memory=True, max_memories=3, max_chars=2400)):
        ev = fetch_memory_evidence_for_judge(
            "600519",
            industry="白酒",
            query_text="白酒放量突破",
            session=db_session,
            embedder=lambda _: [],
        )
    assert set(ev.provenance.hit_memory_ids) == {str(m1.id), str(m2.id), str(m3.id)}


def test_bm25_suppresses_high_df_terms_on_larger_corpus(db_session: Session):
    """验证语料规模 >= 4 且文档频率 > 0.6 的高频词在 BM25 中 IDF 置零。"""
    mems = [
        _seed_analyzed_memory(
            db_session,
            stock_code=f"60000{i}",
            industry="综合",
            lesson=(
                "公共模板词条 量子算力稀缺特征" if i == 0 else f"公共模板词条 常规观察记录{i}"
            ),
            avail_offset_hours=i + 1,
        )
        for i in range(4)
    ]
    db_session.flush()

    assert _recall_by_bm25(mems, "公共模板词条") == []
    hits = _recall_by_bm25(mems, "量子算力稀缺特征")
    assert len(hits) == 1
    assert hits[0][0].id == mems[0].id
