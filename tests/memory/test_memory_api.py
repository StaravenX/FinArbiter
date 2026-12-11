"""/api/v1/memories 与 /dispatch 开启 use_memory 的端到端测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.schema import DispatchArtifacts, DispatchResponse
from fin_arbiter.api.routes.dispatch import get_dispatcher
from fin_arbiter.core.config import settings
from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.schema import (
    MemoryCreateRequest,
    MemoryStatus,
    SubsequentEvidencePack,
)
from fin_arbiter.memory.service import (
    MemoryContext,
    create_memory_observation,
    ensure_observations_for_decisions,
    fetch_memory_evidence_for_judge,
    get_current_memory_context,
    memory_context_scope,
)
from fin_arbiter.records.models import DecisionArchive, ResearchArchive
from tests.archives.test_archives import _sample_report
from tests.memory.test_generation_and_retrieval import _seed_settled_case, _valid_analysis


def test_memories_http_lifecycle_and_errors(
    portfolio_client: TestClient,
    sqlite_session_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """覆盖 /memories 创建、查询、结算、生成复盘、点时检索及错误码。"""
    with sqlite_session_factory() as s, s.begin():
        mem_row, decision, _ = _seed_settled_case(s)
        dec_id = decision.id
        settled_id = mem_row.id

    # 1. 创建新观察计划与查询
    create_resp = portfolio_client.post(
        "/api/v1/memories",
        json={"decision_id": str(dec_id), "observation_days": 3, "industry": "白酒"},
    )
    assert create_resp.status_code == 200
    new_id = create_resp.json()["data"]["id"]
    assert create_resp.json()["data"]["status"] == "PENDING"

    list_resp = portfolio_client.get("/api/v1/memories?status=SETTLED")
    assert list_resp.status_code == 200
    assert any(m["id"] == str(settled_id) for m in list_resp.json()["data"])

    detail_resp = portfolio_client.get(f"/api/v1/memories/{new_id}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["data"]["industry"] == "白酒"

    # 2. 对未到期且未传回测的新建记忆结算
    settle_resp = portfolio_client.post(
        f"/api/v1/memories/{new_id}/settle",
        json={"as_of": "2026-04-26T10:00:00Z"},
    )
    assert settle_resp.status_code == 200
    assert settle_resp.json()["data"]["status"] == "INSUFFICIENT_DATA"

    # 对缺少结算的记忆尝试复盘应返 400
    reflect_err = portfolio_client.post(f"/api/v1/memories/{new_id}/reflect", json={})
    assert reflect_err.status_code == 400

    # 3. 对已结算记忆执行模型深度复盘并按点时检索
    mock_model = MagicMock()
    mock_model.with_structured_output.return_value.invoke.return_value = _valid_analysis("PROFIT")
    monkeypatch.setattr("fin_arbiter.memory.generation.get_chat_model", lambda **_kw: mock_model)
    monkeypatch.setattr(
        "fin_arbiter.memory.service.collect_subsequent_evidence",
        lambda mem, _dec, _comp, **_kw: SubsequentEvidencePack(
            window_start=mem.start_date,
            window_end=mem.due_date,
            unavailable_dimensions=[],
        ),
    )

    reflect_ok = portfolio_client.post(
        f"/api/v1/memories/{settled_id}/reflect",
        json={"model_name": "mock-deep"},
    )
    assert reflect_ok.status_code == 200
    assert reflect_ok.json()["data"]["reflection_type"] == "ANALYZED"

    future_ts = (datetime.now(UTC)).isoformat().replace("+00:00", "Z")
    search_resp = portfolio_client.get(
        f"/api/v1/memories/search?stock_code=600519&as_of={future_ts}"
    )
    assert search_resp.status_code == 200
    assert search_resp.json()["data"]["total"] == 1

    # 4. 边界异常码
    assert portfolio_client.get(f"/api/v1/memories/{uuid.uuid4()}").status_code == 404
    assert portfolio_client.get("/api/v1/memories/search?stock_code=BAD").status_code == 422


def test_dispatch_use_memory_validation_and_scope(
    portfolio_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 /dispatch/chat 开启 use_memory 时的 DB 检查、作用域透传与归档元数据。"""
    captured: dict[str, object] = {}
    mock_dispatcher = MagicMock(spec=DispatcherAgent)

    async def fake_chat(**_kwargs):
        captured["ctx"] = get_current_memory_context()
        return DispatchResponse(query="评估茅台", answer="建议观望", artifacts=DispatchArtifacts())

    mock_dispatcher.chat_async = AsyncMock(side_effect=fake_chat)
    portfolio_client.app.dependency_overrides[get_dispatcher] = lambda: mock_dispatcher

    # DB 未配置时返 503
    monkeypatch.setattr(settings, "database_url", None)
    resp_503 = portfolio_client.post(
        "/api/v1/dispatch/chat",
        json={"query": "评估茅台", "use_memory": True},
    )
    assert resp_503.status_code == 503

    # 配置 DB 后成功传递 MemoryContext
    monkeypatch.setattr(settings, "database_url", "sqlite://")
    resp_ok = portfolio_client.post(
        "/api/v1/dispatch/chat",
        json={"query": "评估茅台", "use_memory": True},
    )
    assert resp_ok.status_code == 200
    ctx = captured.get("ctx")
    assert ctx is not None
    assert ctx.use_memory is True


def _mock_kline_df(rows: list[dict[str, object]]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_settle_due_endpoint_batch_dedup_and_no_repeat(
    portfolio_client: TestClient,
    sqlite_session_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 /memories/settle-due 未到期跳过、并发止损同向去重及提前收口不重复结算。"""
    t_res = datetime(2026, 4, 17, 16, 0, tzinfo=UTC)
    report_passed = _sample_report("300308").model_dump(mode="json")
    report_passed["execution_check"] = {"status": "PASSED", "reasons": []}
    report_passed["decision"].update(
        {
            "rating": "BUY",
            "holding_horizon": "MEDIUM_TERM",
            "current_price": 100.0,
            "entry_price_low": 98.0,
            "entry_price_high": 102.0,
            "stop_loss_price": 95.0,
            "target_profit_price": 130.0,
            "recommended_position_pct": 20.0,
        }
    )

    with sqlite_session_factory() as s, s.begin():
        research = ResearchArchive(
            id=uuid.uuid4(),
            query="评估300308",
            stock_codes=["300308"],
            started_at=t_res - timedelta(minutes=2),
            completed_at=t_res,
            request_payload={"query": "评估300308"},
            response_payload={"answer": "买入"},
            model_info={"quick_model": "q", "deep_model": "d"},
        )
        # 未到期且不触及止损的观察档案
        rep_unmature = _sample_report("600519").model_dump(mode="json")
        rep_unmature["execution_check"] = {"status": "PASSED", "reasons": []}
        rep_unmature["decision"].update(
            {"rating": "BUY", "holding_horizon": "MEDIUM_TERM", "stop_loss_price": 50.0, "target_profit_price": 9999.0}
        )
        dec_unmature = DecisionArchive(
            id=uuid.uuid4(),
            research_id=research.id,
            ordinal=0,
            stock_code="600519",
            rating="BUY",
            dates={"trade_date": "2026-04-17"},
            report_payload=rep_unmature,
        )
        dec_a = DecisionArchive(
            id=uuid.uuid4(),
            research_id=research.id,
            ordinal=1,
            stock_code="300308",
            rating="BUY",
            dates={"trade_date": "2026-04-17"},
            report_payload=report_passed,
        )
        dec_b = DecisionArchive(
            id=uuid.uuid4(),
            research_id=research.id,
            ordinal=2,
            stock_code="300308",
            rating="BUY",
            dates={"trade_date": "2026-04-17"},
            report_payload=report_passed,
        )
        s.add_all([research, dec_unmature, dec_a, dec_b])
        s.flush()

        ensure_observations_for_decisions(s, [dec_unmature.id, dec_a.id, dec_b.id])
        m_a = s.query(AgentMemory).filter_by(decision_id=dec_a.id).one()
        m_b = s.query(AgentMemory).filter_by(decision_id=dec_b.id).one()
        m_b.created_at = m_a.created_at + timedelta(seconds=10)
        id_a, id_b = m_a.id, m_b.id

    def fake_stock_kline(code: str, days: int = 180, adjust: str = "") -> pd.DataFrame:
        _ = days, adjust
        if code == "600519":
            return _mock_kline_df(
                [
                    {"date": "2026-04-20", "open": 1680, "high": 1690, "low": 1670, "close": 1685, "volume": 1000},
                    {"date": "2026-04-22", "open": 1685, "high": 1695, "low": 1675, "close": 1690, "volume": 1000},
                ]
            )
        return _mock_kline_df(
            [
                {"date": "2026-04-20", "open": 100, "high": 102, "low": 99, "close": 101, "volume": 5000},
                {"date": "2026-04-21", "open": 101, "high": 101, "low": 97, "close": 98, "volume": 5000},
                {"date": "2026-04-22", "open": 97, "high": 98, "low": 90, "close": 92, "volume": 8000},
            ]
        )

    fake_idx_df = _mock_kline_df(
        [
            {"date": "2026-04-20", "open": 3800, "high": 3820, "low": 3790, "close": 3805, "volume": 1e6},
            {"date": "2026-04-22", "open": 3800, "high": 3810, "low": 3750, "close": 3760, "volume": 1e6},
        ]
    )
    monkeypatch.setattr("fin_arbiter.memory.batch.fetch_daily_kline", fake_stock_kline)
    monkeypatch.setattr("fin_arbiter.memory.batch.fetch_index_daily_kline", lambda *_a, **_kw: fake_idx_df)

    resp = portfolio_client.post("/api/v1/memories/settle-due", json={"as_of": "2026-04-23T08:00:00Z"})
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["scanned_count"] == 3
    assert data["settled_count"] == 2
    assert data["skipped_not_due"] == 1
    assert data["deep_reflection_candidate_ids"] == [str(id_b)]

    by_id = {item["id"]: item for item in data["items"]}
    assert by_id[str(id_a)]["advice_result"]["needs_deep_reflection"] is False
    assert by_id[str(id_b)]["advice_result"]["needs_deep_reflection"] is True
    assert by_id[str(id_b)]["due_date"] == "2026-04-22"

    # 提前结算收口后立即满足 PIT 检索，且再次扫描不重复结算
    search_resp = portfolio_client.get("/api/v1/memories/search?stock_code=300308&as_of=2026-04-23T09:00:00Z")
    assert search_resp.status_code == 200
    assert search_resp.json()["data"]["total"] == 2

    again = portfolio_client.post(
        "/api/v1/memories/settle-due",
        json={"stock_code": "300308", "as_of": "2026-05-30T08:00:00Z"},
    )
    assert again.status_code == 200
    assert again.json()["data"]["scanned_count"] == 0


def test_lazy_settle_before_judge_retrieval(db_session, monkeypatch: pytest.MonkeyPatch):
    """验证裁决前按需懒结算：存在到期 PENDING 记忆时自动结算并立即检索命中。"""
    t_res = datetime(2026, 4, 17, 16, 0, tzinfo=UTC)
    rep_watch = _sample_report("600519").model_dump(mode="json")
    rep_watch["decision"].update({"rating": "WATCH", "holding_horizon": "SHORT_TERM", "recommended_position_pct": 0.0})

    research = ResearchArchive(
        id=uuid.uuid4(),
        query="观望茅台",
        stock_codes=["600519"],
        started_at=t_res - timedelta(minutes=1),
        completed_at=t_res,
        request_payload={"query": "观望茅台"},
        response_payload={"answer": "观望"},
        model_info={"quick_model": "q", "deep_model": "d"},
    )
    dec = DecisionArchive(
        id=uuid.uuid4(),
        research_id=research.id,
        ordinal=0,
        stock_code="600519",
        rating="WATCH",
        dates={"trade_date": "2026-04-17"},
        report_payload=rep_watch,
    )
    db_session.add_all([research, dec])
    db_session.flush()

    created = ensure_observations_for_decisions(db_session, [dec.id])
    assert len(created) == 1
    assert created[0].observation_days == 10
    assert created[0].status == MemoryStatus.PENDING
    assert ensure_observations_for_decisions(db_session, [dec.id]) == []

    # 创建 2 日观察记录使其在 2026-04-24 已到期
    mem2 = create_memory_observation(db_session, MemoryCreateRequest(decision_id=dec.id, observation_days=2))
    assert mem2.due_date == date(2026, 4, 21)

    stock_df = _mock_kline_df(
        [
            {"date": "2026-04-20", "open": 1680, "high": 1700, "low": 1675, "close": 1690, "volume": 1000},
            {"date": "2026-04-21", "open": 1690, "high": 1710, "low": 1680, "close": 1700, "volume": 1000},
        ]
    )
    idx_df = _mock_kline_df(
        [
            {"date": "2026-04-20", "open": 3800, "high": 3820, "low": 3790, "close": 3805, "volume": 1e6},
            {"date": "2026-04-21", "open": 3805, "high": 3825, "low": 3800, "close": 3810, "volume": 1e6},
        ]
    )
    monkeypatch.setattr("fin_arbiter.memory.batch.fetch_daily_kline", lambda *_a, **_kw: stock_df)
    monkeypatch.setattr("fin_arbiter.memory.batch.fetch_index_daily_kline", lambda *_a, **_kw: idx_df)

    with memory_context_scope(MemoryContext(as_of=datetime(2026, 4, 24, 9, 0, tzinfo=UTC), use_memory=True, lazy_settle=True)):
        mem_ev = fetch_memory_evidence_for_judge("600519", session=db_session)

    assert mem_ev.provenance.status == "HIT"
    assert mem_ev.rag_text is not None
    assert "WATCH_OBSERVED" in mem_ev.rag_text


def test_settle_due_auto_reflect_pushes_deduped_candidates_to_generation(
    portfolio_client: TestClient,
    sqlite_session_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 settle-due 开启 auto_reflect 时仅将去重后的高信息量候选送入深度复盘。"""
    t_res = datetime(2026, 4, 17, 16, 0, tzinfo=UTC)
    rep = _sample_report("300308").model_dump(mode="json")
    rep["execution_check"] = {"status": "PASSED", "reasons": []}
    rep["decision"].update(
        {
            "rating": "BUY",
            "holding_horizon": "MEDIUM_TERM",
            "current_price": 100.0,
            "entry_price_low": 98.0,
            "entry_price_high": 102.0,
            "stop_loss_price": 95.0,
            "target_profit_price": 130.0,
            "recommended_position_pct": 20.0,
        }
    )
    rep["debate_record"]["memo"]["invalidation_triggers"] = ["放量跌破95元止损线"]

    with sqlite_session_factory() as s, s.begin():
        research = ResearchArchive(
            id=uuid.uuid4(),
            query="评估300308",
            stock_codes=["300308"],
            started_at=t_res - timedelta(minutes=2),
            completed_at=t_res,
            request_payload={"query": "评估300308"},
            response_payload={"answer": "买入"},
            model_info={"quick_model": "q", "deep_model": "d"},
        )
        dec_a = DecisionArchive(
            id=uuid.uuid4(),
            research_id=research.id,
            ordinal=0,
            stock_code="300308",
            rating="BUY",
            dates={"trade_date": "2026-04-17"},
            report_payload=rep,
        )
        dec_b = DecisionArchive(
            id=uuid.uuid4(),
            research_id=research.id,
            ordinal=1,
            stock_code="300308",
            rating="BUY",
            dates={"trade_date": "2026-04-17"},
            report_payload=rep,
        )
        s.add_all([research, dec_a, dec_b])
        s.flush()
        ensure_observations_for_decisions(s, [dec_a.id, dec_b.id])
        m_a = s.query(AgentMemory).filter_by(decision_id=dec_a.id).one()
        m_b = s.query(AgentMemory).filter_by(decision_id=dec_b.id).one()
        m_b.created_at = m_a.created_at + timedelta(seconds=10)
        id_a, id_b = m_a.id, m_b.id

    stock_df = _mock_kline_df(
        [
            {"date": "2026-04-20", "open": 100, "high": 102, "low": 99, "close": 101, "volume": 5000},
            {"date": "2026-04-21", "open": 101, "high": 101, "low": 97, "close": 98, "volume": 5000},
            {"date": "2026-04-22", "open": 97, "high": 98, "low": 90, "close": 92, "volume": 8000},
        ]
    )
    idx_df = _mock_kline_df(
        [
            {"date": "2026-04-20", "open": 3800, "high": 3820, "low": 3790, "close": 3805, "volume": 1e6},
            {"date": "2026-04-21", "open": 3805, "high": 3815, "low": 3780, "close": 3800, "volume": 1e6},
            {"date": "2026-04-22", "open": 3800, "high": 3810, "low": 3750, "close": 3760, "volume": 1e6},
        ]
    )
    monkeypatch.setattr("fin_arbiter.memory.batch.fetch_daily_kline", lambda *_a, **_kw: stock_df)
    monkeypatch.setattr("fin_arbiter.memory.batch.fetch_index_daily_kline", lambda *_a, **_kw: idx_df)
    monkeypatch.setattr(
        "fin_arbiter.memory.service.collect_subsequent_evidence",
        lambda mem, _dec, _comp, **_kw: SubsequentEvidencePack(
            window_start=date(2026, 4, 18),
            window_end=mem.due_date,
            market_summary="标的跌破止损，跑输沪深300",
            notices=[{"date": "2026-04-22", "category": "业绩", "title": "订单不及预期说明"}],
            unavailable_dimensions=["观察期联网突发事件未采集"],
        ),
    )

    mock_model = MagicMock()
    mock_model.with_structured_output.return_value.invoke.return_value = _valid_analysis("LOSS")
    monkeypatch.setattr("fin_arbiter.memory.generation.get_chat_model", lambda **_kw: mock_model)

    resp = portfolio_client.post(
        "/api/v1/memories/settle-due",
        json={"as_of": "2026-04-23T08:00:00Z", "auto_reflect": True, "reflection_model_name": "mock-deep"},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["deep_reflection_candidate_ids"] == [str(id_b)]
    assert data["reflected_memory_ids"] == [str(id_b)]
    assert data["reflection_errors"] == {}

    by_id = {item["id"]: item for item in data["items"]}
    assert by_id[str(id_a)]["reflection_type"] == "FACT_ONLY"
    assert by_id[str(id_b)]["reflection_type"] == "ANALYZED"
    assert "观察期联网突发事件未采集" in by_id[str(id_b)]["evidence_limitations"]

    with sqlite_session_factory() as s:
        row_b = s.get(AgentMemory, id_b)
        assert row_b is not None and "subsequent_pack" in (row_b.evidence_snapshot or {})

    # 模型复盘报错时，仅写入 reflection_errors，已结算状态不受影响
    t_res2 = datetime(2026, 4, 17, 16, 0, tzinfo=UTC)
    with sqlite_session_factory() as s, s.begin():
        research2 = ResearchArchive(
            id=uuid.uuid4(),
            query="再评估300308",
            stock_codes=["300308"],
            started_at=t_res2 - timedelta(minutes=1),
            completed_at=t_res2,
            request_payload={"query": "再评估300308"},
            response_payload={"answer": "买入"},
            model_info={},
        )
        dec_err = DecisionArchive(
            id=uuid.uuid4(),
            research_id=research2.id,
            ordinal=0,
            stock_code="300308",
            rating="BUY",
            dates={"trade_date": "2026-04-17"},
            report_payload=rep,
        )
        s.add_all([research2, dec_err])
        s.flush()
        err_mem = ensure_observations_for_decisions(s, [dec_err.id])[0]
        err_id = err_mem.id

    bad_model = MagicMock()
    bad_model.with_structured_output.return_value.invoke.side_effect = RuntimeError("LLM quota exceeded")
    monkeypatch.setattr("fin_arbiter.memory.generation.get_chat_model", lambda **_kw: bad_model)

    resp_err = portfolio_client.post(
        "/api/v1/memories/settle-due",
        json={"as_of": "2026-04-23T08:00:00Z", "auto_reflect": True},
    )
    assert resp_err.status_code == 200
    err_data = resp_err.json()["data"]
    assert err_data["settled_count"] == 1
    assert err_data["reflected_memory_ids"] == []
    assert str(err_id) in err_data["reflection_errors"]
    assert err_data["items"][0]["status"] == "SETTLED"
    assert err_data["items"][0]["reflection_type"] == "FACT_ONLY"
