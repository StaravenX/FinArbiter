"""版本化可演进全局 Playbook 准则引擎与接口测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime, timedelta
from unittest.mock import MagicMock

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from fin_arbiter.core.config import settings
from fin_arbiter.memory.models import AgentMemory
from fin_arbiter.memory.playbook import (
    PLAYBOOK_DISTILL_SYSTEM_PROMPT,
    _DistillAction,
    _DistillPlan,
    approve_playbook_rule,
    create_playbook_rule,
    delete_playbook_rule,
    distill_playbook,
    list_playbook_rules,
    record_playbook_feedback,
    render_active_playbook_prompt,
    retire_playbook_rule,
    rollback_playbook_rule,
    select_distillable_memories,
    update_playbook_rule,
)
from fin_arbiter.memory.schema import (
    MemoryStatus,
    PlaybookCreateRequest,
    PlaybookDistillRequest,
    PlaybookOperation,
    PlaybookStatus,
    PlaybookUpdateRequest,
    ReflectionGenerateRequest,
    ReflectionType,
    SubsequentEvidencePack,
)
from fin_arbiter.memory.service import ensure_observations_for_decisions, generate_memory_reflection
from fin_arbiter.records.models import DecisionArchive, ResearchArchive
from tests.archives.test_archives import _sample_report


def _seed_analyzed_memory(
    session: Session,
    *,
    stock_code: str = "600519",
    industry: str = "白酒",
    strategy: str = "趋势低吸",
    causal_category: str = "ANALYTICAL_JUDGMENT",
    lesson: str = "缩量回踩均线且主力未连续流出时再分批介入",
    confidence: str = "HIGH",
    avail_offset_hours: int = 0,
) -> AgentMemory:
    base_ts = datetime(2026, 4, 24, 9, 0, tzinfo=UTC) + timedelta(hours=avail_offset_hours)
    res = ResearchArchive(
        id=uuid.uuid4(),
        query=f"评估{stock_code}",
        stock_codes=[stock_code],
        started_at=base_ts - timedelta(days=5),
        completed_at=base_ts - timedelta(days=4),
        request_payload={"query": stock_code},
        response_payload={"answer": "BUY"},
        model_info={},
    )
    dec = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res.id,
        ordinal=0,
        stock_code=stock_code,
        rating="BUY",
        dates={"trade_date": "2026-04-17"},
        report_payload=_sample_report(stock_code).model_dump(mode="json"),
    )
    session.add_all([res, dec])
    session.flush()

    mem = AgentMemory(
        id=uuid.uuid4(),
        decision_id=dec.id,
        observation_days=5,
        industry=industry,
        strategy=strategy,
        start_date=date(2026, 4, 20),
        due_date=date(2026, 4, 24),
        due_at=base_ts - timedelta(hours=1),
        settled_at=base_ts,
        available_at=base_ts,
        status=MemoryStatus.SETTLED.value,
        reflection_type=ReflectionType.ANALYZED.value,
        stock_code=stock_code,
        rating="BUY",
        summary=lesson,
        structured_analysis={
            "judgment_reviews": [],
            "outcome_evaluation": {"outcome_type": "PROFIT", "narrative": "ok"},
            "process_evaluation": {"process_quality": "SOUND", "narrative": "ok", "evidence_ids": []},
            "causal_hypotheses": [
                {
                    "category": causal_category,
                    "hypothesis": "归因结论",
                    "evidence_strength": confidence,
                    "evidence_ids": [],
                }
            ],
            "reusable_lessons": [
                {
                    "lesson": lesson,
                    "applicability_conditions": [industry],
                    "invalidation_conditions": ["行业政策重大转向"],
                    "confidence": confidence,
                    "evidence_ids": [],
                }
            ],
            "evidence_limitations": [],
        },
        created_at=base_ts,
        updated_at=base_ts,
    )
    session.add(mem)
    session.flush()
    return mem


def _mock_distill_model(actions: list[_DistillAction]) -> MagicMock:
    m = MagicMock()
    m.with_structured_output.return_value.invoke.return_value = _DistillPlan(actions=actions)
    return m


def test_select_distillable_filters_noise_and_threshold(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证噪音过滤、未达后端配置门槛 0 Token 跳过及已消费记忆去重。"""
    monkeypatch.setattr(settings, "playbook_distill_min_memories", 3)
    _seed_analyzed_memory(db_session, causal_category="MARKET_CHANCE", lesson="市场普跌")
    _seed_analyzed_memory(db_session, causal_category="UNATTRIBUTED", lesson="无法归因")
    _seed_analyzed_memory(db_session, causal_category="ANALYTICAL_JUDGMENT", lesson="低置信", confidence="LOW")
    m1 = _seed_analyzed_memory(db_session, lesson="规律一：严守ATR止损空间", avail_offset_hours=1)
    m2 = _seed_analyzed_memory(db_session, lesson="规律二：净现比连续偏低降仓位", avail_offset_hours=2)

    t_check = datetime(2026, 4, 25, 0, 0, tzinfo=UTC)
    selected = select_distillable_memories(db_session, as_of=t_check)
    assert [m.id for m, _ in selected] == [m1.id, m2.id]

    # 仅 2 条合格记忆，低于后端配置门槛 3 不调用模型
    mock_llm = _mock_distill_model([])
    res_skip = distill_playbook(
        db_session, PlaybookDistillRequest(as_of=t_check), model=mock_llm
    )
    assert res_skip.triggered is False
    assert "未达蒸馏门槛" in (res_skip.skipped_reason or "")
    mock_llm.with_structured_output.return_value.invoke.assert_not_called()

    # 凑够第 3 条后触发蒸馏，并消费 m1, m2, m3
    m3 = _seed_analyzed_memory(db_session, lesson="规律三：高位放量滞涨不追高", avail_offset_hours=3)
    mock_llm_ok = _mock_distill_model(
        [
            _DistillAction(
                operation=PlaybookOperation.ADD,
                rule_text="买入须留足 0.8x ATR14 止损且禁止追高缩量阴跌股",
                applicable_scope="趋势低吸",
                invalidation_conditions=["基本面业绩爆雷"],
                source_memory_ids=[str(m1.id), str(m2.id), str(m3.id)],
            )
        ]
    )
    res_ok = distill_playbook(
        db_session, PlaybookDistillRequest(as_of=t_check), model=mock_llm_ok
    )
    assert res_ok.triggered is True
    assert res_ok.draft_rules == []
    assert len(res_ok.activated_rules) == 1
    assert res_ok.activated_rules[0].rule_id == "PB-001"
    assert res_ok.activated_rules[0].status == PlaybookStatus.ACTIVE
    assert res_ok.activated_rules[0].approved_by == "AUTO"
    assert select_distillable_memories(db_session, as_of=t_check) == []


def test_distill_revise_merge_retire_and_hard_cap(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证严格草案审核模式下 ADD/REVISE/MERGE/RETIRE 全生命周期与上限硬拦截。"""
    monkeypatch.setattr(settings, "playbook_max_active_rules", 2)
    m1 = _seed_analyzed_memory(db_session, lesson="教训A", avail_offset_hours=1)
    m2 = _seed_analyzed_memory(db_session, lesson="教训B", avail_offset_hours=2)
    t1 = datetime(2026, 4, 25, 1, 0, tzinfo=UTC)

    res1 = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m1.id, m2.id], auto_approve=False, as_of=t1),
        model=_mock_distill_model(
            [
                _DistillAction(operation=PlaybookOperation.ADD, rule_text="规则一", source_memory_ids=[str(m1.id)]),
                _DistillAction(operation=PlaybookOperation.ADD, rule_text="规则二", source_memory_ids=[str(m2.id)]),
            ]
        ),
    )
    r1_draft, r2_draft = res1.draft_rules
    approve_playbook_rule(db_session, r1_draft.id, as_of=t1)
    approve_playbook_rule(db_session, r2_draft.id, as_of=t1)

    # 第 3 条新增在上限为 2 时人工审批必须被硬拦截
    m3 = _seed_analyzed_memory(db_session, lesson="教训C", avail_offset_hours=3)
    res2 = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m3.id], auto_approve=False, as_of=t1),
        model=_mock_distill_model([_DistillAction(operation=PlaybookOperation.ADD, rule_text="规则三")]),
    )
    with pytest.raises(Exception, match="超过上限"):
        approve_playbook_rule(db_session, res2.draft_rules[0].id, as_of=t1)

    # 走 REVISE 修订规则一 (PB-001 -> v2) 不增加总数，合法通过并淘汰 v1
    t2 = datetime(2026, 4, 26, 1, 0, tzinfo=UTC)
    res_rev = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m3.id], auto_approve=False, as_of=t2),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.REVISE,
                    target_rule_ids=["PB-001"],
                    rule_text="规则一修订版",
                )
            ]
        ),
    )
    rev_active = approve_playbook_rule(db_session, res_rev.draft_rules[0].id, as_of=t2)
    assert rev_active.rule_id == "PB-001"
    assert rev_active.version == 2
    assert rev_active.status == PlaybookStatus.ACTIVE

    # MERGE 合并 PB-001 与 PB-002 为 PB-004，同时淘汰旧两条
    t3 = datetime(2026, 4, 27, 1, 0, tzinfo=UTC)
    res_merge = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m3.id], auto_approve=False, as_of=t3),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.MERGE,
                    target_rule_ids=["PB-001", "PB-002"],
                    rule_text="合并后的核心风控准则",
                )
            ]
        ),
    )
    merged_active = approve_playbook_rule(db_session, res_merge.draft_rules[0].id, as_of=t3)
    assert merged_active.replaces_rule_ids == ["PB-001", "PB-002"]
    active_now = list_playbook_rules(db_session, status=PlaybookStatus.ACTIVE)
    assert [r.rule_id for r in active_now] == [merged_active.rule_id]

    retired = retire_playbook_rule(db_session, merged_active.id, as_of=t3 + timedelta(hours=1))
    assert retired.status == PlaybookStatus.RETIRED


def test_pit_time_travel_and_prompt_char_budget(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证自动审批 PIT 历史时刻版本还原、弱规则自动淘汰与字符预算控制。"""
    monkeypatch.setattr(settings, "playbook_max_active_rules", 2)
    t1 = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 4, 28, 10, 0, tzinfo=UTC)
    m1 = _seed_analyzed_memory(db_session, lesson="L1", avail_offset_hours=1)
    m2 = _seed_analyzed_memory(db_session, lesson="L2", avail_offset_hours=2)

    res1 = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m1.id, m2.id], auto_approve=True, as_of=t1),
        model=_mock_distill_model(
            [
                _DistillAction(operation=PlaybookOperation.ADD, rule_text="旧准则甲"),
                _DistillAction(operation=PlaybookOperation.ADD, rule_text="旧准则乙"),
            ]
        ),
    )
    assert len(res1.activated_rules) == 2
    # 给 PB-001 正反馈、给 PB-002 负反馈
    record_playbook_feedback(db_session, res1.activated_rules[0].id, helpful=True)
    record_playbook_feedback(db_session, res1.activated_rules[1].id, helpful=False)

    # T2 自动新增 PB-003，上限为 2 时应自动淘汰净分更低的 PB-002
    m3 = _seed_analyzed_memory(db_session, lesson="L3", avail_offset_hours=3)
    res2 = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m3.id], auto_approve=True, as_of=t2),
        model=_mock_distill_model([_DistillAction(operation=PlaybookOperation.ADD, rule_text="新准则丙")]),
    )
    assert "PB-002" in res2.retired_rule_ids

    # PIT 时间旅行：回看 T1 仅见 PB-001 和 PB-002，不见 T2 的 PB-003
    rules_at_t1 = list_playbook_rules(db_session, status=PlaybookStatus.ACTIVE, as_of=t1)
    assert {r.rule_id for r in rules_at_t1} == {"PB-001", "PB-002"}

    rules_at_t2 = list_playbook_rules(db_session, status=PlaybookStatus.ACTIVE, as_of=t2)
    assert [r.rule_id for r in rules_at_t2] == ["PB-001", "PB-003"]

    # Prompt 字符预算：仅够容纳标题 + PB-001，不截断 PB-003 半截内容
    prompt_text, used_ids = render_active_playbook_prompt(db_session, as_of=t2, max_chars=90)
    assert prompt_text is not None
    assert used_ids == ["PB-001"]
    assert "旧准则甲" in prompt_text
    assert "新准则丙" not in prompt_text


def test_playbook_http_routes_and_settle_due_auto_distill(
    portfolio_client: TestClient,
    sqlite_session_factory,
    monkeypatch: pytest.MonkeyPatch,
):
    """验证 /api/v1/playbooks 全路由及 settle-due 达门槛自动蒸馏。"""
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

    with sqlite_session_factory() as s, s.begin():
        research = ResearchArchive(
            id=uuid.uuid4(),
            query="评估300308",
            stock_codes=["300308"],
            started_at=t_res - timedelta(minutes=2),
            completed_at=t_res,
            request_payload={"query": "评估300308"},
            response_payload={"answer": "BUY"},
            model_info={},
        )
        dec = DecisionArchive(
            id=uuid.uuid4(),
            research_id=research.id,
            ordinal=0,
            stock_code="300308",
            rating="BUY",
            dates={"trade_date": "2026-04-17"},
            report_payload=rep,
        )
        s.add_all([research, dec])
        s.flush()
        ensure_observations_for_decisions(s, [dec.id])

    stock_df = pd.DataFrame(
        [
            {"date": "2026-04-20", "open": 100, "high": 102, "low": 99, "close": 101, "volume": 5000},
            {"date": "2026-04-21", "open": 101, "high": 101, "low": 97, "close": 98, "volume": 5000},
            {"date": "2026-04-22", "open": 97, "high": 98, "low": 90, "close": 92, "volume": 8000},
        ]
    )
    idx_df = pd.DataFrame(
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
            window_start=date(2026, 4, 18), window_end=mem.due_date
        ),
    )

    from tests.memory.test_generation_and_retrieval import _valid_analysis

    reflect_llm = MagicMock()
    reflect_llm.with_structured_output.return_value.invoke.return_value = _valid_analysis("LOSS")
    monkeypatch.setattr("fin_arbiter.memory.generation.get_chat_model", lambda **_kw: reflect_llm)

    distill_llm = _mock_distill_model(
        [_DistillAction(operation=PlaybookOperation.ADD, rule_text="遇高波标的控制初始仓位上限")]
    )
    monkeypatch.setattr("fin_arbiter.memory.playbook.get_chat_model", lambda **_kw: distill_llm)
    monkeypatch.setattr(settings, "playbook_distill_min_memories", 1)

    settle_resp = portfolio_client.post(
        "/api/v1/memories/settle-due",
        json={
            "as_of": "2026-04-23T08:00:00Z",
            "auto_reflect": True,
        },
    )
    assert settle_resp.status_code == 200
    assert settle_resp.json()["data"]["distilled_playbook_rule_ids"] == ["PB-001"]

    actives = portfolio_client.get("/api/v1/playbooks?status=ACTIVE").json()["data"]
    assert len(actives) == 1
    assert actives[0]["approved_by"] == "AUTO"
    active_id = actives[0]["id"]

    # 人工修改 ACTIVE 准则：生成 v2 并淘汰 v1
    patch_resp = portfolio_client.patch(
        f"/api/v1/playbooks/{active_id}",
        json={"rule_text": "高波标的初始仓位不得超过总资金 15%"},
    )
    assert patch_resp.status_code == 200
    v2_data = patch_resp.json()["data"]
    assert v2_data["version"] == 2
    assert v2_data["status"] == "ACTIVE"
    assert v2_data["approved_by"] == "HUMAN"
    v2_id = v2_data["id"]

    # 人工撤回 v2：淘汰 v2 并恢复 v3（原准则文案）
    rb_resp = portfolio_client.post(f"/api/v1/playbooks/{v2_id}/rollback")
    assert rb_resp.status_code == 200
    rb_data = rb_resp.json()["data"]
    assert rb_data["rolled_back_rule"]["status"] == "RETIRED"
    assert len(rb_data["restored_rules"]) == 1
    v3_data = rb_data["restored_rules"][0]
    assert v3_data["version"] == 3
    assert v3_data["rule_text"] == "遇高波标的控制初始仓位上限"
    assert v3_data["approved_by"] == "HUMAN_ROLLBACK"
    v3_id = v3_data["id"]

    fb_resp = portfolio_client.post(f"/api/v1/playbooks/{v3_id}/feedback", json={"helpful": True})
    assert fb_resp.status_code == 200
    assert fb_resp.json()["data"]["helpful_count"] == 1

    ret_resp = portfolio_client.post(f"/api/v1/playbooks/{v3_id}/retire")
    assert ret_resp.status_code == 200
    assert ret_resp.json()["data"]["status"] == "RETIRED"

    del_resp = portfolio_client.delete(f"/api/v1/playbooks/{v3_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["data"]["id"] == v3_id
    remaining_ids = {r["id"] for r in portfolio_client.get("/api/v1/playbooks").json()["data"]}
    assert v3_id not in remaining_ids

    # 人工直接新建准则并验证空文本与上限校验
    create_resp = portfolio_client.post(
        "/api/v1/playbooks",
        json={
            "rule_text": "业绩预告窗口期禁止逆势重仓博弈",
            "applicable_scope": "全市场",
            "invalidation_conditions": ["正式年报发布后"],
            "rationale": "人工经验录入",
        },
    )
    assert create_resp.status_code == 200
    created_data = create_resp.json()["data"]
    assert created_data["status"] == "ACTIVE"
    assert created_data["approved_by"] == "HUMAN"
    assert created_data["version"] == 1
    assert created_data["rule_id"].startswith("PB-")

    bad_resp = portfolio_client.post("/api/v1/playbooks", json={"rule_text": "   "})
    assert bad_resp.status_code == 400


def test_human_update_rollback_and_delete_with_pit(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证人工修改 DRAFT/ACTIVE、MERGE 一键撤回恢复双旧规及物理删除释放记忆重蒸馏。"""
    t1 = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 4, 26, 10, 0, tzinfo=UTC)
    t3 = datetime(2026, 4, 27, 10, 0, tzinfo=UTC)
    t4 = datetime(2026, 4, 28, 10, 0, tzinfo=UTC)

    m1 = _seed_analyzed_memory(db_session, lesson="教训一", avail_offset_hours=1)
    m2 = _seed_analyzed_memory(db_session, lesson="教训二", avail_offset_hours=2)

    # 1. DRAFT 原地修改后审批生效
    res_draft = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m1.id], auto_approve=False, as_of=t1),
        model=_mock_distill_model([_DistillAction(operation=PlaybookOperation.ADD, rule_text="草案初稿")]),
    )
    draft_id = res_draft.draft_rules[0].id
    edited_draft = update_playbook_rule(
        db_session,
        draft_id,
        PlaybookUpdateRequest(rule_text="草案精修版", applicable_scope="科技成长", as_of=t1),
    )
    assert edited_draft.id == draft_id
    assert edited_draft.version == 1
    assert edited_draft.status == PlaybookStatus.DRAFT
    assert edited_draft.rule_text == "草案精修版"
    pb1 = approve_playbook_rule(db_session, draft_id, as_of=t1)

    # 2. ACTIVE 版本化修改并校验 PIT 时点还原
    pb1_v2 = update_playbook_rule(
        db_session,
        pb1.id,
        PlaybookUpdateRequest(rule_text="生效修订版", as_of=t2),
    )
    assert pb1_v2.version == 2
    assert pb1_v2.status == PlaybookStatus.ACTIVE
    assert [r.rule_text for r in list_playbook_rules(db_session, as_of=t1)] == ["草案精修版"]
    assert [r.rule_text for r in list_playbook_rules(db_session, as_of=t2)] == ["生效修订版"]

    # 3. 新增 PB-002 后自动 MERGE 为 PB-003，一键撤回恢复 PB-001 和 PB-002
    res2 = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m2.id], as_of=t2),
        model=_mock_distill_model([_DistillAction(operation=PlaybookOperation.ADD, rule_text="规则二原文")]),
    )
    pb2 = res2.activated_rules[0]
    m3 = _seed_analyzed_memory(db_session, lesson="教训三", avail_offset_hours=3)
    res_merge = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m3.id], as_of=t3),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.MERGE,
                    target_rule_ids=[pb1_v2.rule_id, pb2.rule_id],
                    rule_text="误合并的新准则",
                )
            ]
        ),
    )
    merged_pb3 = res_merge.activated_rules[0]
    rb = rollback_playbook_rule(db_session, merged_pb3.id, as_of=t4)
    assert rb.rolled_back_rule.status == PlaybookStatus.RETIRED
    restored_by_id = {r.rule_id: r for r in rb.restored_rules}
    assert set(restored_by_id) == {pb1_v2.rule_id, pb2.rule_id}
    assert restored_by_id[pb1_v2.rule_id].rule_text == "生效修订版"
    assert restored_by_id[pb2.rule_id].rule_text == "规则二原文"

    # 4. 物理删除引用 m3 的 PB-003 后，m3 重新进入未消费待蒸馏队列
    assert all(m.id != m3.id for m, _ in select_distillable_memories(db_session, as_of=t4))
    deleted = delete_playbook_rule(db_session, merged_pb3.id)
    assert deleted.id == merged_pb3.id
    assert any(m.id == m3.id for m, _ in select_distillable_memories(db_session, as_of=t4))

    # 5. 人工新建准则受后端配置上限拦截（当前有 PB-001 和 PB-002 两条 ACTIVE）
    monkeypatch.setattr(settings, "playbook_max_active_rules", 2)
    with pytest.raises(Exception, match="超过上限"):
        create_playbook_rule(
            db_session,
            PlaybookCreateRequest(rule_text="超限测试准则", as_of=t4),
        )
    monkeypatch.setattr(settings, "playbook_max_active_rules", 3)
    manual_rule = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(rule_text="手工补充准则", applicable_scope="高股息", as_of=t4),
    )
    assert manual_rule.status == PlaybookStatus.ACTIVE
    assert manual_rule.approved_by == "HUMAN"
    assert manual_rule.applicable_scope == "高股息"


def test_single_reflect_triggers_auto_distill_on_threshold(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证单条深度复盘积累达到后端门槛后自动触发 Playbook 蒸馏，未满不调用。"""
    from tests.memory.test_generation_and_retrieval import _valid_analysis

    monkeypatch.setattr(settings, "playbook_distill_min_memories", 2)
    monkeypatch.setattr(
        "fin_arbiter.memory.service.collect_subsequent_evidence",
        lambda mem, _dec, _comp, **_kw: SubsequentEvidencePack(
            window_start=mem.start_date, window_end=mem.due_date
        ),
    )

    def _seed_fact_memory(code: str, offset_h: int) -> AgentMemory:
        base_ts = datetime(2026, 4, 24, 9, 0, tzinfo=UTC) + timedelta(hours=offset_h)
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
            industry="科技",
            strategy="趋势突破",
            start_date=date(2026, 4, 20),
            due_date=date(2026, 4, 24),
            due_at=base_ts - timedelta(hours=1),
            settled_at=base_ts,
            available_at=base_ts,
            status=MemoryStatus.SETTLED.value,
            reflection_type=ReflectionType.FACT_ONLY.value,
            stock_code=code,
            rating="BUY",
            summary="事实结算摘要",
            advice_result={
                "status": "SETTLED",
                "outcome": "PROFIT",
                "stock_return_pct": "6.5",
                "excess_return_pct": "4.0",
                "narrative": "建议侧模拟盈利 6.5%",
            },
            actual_result={
                "status": "NOT_EXECUTED",
                "has_linked_trades": False,
                "narrative": "未关联真实成交",
            },
            evidence_snapshot={"observation_bars": [], "linked_trades": []},
            created_at=base_ts,
            updated_at=base_ts,
        )
        db_session.add(mem)
        db_session.flush()
        return mem

    m1 = _seed_fact_memory("600519", 1)
    m2 = _seed_fact_memory("300750", 2)

    reflect_llm = MagicMock()
    reflect_llm.with_structured_output.return_value.invoke.return_value = _valid_analysis("PROFIT")
    distill_llm = _mock_distill_model(
        [
            _DistillAction(
                operation=PlaybookOperation.ADD,
                rule_text="突破前高须伴随量能温和放大",
                source_memory_ids=[str(m1.id), str(m2.id)],
            )
        ]
    )

    t_now = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    generate_memory_reflection(
        db_session,
        m1.id,
        ReflectionGenerateRequest(),
        model=reflect_llm,
        distill_model=distill_llm,
        now=t_now,
    )
    distill_llm.with_structured_output.return_value.invoke.assert_not_called()
    assert list_playbook_rules(db_session, status=PlaybookStatus.ACTIVE) == []

    generate_memory_reflection(
        db_session,
        m2.id,
        ReflectionGenerateRequest(),
        model=reflect_llm,
        distill_model=distill_llm,
        now=t_now + timedelta(minutes=10),
    )
    distill_llm.with_structured_output.return_value.invoke.assert_called_once()
    actives = list_playbook_rules(db_session, status=PlaybookStatus.ACTIVE)
    assert len(actives) == 1
    assert actives[0].rule_text == "突破前高须伴随量能温和放大"


def test_playbook_lesson_type_filter_regime_and_validation(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证 PROCESS_OR_DATA_NOTE 剔除、体制硬过滤、字段上限校验、默认配置与零引导词。"""
    from pydantic import ValidationError

    from fin_arbiter.core.config import Settings

    for env_key in ("PLAYBOOK_MAX_ACTIVE_RULES", "PLAYBOOK_PROMPT_MAX_CHARS"):
        monkeypatch.delenv(env_key, raising=False)
    assert settings.playbook_max_active_rules == 8
    assert settings.playbook_prompt_max_chars == 1600
    assert Settings.playbook_max_active_rules == 8
    assert Settings.playbook_prompt_max_chars == 1600

    for word in ("避免", "防止", "建议", "警惕", "勿"):
        assert word not in PLAYBOOK_DISTILL_SYSTEM_PROMPT

    with pytest.raises(ValidationError):
        _DistillAction(operation=PlaybookOperation.ADD, rule_text="x" * 161)
    with pytest.raises(ValidationError):
        _DistillAction(operation=PlaybookOperation.ADD, rule_text="合规规则", applicable_scope="s" * 65)
    with pytest.raises(ValidationError):
        _DistillAction(
            operation=PlaybookOperation.ADD,
            rule_text="合规规则",
            invalidation_conditions=["c1", "c2", "c3"],
        )

    # 仅含 PROCESS_OR_DATA_NOTE 的记忆应被 select_distillable_memories 剔除
    m_note = _seed_analyzed_memory(db_session, lesson="结算口径仅作记录", avail_offset_hours=1)
    m_note.structured_analysis = {
        **(m_note.structured_analysis or {}),
        "reusable_lessons": [
            {
                "lesson": "结算口径说明",
                "lesson_type": "PROCESS_OR_DATA_NOTE",
                "confidence": "HIGH",
                "applicability_conditions": [],
                "invalidation_conditions": [],
                "evidence_ids": [],
            }
        ],
    }
    m_rule = _seed_analyzed_memory(db_session, lesson="回调至支撑位再分批承接", avail_offset_hours=2)
    dec = db_session.get(DecisionArchive, m_rule.decision_id)
    assert dec is not None
    dec.report_payload = {**(dec.report_payload or {}), "market_regime_label": "BULLISH"}
    db_session.flush()

    t_check = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    selected = select_distillable_memories(db_session, as_of=t_check)
    assert [m.id for m, _ in selected] == [m_rule.id]

    # 蒸馏 prompt 附带 market_regime_label，且准则持久化 applicable_regime
    captured_prompts: list[str] = []

    def _capture_gen(**kwargs):
        captured_prompts.append(kwargs["user_prompt"])
        return _DistillPlan(
            actions=[
                _DistillAction(
                    operation=PlaybookOperation.ADD,
                    rule_text="强势趋势中回踩均线分批布局",
                    applicable_scope="趋势股",
                    applicable_regime="BULLISH",
                    invalidation_conditions=["量价背离"],
                    source_memory_ids=[str(m_rule.id)],
                )
            ]
        )

    monkeypatch.setattr("fin_arbiter.memory.playbook.generate_structured_output", _capture_gen)
    distill_res = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m_rule.id], auto_approve=True, as_of=t_check),
        model=object(),
    )
    assert "体制: BULLISH" in captured_prompts[0]
    bull_rule = distill_res.activated_rules[0]
    assert bull_rule.applicable_regime == "BULLISH"

    all_rule = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="严格执行单笔止损预算",
            applicable_regime="ALL",
            as_of=t_check,
        ),
    )

    bull_list = list_playbook_rules(
        db_session, status=PlaybookStatus.ACTIVE, as_of=t_check, current_regime="BULLISH"
    )
    assert {r.rule_id for r in bull_list} == {bull_rule.rule_id, all_rule.rule_id}

    bear_list = list_playbook_rules(
        db_session, status=PlaybookStatus.ACTIVE, as_of=t_check, current_regime="BEARISH"
    )
    assert [r.rule_id for r in bear_list] == [all_rule.rule_id]

    bear_prompt, bear_ids = render_active_playbook_prompt(
        db_session, as_of=t_check, current_regime="BEARISH"
    )
    assert bear_prompt is not None
    assert bear_ids == [all_rule.rule_id]
    assert "体制: ALL" in bear_prompt
    assert bull_rule.rule_text not in bear_prompt

    # 更新与回滚保留/透传 applicable_regime
    updated = update_playbook_rule(
        db_session,
        bull_rule.id,
        PlaybookUpdateRequest(applicable_regime="NEUTRAL", as_of=t_check + timedelta(minutes=5)),
    )
    assert updated.applicable_regime == "NEUTRAL"
    rb = rollback_playbook_rule(
        db_session, updated.id, as_of=t_check + timedelta(minutes=10)
    )
    assert rb.restored_rules[0].applicable_regime == "BULLISH"


def test_distill_requires_multi_source_and_caps_adds_and_carries_revise_counts(
    db_session: Session,
):
    """验证自动批量蒸馏对 ADD 校验跨多样本、限制单次新增上限，且 REVISE 衰减继承历史正负反馈。"""
    from fin_arbiter.memory.models import AgentPlaybookRule

    m1 = _seed_analyzed_memory(db_session, lesson="教训一", avail_offset_hours=1)
    m2 = _seed_analyzed_memory(db_session, lesson="教训二", avail_offset_hours=2)
    m3 = _seed_analyzed_memory(db_session, lesson="教训三", avail_offset_hours=3)
    t1 = datetime(2026, 4, 25, 2, 0, tzinfo=UTC)

    res = distill_playbook(
        db_session,
        PlaybookDistillRequest(auto_approve=True, as_of=t1),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.ADD,
                    rule_text="单样本规则应被跳过",
                    source_memory_ids=[str(m1.id)],
                ),
                _DistillAction(
                    operation=PlaybookOperation.ADD,
                    rule_text="有效跨样本规则一",
                    source_memory_ids=[str(m1.id), str(m2.id)],
                ),
                _DistillAction(
                    operation=PlaybookOperation.ADD,
                    rule_text="有效跨样本规则二",
                    source_memory_ids=[str(m2.id), str(m3.id)],
                ),
                _DistillAction(
                    operation=PlaybookOperation.ADD,
                    rule_text="超单次上限规则三应被跳过",
                    source_memory_ids=[str(m1.id), str(m3.id)],
                ),
            ]
        ),
    )
    assert len(res.activated_rules) == 2
    assert any("跨多样本" in w for w in res.warnings)
    assert any("超过上限" in w for w in res.warnings)

    pb1 = res.activated_rules[0]
    row = db_session.get(AgentPlaybookRule, pb1.id)
    assert row is not None
    row.helpful_count = 6
    row.contradicted_count = 4
    db_session.flush()

    m4 = _seed_analyzed_memory(db_session, lesson="教训四", avail_offset_hours=4)
    res_rev = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m4.id], auto_approve=True, as_of=t1 + timedelta(hours=1)),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.REVISE,
                    target_rule_ids=[pb1.rule_id],
                    rule_text="修订后的规则一",
                    source_memory_ids=[str(m4.id)],
                )
            ]
        ),
    )
    assert len(res_rev.activated_rules) == 1
    revised = res_rev.activated_rules[0]
    assert revised.version == 2
    assert revised.helpful_count == 3
    assert revised.contradicted_count == 2


def test_playbook_citation_attribution_and_retired_history_prompt(db_session):
    """验证显式引用 PB-xxx 时仅归因被引规则，以及蒸馏提示词注入近期已淘汰准则历史。"""
    from fin_arbiter.memory.models import AgentPlaybookRule
    from fin_arbiter.memory.schema import AdviceOutcome
    from fin_arbiter.memory.service import apply_playbook_feedback_for_decision
    from fin_arbiter.records.models import DecisionArchive, ResearchArchive

    now = datetime(2026, 4, 25, 1, 0, tzinfo=UTC)
    r1 = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-001",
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
        rule_id="PB-002",
        version=1,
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
    r_ret = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-009",
        version=1,
        rule_text="曾被淘汰的历史规则",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="ADD",
        status=PlaybookStatus.RETIRED.value,
        approved_by="AUTO",
        helpful_count=1,
        contradicted_count=4,
        effective_at=now - timedelta(days=5),
        retired_at=now - timedelta(days=1),
        created_at=now - timedelta(days=5),
        updated_at=now - timedelta(days=1),
    )
    res_arc = ResearchArchive(
        id=uuid.uuid4(),
        query="test",
        stock_codes=["600519"],
        started_at=now,
        completed_at=now,
        request_payload={},
        response_payload={},
        model_info={},
    )
    dec = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res_arc.id,
        ordinal=0,
        stock_code="600519",
        rating="BUY",
        dates={"trade_date": "2026-04-20"},
        report_payload={
            "decision": {"rating": "BUY", "executive_summary": "本判断明确遵循 PB-001 规则执行。"},
            "memory_provenance": {"playbook_rule_ids": ["PB-001", "PB-002"]},
        },
    )
    db_session.add_all([r1, r2, r_ret, res_arc, dec])
    db_session.flush()

    snap: dict = {}
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec,
        outcome=AdviceOutcome.LOSS,
        prev_snapshot={},
        snapshot_payload=snap,
        now=now,
        defer_circuit_breaker=True,
    )
    db_session.flush()
    assert r1.contradicted_count == 1
    assert r2.contradicted_count == 0
    assert snap["playbook_feedback_applied"] is True

    # 验证 distill_playbook 将近期 RETIRED 规则注入提示词
    captured_prompts: list[str] = []

    class _CaptureModel:
        def with_structured_output(self, *_a, **_k):
            class _Inv:
                def invoke(self, messages, **_kw):
                    captured_prompts.append(str(messages[-1].content))
                    return _DistillPlan(actions=[])

            return _Inv()

    m1 = _seed_analyzed_memory(db_session, lesson="教训一", avail_offset_hours=1)
    m2 = _seed_analyzed_memory(db_session, lesson="教训二", avail_offset_hours=2)
    distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m1.id, m2.id], auto_approve=True, as_of=now + timedelta(hours=3)),
        model=_CaptureModel(),
    )
    assert captured_prompts
    assert "PB-009" in captured_prompts[0]
    assert "曾被淘汰的历史规则" in captured_prompts[0]


def test_distill_preserves_general_all_regime_and_inherits_revise_metadata(db_session):
    """验证单一体制来源的通用 ALL 规则不被强制降级，且 REVISE 自动继承旧版失效条件与作用域。"""
    from fin_arbiter.records.models import DecisionArchive

    now = datetime(2026, 4, 25, 1, 0, tzinfo=UTC)
    m_bull1 = _seed_analyzed_memory(db_session, lesson="牛市教训1", avail_offset_hours=1)
    m_bull2 = _seed_analyzed_memory(db_session, lesson="牛市教训2", avail_offset_hours=2)
    m_bull3 = _seed_analyzed_memory(db_session, lesson="牛市教训3", avail_offset_hours=3)
    for m_obj in (m_bull1, m_bull2, m_bull3):
        dec = db_session.get(DecisionArchive, m_obj.decision_id)
        assert dec is not None
        payload = dict(dec.report_payload or {})
        payload["market_regime_label"] = "BULLISH"
        dec.report_payload = payload
    db_session.flush()

    res = distill_playbook(
        db_session,
        PlaybookDistillRequest(auto_approve=True, as_of=now + timedelta(hours=4)),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.ADD,
                    rule_text="通用止损缓冲风控规则",
                    applicable_scope="高波动(ATR≥5%)标的止损缓冲",
                    applicable_regime="ALL",
                    invalidation_conditions=["波动率回落至 ATR<3%"],
                    source_memory_ids=[str(m_bull1.id), str(m_bull2.id)],
                ),
                _DistillAction(
                    operation=PlaybookOperation.ADD,
                    rule_text="牛市趋势持股防洗盘规则",
                    applicable_scope="多头趋势持股",
                    applicable_regime="BULLISH",
                    invalidation_conditions=["连续 2 日收盘跌破 MA20"],
                    source_memory_ids=[str(m_bull1.id), str(m_bull2.id)],
                ),
            ]
        ),
    )
    by_text = {r.rule_text: r for r in res.activated_rules}
    general_rule = by_text["通用止损缓冲风控规则"]
    assert general_rule.applicable_regime == "ALL"
    assert by_text["牛市趋势持股防洗盘规则"].applicable_regime == "BULLISH"

    # REVISE 时模型若漏填 invalidation_conditions 且将 applicable_scope 退化为 ALL，代码层自动继承旧值
    res_rev = distill_playbook(
        db_session,
        PlaybookDistillRequest(
            memory_ids=[m_bull3.id],
            auto_approve=True,
            as_of=now + timedelta(hours=5),
        ),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.REVISE,
                    target_rule_ids=[general_rule.rule_id],
                    rule_text="重写后的高波动标的 2×ATR 止损缓冲规则",
                    applicable_scope="ALL",
                    applicable_regime="ALL",
                    invalidation_conditions=[],
                    source_memory_ids=[str(m_bull3.id)],
                )
            ]
        ),
    )
    assert len(res_rev.activated_rules) == 1
    revised = res_rev.activated_rules[0]
    assert revised.applicable_scope == "高波动(ATR≥5%)标的止损缓冲"
    assert revised.invalidation_conditions == ["波动率回落至 ATR<3%"]
    assert revised.applicable_regime == "ALL"


def test_human_rule_auto_revise_resets_counts_and_batch_deferred_circuit_breaker(db_session: Session):
    """验证 HUMAN 规则经自动 REVISE 转 AUTO 时反馈计数归零，以及批量延迟熔断在批末统一判定。"""
    from fin_arbiter.memory.models import AgentPlaybookRule
    from fin_arbiter.memory.schema import AdviceOutcome
    from fin_arbiter.memory.service import (
        apply_playbook_feedback_for_decision,
        evaluate_playbook_circuit_breakers,
    )
    from fin_arbiter.records.models import DecisionArchive, ResearchArchive

    now = datetime(2026, 4, 25, 10, 0, tzinfo=UTC)
    human_rule = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-201",
        version=1,
        rule_text="人工原始规则",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="ADD",
        helpful_count=2,
        contradicted_count=6,
        status=PlaybookStatus.ACTIVE.value,
        approved_by="HUMAN",
        effective_at=now - timedelta(days=3),
        created_at=now - timedelta(days=3),
        updated_at=now - timedelta(days=3),
    )
    db_session.add(human_rule)
    db_session.flush()

    m1 = _seed_analyzed_memory(db_session, lesson="教训一", avail_offset_hours=1)
    res_rev = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m1.id], auto_approve=True, as_of=now),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.REVISE,
                    target_rule_ids=["PB-201"],
                    rule_text="自动修订后的规则",
                    source_memory_ids=[str(m1.id)],
                )
            ]
        ),
    )
    assert len(res_rev.activated_rules) == 1
    rev_rule = res_rev.activated_rules[0]
    assert rev_rule.approved_by == "AUTO"
    assert rev_rule.helpful_count == 0
    assert rev_rule.contradicted_count == 0
    assert evaluate_playbook_circuit_breakers(db_session, now=now) == []

    # 批量延迟熔断：rule_keep 批内先负后正维持 ACTIVE；rule_trip 批内暂不熔断，批末统一 RETIRED
    rule_keep = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-301",
        version=1,
        rule_text="先负后正规则",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="ADD",
        helpful_count=1,
        contradicted_count=2,
        status=PlaybookStatus.ACTIVE.value,
        approved_by="AUTO",
        effective_at=now,
        created_at=now,
        updated_at=now,
    )
    rule_trip = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-302",
        version=1,
        rule_text="净负熔断规则",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="ADD",
        helpful_count=1,
        contradicted_count=2,
        status=PlaybookStatus.ACTIVE.value,
        approved_by="AUTO",
        effective_at=now,
        created_at=now,
        updated_at=now,
    )
    res_arc = ResearchArchive(
        id=uuid.uuid4(),
        query="批量延迟熔断测试",
        stock_codes=["600519"],
        started_at=now,
        completed_at=now,
        request_payload={},
        response_payload={},
        model_info={},
    )
    db_session.add_all([rule_keep, rule_trip, res_arc])
    db_session.flush()

    def _make_dec(ordinal: int, rids: list[str], cited_rids: list[str] | None = None) -> DecisionArchive:
        cite_list = rids if cited_rids is None else cited_rids
        dec = DecisionArchive(
            id=uuid.uuid4(),
            research_id=res_arc.id,
            ordinal=ordinal,
            stock_code="600519",
            rating="BUY",
            dates={"trade_date": "2026-04-20"},
            report_payload={
                "decision": {
                    "executive_summary": f"本次裁决遵循 {'、'.join(cite_list)} 执行。" if cite_list else "本次裁决未引用任何准则。"
                },
                "memory_provenance": {"playbook_rule_ids": rids},
            },
        )
        db_session.add(dec)
        db_session.flush()
        return dec

    # 批内第一条 LOSS：两条规则均暂不触发熔断
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=_make_dec(0, ["PB-301", "PB-302"]),
        outcome=AdviceOutcome.LOSS,
        prev_snapshot=None,
        snapshot_payload={},
        now=now,
        defer_circuit_breaker=True,
    )
    assert rule_keep.status == PlaybookStatus.ACTIVE.value
    assert rule_trip.status == PlaybookStatus.ACTIVE.value

    # 批内随后三条 PROFIT 仅命中 PB-301（计为 4/3，保持净正）
    for idx in (1, 2, 3):
        apply_playbook_feedback_for_decision(
            session=db_session,
            decision=_make_dec(idx, ["PB-301"]),
            outcome=AdviceOutcome.PROFIT,
            prev_snapshot=None,
            snapshot_payload={},
            now=now,
            defer_circuit_breaker=True,
        )

    retired = evaluate_playbook_circuit_breakers(db_session, now=now)
    assert retired == ["PB-302"]
    assert rule_keep.status == PlaybookStatus.ACTIVE.value
    assert rule_keep.helpful_count == 4
    assert rule_keep.contradicted_count == 3
    assert rule_trip.status == PlaybookStatus.RETIRED.value
    assert rule_trip.retired_at == now


def test_playbook_feedback_precision_retired_version_no_broadcast_and_50pct_breaker(
    db_session: Session,
):
    """验证按 (rule_id, version) 跨状态精准回写、未点名不连坐广播以及 50% 冲突率熔断出口。"""
    from fin_arbiter.memory.models import AgentPlaybookRule
    from fin_arbiter.memory.schema import AdviceOutcome
    from fin_arbiter.memory.service import apply_playbook_feedback_for_decision
    from fin_arbiter.records.models import DecisionArchive, ResearchArchive

    now = datetime(2026, 4, 26, 10, 0, tzinfo=UTC)
    old_v1 = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-401",
        version=1,
        rule_text="已退休旧版规则",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="ADD",
        helpful_count=1,
        contradicted_count=0,
        status=PlaybookStatus.RETIRED.value,
        approved_by="AUTO",
        effective_at=now - timedelta(days=30),
        retired_at=now - timedelta(days=5),
        created_at=now - timedelta(days=30),
        updated_at=now - timedelta(days=5),
    )
    new_v2 = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-401",
        version=2,
        rule_text="当前活跃新版规则",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="REVISE",
        helpful_count=0,
        contradicted_count=0,
        status=PlaybookStatus.ACTIVE.value,
        approved_by="AUTO",
        effective_at=now - timedelta(days=5),
        created_at=now - timedelta(days=5),
        updated_at=now - timedelta(days=5),
    )
    tie_rule = AgentPlaybookRule(
        id=uuid.uuid4(),
        rule_id="PB-402",
        version=1,
        rule_text="50% 冲突率规则",
        applicable_scope="ALL",
        applicable_regime="ALL",
        operation="ADD",
        helpful_count=3,
        contradicted_count=2,
        status=PlaybookStatus.ACTIVE.value,
        approved_by="AUTO",
        effective_at=now - timedelta(days=10),
        created_at=now - timedelta(days=10),
        updated_at=now - timedelta(days=10),
    )
    res_arc = ResearchArchive(
        id=uuid.uuid4(),
        query="精准回写与熔断测试",
        stock_codes=["300308"],
        started_at=now,
        completed_at=now,
        request_payload={},
        response_payload={},
        model_info={},
    )
    db_session.add_all([old_v1, new_v2, tie_rule, res_arc])
    db_session.flush()

    # 1. 未点名引用任何 PB-xxx 时不向在线规则广播连坐
    dec_uncited = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res_arc.id,
        ordinal=0,
        stock_code="300308",
        rating="BUY",
        dates={"trade_date": "2026-04-01"},
        report_payload={
            "decision": {"executive_summary": "纯基本面看多，未提及具体准则编号。"},
            "memory_provenance": {
                "playbook_rule_ids": ["PB-401", "PB-402"],
                "playbook_rule_versions": {"PB-401": 2, "PB-402": 1},
            },
        },
    )
    db_session.add(dec_uncited)
    db_session.flush()
    snap_uncited: dict[str, object] = {}
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec_uncited,
        outcome=AdviceOutcome.LOSS,
        prev_snapshot=None,
        snapshot_payload=snap_uncited,
        now=now,
    )
    assert snap_uncited["playbook_feedback_applied"] is True
    assert new_v2.contradicted_count == 0
    assert tie_rule.contradicted_count == 2

    # 2. 滞后结算精准回写到已退休的 PB-401 v1，不影响活跃的 v2
    dec_old_v1 = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res_arc.id,
        ordinal=1,
        stock_code="300308",
        rating="BUY",
        dates={"trade_date": "2026-03-25"},
        report_payload={
            "decision": {"executive_summary": "依据 PB-401 执行止损缓冲评估。"},
            "memory_provenance": {
                "playbook_rule_ids": ["PB-401"],
                "playbook_rule_versions": {"PB-401": 1},
            },
        },
    )
    db_session.add(dec_old_v1)
    db_session.flush()
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec_old_v1,
        outcome=AdviceOutcome.PROFIT,
        prev_snapshot=None,
        snapshot_payload={},
        now=now,
    )
    assert old_v1.helpful_count == 2
    assert new_v2.helpful_count == 0

    # 3. 累计 6 次且 3/3（冲突率 50%）触发熔断淘汰
    dec_tie = DecisionArchive(
        id=uuid.uuid4(),
        research_id=res_arc.id,
        ordinal=2,
        stock_code="300308",
        rating="BUY",
        dates={"trade_date": "2026-04-15"},
        report_payload={
            "decision": {"executive_summary": "遵循 PB-402 介入。"},
            "memory_provenance": {
                "playbook_rule_ids": ["PB-402"],
                "playbook_rule_versions": {"PB-402": 1},
            },
        },
    )
    db_session.add(dec_tie)
    db_session.flush()
    apply_playbook_feedback_for_decision(
        session=db_session,
        decision=dec_tie,
        outcome=AdviceOutcome.LOSS,
        prev_snapshot=None,
        snapshot_payload={},
        now=now,
    )
    assert tie_rule.helpful_count == 3
    assert tie_rule.contradicted_count == 3
    assert tie_rule.status == PlaybookStatus.RETIRED.value
    assert tie_rule.retired_at == now


def test_playbook_per_regime_bucket_cap_and_prompt_interleaving(
    db_session: Session, monkeypatch: pytest.MonkeyPatch
):
    """验证按行情体制分桶限额、同桶驱逐不误杀休眠体制，以及渲染时通用与体制规则交替保底。"""
    monkeypatch.setattr(settings, "playbook_max_active_rules", 2)
    t1 = datetime(2026, 5, 1, 10, 0, tzinfo=UTC)
    t2 = datetime(2026, 5, 2, 10, 0, tzinfo=UTC)

    # 1. 休眠的 BEARISH 规则零反馈，同时 BULLISH 塞满 2 条高分规则
    bear_rule = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="熊市破位减仓纪律",
            applicable_scope="熊市持仓",
            applicable_regime="BEARISH",
            as_of=t1,
        ),
    )
    all_rule_1 = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="全行情通用止损防线一",
            applicable_scope="通用风控",
            applicable_regime="ALL",
            as_of=t1,
        ),
    )
    all_rule_2 = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="全行情通用赔率核验二",
            applicable_scope="通用风控",
            applicable_regime="ALL",
            as_of=t1,
        ),
    )
    bull_1 = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="牛市趋势回踩规则甲",
            applicable_scope="牛市趋势",
            applicable_regime="BULLISH",
            as_of=t1,
        ),
    )
    bull_2 = create_playbook_rule(
        db_session,
        PlaybookCreateRequest(
            rule_text="牛市缩量突破规则乙",
            applicable_scope="牛市趋势",
            applicable_regime="BULLISH",
            as_of=t1,
        ),
    )
    for _ in range(3):
        record_playbook_feedback(db_session, all_rule_1.id, helpful=True)
        record_playbook_feedback(db_session, all_rule_2.id, helpful=True)
    record_playbook_feedback(db_session, bull_1.id, helpful=True)
    record_playbook_feedback(db_session, bull_1.id, helpful=True)
    record_playbook_feedback(db_session, bull_2.id, helpful=True)

    # 2. BULLISH 桶满后新增第 3 条 BULLISH 规则：仅淘汰同桶最弱 bull_2，绝不误杀 0 分的 bear_rule
    m1 = _seed_analyzed_memory(db_session, lesson="牛市新经验", avail_offset_hours=1)
    res_add = distill_playbook(
        db_session,
        PlaybookDistillRequest(memory_ids=[m1.id], auto_approve=True, as_of=t2),
        model=_mock_distill_model(
            [
                _DistillAction(
                    operation=PlaybookOperation.ADD,
                    rule_text="牛市加速段防追高规则丙",
                    applicable_scope="牛市加速",
                    applicable_regime="BULLISH",
                    invalidation_conditions=["回踩MA20缩量企稳"],
                )
            ]
        ),
    )
    assert bull_2.rule_id in res_add.retired_rule_ids
    assert bear_rule.rule_id not in res_add.retired_rule_ids
    active_ids = {r.rule_id for r in list_playbook_rules(db_session, status=PlaybookStatus.ACTIVE)}
    assert bear_rule.rule_id in active_ids
    assert bull_1.rule_id in active_ids
    assert bull_2.rule_id not in active_ids

    # 3. 人工把 BEARISH 规则改到已满的 BULLISH 桶时须拦截
    with pytest.raises(Exception, match="超过上限"):
        update_playbook_rule(
            db_session,
            bear_rule.id,
            PlaybookUpdateRequest(applicable_regime="BULLISH", as_of=t2),
        )

    # 4. 字符预算紧张时，ALL 与当前体制 BULLISH 交替渲染，不让高分 ALL 饿死 BULLISH
    prompt_text, used_ids = render_active_playbook_prompt(
        db_session,
        as_of=t2,
        current_regime="BULLISH",
        max_chars=155,
    )
    assert prompt_text is not None
    assert len(used_ids) == 2
    assert all_rule_1.rule_id in used_ids
    assert bull_1.rule_id in used_ids
