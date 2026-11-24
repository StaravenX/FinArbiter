"""回测服务与 /api/v1/backtests HTTP 生命周期测试（基于内存 SQLite）。"""

from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from fin_arbiter.backtest.models import BacktestRun
from fin_arbiter.backtest.schema import BacktestMode, CreateBacktestRunRequest
from fin_arbiter.backtest.service import (
    BacktestRunNotFoundError,
    create_backtest_run,
    get_backtest_run,
    list_backtest_runs,
)
from fin_arbiter.records.models import (
    DecisionArchive,
    LedgerEntry,
    PortfolioAccount,
    ResearchArchive,
)
from tests.backtest.conftest import bundle_dict, stamp


def _seed_account(session: Session) -> PortfolioAccount:
    account = PortfolioAccount(
        id=uuid.uuid4(),
        name="真实模式测试账本",
        mode="REAL",
        version=2,
        created_at=stamp(17),
    )
    rows = [
        LedgerEntry(
            id=uuid.uuid4(),
            account_id=account.id,
            sequence=1,
            kind="DEPOSIT",
            amount=Decimal(10000),
            fees=Decimal(0),
            occurred_at=stamp(18, 10),
        ),
        LedgerEntry(
            id=uuid.uuid4(),
            account_id=account.id,
            sequence=2,
            kind="BUY",
            stock_code="600519",
            quantity=100,
            price=Decimal(10),
            fees=Decimal(5),
            occurred_at=stamp(20, 10),
        ),
    ]
    session.add_all([account, *rows])
    session.flush()
    return account


def _seed_decision(session: Session, *, trade_date: str = "2026-04-17") -> DecisionArchive:
    research = ResearchArchive(
        id=uuid.uuid4(),
        query="茅台投研评估",
        stock_codes=["600519"],
        started_at=stamp(19, 10),
        completed_at=stamp(19, 11),
        request_payload={"query": "茅台投研评估"},
        response_payload={"answer": "建议买入"},
        model_info={"quick_model": "mock-quick", "deep_model": "mock-deep"},
    )
    decision = DecisionArchive(
        id=uuid.uuid4(),
        research_id=research.id,
        ordinal=0,
        stock_code="600519",
        rating="BUY",
        dates={"trade_date": trade_date},
        report_payload={
            "decision": {
                "rating": "BUY",
                "recommended_position_pct": 30,
                "entry_price_low": 9,
                "entry_price_high": 11,
            },
            "execution_check": {"status": "PASSED"},
        },
    )
    session.add_all([research, decision])
    session.flush()
    return decision


def _request_payload(mode: str = "DECISION_SIMULATION", **kw) -> dict:
    payload = {
        "mode": mode,
        "start_date": date(2026, 4, 20),
        "end_date": date(2026, 4, 24),
        "data_bundle": bundle_dict(),
    }
    payload.update(kw)
    return CreateBacktestRunRequest.model_validate(payload).model_dump(mode="json")


def test_backtest_service_preserves_source_ledger_and_deletes_set_null(db_session: Session):
    """验证回测执行冻结快照，不篡改源账本，且删除源账户后保留回测记录。"""
    account = _seed_account(db_session)
    _seed_decision(db_session)

    run = create_backtest_run(
        db_session,
        CreateBacktestRunRequest.model_validate(
            _request_payload("LEDGER_REPLAY", account_id=account.id)
        ),
    )
    assert run.source_account_id == account.id
    assert len(run.frozen_input["sources"]["entries"]) == 2
    assert len(list_backtest_runs(db_session, mode=BacktestMode.LEDGER_REPLAY)) == 1
    assert get_backtest_run(db_session, run.id).id == run.id

    # 源账本保持原状，且删除源账户时外键 ON DELETE SET NULL
    assert db_session.execute(select(func.count(LedgerEntry.id))).scalar_one() == 2
    db_session.delete(account)
    db_session.flush()
    db_session.expire_all()

    refreshed = db_session.execute(select(BacktestRun).where(BacktestRun.id == run.id)).scalar_one()
    assert refreshed.source_account_id is None


@pytest.mark.parametrize("mode", ["LEDGER_REPLAY", "DECISION_SIMULATION"])
def test_backtest_http_lifecycle(
    portfolio_client: TestClient,
    sqlite_session_factory,
    mode: str,
):
    """验证 POST/GET /api/v1/backtests/runs 端到端生命周期（双模式）。"""
    with sqlite_session_factory() as s, s.begin():
        acc = _seed_account(s)
        dec = _seed_decision(s)
        acc_id, dec_id = acc.id, dec.id

    payload = _request_payload(
        mode,
        **({"account_id": acc_id} if mode == "LEDGER_REPLAY" else {"decision_ids": [dec_id]}),
    )
    created = portfolio_client.post("/api/v1/backtests/runs", json=payload)
    assert created.status_code == 200, created.text
    data = created.json()["data"]
    run_id = data["id"]
    assert data["mode"] == mode
    assert data["result"]["performance"]["is_complete"] is True

    listing = portfolio_client.get(f"/api/v1/backtests/runs?mode={mode}")
    assert listing.status_code == 200
    assert listing.json()["data"][0]["id"] == run_id

    detail = portfolio_client.get(f"/api/v1/backtests/runs/{run_id}")
    assert detail.status_code == 200
    assert detail.json()["data"] == data


def test_backtest_http_errors_and_pit_rejection(
    portfolio_client: TestClient,
    sqlite_session_factory,
):
    """验证缺失 ID 返回 404、非法输入返回 422、未来日期穿越档案返回 400。"""
    missing_payload = _request_payload(decision_ids=[uuid.uuid4()])
    assert portfolio_client.post("/api/v1/backtests/runs", json=missing_payload).status_code == 404
    assert portfolio_client.get(f"/api/v1/backtests/runs/{uuid.uuid4()}").status_code == 404

    with sqlite_session_factory() as s, s.begin():
        future_dec = _seed_decision(s, trade_date="2026-04-25")
        future_id = future_dec.id

    future_payload = _request_payload(decision_ids=[future_id])
    resp = portfolio_client.post("/api/v1/backtests/runs", json=future_payload)
    assert resp.status_code == 400
    assert "晚于研究完成日期" in resp.json()["detail"]

    bad_payload = _request_payload(decision_ids=[future_id])
    bad_payload["initial_cash"] = "NaN"
    assert portfolio_client.post("/api/v1/backtests/runs", json=bad_payload).status_code == 422

    with sqlite_session_factory() as s, pytest.raises(BacktestRunNotFoundError):
        get_backtest_run(s, uuid.uuid4())
