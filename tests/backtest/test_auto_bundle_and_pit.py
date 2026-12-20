"""自动回测数据包组装、回测账本持久化与 as_of_date 透传单元测试。"""

from __future__ import annotations

import uuid
from datetime import UTC, date, datetime
from decimal import Decimal
from unittest.mock import MagicMock

import pandas as pd
import pytest

from fin_arbiter.backtest.data import build_auto_data_bundle
from fin_arbiter.backtest.schema import (
    BacktestMode,
    CreateBacktestRunRequest,
)
from fin_arbiter.backtest.service import create_backtest_run, list_backtest_runs
from fin_arbiter.records.accounts import get_account, get_entries
from fin_arbiter.records.models import DecisionArchive, ResearchArchive
from fin_arbiter.records.schema import AccountMode
from fin_arbiter.research.analysts.team import AnalystTeam
from fin_arbiter.research.fact_store import SessionFactStore, fact_reuse_scope


def _mock_kline_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"date": "2026-12-01", "open": 100.0, "high": 103.0, "low": 99.0, "close": 102.0, "volume": 100000.0},
            {"date": "2026-12-02", "open": 101.0, "high": 105.0, "low": 100.0, "close": 104.0, "volume": 120000.0},
            {"date": "2026-12-03", "open": 104.0, "high": 108.0, "low": 103.0, "close": 107.0, "volume": 150000.0},
        ]
    )


def test_build_auto_data_bundle_and_save_backtest_account(
    db_session,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "fin_arbiter.backtest.data.fetch_daily_kline",
        lambda code, days=180, adjust="", as_of_date=None: _mock_kline_df(),
    )
    monkeypatch.setattr(
        "fin_arbiter.backtest.data.fetch_index_daily_kline",
        lambda symbol="sh000300", days=180: _mock_kline_df(),
    )

    research = ResearchArchive(
        id=uuid.uuid4(),
        query="分析 600519",
        stock_codes=["600519"],
        started_at=datetime(2026, 12, 1, 9, 55, tzinfo=UTC),
        completed_at=datetime(2026, 12, 1, 10, 0, tzinfo=UTC),  # 18:00 CST -> 次日开盘执行
        request_payload={},
        response_payload={},
        model_info={},
    )
    decision = DecisionArchive(
        id=uuid.uuid4(),
        research_id=research.id,
        ordinal=0,
        account_id=None,
        stock_code="600519",
        rating="BUY",
        dates={"trade_date": "2026-12-01"},
        report_payload={
            "decision": {
                "rating": "BUY",
                "recommended_position_pct": 20,
                "entry_price_low": 98.0,
                "entry_price_high": 103.0,
                "stop_loss_price": 90.0,
                "target_profit_price": 120.0,
            },
            "execution_check": {"status": "PASSED"},
        },
    )
    db_session.add_all([research, decision])
    db_session.commit()

    req = CreateBacktestRunRequest(
        mode=BacktestMode.DECISION_SIMULATION,
        decision_ids=[decision.id],
        initial_cash=Decimal(100000),
        start_date=date(2026, 12, 1),
        end_date=date(2026, 12, 3),
        save_as_account_name="模拟回测账本A",
    )
    run = create_backtest_run(db_session, req)
    db_session.commit()

    assert run.source_account_id is not None
    acc = get_account(db_session, run.source_account_id)
    assert acc.mode == AccountMode.BACKTEST
    assert acc.name == "模拟回测账本A"

    entries = get_entries(db_session, acc.id)
    assert entries[0].kind == "DEPOSIT"
    assert any(e.kind == "BUY" and e.decision_id == decision.id for e in entries)

    filtered = list_backtest_runs(db_session, account_id=acc.id)
    assert [r.id for r in filtered] == [run.id]


def test_auto_data_bundle_rejects_empty_ledger() -> None:
    with pytest.raises(ValueError, match="无成交流水"):
        build_auto_data_bundle(BacktestMode.LEDGER_REPLAY, {"entries": []})


def test_analyst_team_propagates_as_of_date_and_bypasses_live_cache() -> None:
    seen: dict[str, str | None] = {}

    def _make_agent(name: str):
        agent = MagicMock()

        def _audit(stock_code: str, **kwargs):
            seen[name] = kwargs.get("as_of_date")
            return MagicMock(summary="fact"), MagicMock(summary="report")

        agent.audit.side_effect = _audit
        return agent

    team = AnalystTeam(
        technical_agent=_make_agent("technical"),
        fundamental_agent=_make_agent("fundamental"),
        sentiment_agent=_make_agent("sentiment"),
        news_agent=_make_agent("news"),
    )
    store = SessionFactStore()
    with fact_reuse_scope(store), pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "fin_arbiter.research.analysts.team.AnalystReportsBundle",
            lambda **kw: MagicMock(**kw),
        )
        team.run_parallel("300308", as_of_date="2026-07-01")

    assert seen == {
        "technical": "2026-07-01",
        "fundamental": "2026-07-01",
        "sentiment": "2026-07-01",
        "news": "2026-07-01",
    }
    assert store.get_analyst_slice("300308", "technical") is None


def test_backtests_api_account_filter_and_save_validation(portfolio_client) -> None:
    resp = portfolio_client.post(
        "/api/v1/backtests/runs",
        json={
            "mode": "LEDGER_REPLAY",
            "account_id": str(uuid.uuid4()),
            "save_as_account_name": "非法",
        },
    )
    assert resp.status_code == 422

    list_resp = portfolio_client.get(f"/api/v1/backtests/runs?account_id={uuid.uuid4()}")
    assert list_resp.status_code == 200
    assert list_resp.json()["data"] == []
