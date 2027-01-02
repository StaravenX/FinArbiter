"""账户自定义交易费率（股票 / 场内 ETF）与智能导入估算单元测试。"""

from __future__ import annotations

from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from fin_arbiter.api.app import app
from fin_arbiter.api.routes.portfolio import get_portfolio_db
from fin_arbiter.core.database import Base, ensure_schema
from fin_arbiter.records.accounts import create_account, update_account
from fin_arbiter.records.fees import AccountFeeConfig, estimate_trade_fees
from fin_arbiter.records.schema import AccountMode, CreateAccountRequest, UpdateAccountRequest


@pytest.fixture()
def db_session() -> Session:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session:
        yield session
    engine.dispose()


def test_default_fee_estimation_stock_vs_etf() -> None:
    cfg = AccountFeeConfig()
    assert cfg.etf_min_commission == Decimal("5.00")

    # 股票买入 10,000 元：佣金 max(5, 2.5)=5 + 过户 0.10 = 5.10
    assert estimate_trade_fees("BUY", "600519", Decimal("100.00"), 100, cfg) == Decimal("5.10")
    # 股票卖出 10,000 元：5 + 0.10 + 印花税 5.00 = 10.10
    assert estimate_trade_fees("SELL", "600519", Decimal("100.00"), 100, cfg) == Decimal("10.10")

    # 场内 ETF 买入/卖出 10,000 元：默认不免 5，无过户费、免印花税 -> 5.00
    assert estimate_trade_fees("BUY", "510300", Decimal("4.000"), 2500, cfg) == Decimal("5.00")
    assert estimate_trade_fees("SELL", "510300", Decimal("4.000"), 2500, cfg) == Decimal("5.00")


def test_custom_fee_config_etf_zero_min_and_custom_rates() -> None:
    cfg = AccountFeeConfig(
        stock_commission_rate=Decimal("0.0001"),
        stock_min_commission=Decimal("0.10"),
        etf_commission_rate=Decimal("0.00005"),
        etf_min_commission=Decimal("0.00"),
        etf_transfer_fee_rate=Decimal("0.00"),
    )
    # 场内 ETF 免 5 + 万 0.5：10,000 元成交 -> 0.50 元
    assert estimate_trade_fees("BUY", "159915", Decimal("2.000"), 5000, cfg) == Decimal("0.50")
    assert estimate_trade_fees("SELL", "159915", Decimal("2.000"), 5000, cfg) == Decimal("0.50")
    # 股票低佣万 1 + 最低 0.10：10,000 元买入 -> 1.00 + 0.10 = 1.10
    assert estimate_trade_fees("BUY", "000001", Decimal("10.00"), 1000, cfg) == Decimal("1.10")


def test_account_create_and_patch_fee_config_api(db_session: Session) -> None:
    def _override_db():
        yield db_session

    app.dependency_overrides[get_portfolio_db] = _override_db
    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/portfolio/accounts",
            json={
                "name": "免5低佣实盘",
                "mode": "REAL",
                "fee_config": {
                    "stock_commission_rate": "0.0001",
                    "stock_min_commission": "5.00",
                    "stock_transfer_fee_rate": "0.00001",
                    "stock_stamp_tax_rate": "0.0005",
                    "etf_commission_rate": "0.00006",
                    "etf_min_commission": "0.00",
                    "etf_transfer_fee_rate": "0.00",
                },
            },
        )
        assert resp.status_code == 200
        body = resp.json()["data"]
        acc_id = body["id"]
        assert Decimal(body["fee_config"]["etf_min_commission"]) == Decimal("0.00")

        patch_resp = client.patch(
            f"/api/v1/portfolio/accounts/{acc_id}",
            json={
                "fee_config": {
                    "stock_commission_rate": "0.00015",
                    "stock_min_commission": "5.00",
                    "stock_transfer_fee_rate": "0.00001",
                    "stock_stamp_tax_rate": "0.0005",
                    "etf_commission_rate": "0.0001",
                    "etf_min_commission": "5.00",
                    "etf_transfer_fee_rate": "0.00",
                }
            },
        )
        assert patch_resp.status_code == 200
        updated = patch_resp.json()["data"]
        assert Decimal(updated["fee_config"]["stock_commission_rate"]) == Decimal("0.00015")
        assert Decimal(updated["fee_config"]["etf_min_commission"]) == Decimal("5.00")
    finally:
        app.dependency_overrides.pop(get_portfolio_db, None)


def test_account_service_update_and_incremental_column() -> None:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    with engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE portfolio_accounts ("
                "id VARCHAR(36) PRIMARY KEY, name VARCHAR(128) NOT NULL, "
                "mode VARCHAR(32) NOT NULL, version BIGINT NOT NULL, created_at DATETIME NOT NULL)"
            )
        )
    assert ensure_schema(engine=engine) is True
    factory = sessionmaker(bind=engine, expire_on_commit=False)
    with factory() as session, session.begin():
        acc = create_account(
            session,
            CreateAccountRequest(name="默认账本", mode=AccountMode.SIMULATION),
        )
        assert acc.fee_config is None
        update_account(
            session,
            acc.id,
            UpdateAccountRequest(fee_config=AccountFeeConfig(etf_min_commission=Decimal("0.00"))),
        )
        assert acc.fee_config is not None
        assert Decimal(str(acc.fee_config["etf_min_commission"])) == Decimal("0.00")
    engine.dispose()
