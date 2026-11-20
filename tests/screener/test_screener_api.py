"""选股模块 FastAPI 接口层测试。"""

from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from fin_arbiter.api.app import app
from fin_arbiter.api.routes.screener import get_screener_pipeline
from fin_arbiter.research.screener.engine import MarketSnapshotUnavailableError
from fin_arbiter.research.screener.industry import IndustryLookupError
from fin_arbiter.research.screener.pipeline import AdaptiveScreenerPipeline
from fin_arbiter.research.screener.schema import (
    ScreenerStrategy,
    ScreeningCandidate,
    ScreeningResult,
)


@pytest.fixture
def mock_screening_result() -> ScreeningResult:
    return ScreeningResult(
        user_query="半导体芯片龙头",
        strategy=ScreenerStrategy(
            strategy_name="半导体测试策略",
            target_industry="半导体",
            min_candidates=1,
            max_candidates=3,
        ),
        candidates=[
            ScreeningCandidate(
                stock_code="688981",
                stock_name="中芯国际",
                current_price=85.0,
                pct_change_1d=4.5,
                selection_rationale="半导体代工龙头，放量突破",
            )
        ],
        summary="测试选股总结",
    )


def test_screener_run_api(mock_screening_result):
    mock_pipeline = MagicMock(spec=AdaptiveScreenerPipeline)
    mock_pipeline.run.return_value = mock_screening_result
    app.dependency_overrides[get_screener_pipeline] = lambda: mock_pipeline

    try:
        client = TestClient(app)
        resp = client.post(
            "/api/v1/screener/run",
            json={"query": "半导体芯片龙头", "max_iterations": 2},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["code"] == 200
        assert body["data"]["user_query"] == "半导体芯片龙头"
        assert body["data"]["candidates"][0]["stock_code"] == "688981"
    finally:
        app.dependency_overrides.clear()


def test_screener_run_api_error_status_codes():
    """验证行情不可用返回 503，行业或参数错误返回 400。"""
    mock_pipeline = MagicMock(spec=AdaptiveScreenerPipeline)
    app.dependency_overrides[get_screener_pipeline] = lambda: mock_pipeline
    client = TestClient(app)

    try:
        mock_pipeline.run.side_effect = MarketSnapshotUnavailableError("数据源不可用")
        resp_503 = client.post(
            "/api/v1/screener/run",
            json={"query": "半导体芯片龙头", "max_iterations": 2},
        )
        assert resp_503.status_code == 503
        assert "行情快照服务暂时不可用" in resp_503.json()["detail"]

        mock_pipeline.run.side_effect = IndustryLookupError("未找到行业板块")
        resp_400 = client.post(
            "/api/v1/screener/run",
            json={"query": "未知板块", "max_iterations": 2},
        )
        assert resp_400.status_code == 400
        assert "选股参数或行业条件无效" in resp_400.json()["detail"]
    finally:
        app.dependency_overrides.clear()
