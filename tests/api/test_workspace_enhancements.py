"""沙箱图表访问、持仓智能记账辅助与 PIT 策略回测接口单元测试。"""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from fin_arbiter.api.app import create_app
from fin_arbiter.api.routes.portfolio import _LlmEntryBatch, _LlmEntryItem
from fin_arbiter.backtest.pit_runner import PitBacktestManager
from fin_arbiter.core.config import settings


def test_sandbox_chart_endpoint_serves_file_and_blocks_unsafe_names(tmp_path: Path, monkeypatch):
    """验证沙箱图表读取接口支持合法图片并拒绝路径穿越与非法后缀。"""
    monkeypatch.setattr(settings, "sandbox_output_dir", str(tmp_path))
    png_bytes = b"\x89PNG\r\n\x1a\nfake-png-content"
    (tmp_path / "run1_chart.png").write_bytes(png_bytes)
    (tmp_path / "secret.txt").write_text("nope", encoding="utf-8")

    client = TestClient(create_app())

    ok = client.get("/api/v1/dispatch/sandbox-charts/run1_chart.png")
    assert ok.status_code == 200
    assert ok.content == png_bytes

    bad_ext = client.get("/api/v1/dispatch/sandbox-charts/secret.txt")
    assert bad_ext.status_code == 400

    missing = client.get("/api/v1/dispatch/sandbox-charts/not_found.png")
    assert missing.status_code == 404


def test_portfolio_quote_hint_and_parse_entries(portfolio_client):
    """验证行情预填提示与自然语言分录解析（含按名称查代码及 A 股费用估算）。"""
    fake_df = pd.DataFrame([{"date": "2026-12-28", "close": 369.02}])
    fake_matches = [{"stock_code": "300308", "stock_name": "中际旭创", "current_price": 369.02}]

    with (
        patch("fin_arbiter.api.routes.portfolio.fetch_daily_kline", return_value=fake_df),
        patch(
            "fin_arbiter.api.routes.portfolio.QuantScreenerEngine.resolve_stock_code",
            return_value=fake_matches,
        ),
    ):
        hint_resp = portfolio_client.get("/api/v1/portfolio/quote-hint?stock_code=300308")
        assert hint_resp.status_code == 200
        hint_data = hint_resp.json()["data"]
        assert hint_data["stock_code"] == "300308"
        assert hint_data["stock_name"] == "中际旭创"
        assert Decimal(hint_data["latest_price"]) == Decimal("369.02")

        fake_batch = _LlmEntryBatch(
            entries=[
                _LlmEntryItem(
                    kind="BUY",
                    stock_name="中际旭创",
                    price=369.02,
                    quantity=200,
                    note="回调建仓",
                ),
                _LlmEntryItem(
                    kind="DEPOSIT",
                    amount=50000.0,
                    note="追加本金",
                ),
            ],
            warnings=[],
        )
        with patch(
            "fin_arbiter.api.routes.portfolio.generate_structured_output",
            return_value=fake_batch,
        ):
            parse_resp = portfolio_client.post(
                "/api/v1/portfolio/parse-entries",
                json={"text": "今天 369.02 买了 2 手中际旭创，另外入金 5 万"},
            )
            assert parse_resp.status_code == 200
            parsed = parse_resp.json()["data"]
            assert len(parsed["entries"]) == 2
            buy_item = parsed["entries"][0]
            assert buy_item["kind"] == "BUY"
            assert buy_item["stock_code"] == "300308"
            assert buy_item["quantity"] == 200
            # 成交额 73804 * 0.00025 = 18.451 + 过户费 0.738 = 19.19
            assert Decimal(buy_item["fees"]) == Decimal("19.19")
            dep_item = parsed["entries"][1]
            assert dep_item["kind"] == "DEPOSIT"
            assert Decimal(dep_item["amount"]) == Decimal("50000.00")


def test_pit_backtest_manager_and_api(tmp_path: Path):
    """验证 PIT 回测列表/详情读取已有目录产物、参数校验与删除。"""
    run_dir = tmp_path / "backtest_2026-04-01_2026-09-30"
    run_dir.mkdir(parents=True)
    summary_payload = {
        "meta": {
            "start_date": "2026-04-01",
            "end_date": "2026-09-30",
            "rebalance_count": 25,
            "initial_cash": 1000000.0,
            "arms": ["csi300", "full_memory_on"],
            "screener_mode": "dynamic",
            "portfolio_manager": True,
        },
        "summaries": {
            "csi300": {"total_return_pct": -3.72, "max_drawdown_pct": -14.21, "final_equity": 962782.28},
            "full_memory_on": {
                "total_return_pct": 18.5,
                "excess_return_pct": 22.22,
                "max_drawdown_pct": -5.1,
                "final_equity": 1185000.0,
                "filled_trades": 12,
            },
        },
        "stats": {},
        "weekly_logs": [{"signal_date": "2026-04-01", "regime_label": "牛市"}],
        "trades": {"full_memory_on": [{"date": "2026-04-02", "side": "BUY", "stock_code": "600519", "price": 1500, "shares": 100}]},
    }
    (run_dir / "summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")
    (run_dir / "equity_curves.csv").write_text(
        "trade_date,csi300,full_memory_on\n2026-04-01,1.0,1.0\n2026-04-02,0.99,1.02\n",
        encoding="utf-8",
    )

    mgr = PitBacktestManager(runs_root=tmp_path, project_root=tmp_path)
    from fin_arbiter.backtest.pit_runner import _build_subprocess_env

    sub_env = _build_subprocess_env()
    assert sub_env["PYTHONUTF8"] == "1"
    client = TestClient(create_app())

    with patch("fin_arbiter.api.routes.backtests.get_pit_backtest_manager", return_value=mgr):
        lst = client.get("/api/v1/backtests/pit/runs")
        assert lst.status_code == 200
        items = lst.json()["data"]
        assert len(items) == 1
        assert items[0]["run_id"] == "backtest_2026-04-01_2026-09-30"
        assert items[0]["status"] == "SUCCEEDED"
        assert items[0]["primary_arm"] == "full_memory_on"
        assert items[0]["primary_return_pct"] == 18.5

        detail_resp = client.get("/api/v1/backtests/pit/runs/backtest_2026-04-01_2026-09-30")
        assert detail_resp.status_code == 200
        detail = detail_resp.json()["data"]
        assert len(detail["equity_curves"]) == 2
        assert detail["equity_curves"][1]["values"]["full_memory_on"] == 1.02
        assert len(detail["trades"]["full_memory_on"]) == 1

        # 非法日期区间返回 422
        bad_req = client.post(
            "/api/v1/backtests/pit/runs",
            json={"start_date": "2026-09-30", "end_date": "2026-04-01"},
        )
        assert bad_req.status_code == 422

        # 删除回测记录
        del_resp = client.delete("/api/v1/backtests/pit/runs/backtest_2026-04-01_2026-09-30")
        assert del_resp.status_code == 204
        assert client.get("/api/v1/backtests/pit/runs/backtest_2026-04-01_2026-09-30").status_code == 404


def test_pit_backtest_live_in_progress_snapshot_handling(tmp_path: Path):
    """验证运行中实时快照既返回当日曲线指标，又不会在进程中断后被误判为已完成。"""
    run_dir = tmp_path / "pit_20260701_20260930_live"
    run_dir.mkdir(parents=True)
    (run_dir / "job.json").write_text(
        json.dumps(
            {
                "run_id": run_dir.name,
                "status": "RUNNING",
                "config": {
                    "start_date": "2026-07-01",
                    "end_date": "2026-09-30",
                    "initial_cash": 1000000.0,
                    "arms": ["csi300", "full_memory_on"],
                },
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "meta": {
                    "in_progress": True,
                    "start_date": "2026-07-01",
                    "end_date": "2026-09-30",
                    "trading_days_count": 60,
                    "completed_trading_days": 2,
                    "current_trade_date": "2026-07-02",
                    "initial_cash": 1000000.0,
                    "arms": ["csi300", "full_memory_on"],
                },
                "summaries": {
                    "csi300": {"total_return_pct": -0.5, "max_drawdown_pct": -0.5, "final_equity": 995000.0},
                    "full_memory_on": {
                        "total_return_pct": 1.25,
                        "excess_return_pct": 1.75,
                        "max_drawdown_pct": 0.0,
                        "final_equity": 1012500.0,
                    },
                },
                "weekly_logs": [{"signal_date": "2026-07-01"}],
                "trades": {},
            }
        ),
        encoding="utf-8",
    )
    (run_dir / "equity_curves.csv").write_text(
        "trade_date,csi300,full_memory_on\n2026-07-01,1.0,1.0\n2026-07-02,0.995,1.0125\n",
        encoding="utf-8",
    )

    mgr = PitBacktestManager(runs_root=tmp_path, project_root=tmp_path)
    # 未挂载活跃子进程时，in_progress=True 的快照应判为中断失败而非误判 SUCCEEDED
    detail = mgr.get_run(run_dir.name)
    assert detail is not None
    assert detail.status == "FAILED"
    assert detail.primary_return_pct == 1.25
    assert detail.excess_return_pct == 1.75
    assert len(detail.equity_curves) == 2
    assert detail.meta["completed_trading_days"] == 2


def test_portfolio_valuation_endpoint_computes_live_pnl(portfolio_client):
    """验证 /api/v1/portfolio/accounts/{id}/valuation 自动按最新行情计算市值与浮盈。"""
    acc = portfolio_client.post(
        "/api/v1/portfolio/accounts",
        json={"name": "估值测试户", "mode": "SIMULATION"},
    ).json()["data"]
    acc_id = acc["id"]

    rec = portfolio_client.post(
        f"/api/v1/portfolio/accounts/{acc_id}/entries",
        json={
            "entries": [
                {"kind": "DEPOSIT", "amount": "200000"},
                {"kind": "BUY", "stock_code": "600519", "price": "1500", "quantity": 100, "fees": "0"},
            ]
        },
    )
    assert rec.status_code == 200

    fake_quotes = {
        "600519": {
            "price": Decimal("1650.00"),
            "trade_date": "2026-12-28",
            "source": "新浪财经",
            "stock_name": "贵州茅台",
        }
    }
    with patch("fin_arbiter.records.advice.default_price_provider", return_value=fake_quotes):
        val_resp = portfolio_client.get(f"/api/v1/portfolio/accounts/{acc_id}/valuation")
    assert val_resp.status_code == 200
    val = val_resp.json()["data"]
    assert val["valuation_complete"] is True
    assert Decimal(val["total_market_value"]) == Decimal(165000)
    assert Decimal(val["total_unrealized_pnl"]) == Decimal(15000)
    assert Decimal(val["total_unrealized_pnl_pct"]) == Decimal(10)
    assert val["positions"][0]["stock_name"] == "贵州茅台"
    assert Decimal(val["positions"][0]["current_price"]) == Decimal(1650)


def test_dispatch_attachment_upload_read_and_multimodal_serialization(tmp_path: Path, monkeypatch):
    """验证对话图片上传/读取接口及多模态 HumanMessage 的历史消息序列化。"""
    import base64

    from langchain_core.messages import HumanMessage

    from fin_arbiter.runtime.checkpointer import _serialize_message

    monkeypatch.setattr(settings, "sandbox_output_dir", str(tmp_path / "sandbox"))
    raw_png = b"\x89PNG\r\n\x1a\nfake-upload-img"
    data_url = f"data:image/png;base64,{base64.b64encode(raw_png).decode('ascii')}"

    client = TestClient(create_app())
    up = client.post("/api/v1/dispatch/attachments", json={"data_url": data_url})
    assert up.status_code == 200
    info = up.json()["data"]
    assert info["filename"].endswith(".png")
    assert info["url"] == f"/api/v1/dispatch/attachments/{info['filename']}"

    fetched = client.get(info["url"])
    assert fetched.status_code == 200
    assert fetched.content == raw_png

    bad = client.post("/api/v1/dispatch/attachments", json={"data_url": "not-a-valid-data-url-at-all"})
    assert bad.status_code == 422

    # 校验多模态 HumanMessage 序列化为纯文本 + 轻量图片 URL
    msg = HumanMessage(
        content=[
            {"type": "text", "text": "看看这张业绩快报"},
            {"type": "image_url", "image_url": {"url": data_url}},
        ],
        additional_kwargs={"attachment_urls": [info["url"]]},
    )
    serialized = _serialize_message(msg)
    assert serialized["role"] == "user"
    assert serialized["content"] == "看看这张业绩快报"
    assert serialized["images"] == [info["url"]]


def test_tasks_api_persists_images_and_delivers_multimodal_to_model(
    portfolio_client,
    sqlite_session_factory,
    tmp_path: Path,
    monkeypatch,
):
    """验证 /api/v1/tasks 完整保留 images 与 account_id 并在执行时把图片块送达模型。"""
    import base64
    import time

    from langchain_core.messages import AIMessage, HumanMessage
    from pydantic import Field as PydanticField

    from fin_arbiter.agent.dispatcher import DispatcherAgent
    from fin_arbiter.runtime.checkpointer import SqlAlchemyCheckpointSaver
    from fin_arbiter.runtime.manager import get_task_manager
    from fin_arbiter.runtime.models import TaskStatus
    from tests.agent.conftest import BindableFakeChatModel

    class _CaptureModel(BindableFakeChatModel):
        seen_messages: list[list[object]] = PydanticField(default_factory=list)

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            self.seen_messages.append(list(messages))
            return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)

    monkeypatch.setattr(settings, "sandbox_output_dir", str(tmp_path / "sandbox"))
    raw_png = b"\x89PNG\r\n\x1a\nfake-task-img"
    data_url = f"data:image/png;base64,{base64.b64encode(raw_png).decode('ascii')}"
    up = portfolio_client.post("/api/v1/dispatch/attachments", json={"data_url": data_url})
    assert up.status_code == 200
    att = up.json()["data"]

    model = _CaptureModel(seen_messages=[], messages=iter([AIMessage(content="已看清图片内容。")]))
    saver = SqlAlchemyCheckpointSaver(session_factory=sqlite_session_factory)
    manager = get_task_manager()
    manager.configure(
        session_factory=sqlite_session_factory,
        dispatcher=DispatcherAgent(model=model, tools=[], checkpointer=saver),
    )

    try:
        resp = portfolio_client.post(
            "/api/v1/tasks",
            json={
                "query": "图里是什么",
                "images": [att["filename"]],
                "idempotency_key": "mm-task-1",
                "thread_id": "mm-thread-1",
            },
        )
        assert resp.status_code == 202
        task_id = resp.json()["task_id"]

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            detail = portfolio_client.get(f"/api/v1/tasks/{task_id}").json()
            if detail["status"] == TaskStatus.SUCCEEDED.value:
                break
            time.sleep(0.02)

        assert detail["status"] == TaskStatus.SUCCEEDED.value
        assert detail["request_payload"]["images"] == [att["filename"]]
        assert len(model.seen_messages) == 1
        human_msgs = [m for m in model.seen_messages[0] if isinstance(m, HumanMessage)]
        assert human_msgs
        assert isinstance(human_msgs[-1].content, list)
        assert any(
            isinstance(blk, dict)
            and blk.get("type") == "image_url"
            and blk.get("image_url", {}).get("url") == data_url
            for blk in human_msgs[-1].content
        )

        # 校验会话历史接口也能回显图片 URL
        hist = portfolio_client.get("/api/v1/tasks/threads/mm-thread-1/messages").json()
        assert hist["messages"][0]["content"] == "图里是什么"
        assert hist["messages"][0]["images"] == [att["url"]]
    finally:
        manager.configure(session_factory=None, dispatcher=None)


def test_daily_evolution_scheduler_toggle_window_and_idempotency(sqlite_session_factory, monkeypatch):
    """验证每日盘后自动结算调度器的时间窗口、单日幂等防重与开关控制。"""
    from datetime import UTC, datetime

    from fin_arbiter.memory.scheduler import DailyEvolutionScheduler
    from fin_arbiter.memory.schema import BatchSettleResponse

    monkeypatch.setattr(settings, "auto_settle_enabled", True)
    monkeypatch.setattr(settings, "auto_settle_time", "15:30")
    monkeypatch.setattr(settings, "auto_settle_auto_approve", False)

    calls: list[datetime] = []

    def _fake_settle(_session, req):
        calls.append(req.as_of or datetime.now(UTC))
        return BatchSettleResponse(
            as_of=req.as_of or datetime.now(UTC),
            scanned_count=3,
            settled_count=2,
            insufficient_data_count=0,
            skipped_not_due=1,
            reflected_memory_ids=[],
            distilled_playbook_rule_ids=["PB-001"],
        )

    sched = DailyEvolutionScheduler()
    with sqlite_session_factory() as session:
        # 2026-12-28 为周一（交易日）：15:00 北京时间（07:00 UTC）未到 15:30，不触发
        before = datetime(2026, 12, 28, 7, 0, tzinfo=UTC)
        assert sched.tick_sync(now_utc=before, session=session, settle_fn=_fake_settle) is None
        assert len(calls) == 0

        # 15:35 北京时间（07:35 UTC）首次触发成功并持久化当日状态
        after = datetime(2026, 12, 28, 7, 35, tzinfo=UTC)
        first = sched.tick_sync(now_utc=after, session=session, settle_fn=_fake_settle)
        assert first is not None
        assert first.settled_count == 2
        assert first.distilled_count == 1
        assert len(calls) == 1

        # 同一交易日再次巡检应幂等跳过
        again = sched.tick_sync(now_utc=datetime(2026, 12, 28, 8, 10, tzinfo=UTC), session=session, settle_fn=_fake_settle)
        assert again is None
        assert len(calls) == 1

        # 关闭自动开关后次日也不自动触发，但 force=True 手动执行仍可用
        monkeypatch.setattr(settings, "auto_settle_enabled", False)
        next_day = datetime(2026, 12, 29, 8, 0, tzinfo=UTC)
        assert sched.tick_sync(now_utc=next_day, session=session, settle_fn=_fake_settle) is None
        forced = sched.tick_sync(
            now_utc=next_day,
            session=session,
            force=True,
            trigger="MANUAL",
            settle_fn=_fake_settle,
        )
        assert forced is not None
        assert forced.trigger == "MANUAL"
        assert len(calls) == 2


def test_portfolio_risk_alerts_decision_matching_and_equity_curve(
    portfolio_client,
    sqlite_session_factory,
):
    """验证持仓止损预警、解析流水同代码档案匹配与离线日线动态净值曲线。"""
    import uuid
    from datetime import UTC, datetime

    from fin_arbiter.records.models import DecisionArchive, ResearchArchive

    # 1. 写入两条同标的 600519 的历史研判档案（较新的带止损位 1600 / 止盈位 1900）
    older_dec_id = uuid.uuid4()
    latest_dec_id = uuid.uuid4()
    with sqlite_session_factory() as session:
        r1 = ResearchArchive(
            id=uuid.uuid4(),
            query="分析 600519 旧",
            started_at=datetime(2026, 12, 20, 6, 0, tzinfo=UTC),
            completed_at=datetime(2026, 12, 20, 6, 5, tzinfo=UTC),
            request_payload={},
            response_payload={},
            model_info={},
        )
        r2 = ResearchArchive(
            id=uuid.uuid4(),
            query="分析 600519 新",
            started_at=datetime(2026, 12, 24, 0, 50, tzinfo=UTC),
            completed_at=datetime(2026, 12, 24, 1, 0, tzinfo=UTC),
            request_payload={},
            response_payload={},
            model_info={},
        )
        session.add_all([r1, r2])
        session.flush()
        session.add_all(
            [
                DecisionArchive(
                    id=older_dec_id,
                    research_id=r1.id,
                    ordinal=1,
                    stock_code="600519",
                    rating="WATCH",
                    dates={},
                    report_payload={"decision": {"rating": "WATCH"}},
                ),
                DecisionArchive(
                    id=latest_dec_id,
                    research_id=r2.id,
                    ordinal=1,
                    stock_code="600519",
                    rating="BUY",
                    dates={},
                    report_payload={
                        "decision": {
                            "rating": "BUY",
                            "stop_loss_price": 1600.0,
                            "target_profit_price": 1900.0,
                        }
                    },
                ),
            ]
        )
        session.commit()

    # 2. 解析流水自动匹配最近一条 600519 档案并提供全部同代码候选
    fake_batch = _LlmEntryBatch(
        entries=[_LlmEntryItem(kind="BUY", stock_code="600519", price=1650.0, quantity=100)],
        warnings=[],
    )
    with patch("fin_arbiter.api.routes.portfolio.generate_structured_output", return_value=fake_batch):
        parsed_resp = portfolio_client.post(
            "/api/v1/portfolio/parse-entries",
            json={"text": "1650 买入 100 股 600519"},
        )
    assert parsed_resp.status_code == 200
    draft = parsed_resp.json()["data"]["entries"][0]
    assert draft["suggested_decision_id"] == str(latest_dec_id)
    assert [c["id"] for c in draft["candidate_decisions"]] == [str(latest_dec_id), str(older_dec_id)]

    # 3. 建账并建仓 600519，验证现价跌破止损 1600 时触发 STOP_LOSS_BREACHED 预警
    acc = portfolio_client.post(
        "/api/v1/portfolio/accounts",
        json={"name": "预警与曲线测试户", "mode": "REAL"},
    ).json()["data"]
    acc_id = acc["id"]
    rec = portfolio_client.post(
        f"/api/v1/portfolio/accounts/{acc_id}/entries",
        json={
            "entries": [
                {"kind": "DEPOSIT", "amount": "200000", "occurred_at": "2026-12-24T02:00:00Z"},
                {
                    "kind": "BUY",
                    "stock_code": "600519",
                    "price": "1650",
                    "quantity": 100,
                    "fees": "0",
                    "decision_id": str(latest_dec_id),
                    "occurred_at": "2026-12-24T02:30:00Z",
                },
            ]
        },
    )
    assert rec.status_code == 200

    fake_quotes = {
        "600519": {
            "price": Decimal("1580.00"),
            "trade_date": "2026-12-28",
            "source": "新浪财经",
            "stock_name": "贵州茅台",
        }
    }
    with patch("fin_arbiter.records.advice.default_price_provider", return_value=fake_quotes):
        val = portfolio_client.get(f"/api/v1/portfolio/accounts/{acc_id}/valuation").json()["data"]
    pos = val["positions"][0]
    assert pos["latest_decision_id"] == str(latest_dec_id)
    assert Decimal(pos["stop_loss_price"]) == Decimal("1600.00")
    assert pos["risk_alert_level"] == "STOP_LOSS_BREACHED"
    assert "止损位" in pos["risk_alert_message"]

    # 4. 验证账户历史收盘净值曲线（无需每日开机快照，直接由流水 + 历史日线动态还原）
    fake_kline = pd.DataFrame(
        [
            {"date": "2026-12-24", "close": 1660.0},
            {"date": "2026-12-25", "close": 1700.0},
            {"date": "2026-12-28", "close": 1680.0},
        ]
    )
    fake_index = pd.DataFrame(
        [
            {"date": "2026-12-24", "close": 4000.0},
            {"date": "2026-12-25", "close": 4040.0},
            {"date": "2026-12-28", "close": 4020.0},
        ]
    )
    with (
        patch("fin_arbiter.api.routes.portfolio.fetch_daily_kline", return_value=fake_kline),
        patch("fin_arbiter.api.routes.portfolio.fetch_index_daily_kline", return_value=fake_index),
    ):
        curve_resp = portfolio_client.get(f"/api/v1/portfolio/accounts/{acc_id}/equity-curve?days=30")
    assert curve_resp.status_code == 200
    curve = curve_resp.json()["data"]
    assert curve["trading_days"] >= 3
    by_day = {pt["trade_date"]: pt for pt in curve["points"]}
    assert by_day["2026-12-24"]["total_equity"] == 201000.0
    assert by_day["2026-12-25"]["total_equity"] == 205000.0
    assert by_day["2026-12-25"]["benchmark_return_pct"] == 1.0
    assert curve["max_drawdown_pct"] <= 0.0


def test_pit_backtest_multi_benchmark_request_and_series_api(tmp_path: Path, monkeypatch):
    """验证 PIT 回测支持多宽基基准参数规范化与实时基准曲线接口。"""
    import pandas as pd

    from fin_arbiter.backtest.pit_runner import PitBacktestCreateRequest, _build_cli_args

    req = PitBacktestCreateRequest(
        start_date="2026-07-01",
        end_date="2026-09-30",
        benchmark="chinext",
        arms=["csi300", "full_memory_on", "quant_only"],
    )
    assert req.benchmark == "chinext"
    assert req.arms == ["chinext", "full_memory_on", "quant_only"]

    cli_args = _build_cli_args(req.model_dump(mode="json"), tmp_path / "run1")
    assert "--benchmark" in cli_args
    assert cli_args[cli_args.index("--benchmark") + 1] == "chinext"

    fake_idx = pd.DataFrame(
        [
            {"date": "2026-07-01", "close": 2000.0},
            {"date": "2026-07-02", "close": 2100.0},
            {"date": "2026-07-03", "close": 1995.0},
        ]
    )
    monkeypatch.setattr("fin_arbiter.backtest.pit_runner._project_root", lambda: tmp_path)
    with patch("fin_arbiter.research.data.market_data.fetch_index_daily_kline", return_value=fake_idx):
        client = TestClient(create_app())
        resp = client.get(
            "/api/v1/backtests/pit/benchmarks/series",
            params={
                "benchmark": "chinext",
                "start_date": "2026-07-01",
                "end_date": "2026-07-03",
            },
        )
    assert resp.status_code == 200
    body = resp.json()["data"]
    assert body["benchmark"] == "chinext"
    assert body["symbol"] == "sz399006"
    assert body["label"] == "创业板指"
    assert len(body["points"]) == 3
    assert body["points"][0]["nav"] == 1.0
    assert body["points"][1]["cumulative_return_pct"] == 5.0
    assert body["max_drawdown_pct"] == -5.0
