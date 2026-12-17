"""可选 Langfuse LLM 链路可观测性适配层单元测试（全离线 Mock）。"""

from __future__ import annotations

import threading
import time
from typing import Any

import langfuse
import langfuse.langchain as langfuse_langchain
import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from fin_arbiter.agent.compaction import StructuredCompactionOutput, _invoke_structured_summary
from fin_arbiter.agent.dispatcher import DispatcherAgent
from fin_arbiter.agent.tools import DispatchToolExecutor
from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import ExecutionContext, execution_context_scope
from fin_arbiter.core.llm import chat_completion, generate_structured_output
from fin_arbiter.core.observability import (
    build_langchain_config,
    create_langfuse_callback,
    flush_langfuse_async,
    get_langfuse_client,
    is_langfuse_enabled,
    reset_langfuse_client,
    shutdown_langfuse,
)
from fin_arbiter.core.token_budget import ContextBudget
from fin_arbiter.research.workflow import FinArbiter
from tests.agent.conftest import BindableFakeChatModel, mock_analyst_bundle


class _SimpleOutput(BaseModel):
    stock_code: str
    summary: str


class _RecordingCallbackHandler(BaseCallbackHandler):
    """记录 LangChain / LangGraph 回调收到的 metadata 与 tags。"""

    def __init__(self, *, public_key: str | None = None) -> None:
        super().__init__()
        self.public_key = public_key
        self.seen_metadata: list[dict[str, Any]] = []

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: Any,
        parent_run_id: Any = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        del serialized, messages, run_id, parent_run_id, kwargs
        self.seen_metadata.append(
            {"tags": list(tags or []), "metadata": dict(metadata or {})}
        )


def _install_fake_langfuse(
    monkeypatch: pytest.MonkeyPatch,
    *,
    flush_delay: float = 0.0,
    flush_error: Exception | None = None,
    shutdown_error: Exception | None = None,
) -> dict[str, Any]:
    """注入离线 Langfuse 客户端与 CallbackHandler 替身。"""
    state: dict[str, Any] = {
        "clients": [],
        "handlers": [],
        "flush_calls": 0,
        "shutdown_calls": 0,
        "flush_event": threading.Event(),
    }

    class _FakeLangfuse:
        def __init__(
            self,
            *,
            public_key: str | None = None,
            secret_key: str | None = None,
            base_url: str | None = None,
        ) -> None:
            self.init_kwargs = {
                "public_key": public_key,
                "secret_key": secret_key,
                "base_url": base_url,
            }
            state["clients"].append(self)

        def flush(self) -> None:
            state["flush_calls"] += 1
            if flush_delay > 0:
                time.sleep(flush_delay)
            state["flush_event"].set()
            if flush_error is not None:
                raise flush_error

        def shutdown(self) -> None:
            state["shutdown_calls"] += 1
            if shutdown_error is not None:
                raise shutdown_error

    def _fake_handler_factory(*, public_key: str | None = None) -> _RecordingCallbackHandler:
        handler = _RecordingCallbackHandler(public_key=public_key)
        state["handlers"].append(handler)
        return handler

    monkeypatch.setattr(langfuse, "Langfuse", _FakeLangfuse)
    monkeypatch.setattr(langfuse_langchain, "CallbackHandler", _fake_handler_factory)
    return state


@pytest.mark.asyncio
async def test_langfuse_disabled_zero_overhead_and_minimal_mock_compat(
    monkeypatch: pytest.MonkeyPatch,
):
    """未配置密钥或密钥不全时默认关闭、零回调开销，且兼容不接收 config 形参的极简 Mock。"""
    assert is_langfuse_enabled() is False
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-only")
    assert is_langfuse_enabled() is False
    assert get_langfuse_client() is None
    assert create_langfuse_callback() is None

    ctx = ExecutionContext(task_id="t-off", session_id="s-off")
    assert ctx.callbacks == ()
    assert build_langchain_config() == {}
    assert build_langchain_config({"recursion_limit": 12}) == {"recursion_limit": 12}

    class _NoConfigStructured:
        def invoke(self, messages: Any) -> dict[str, Any]:
            del messages
            return {
                "raw": AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc1",
                            "name": "_SimpleOutput",
                            "args": {"stock_code": "600519", "summary": "结构化测试通过。"},
                        }
                    ],
                ),
                "parsed": None,
                "parsing_error": None,
            }

    class _NoConfigLLM:
        def with_structured_output(self, *_args: Any, **_kwargs: Any) -> _NoConfigStructured:
            return _NoConfigStructured()

        def invoke(self, messages: Any) -> AIMessage:
            del messages
            return AIMessage(content="普通回复文本")

    class _NoConfigAsyncSummaryLLM:
        def with_structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
            return self

        async def ainvoke(self, messages: Any) -> dict[str, Any]:
            del messages
            return {
                "raw": AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_comp",
                            "name": "StructuredCompactionOutput",
                            "args": {
                                "goal": "测试目标",
                                "completed": [],
                                "pending": [],
                                "conflicts": [],
                                "evidence_refs": [],
                                "narrative": "紧凑脉络",
                            },
                        }
                    ],
                ),
                "parsed": None,
                "parsing_error": None,
            }

    with execution_context_scope(ctx):
        out = generate_structured_output(
            "sys", "user", _SimpleOutput, model=_NoConfigLLM()
        )
        text = chat_completion("sys", "user", model=_NoConfigLLM())
        compacted = await _invoke_structured_summary(
            summary_model=_NoConfigAsyncSummaryLLM(),
            prompt_text="摘要输入",
            budget=ContextBudget(),
        )

    assert out.stock_code == "600519"
    assert text == "普通回复文本"
    assert isinstance(compacted, StructuredCompactionOutput)
    assert compacted.goal == "测试目标"


def test_langfuse_singleton_host_and_metadata_dedup(monkeypatch: pytest.MonkeyPatch):
    """启用后仅初始化单次客户端并透传 host/base_url，回调与标签去重并注入追踪元数据。"""
    state = _install_fake_langfuse(monkeypatch)
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-lf-123")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-lf-456")
    monkeypatch.setattr(settings, "langfuse_host", "https://langfuse.internal")

    ctx1 = ExecutionContext(task_id="task-uuid-1", session_id="thread-abc")
    ctx2 = ExecutionContext(task_id="task-uuid-2")
    assert len(state["clients"]) == 1
    assert state["clients"][0].init_kwargs == {
        "public_key": "pk-lf-123",
        "secret_key": "sk-lf-456",
        "base_url": "https://langfuse.internal",
    }
    assert len(ctx1.callbacks) == 1
    assert len(ctx2.callbacks) == 1
    assert state["handlers"][0].public_key == "pk-lf-123"

    cb1 = ctx1.callbacks[0]
    with execution_context_scope(ctx1):
        cfg = build_langchain_config(
            {
                "callbacks": [cb1],
                "metadata": {"langfuse_tags": ["existing", "debate"]},
                "recursion_limit": 20,
            },
            stock_code="600519",
            stage="debate",
            tags=["bull", "debate"],
        )

    assert cfg["recursion_limit"] == 20
    assert cfg["callbacks"] == [cb1]
    meta = cfg["metadata"]
    assert meta["langfuse_session_id"] == "thread-abc"
    assert meta["fin_arbiter_task_id"] == "task-uuid-1"
    assert meta["stage"] == "debate"
    assert meta["stock_code"] == "600519"
    assert meta["langfuse_tags"] == ["existing", "debate", "bull", "stock:600519"]

    # 未传入 session_id 时回退 task_id 作为 langfuse_session_id
    with execution_context_scope(ctx2):
        cfg2 = build_langchain_config()
    assert cfg2["metadata"]["langfuse_session_id"] == "task-uuid-2"


@pytest.mark.asyncio
async def test_langfuse_propagates_across_llm_compaction_dispatcher_and_arbiter(
    monkeypatch: pytest.MonkeyPatch,
):
    """验证启用 Langfuse 后，回调与元数据贯通 llm / compaction / Dispatcher / FinArbiter 全链路。"""
    state = _install_fake_langfuse(monkeypatch)
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-lf-chain")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-lf-chain")

    recorded_configs: list[dict[str, Any]] = []

    class _RecordingTextLLM:
        def __init__(self) -> None:
            self.calls = 0

        def invoke(self, messages: Any, config: dict[str, Any] | None = None) -> AIMessage:
            del messages
            self.calls += 1
            recorded_configs.append(dict(config or {}))
            if self.calls == 1:
                return AIMessage(content="   ")
            return AIMessage(
                content="重试验收成功",
                usage_metadata={"input_tokens": 120, "output_tokens": 30, "total_tokens": 150},
            )

    class _RecordingStructuredLLM:
        def with_structured_output(self, *_args: Any, **_kwargs: Any) -> Any:
            return self

        def invoke(self, messages: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
            del messages
            recorded_configs.append(dict(config or {}))
            return {
                "raw": AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_s1",
                            "name": "_SimpleOutput",
                            "args": {"stock_code": "000858", "summary": "结构化通过"},
                        }
                    ],
                    usage_metadata={"input_tokens": 80, "output_tokens": 20, "total_tokens": 100},
                ),
                "parsed": None,
                "parsing_error": None,
            }

        async def ainvoke(self, messages: Any, config: dict[str, Any] | None = None) -> dict[str, Any]:
            del messages
            recorded_configs.append(dict(config or {}))
            return {
                "raw": AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "tc_c1",
                            "name": "StructuredCompactionOutput",
                            "args": {
                                "goal": "压缩目标",
                                "completed": [],
                                "pending": [],
                                "conflicts": [],
                                "evidence_refs": [],
                                "narrative": "主干摘要",
                            },
                        }
                    ],
                ),
                "parsed": None,
                "parsing_error": None,
            }

    # 1) llm.py（含空输出重试）与 compaction.py 透传及本地 Token 账本不受影响
    ctx = ExecutionContext(task_id="task-chain", session_id="session-chain")
    with execution_context_scope(ctx):
        text_out = chat_completion("sys", "user", model=_RecordingTextLLM())
        struct_out = generate_structured_output("sys", "user", _SimpleOutput, model=_RecordingStructuredLLM())
        comp_out = await _invoke_structured_summary(
            summary_model=_RecordingStructuredLLM(),
            prompt_text="摘要",
            budget=ContextBudget(),
        )

    assert text_out == "重试验收成功"
    assert struct_out.stock_code == "000858"
    assert comp_out.goal == "压缩目标"
    assert len(recorded_configs) == 4
    assert all(ctx.callbacks[0] in cfg["callbacks"] for cfg in recorded_configs)
    assert recorded_configs[-1]["metadata"]["stage"] == "dispatcher_compaction"

    summary = ctx.export_token_usage()
    assert summary.total_calls == 4
    assert summary.total_retries == 1
    assert summary.input_tokens == 200
    assert summary.output_tokens == 50

    # 2) DispatcherAgent.stream_chat：自建上下文时透传 session 与 stage，并在退出时异步 flush
    state["flush_event"].clear()
    flush_before = state["flush_calls"]
    disp = DispatcherAgent(
        model=BindableFakeChatModel(
            messages=iter([AIMessage(content="主控完成"), AIMessage(content="外层完成")])
        ),
        tool_executor=DispatchToolExecutor(),
    )
    events = [ev async for ev in disp.stream_chat("分析茅台", thread_id="disp-thread-1")]
    assert events[-1].event == "complete"
    assert state["flush_event"].wait(timeout=1.0)
    assert state["flush_calls"] == flush_before + 1
    disp_handlers = [h for h in state["handlers"] if h.seen_metadata]
    assert any(
        item["metadata"].get("langfuse_session_id") == "disp-thread-1"
        and item["metadata"].get("stage") == "dispatcher"
        for h in disp_handlers
        for item in h.seen_metadata
    )

    # 外层已有 ExecutionContext 时，DispatcherAgent 不提前触发 flush
    flush_mid = state["flush_calls"]
    outer_ctx = ExecutionContext(task_id="outer-task", session_id="outer-thread")
    with execution_context_scope(outer_ctx):
        async for _ in disp.stream_chat("外层调用", thread_id="outer-thread"):
            pass
    assert state["flush_calls"] == flush_mid

    # 3) FinArbiter.arbitrate_async：独立调用时透传 stock_code 与 stage='arbitration' 并触发 flush
    state["flush_event"].clear()
    flush_before_arb = state["flush_calls"]

    class _FakeAnalystTeam:
        async def run_async(self, **_kwargs: Any) -> Any:
            return mock_analyst_bundle.__wrapped__()

    class _FakeDebateArena:
        def conduct_debate(self, **_kwargs: Any) -> Any:
            from fin_arbiter.research.debate.schema import DebateMemo, FullDebateRecord

            return FullDebateRecord(
                stock_code="600519",
                memo=DebateMemo(
                    stock_code="600519",
                    bullish_arguments=["现金流充沛"],
                    bearish_arguments=["估值承压"],
                    consensus_strengths=["现金流充沛"],
                    consensus_risk_factors=["估值承压"],
                    dominant_side="BULL_DOMINANT",
                    debate_verdict="温和偏多",
                ),
            )

    class _FakeJudge:
        def judge(self, **kwargs: Any) -> Any:
            from fin_arbiter.research.judgement.schema import FinalArbitrationDecision, RatingAction

            return FinalArbitrationDecision(
                stock_code=kwargs["stock_code"],
                rating=RatingAction.WATCH,
                confidence_score=75,
                current_price=kwargs["current_price"],
                recommended_position_pct=0.0,
                holding_horizon="MEDIUM_TERM",
                executive_summary="继续观察等待估值修复。",
            )

    arbiter = FinArbiter(
        analyst_team=_FakeAnalystTeam(),
        debate_arena=_FakeDebateArena(),
        judge=_FakeJudge(),
    )
    observed_arb_configs: list[dict[str, Any]] = []
    orig_ainvoke = arbiter._arbitration_graph.ainvoke

    async def _spy_ainvoke(inp: Any, config: dict[str, Any] | None = None) -> Any:
        observed_arb_configs.append(dict(config or {}))
        return await orig_ainvoke(inp, config=config)

    monkeypatch.setattr(arbiter._arbitration_graph, "ainvoke", _spy_ainvoke)
    res = await arbiter.arbitrate_async("600519", thread_id="arb-thread-1")
    assert res.stock_code == "600519"
    assert state["flush_event"].wait(timeout=1.0)
    assert state["flush_calls"] == flush_before_arb + 1
    assert len(observed_arb_configs) == 1
    arb_meta = observed_arb_configs[0]["metadata"]
    assert arb_meta["stock_code"] == "600519"
    assert arb_meta["stage"] == "arbitration"
    assert arb_meta["langfuse_session_id"] == "arb-thread-1"
    assert "stock:600519" in arb_meta["langfuse_tags"]


def test_langfuse_errors_degrade_silently_and_flush_is_non_blocking(
    monkeypatch: pytest.MonkeyPatch,
):
    """客户端初始化失败、flush 阻塞/异常、shutdown 异常均静默降级，不阻塞且不抛错。"""
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-err")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-err")

    def _boom_client(**_kwargs: Any) -> Any:
        raise RuntimeError("init boom")

    monkeypatch.setattr(langfuse, "Langfuse", _boom_client)
    assert get_langfuse_client() is None
    assert create_langfuse_callback() is None

    # 客户端成功但 CallbackHandler 初始化失败
    _install_fake_langfuse(monkeypatch)
    monkeypatch.setattr(
        langfuse_langchain,
        "CallbackHandler",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("handler boom")),
    )
    assert get_langfuse_client() is not None
    assert create_langfuse_callback() is None
    reset_langfuse_client()

    # flush 慢（0.8s）且抛异常时，flush_langfuse_async 立即返回不阻塞
    state = _install_fake_langfuse(
        monkeypatch,
        flush_delay=0.8,
        flush_error=RuntimeError("flush boom"),
        shutdown_error=RuntimeError("shutdown boom"),
    )
    assert get_langfuse_client() is not None
    t0 = time.perf_counter()
    flush_langfuse_async()
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.2
    assert state["flush_event"].wait(timeout=2.0)
    assert state["flush_calls"] == 1

    # shutdown 抛异常静默降级并清理单例缓存，后续重新初始化新实例
    shutdown_langfuse()
    assert state["shutdown_calls"] == 1
    assert get_langfuse_client() is not None
    assert len(state["clients"]) == 2
