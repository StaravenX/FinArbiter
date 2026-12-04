"""LLM 统一模型配置与结构化生成测试。"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_openai import ChatOpenAI

from fin_arbiter.core.llm import (
    DEFAULT_LLM_TIMEOUT,
    chat_completion,
    generate_structured_output,
    get_chat_model,
)
from fin_arbiter.research.debate.schema import DebateMemo
from fin_arbiter.research.judgement.schema import FinalArbitrationDecision


def test_get_chat_model_uses_centralized_settings(monkeypatch):
    """验证集中模型构造使用配置中的凭证、Base URL 与统一超时。"""
    from fin_arbiter.core import llm as llm_module

    monkeypatch.setattr(llm_module.settings, "openai_api_key", "test-api-key")
    monkeypatch.setattr(llm_module.settings, "openai_api_base", "https://example.com/v1")
    monkeypatch.setattr(llm_module.settings, "quick_model", "test-quick-model")

    model = get_chat_model()
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "test-quick-model"
    assert model.request_timeout == DEFAULT_LLM_TIMEOUT


def test_generate_structured_output_retry_on_validation_error():
    """验证结构化校验失败时触发一次重试并透传 validation_context。"""
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = [
        {
            "raw": AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "FinalArbitrationDecision",
                        "args": {
                            "stock_code": "999999",
                            "current_price": -10,
                            "rating": "WATCH",
                            "recommended_position_pct": 25.0,
                            "executive_summary": "观望",
                        },
                        "id": "call_bad",
                        "type": "tool_call",
                    }
                ],
            ),
            "parsed": None,
            "parsing_error": None,
        },
        {
            "raw": AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "FinalArbitrationDecision",
                        "args": {
                            "stock_code": "999999",
                            "current_price": -10,
                            "rating": "WATCH",
                            "recommended_position_pct": 0.0,
                            "executive_summary": "等待确认",
                        },
                        "id": "call_good",
                        "type": "tool_call",
                    }
                ],
            ),
            "parsed": None,
            "parsing_error": None,
        },
    ]
    mock_model.with_structured_output.return_value = structured

    decision = generate_structured_output(
        system_prompt="sys",
        user_prompt="【标的代码】: 600036",
        response_model=FinalArbitrationDecision,
        model=mock_model,
        validation_context={"stock_code": "600036", "current_price": 40.0, "is_holding": False},
    )

    mock_model.with_structured_output.assert_called_once_with(
        FinalArbitrationDecision,
        method="function_calling",
        include_raw=True,
    )
    assert structured.invoke.call_count == 2
    assert decision.stock_code == "600036"
    assert decision.current_price == 40.0
    assert decision.recommended_position_pct == 0.0


def test_generate_structured_output_fills_defaults_for_missing_fields():
    """验证缺失 stock_code 或 summary 字段时能够自动补齐兜底值。"""
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "DebateMemo",
                    "args": {
                        "bullish_arguments": ["现金流稳健"],
                        "bearish_arguments": ["估值波动风险"],
                        "dominant_side": "BULL_DOMINANT",
                        "debate_verdict": "多方在估值安全边际上占优。",
                    },
                    "id": "call_memo",
                    "type": "tool_call",
                }
            ],
        ),
        "parsed": None,
        "parsing_error": None,
    }
    mock_model.with_structured_output.return_value = structured

    memo = generate_structured_output(
        system_prompt="sys",
        user_prompt="【标的代码】: 600036",
        response_model=DebateMemo,
        model=mock_model,
    )

    assert memo.stock_code == "600036"
    assert memo.dominant_side == "BULL_DOMINANT"


def test_generate_structured_output_raises_after_two_failures():
    """验证连续两次校验失败后抛出 ValueError。"""
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.return_value = {
        "raw": AIMessage(content="invalid"),
        "parsed": None,
        "parsing_error": ValueError("schema mismatch"),
    }
    mock_model.with_structured_output.return_value = structured

    with pytest.raises(ValueError, match="LLM 结构化输出经过重试后仍无法通过校验"):
        generate_structured_output(
            system_prompt="sys",
            user_prompt="prompt",
            response_model=DebateMemo,
            model=mock_model,
        )
    assert structured.invoke.call_count == 2


def test_chat_completion_retries_on_empty_content():
    """验证文本生成返回空串时自动重试一次。"""
    mock_model = MagicMock()
    mock_model.invoke.side_effect = [
        SimpleNamespace(content=""),
        SimpleNamespace(content="分析文本结果"),
    ]

    result = chat_completion("sys", "usr", model=mock_model)
    assert result == "分析文本结果"
    assert mock_model.invoke.call_count == 2


def test_generate_structured_output_reports_truncated_tool_call_and_retries():
    """验证 tool_calls 截断且 parsing_error 为空时反馈明确错误并重试。"""
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = [
        {
            "raw": AIMessage(
                content="",
                invalid_tool_calls=[{"name": "DebateMemo", "args": "{truncated", "id": "c1", "error": "EOF"}],
                response_metadata={"finish_reason": "length"},
            ),
            "parsed": None,
            "parsing_error": None,
        },
        {
            "raw": AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "DebateMemo",
                        "args": {
                            "stock_code": "600036",
                            "bullish_arguments": ["盈利稳健"],
                            "bearish_arguments": ["估值波动"],
                            "dominant_side": "BALANCED",
                            "debate_verdict": "多空均衡。",
                        },
                        "id": "c2",
                        "type": "tool_call",
                    }
                ],
            ),
            "parsed": None,
            "parsing_error": None,
        },
    ]
    mock_model.with_structured_output.return_value = structured

    memo = generate_structured_output(
        system_prompt="sys",
        user_prompt="【标的代码】: 600036",
        response_model=DebateMemo,
        model=mock_model,
    )

    assert memo.dominant_side == "BALANCED"
    assert structured.invoke.call_count == 2
    retry_prompt = structured.invoke.call_args_list[1].args[0][1].content
    assert "finish_reason=length" in retry_prompt
    assert "invalid_tool_calls=True" in retry_prompt


def test_generate_structured_output_retry_includes_previous_tool_args():
    """验证校验失败触发重试时在反馈中附带上一次的原始工具调用参数，便于就地补齐字段。"""
    mock_model = MagicMock()
    structured = MagicMock()
    structured.invoke.side_effect = [
        {
            "raw": AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "FinalArbitrationDecision",
                        "args": {
                            "stock_code": "300308",
                            "current_price": 525.45,
                            "rating": "BUY",
                            "entry_price_low": 495.0,
                            "entry_price_high": 512.0,
                            "stop_loss_price": 478.0,
                            "recommended_position_pct": 12.0,
                            "executive_summary": "回踩介入，目标看至610元",
                        },
                        "id": "call_1",
                        "type": "tool_call",
                    }
                ],
            ),
            "parsed": None,
            "parsing_error": None,
        },
        {
            "raw": AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "FinalArbitrationDecision",
                        "args": {
                            "stock_code": "300308",
                            "current_price": 525.45,
                            "rating": "BUY",
                            "entry_price_low": 495.0,
                            "entry_price_high": 512.0,
                            "stop_loss_price": 478.0,
                            "target_profit_price": 610.0,
                            "recommended_position_pct": 12.0,
                            "executive_summary": "回踩介入，目标看至610元",
                        },
                        "id": "call_2",
                        "type": "tool_call",
                    }
                ],
            ),
            "parsed": None,
            "parsing_error": None,
        },
    ]
    mock_model.with_structured_output.return_value = structured

    decision = generate_structured_output(
        system_prompt="sys",
        user_prompt="【标的代码】: 300308",
        response_model=FinalArbitrationDecision,
        model=mock_model,
        validation_context={"stock_code": "300308", "current_price": 525.45, "is_holding": False},
    )

    assert decision.target_profit_price == 610.0
    assert structured.invoke.call_count == 2
    retry_prompt = structured.invoke.call_args_list[1].args[0][1].content
    assert "target_profit_price" in retry_prompt
    assert "495.0" in retry_prompt
    assert "回踩介入，目标看至610元" in retry_prompt


def test_reasoning_chat_openai_preserves_reasoning_content(monkeypatch):
    """验证模型层透传非流式与流式响应中的 reasoning_content / reasoning 字段。"""
    from fin_arbiter.core import llm as llm_module

    monkeypatch.setattr(llm_module.settings, "openai_api_key", "test-api-key")
    monkeypatch.setattr(llm_module.settings, "quick_model", "deepseek-reasoner")
    model = get_chat_model()
    assert isinstance(model, ChatOpenAI)

    chat_res = model._create_chat_result(
        {
            "model": "deepseek-reasoner",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "最终结论",
                        "reasoning_content": "逐步核对财报增速",
                    },
                }
            ],
        }
    )
    msg = chat_res.generations[0].message
    assert isinstance(msg, AIMessage)
    assert msg.additional_kwargs["reasoning_content"] == "逐步核对财报增速"

    gen_chunk = model._convert_chunk_to_generation_chunk(
        {
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": "", "reasoning": "流式思考片段"},
                    "finish_reason": None,
                }
            ]
        },
        AIMessageChunk,
        None,
    )
    assert gen_chunk is not None
    assert gen_chunk.message.additional_kwargs["reasoning_content"] == "流式思考片段"
