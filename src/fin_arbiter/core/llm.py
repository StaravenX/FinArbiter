"""LLM 统一模型配置与结构化生成模块。"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from fin_arbiter.core.config import settings
from fin_arbiter.core.execution import ExecutionControlSignal, get_current_execution_context
from fin_arbiter.core.observability import build_langchain_config

DEFAULT_LLM_TIMEOUT = 120.0


def _extract_reasoning_field(payload: Any) -> str:
    """从 OpenAI 兼容消息或增量 delta 中提取推理文本。"""
    if payload is None:
        return ""
    if isinstance(payload, Mapping):
        value = payload.get("reasoning_content") or payload.get("reasoning")
    else:
        value = getattr(payload, "reasoning_content", None) or getattr(payload, "reasoning", None)
    return value if isinstance(value, str) else ""


class _ReasoningChatOpenAI(ChatOpenAI):
    """透传 OpenAI 兼容接口扩展推理字段（reasoning_content / reasoning）的 ChatOpenAI 子类。"""

    def _create_chat_result(
        self,
        response: dict[str, Any] | Any,
        generation_info: dict[str, Any] | None = None,
    ) -> ChatResult:
        result = super()._create_chat_result(response, generation_info=generation_info)
        raw_choices = (
            response.get("choices") if isinstance(response, Mapping) else getattr(response, "choices", None)
        ) or []
        for gen, choice in zip(result.generations, raw_choices, strict=False):
            raw_msg = (
                choice.get("message") if isinstance(choice, Mapping) else getattr(choice, "message", None)
            )
            if (reasoning := _extract_reasoning_field(raw_msg)) and isinstance(gen.message, AIMessage):
                gen.message.additional_kwargs["reasoning_content"] = reasoning
        return result

    def _convert_chunk_to_generation_chunk(
        self,
        chunk: dict[str, Any],
        default_chunk_class: type[Any],
        base_generation_info: dict[str, Any] | None,
    ) -> ChatGenerationChunk | None:
        gen_chunk = super()._convert_chunk_to_generation_chunk(
            chunk, default_chunk_class, base_generation_info
        )
        if gen_chunk is None or not isinstance(chunk, Mapping):
            return gen_chunk
        choices = chunk.get("choices") or (chunk.get("chunk") or {}).get("choices") or []
        if not choices:
            return gen_chunk
        first = choices[0]
        delta = first.get("delta") if isinstance(first, Mapping) else getattr(first, "delta", None)
        if reasoning := _extract_reasoning_field(delta):
            gen_chunk.message.additional_kwargs["reasoning_content"] = reasoning
        return gen_chunk


def get_chat_model(
    model_name: str | None = None,
    *,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    timeout: float = DEFAULT_LLM_TIMEOUT,
    max_retries: int | None = None,
) -> ChatOpenAI:
    """构造统一超时与凭证的 ChatOpenAI 实例。"""
    mdl = model_name or settings.quick_model
    if not mdl:
        raise ValueError("未指定模型名称，请在 .env 中配置 QUICK_MODEL_NAME 或在调用时显式指定")

    ctx = get_current_execution_context()
    effective_timeout = timeout
    use_deep_creds = bool(settings.deep_model and mdl == settings.deep_model)
    resolved_api_key = (
        (settings.deep_api_key or settings.openai_api_key)
        if use_deep_creds
        else settings.openai_api_key
    )
    resolved_base_url = (
        (settings.deep_api_base or settings.openai_api_base)
        if use_deep_creds
        else settings.openai_api_base
    )
    kwargs: dict[str, Any] = {
        "model": mdl,
        "api_key": resolved_api_key or "EMPTY_API_KEY",
        "temperature": temperature,
    }
    if max_retries is not None:
        kwargs["max_retries"] = max_retries
    if ctx is not None and ctx.enforce_budget:
        rem = ctx.remaining_timeout()
        if rem is not None:
            effective_timeout = min(timeout, rem)
        if max_retries is None:
            # 在预算受控模式下由调用层显式管理重试，防止底层 SDK 静默绕过计数
            kwargs["max_retries"] = 0
    kwargs["timeout"] = effective_timeout
    if resolved_base_url:
        kwargs["base_url"] = resolved_base_url
    resolved_reasoning_effort = (
        settings.deep_reasoning_effort if use_deep_creds else settings.quick_reasoning_effort
    ).strip()
    if resolved_reasoning_effort:
        kwargs["reasoning_effort"] = resolved_reasoning_effort
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    return _ReasoningChatOpenAI(**kwargs)


def _extract_raw_tool_args(raw_msg: Any) -> dict[str, Any] | None:
    """从 AIMessage.tool_calls 中提取原始参数字典。"""
    tool_calls = getattr(raw_msg, "tool_calls", None)
    if isinstance(tool_calls, list) and tool_calls:
        args = tool_calls[0].get("args") if isinstance(tool_calls[0], dict) else None
        if isinstance(args, dict):
            return dict(args)
    return None


def _fill_missing_defaults(
    data: dict[str, Any],
    response_model: type[BaseModel],
    user_prompt: str,
) -> dict[str, Any]:
    """为缺失的标的代码或摘要字段补充兜底值，减少模型遗漏导致的校验波动。"""
    filled = dict(data)
    fields = response_model.model_fields
    if "stock_code" in fields and not filled.get("stock_code"):
        code_match = re.search(r"【标的代码】[:：\s]*(\w+)", user_prompt)
        filled["stock_code"] = code_match.group(1) if code_match else "UNKNOWN"
    if "summary" in fields and not filled.get("summary"):
        for cand in ("overall_summary", "conclusion", "analysis_summary", "verdict"):
            if filled.get(cand):
                filled["summary"] = filled[cand]
                break
        if not filled.get("summary"):
            text_vals = [
                str(v)
                for k, v in filled.items()
                if isinstance(v, str)
                and len(v) > 10
                and k not in ("stock_code", "trade_date", "as_of_date")
            ]
            filled["summary"] = text_vals[0] if text_vals else "基于量化指标生成的结构化解析结果。"
    return filled


def _validate_structured_result[T: BaseModel](
    result: Any,
    response_model: type[T],
    user_prompt: str,
    validation_context: dict[str, Any] | None,
) -> T:
    """校验 with_structured_output 返回结果并透传 validation_context。"""
    parsed = result
    if isinstance(result, dict) and {"raw", "parsed", "parsing_error"} <= result.keys():
        raw_msg = result.get("raw")
        raw_args = _extract_raw_tool_args(raw_msg)
        if raw_args is not None:
            payload = _fill_missing_defaults(raw_args, response_model, user_prompt)
            return response_model.model_validate(payload, context=validation_context)
        parsed = result.get("parsed")
        if result.get("parsing_error") is not None:
            raise ValueError(result["parsing_error"])
        if parsed is None:
            meta = getattr(raw_msg, "response_metadata", None) or {}
            finish_reason = meta.get("finish_reason") if isinstance(meta, dict) else None
            has_invalid = bool(getattr(raw_msg, "invalid_tool_calls", None))
            raise ValueError(
                f"模型未返回有效结构化工具调用 (finish_reason={finish_reason}, invalid_tool_calls={has_invalid})，请精简字段内容后重试"
            )

    payload: dict[str, Any] | None = None
    if isinstance(parsed, BaseModel):
        if isinstance(parsed, response_model) and validation_context is None:
            return parsed
        payload = parsed.model_dump()
    elif isinstance(parsed, dict):
        payload = parsed

    if payload is not None:
        filled = _fill_missing_defaults(payload, response_model, user_prompt)
        return response_model.model_validate(filled, context=validation_context)

    raise ValueError(f"结构化输出返回类型不受支持: {type(result).__name__}")


def generate_structured_output[T: BaseModel](
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    model_name: str | None = None,
    temperature: float = 0.2,
    max_tokens: int | None = None,
    model: BaseChatModel | ChatOpenAI | Any | None = None,
    validation_context: dict[str, Any] | None = None,
    image_urls: list[str] | None = None,
) -> T:
    """使用 function calling 生成并校验 Pydantic 结构化输出，失败时反馈错误重试一次。"""
    llm = model or get_chat_model(
        model_name=model_name or settings.quick_model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    structured_llm = llm.with_structured_output(
        response_model,
        method="function_calling",
        include_raw=True,
    )

    def _build_user_content(text: str) -> str | list[dict[str, Any]]:
        if not image_urls:
            return text
        blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
        for url in image_urls:
            blocks.append({"type": "image_url", "image_url": {"url": url}})
        return blocks

    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=_build_user_content(user_prompt)),
    ]

    last_error: Exception | None = None
    ctx = get_current_execution_context()
    config = build_langchain_config()
    for attempt in range(2):
        raw_args: dict[str, Any] | None = None
        try:
            if ctx is not None:
                ctx.remaining_timeout()
                ctx.reserve_model_call(retrying=(attempt > 0))
            result = (
                structured_llm.invoke(messages, config=config)
                if config
                else structured_llm.invoke(messages)
            )
            raw_msg = result.get("raw") if isinstance(result, dict) else result
            if ctx is not None:
                ctx.record_model_usage(
                    messages=messages,
                    raw_response=raw_msg,
                    retrying=(attempt > 0),
                )
            if isinstance(result, dict):
                raw_args = _extract_raw_tool_args(raw_msg)
            return _validate_structured_result(
                result,
                response_model=response_model,
                user_prompt=user_prompt,
                validation_context=validation_context,
            )
        except ExecutionControlSignal:
            raise
        except Exception as exc:
            if isinstance(exc, TimeoutError) or type(exc).__name__ in {
                "APITimeoutError",
                "ReadTimeout",
                "ConnectTimeout",
                "TimeoutException",
            }:
                raise
            last_error = exc
            if attempt == 0:
                prev_hint = ""
                if raw_args is not None:
                    prev_json = json.dumps(raw_args, ensure_ascii=False)
                    prev_hint = (
                        f"上一次生成的工具参数: {prev_json}\n"
                        "请在保留已生成有效字段的基础上补齐或修正上述报错指出的字段后再重新调用工具。\n"
                    )
                messages = [
                    SystemMessage(content=system_prompt),
                    HumanMessage(
                        content=_build_user_content(
                            f"{user_prompt}\n\n"
                            f"【输出格式校验错误反馈】\n"
                            f"上一次生成未通过校验: {exc}。\n"
                            f"{prev_hint}"
                            "请严格遵循结构化输出字段类型与约束重新生成完整结果。"
                        )
                    ),
                ]

    raise ValueError(f"LLM 结构化输出经过重试后仍无法通过校验 ({response_model.__name__}): {last_error}")


def _extract_message_text(response: Any) -> str:
    """从 ChatOpenAI 响应中提取纯文本内容。"""
    if isinstance(response, str):
        return response
    if isinstance(response, AIMessage) or hasattr(response, "content"):
        content = getattr(response, "content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = [
                item if isinstance(item, str) else item.get("text", "")
                for item in content
                if isinstance(item, str) or (isinstance(item, dict) and isinstance(item.get("text"), str))
            ]
            return "\n".join(parts)
    return str(response or "")


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    model_name: str | None = None,
    temperature: float = 0.3,
    max_tokens: int | None = None,
    model: BaseChatModel | ChatOpenAI | Any | None = None,
) -> str:
    """通过 ChatOpenAI 进行文本对话生成，空输出时自动重试一次。"""
    llm = model or get_chat_model(
        model_name=model_name or settings.quick_model,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    messages: list[BaseMessage] = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_prompt),
    ]
    ctx = get_current_execution_context()
    config = build_langchain_config()
    if ctx is not None:
        ctx.remaining_timeout()
        ctx.reserve_model_call(retrying=False)
    response = llm.invoke(messages, config=config) if config else llm.invoke(messages)
    if ctx is not None:
        ctx.record_model_usage(messages=messages, raw_response=response, retrying=False)
    content = _extract_message_text(response)
    if not content.strip():
        if ctx is not None:
            ctx.remaining_timeout()
            ctx.reserve_model_call(retrying=True)
        response = llm.invoke(messages, config=config) if config else llm.invoke(messages)
        if ctx is not None:
            ctx.record_model_usage(messages=messages, raw_response=response, retrying=True)
        content = _extract_message_text(response)
    return content
