"""LLM 统一客户端与结构化生成模块。"""

import json
import re
from typing import Any

from openai import OpenAI
from pydantic import BaseModel

from fin_arbiter.core.config import settings


def get_llm_client() -> OpenAI:
    """获取 OpenAI 兼容 API 客户端。"""
    kwargs: dict[str, Any] = {"timeout": 120.0}
    if settings.openai_api_key:
        kwargs["api_key"] = settings.openai_api_key
    if settings.openai_api_base:
        kwargs["base_url"] = settings.openai_api_base
    return OpenAI(**kwargs)


def extract_json_block(text: str) -> str:
    """从大模型回复中提取 JSON 代码块或纯 JSON 文本。"""
    text = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text)
    if match:
        return match.group(1).strip()
    return text


def generate_structured_output[T: BaseModel](
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    model_name: str | None = None,
    client: OpenAI | None = None,
    temperature: float = 0.2,
) -> T:
    """调用 LLM 并结构化反序列化为指定 Pydantic 模型。"""
    cli = client or get_llm_client()
    mdl = model_name or settings.quick_model
    if not mdl:
        raise ValueError("未指定模型名称，请在 .env 中配置 QUICK_MODEL_NAME 或在调用时显式指定")

    schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    enforced_system = (
        f"{system_prompt}\n\n"
        "【输出契约要求】\n"
        "按以下 JSON Schema 输出纯 JSON 对象:\n"
        f"{schema_json}"
    )

    resp = cli.chat.completions.create(
        model=mdl,
        temperature=temperature,
        messages=[
            {"role": "system", "content": enforced_system},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    cleaned = extract_json_block(content)
    return response_model.model_validate_json(cleaned)


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    model_name: str | None = None,
    client: OpenAI | None = None,
    temperature: float = 0.3,
) -> str:
    """调用 LLM 进行自由文本生成。"""
    cli = client or get_llm_client()
    mdl = model_name or settings.quick_model
    if not mdl:
        raise ValueError("未指定模型名称，请在 .env 中配置 QUICK_MODEL_NAME 或在调用时显式指定")

    resp = cli.chat.completions.create(
        model=mdl,
        temperature=temperature,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content or ""
