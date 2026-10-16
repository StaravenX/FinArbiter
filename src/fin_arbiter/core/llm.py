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
    max_tokens: int = 4096,
) -> T:
    """调用 LLM 并结构化反序列化为指定 Pydantic 模型。"""
    cli = client or get_llm_client()
    mdl = model_name or settings.quick_model
    if not mdl:
        raise ValueError("未指定模型名称，请在 .env 中配置 QUICK_MODEL_NAME 或在调用时显式指定")

    schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    fields_list = list(response_model.model_fields.keys())
    enforced_system = (
        f"{system_prompt}\n\n"
        "【输出契约要求】\n"
        "输出纯 JSON 对象。\n"
        f"根对象直接包含以下字段: {json.dumps(fields_list, ensure_ascii=False)}。\n"
        f"完整 Schema 规范如下:\n{schema_json}"
    )

    resp = cli.chat.completions.create(
        model=mdl,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": enforced_system},
            {"role": "user", "content": user_prompt},
        ],
    )
    content = resp.choices[0].message.content or "{}"
    cleaned = extract_json_block(content)

    data = json.loads(cleaned)
    if isinstance(data, dict) and "properties" in data and isinstance(data["properties"], dict):
        data = data["properties"]

    return response_model.model_validate(data)


def chat_completion(
    system_prompt: str,
    user_prompt: str,
    model_name: str | None = None,
    client: OpenAI | None = None,
    temperature: float = 0.3,
    max_tokens: int = 8192,
) -> str:
    """调用 LLM 进行自由文本生成。"""
    cli = client or get_llm_client()
    mdl = model_name or settings.quick_model
    if not mdl:
        raise ValueError("未指定模型名称，请在 .env 中配置 QUICK_MODEL_NAME 或在调用时显式指定")

    resp = cli.chat.completions.create(
        model=mdl,
        temperature=temperature,
        max_tokens=max_tokens,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return resp.choices[0].message.content or ""
