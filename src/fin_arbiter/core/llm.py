"""LLM 统一客户端与结构化生成模块。"""

import contextlib
import json
import re
from typing import Any

from openai import OpenAI
from pydantic import BaseModel

from fin_arbiter.core.config import settings


def get_llm_client() -> OpenAI:
    """获取 OpenAI 兼容 API 客户端。"""
    kwargs: dict[str, Any] = {"timeout": 300.0}
    if settings.openai_api_key:
        kwargs["api_key"] = settings.openai_api_key
    if settings.openai_api_base:
        kwargs["base_url"] = settings.openai_api_base
    return OpenAI(**kwargs)


def extract_json_block(text: str) -> str:
    """从大模型回复中提取 JSON 代码块或纯 JSON 文本。"""
    cleaned = text.strip()
    match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if match:
        return match.group(1).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    start = cleaned.find("{")
    if start != -1:
        end = cleaned.rfind("}")
        if end != -1 and end > start:
            return cleaned[start : end + 1].strip()
        return cleaned[start:].strip()
    return cleaned


def repair_json(text: str) -> str:
    """修复截断或语法不完整的 JSON 文本。"""
    cleaned = extract_json_block(text)
    start = cleaned.find("{")
    if start == -1:
        return cleaned
    cand = cleaned[start:].strip()

    end = cand.rfind("}")
    if end != -1:
        attempt = cand[: end + 1]
        cleaned_attempt = re.sub(r",\s*([\]}])", r"\1", attempt)
        with contextlib.suppress(Exception):
            json.loads(cleaned_attempt, strict=False)
            return cleaned_attempt

    in_string = False
    escape = False
    stack: list[str] = []
    chars: list[str] = []

    for ch in cand:
        if escape:
            escape = False
            chars.append(ch)
            continue
        if ch == "\\":
            escape = True
            chars.append(ch)
            continue
        if ch == '"':
            in_string = not in_string
            chars.append(ch)
            continue
        if in_string:
            chars.append(ch)
            continue

        if ch in "{[":
            stack.append(ch)
            chars.append(ch)
        elif ch in "}]":
            if stack:
                top = stack[-1]
                if (ch == "}" and top == "{") or (ch == "]" and top == "["):
                    stack.pop()
                    chars.append(ch)
        else:
            chars.append(ch)

    repaired = "".join(chars).rstrip()
    if in_string:
        repaired += '"'

    if re.search(r':\s*"?[^"]*$', repaired):
        repaired = re.sub(r',?\s*"[^"]*"\s*:\s*"?[^"]*$', "", repaired)

    repaired = re.sub(r"[,:\s]+$", "", repaired)

    closing_map = {"{": "}", "[": "]"}
    while stack:
        open_bracket = stack.pop()
        repaired = re.sub(r",\s*$", "", repaired)
        repaired += closing_map[open_bracket]

    return re.sub(r",\s*([\]}])", r"\1", repaired)


def _safe_parse_json(text: str) -> dict[str, Any] | None:
    """尝试以标准和自动修复两种方式反序列化 JSON。"""
    for candidate in (extract_json_block(text), repair_json(text)):
        with contextlib.suppress(Exception):
            res = json.loads(candidate, strict=False)
            if isinstance(res, dict):
                return res
    return None


def generate_structured_output[T: BaseModel](
    system_prompt: str,
    user_prompt: str,
    response_model: type[T],
    model_name: str | None = None,
    client: OpenAI | None = None,
    temperature: float = 0.2,
    max_tokens: int = 8192,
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
    content = resp.choices[0].message.content or ""

    def _prepare_and_validate(raw_content: str) -> tuple[T | None, Any]:
        parsed = _safe_parse_json(raw_content)
        if not parsed or not isinstance(parsed, dict):
            return None, "JSON 解析失败或内容非有效字典"

        if "properties" in parsed and isinstance(parsed["properties"], dict):
            parsed = parsed["properties"]
        elif response_model.__name__ in parsed and isinstance(parsed[response_model.__name__], dict):
            parsed = parsed[response_model.__name__]
        elif not any(f in parsed for f in fields_list):
            for val in parsed.values():
                if isinstance(val, dict) and any(f in val for f in fields_list):
                    parsed = val
                    break

        if "stock_code" in fields_list and "stock_code" not in parsed:
            code_match = re.search(r"【标的代码】[:：\s]*(\w+)", user_prompt)
            if code_match:
                parsed["stock_code"] = code_match.group(1)

        if "summary" in fields_list and ("summary" not in parsed or not parsed["summary"]):
            for cand in ("overall_summary", "conclusion", "analysis_summary", "verdict"):
                if parsed.get(cand):
                    parsed["summary"] = parsed[cand]
                    break
            if "summary" not in parsed or not parsed["summary"]:
                text_vals = [
                    str(v)
                    for k, v in parsed.items()
                    if isinstance(v, str) and len(v) > 10 and k not in ("stock_code", "trade_date", "as_of_date")
                ]
                parsed["summary"] = text_vals[0] if text_vals else "研报客观解读综合总结"

        try:
            return response_model.model_validate(parsed), None
        except Exception as exc:
            return None, exc

    model_obj, err = _prepare_and_validate(content)
    if model_obj is not None:
        return model_obj

    # 首次响应无法解析、截断缺字段或校验失败时进行二次重试
    retry_prompt = (
        f"{user_prompt}\n\n"
        f"【输出格式错误反馈】\n"
        f"上一次生成未通过校验，错误原因: {err}。\n"
        "请务必输出完整且合法的纯 JSON 对象，以 '{' 开头，以 '}' 结尾。\n"
        f"必须直接包含全部必需字段: {json.dumps(fields_list, ensure_ascii=False)}。\n"
        "每条论据控制在 50—80 字，完整输出所有字段。"
    )
    retry_resp = cli.chat.completions.create(
        model=mdl,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": enforced_system},
            {"role": "user", "content": retry_prompt},
        ],
    )
    content = retry_resp.choices[0].message.content or "{}"
    model_obj, err = _prepare_and_validate(content)
    if model_obj is not None:
        return model_obj

    raise ValueError(f"大模型返回内容未能通过 {response_model.__name__} 结构化校验 ({err}): {content[:300]}")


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
    content = resp.choices[0].message.content or ""

    # 若响应内容为空，进行一次自动重试
    if not content.strip():
        retry_resp = cli.chat.completions.create(
            model=mdl,
            temperature=temperature,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        content = retry_resp.choices[0].message.content or ""

    return content

