"""可选 Langfuse LLM 链路可观测性适配模块。

未配置 Langfuse 密钥时保持零开销；接入失败或上报异常时静默降级，不阻断主研究链路。
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from fin_arbiter.core.config import register_settings_listener, settings

logger = logging.getLogger(__name__)

_client_lock = threading.Lock()
_langfuse_client: Any | None = None
_langfuse_init_key: tuple[str, str, str] | None = None


def is_langfuse_enabled() -> bool:
    """当且仅当 Langfuse 公钥与私钥均已配置时启用可观测性上报。"""
    return bool(settings.langfuse_public_key.strip() and settings.langfuse_secret_key.strip())


def reset_langfuse_client() -> None:
    """清空缓存的 Langfuse 客户端实例，供测试环境隔离使用。"""
    global _langfuse_client, _langfuse_init_key
    with _client_lock:
        _langfuse_client = None
        _langfuse_init_key = None


def get_langfuse_client() -> Any | None:
    """获取或惰性初始化进程级 Langfuse 客户端单例；未启用或失败时返回 None。"""
    global _langfuse_client, _langfuse_init_key
    if not is_langfuse_enabled():
        return None

    public_key = settings.langfuse_public_key.strip()
    secret_key = settings.langfuse_secret_key.strip()
    host = settings.langfuse_host.strip()
    key = (public_key, secret_key, host)

    with _client_lock:
        if _langfuse_client is not None and _langfuse_init_key == key:
            return _langfuse_client
        try:
            from langfuse import Langfuse

            kwargs: dict[str, Any] = {
                "public_key": public_key,
                "secret_key": secret_key,
            }
            if host:
                kwargs["base_url"] = host
            client = Langfuse(**kwargs)
        except Exception as exc:
            logger.warning("Langfuse 客户端初始化失败，已降级关闭链路追踪: %s", exc)
            return None

        _langfuse_client = client
        _langfuse_init_key = key
        return client


def create_langfuse_callback() -> Any | None:
    """创建与当前客户端关联的 LangChain CallbackHandler；未启用或失败时返回 None。"""
    if get_langfuse_client() is None:
        return None
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler(public_key=settings.langfuse_public_key.strip())
    except Exception as exc:
        logger.warning("创建 Langfuse LangChain 回调处理器失败，已静默跳过: %s", exc)
        return None


def _dedup_callbacks(sources: Sequence[Any]) -> list[Any]:
    seen_ids: set[int] = set()
    merged: list[Any] = []
    for cb in sources:
        if cb is None:
            continue
        cb_id = id(cb)
        if cb_id in seen_ids:
            continue
        seen_ids.add(cb_id)
        merged.append(cb)
    return merged


def _dedup_tags(parts: Sequence[str | None]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for raw in parts:
        if not raw:
            continue
        tag = str(raw).strip()
        if tag and tag not in seen:
            seen.add(tag)
            result.append(tag)
    return result


def build_langchain_config(
    base_config: Mapping[str, Any] | None = None,
    *,
    stock_code: str | None = None,
    stage: str | None = None,
    tags: Sequence[str] | None = None,
) -> dict[str, Any]:
    """为 LangChain / LangGraph 调用注入当前上下文回调与追踪元数据。

    当无任何活跃回调时直接返回浅拷贝后的基础配置，避免向轻量测试替身注入额外参数。
    """
    from fin_arbiter.core.execution import (
        get_current_execution_context,
        get_current_execution_stage,
    )

    config: dict[str, Any] = dict(base_config) if base_config is not None else {}
    ctx = get_current_execution_context()

    raw_callbacks: list[Any] = []
    existing_callbacks = config.get("callbacks")
    if isinstance(existing_callbacks, Sequence) and not isinstance(existing_callbacks, (str, bytes)):
        raw_callbacks.extend(existing_callbacks)
    if ctx is not None and ctx.callbacks:
        raw_callbacks.extend(ctx.callbacks)

    merged_callbacks = _dedup_callbacks(raw_callbacks)
    if not merged_callbacks:
        return config

    config["callbacks"] = merged_callbacks
    raw_meta = config.get("metadata")
    metadata: dict[str, Any] = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}

    if ctx is not None:
        session_id = ctx.session_id or str(ctx.task_id)
        metadata.setdefault("langfuse_session_id", session_id)
        metadata.setdefault("fin_arbiter_task_id", str(ctx.task_id))

    resolved_stage = stage or get_current_execution_stage()
    if stage:
        metadata["stage"] = stage
    elif resolved_stage:
        metadata.setdefault("stage", resolved_stage)

    if stock_code:
        metadata["stock_code"] = stock_code

    existing_tags = metadata.get("langfuse_tags")
    tag_candidates: list[str | None] = []
    if isinstance(existing_tags, Sequence) and not isinstance(existing_tags, (str, bytes)):
        tag_candidates.extend(str(item) for item in existing_tags)
    tag_candidates.append(resolved_stage)
    if tags:
        tag_candidates.extend(tags)
    if stock_code:
        tag_candidates.append(f"stock:{stock_code}")

    merged_tags = _dedup_tags(tag_candidates)
    if merged_tags:
        metadata["langfuse_tags"] = merged_tags

    config["metadata"] = metadata
    return config


def flush_langfuse_async() -> None:
    """在守护线程中异步刷新已缓冲的 Langfuse 追踪事件，不阻塞调用方。"""
    with _client_lock:
        client = _langfuse_client
    if client is None:
        return

    def _do_flush() -> None:
        try:
            client.flush()
        except Exception as exc:
            logger.warning("Langfuse 异步 flush 异常，已忽略: %s", exc)

    thread = threading.Thread(target=_do_flush, name="langfuse-flush", daemon=True)
    thread.start()


def shutdown_langfuse() -> None:
    """在应用停机阶段刷新并关闭 Langfuse 客户端单例。"""
    global _langfuse_client, _langfuse_init_key
    with _client_lock:
        client = _langfuse_client
        _langfuse_client = None
        _langfuse_init_key = None
    if client is None:
        return

    try:
        if hasattr(client, "shutdown"):
            client.shutdown()
        elif hasattr(client, "flush"):
            client.flush()
    except Exception as exc:
        logger.warning("Langfuse 关闭清理异常，已忽略: %s", exc)


register_settings_listener(reset_langfuse_client)
