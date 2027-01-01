"""配置管理与运行时热生效模块。

配置读取优先级：数据库运行时配置 (app_settings) > 环境变量 > 默认值。
"""

from __future__ import annotations

import functools
import logging
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from threading import RLock
from typing import TYPE_CHECKING, Any, Literal

import requests
from dotenv import load_dotenv

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

load_dotenv()

# 国内金融数据接口直连配置
os.environ.setdefault("NO_PROXY", "*")

DEFAULT_HTTP_TIMEOUT = 20.0
logger = logging.getLogger(__name__)


def _install_default_requests_timeout() -> None:
    """为未显式指定 timeout 的 requests 调用注入默认超时，防止第三方数据源无限挂起。"""
    orig_request = requests.Session.request
    if getattr(orig_request, "_fin_arbiter_default_timeout", False):
        return

    @functools.wraps(orig_request)
    def _request_with_timeout(
        self: requests.Session,
        method: str | bytes,
        url: str | bytes,
        *args: Any,
        **kwargs: Any,
    ) -> requests.Response:
        if kwargs.get("timeout") is None:
            kwargs["timeout"] = DEFAULT_HTTP_TIMEOUT
        return orig_request(self, method, url, *args, **kwargs)

    _request_with_timeout._fin_arbiter_default_timeout = True  # type: ignore[attr-defined]
    requests.Session.request = _request_with_timeout  # type: ignore[method-assign]


_install_default_requests_timeout()

SettingKind = Literal["str", "optional_str", "int", "bool"]
SettingSource = Literal["db", "env", "default"]
_HHMM_RE = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


@dataclass(frozen=True)
class SettingSpec:
    """单项配置元数据定义。"""

    attr: str
    env_key: str
    default: Any
    kind: SettingKind = "str"
    secret: bool = False
    editable: bool = True
    group: str = "runtime"
    strip: bool = True
    min_value: int | None = None
    max_value: int | None = None
    fallback_env_keys: tuple[str, ...] = ()


SETTING_SPECS: tuple[SettingSpec, ...] = (
    # LLM 核心配置
    SettingSpec("openai_api_base", "OPENAI_API_BASE", None, kind="optional_str", group="llm"),
    SettingSpec("openai_api_key", "OPENAI_API_KEY", "", secret=True, group="llm"),
    SettingSpec("quick_model", "QUICK_MODEL_NAME", "", group="llm"),
    SettingSpec("quick_reasoning_effort", "QUICK_REASONING_EFFORT", "", group="llm"),
    SettingSpec("deep_model", "DEEP_MODEL_NAME", "", group="llm"),
    SettingSpec("deep_api_base", "DEEP_API_BASE", None, kind="optional_str", group="llm"),
    SettingSpec("deep_api_key", "DEEP_API_KEY", "", secret=True, group="llm"),
    SettingSpec("deep_reasoning_effort", "DEEP_REASONING_EFFORT", "", group="llm"),
    # 数据库与默认账户（DATABASE_URL 仅由启动环境决定，不开放运行时覆盖）
    SettingSpec(
        "database_url",
        "DATABASE_URL",
        None,
        kind="optional_str",
        secret=True,
        editable=False,
        group="runtime",
    ),
    SettingSpec(
        "portfolio_account_id",
        "PORTFOLIO_ACCOUNT_ID",
        None,
        kind="optional_str",
        group="runtime",
    ),
    SettingSpec(
        "max_single_position_pct",
        "MAX_SINGLE_POSITION_PCT",
        30,
        kind="int",
        min_value=5,
        max_value=100,
        group="runtime",
    ),
    # 推荐免费数据源
    SettingSpec(
        "ftshare_base_url",
        "FTSHARE_BASE_URL",
        "https://market.ft.tech/gateway/",
        group="data_sources",
    ),
    SettingSpec("ftshare_api_key", "FTSHARE_API_KEY", "", secret=True, group="data_sources"),
    SettingSpec(
        "hithink_base_url",
        "HITHINK_FINANCE_BASE_URL",
        "https://fuyao.aicubes.cn",
        group="data_sources",
    ),
    SettingSpec(
        "hithink_api_key",
        "HITHINK_FINANCE_API_KEY",
        "",
        secret=True,
        group="data_sources",
    ),
    # 通用全网扩展检索（高级选配）
    SettingSpec("web_search_provider", "WEB_SEARCH_PROVIDER", "", group="web_search"),
    SettingSpec("web_search_api_key", "WEB_SEARCH_API_KEY", "", secret=True, group="web_search"),
    SettingSpec("web_search_base_url", "WEB_SEARCH_BASE_URL", "", group="web_search"),
    # 计算与绘图沙箱（docker=强隔离容器，local=进程内子进程隔离，适用于全栈 Docker 容器内免 docker.sock 场景）
    SettingSpec(
        "sandbox_mode",
        "SANDBOX_MODE",
        "docker",
        group="sandbox",
    ),
    SettingSpec(
        "sandbox_docker_image",
        "SANDBOX_DOCKER_IMAGE",
        "fin-arbiter-sandbox:latest",
        group="sandbox",
    ),
    SettingSpec(
        "sandbox_timeout_seconds",
        "SANDBOX_TIMEOUT_SECONDS",
        30,
        kind="int",
        min_value=5,
        group="sandbox",
    ),
    SettingSpec("sandbox_memory_limit", "SANDBOX_MEMORY_LIMIT", "512m", group="sandbox"),
    SettingSpec("sandbox_cpu_limit", "SANDBOX_CPU_LIMIT", "1.0", group="sandbox"),
    SettingSpec(
        "sandbox_pids_limit",
        "SANDBOX_PIDS_LIMIT",
        64,
        kind="int",
        min_value=16,
        group="sandbox",
    ),
    SettingSpec(
        "sandbox_output_dir",
        "SANDBOX_OUTPUT_DIR",
        "charts/sandbox",
        editable=False,
        group="sandbox",
    ),
    # Playbook 全局反思准则与记忆策略
    SettingSpec(
        "playbook_distill_min_memories",
        "PLAYBOOK_DISTILL_MIN_MEMORIES",
        3,
        kind="int",
        min_value=1,
        max_value=20,
        group="evolution",
    ),
    SettingSpec(
        "playbook_distill_max_memories",
        "PLAYBOOK_DISTILL_MAX_MEMORIES",
        15,
        kind="int",
        min_value=1,
        max_value=50,
        group="evolution",
    ),
    SettingSpec(
        "playbook_max_active_rules",
        "PLAYBOOK_MAX_ACTIVE_RULES",
        8,
        kind="int",
        min_value=1,
        max_value=30,
        group="evolution",
    ),
    SettingSpec(
        "playbook_prompt_max_chars",
        "PLAYBOOK_PROMPT_MAX_CHARS",
        1600,
        kind="int",
        min_value=200,
        max_value=8000,
        group="evolution",
    ),
    SettingSpec(
        "memory_obs_days_short",
        "MEMORY_OBS_DAYS_SHORT",
        10,
        kind="int",
        min_value=1,
        max_value=250,
        group="evolution",
    ),
    SettingSpec(
        "memory_obs_days_medium",
        "MEMORY_OBS_DAYS_MEDIUM",
        30,
        kind="int",
        min_value=1,
        max_value=250,
        group="evolution",
    ),
    SettingSpec(
        "memory_obs_days_long",
        "MEMORY_OBS_DAYS_LONG",
        60,
        kind="int",
        min_value=1,
        max_value=250,
        group="evolution",
    ),
    SettingSpec(
        "memory_rag_max_items",
        "MEMORY_RAG_MAX_ITEMS",
        3,
        kind="int",
        min_value=1,
        max_value=10,
        group="evolution",
    ),
    # 每日盘后自动结算与进化调度
    SettingSpec(
        "auto_settle_enabled",
        "AUTO_SETTLE_ENABLED",
        True,
        kind="bool",
        group="evolution",
    ),
    SettingSpec(
        "auto_settle_time",
        "AUTO_SETTLE_TIME",
        "15:30",
        group="evolution",
    ),
    SettingSpec(
        "auto_settle_auto_approve",
        "AUTO_SETTLE_AUTO_APPROVE",
        False,
        kind="bool",
        group="evolution",
    ),
    # 混合语义反思记忆 RAG 可选 Embedding
    SettingSpec("embedding_model", "EMBEDDING_MODEL_NAME", "", group="embedding"),
    SettingSpec("embedding_api_base", "EMBEDDING_API_BASE", "", group="embedding"),
    SettingSpec("embedding_api_key", "EMBEDDING_API_KEY", "", secret=True, group="embedding"),
    # 上下文窗口预算与主控调度步数
    SettingSpec(
        "context_window_tokens",
        "CONTEXT_WINDOW_TOKENS",
        128000,
        kind="int",
        min_value=4096,
        group="runtime",
    ),
    SettingSpec(
        "max_dispatch_steps",
        "MAX_DISPATCH_STEPS",
        8,
        kind="int",
        min_value=1,
        group="runtime",
    ),
    # Langfuse 可选 LLM 链路可观测性
    SettingSpec("langfuse_public_key", "LANGFUSE_PUBLIC_KEY", "", group="langfuse"),
    SettingSpec("langfuse_secret_key", "LANGFUSE_SECRET_KEY", "", secret=True, group="langfuse"),
    SettingSpec(
        "langfuse_host",
        "LANGFUSE_HOST",
        "",
        group="langfuse",
        fallback_env_keys=("LANGFUSE_BASE_URL",),
    ),
)

SETTING_SPECS_BY_KEY: dict[str, SettingSpec] = {s.env_key: s for s in SETTING_SPECS}
SETTING_SPECS_BY_ATTR: dict[str, SettingSpec] = {s.attr: s for s in SETTING_SPECS}
EDITABLE_SETTING_KEYS: frozenset[str] = frozenset(
    s.env_key for s in SETTING_SPECS if s.editable
)

_runtime_lock = RLock()
_runtime_overrides: dict[str, str] = {}
_settings_version: int = 0
_change_listeners: list[Callable[[], None]] = []


def _parse_int(raw: str, default: int, min_value: int | None, max_value: int | None = None) -> int:
    text = raw.strip()
    if not text:
        return default
    try:
        val = int(text)
    except ValueError:
        return default
    if min_value is not None:
        val = max(min_value, val)
    if max_value is not None:
        val = min(max_value, val)
    return val


def _parse_bool(raw: str, default: bool) -> bool:
    text = raw.strip().lower()
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off"}:
        return False
    return default


def _convert_raw(spec: SettingSpec, raw: str) -> Any:
    if spec.kind == "int":
        return _parse_int(raw, int(spec.default), spec.min_value, spec.max_value)
    if spec.kind == "bool":
        return _parse_bool(raw, bool(spec.default))
    text = raw.strip() if spec.strip else raw
    if spec.kind == "optional_str":
        return text or None
    return text


def _read_env_raw(spec: SettingSpec) -> str | None:
    keys = (spec.env_key, *spec.fallback_env_keys)
    for k in keys:
        if k in os.environ:
            val = os.environ[k]
            if val.strip() or not spec.fallback_env_keys:
                return val
    return None


def resolve_setting_with_source(env_key: str) -> tuple[Any, SettingSource]:
    """按 DB 运行时配置 > 环境变量 > 默认值 顺序解析单项配置及其生效来源。"""
    spec = SETTING_SPECS_BY_KEY[env_key]
    with _runtime_lock:
        if spec.editable and env_key in _runtime_overrides:
            raw_db = _runtime_overrides[env_key]
            return _convert_raw(spec, raw_db), "db"
    raw_env = _read_env_raw(spec)
    if raw_env is not None:
        return _convert_raw(spec, raw_env), "env"
    return spec.default, "default"


def resolve_setting_value(env_key: str) -> Any:
    """返回配置项当前生效值。"""
    value, _ = resolve_setting_with_source(env_key)
    return value


def mask_secret(value: str | None) -> str:
    """对敏感密钥做前端展示脱敏。"""
    text = (value or "").strip()
    if not text:
        return ""
    if len(text) <= 8:
        return "****"
    return f"{text[:4]}****{text[-4:]}"


def is_masked_placeholder(value: str, current_raw: str) -> bool:
    """判断传入字符串是否为脱敏占位符，避免保存时把真实密钥覆盖成掩码。"""
    trimmed = value.strip()
    if not trimmed or "****" not in trimmed:
        return False
    return trimmed == mask_secret(current_raw) or trimmed == "****"


def get_settings_version() -> int:
    """返回运行时配置变更版本号，供缓存感知刷新。"""
    with _runtime_lock:
        return _settings_version


def register_settings_listener(callback: Callable[[], None]) -> None:
    """注册配置变更回调，当运行时配置更新时自动触发客户端缓存刷新。"""
    with _runtime_lock:
        if callback not in _change_listeners:
            _change_listeners.append(callback)


def _notify_listeners() -> None:
    with _runtime_lock:
        listeners = list(_change_listeners)
    for cb in listeners:
        try:
            cb()
        except Exception as exc:
            logger.warning("配置热更新回调执行异常: %s", exc)


def apply_runtime_overrides(
    values: Mapping[str, str],
    *,
    replace: bool = True,
) -> int:
    """更新内存中的数据库运行时配置覆盖层并通知下游客户端刷新。"""
    global _settings_version
    with _runtime_lock:
        if replace:
            _runtime_overrides.clear()
        for k, v in values.items():
            if k in EDITABLE_SETTING_KEYS:
                _runtime_overrides[k] = "" if v is None else str(v)
        _settings_version += 1
        version = _settings_version
    _notify_listeners()
    return version


def clear_runtime_overrides() -> None:
    """清空内存运行时配置覆盖（供测试环境隔离使用）。"""
    global _settings_version
    with _runtime_lock:
        _runtime_overrides.clear()
        _settings_version += 1
    _notify_listeners()


def load_runtime_settings_from_db(session: Session | None = None) -> dict[str, str]:
    """从数据库 app_settings 表加载全部运行时配置并刷新内存；数据库不可用时返回空字典。"""
    from sqlalchemy import select

    from fin_arbiter.core.models import AppSetting

    if session is not None:
        rows = session.execute(select(AppSetting.key, AppSetting.value)).all()
        loaded = {str(k): str(v) for k, v in rows if str(k) in EDITABLE_SETTING_KEYS}
        apply_runtime_overrides(loaded, replace=True)
        return loaded

    if not settings.database_url:
        return {}

    from fin_arbiter.core.database import get_session_factory

    try:
        factory = get_session_factory()
        with factory() as sess:
            rows = sess.execute(select(AppSetting.key, AppSetting.value)).all()
            loaded = {str(k): str(v) for k, v in rows if str(k) in EDITABLE_SETTING_KEYS}
    except Exception as exc:
        logger.warning("启动加载数据库运行时配置跳过: %s", exc)
        return {}

    apply_runtime_overrides(loaded, replace=True)
    return loaded


def save_runtime_settings_to_db(
    session: Session,
    updates: Mapping[str, str | None],
) -> dict[str, str]:
    """持久化运行时配置变更到 app_settings 表并立即刷新内存缓存。

    语义：
    - 传入 None：删除该键在数据库中的覆盖，恢复为环境变量或默认值；
    - 传入敏感项的脱敏占位符：保持当前值不变，跳过写入；
    - 传入其他字符串：写入/更新数据库覆盖层。
    """
    from sqlalchemy import select

    from fin_arbiter.core.models import AppSetting

    now = datetime.now(UTC)
    existing = {
        row.key: row
        for row in session.scalars(select(AppSetting)).all()
    }

    for key, raw_val in updates.items():
        if key not in EDITABLE_SETTING_KEYS:
            raise ValueError(f"不支持动态修改的配置项: {key}")
        spec = SETTING_SPECS_BY_KEY[key]

        if raw_val is None:
            if key in existing:
                session.delete(existing[key])
            continue

        val_str = str(raw_val).strip() if spec.strip else str(raw_val)
        if spec.secret:
            current_val = str(resolve_setting_value(key) or "")
            if is_masked_placeholder(val_str, current_val):
                continue

        if spec.kind == "int":
            if not val_str:
                if key in existing:
                    session.delete(existing[key])
                continue
            try:
                parsed = int(val_str)
            except ValueError as exc:
                raise ValueError(f"配置项 {key} 必须为整数") from exc
            if spec.min_value is not None and parsed < spec.min_value:
                raise ValueError(f"配置项 {key} 不能小于 {spec.min_value}")
            if spec.max_value is not None and parsed > spec.max_value:
                raise ValueError(f"配置项 {key} 不能大于 {spec.max_value}")
            val_str = str(parsed)

        if spec.kind == "bool":
            lowered = val_str.lower()
            if not lowered:
                if key in existing:
                    session.delete(existing[key])
                continue
            if lowered not in {"true", "false", "1", "0", "yes", "no", "on", "off"}:
                raise ValueError(f"配置项 {key} 必须为布尔值 (true/false)")
            val_str = "true" if lowered in {"true", "1", "yes", "on"} else "false"

        if key == "AUTO_SETTLE_TIME" and val_str and not _HHMM_RE.match(val_str):
            raise ValueError("AUTO_SETTLE_TIME 格式必须为 HH:MM（如 15:30）")

        if key == "WEB_SEARCH_PROVIDER" and val_str and val_str.lower() not in {"baidu", "bocha"}:
            raise ValueError("WEB_SEARCH_PROVIDER 仅支持 baidu、bocha 或留空")
        if key in {"QUICK_REASONING_EFFORT", "DEEP_REASONING_EFFORT"}:
            if val_str and val_str.lower() not in {"low", "medium", "high"}:
                raise ValueError(f"{key} 仅支持 low、medium、high 或留空")
            val_str = val_str.lower()

        row = existing.get(key)
        if row is None:
            session.add(AppSetting(key=key, value=val_str, updated_at=now))
        else:
            row.value = val_str
            row.updated_at = now

    session.commit()
    return load_runtime_settings_from_db(session)


class _DynamicSetting:
    """非数据描述符：动态读取运行时配置，同时保持测试对实例属性的 monkeypatch 隔离。"""

    def __init__(self, spec: SettingSpec) -> None:
        self.spec = spec

    def __get__(self, instance: Any, owner: type[Any] | None = None) -> Any:
        return resolve_setting_value(self.spec.env_key)


class Settings:
    """全局动态配置入口（优先级：数据库运行时配置 > 环境变量 > 默认值）。"""

    openai_api_base: str | None = _DynamicSetting(SETTING_SPECS_BY_ATTR["openai_api_base"])  # type: ignore[assignment]
    openai_api_key: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["openai_api_key"])  # type: ignore[assignment]
    quick_model: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["quick_model"])  # type: ignore[assignment]
    quick_reasoning_effort: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["quick_reasoning_effort"])  # type: ignore[assignment]
    deep_model: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["deep_model"])  # type: ignore[assignment]
    deep_api_base: str | None = _DynamicSetting(SETTING_SPECS_BY_ATTR["deep_api_base"])  # type: ignore[assignment]
    deep_api_key: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["deep_api_key"])  # type: ignore[assignment]
    deep_reasoning_effort: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["deep_reasoning_effort"])  # type: ignore[assignment]

    database_url: str | None = _DynamicSetting(SETTING_SPECS_BY_ATTR["database_url"])  # type: ignore[assignment]
    portfolio_account_id: str | None = _DynamicSetting(SETTING_SPECS_BY_ATTR["portfolio_account_id"])  # type: ignore[assignment]
    max_single_position_pct: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["max_single_position_pct"])  # type: ignore[assignment]

    ftshare_base_url: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["ftshare_base_url"])  # type: ignore[assignment]
    ftshare_api_key: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["ftshare_api_key"])  # type: ignore[assignment]

    hithink_base_url: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["hithink_base_url"])  # type: ignore[assignment]
    hithink_api_key: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["hithink_api_key"])  # type: ignore[assignment]

    web_search_provider: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["web_search_provider"])  # type: ignore[assignment]
    web_search_api_key: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["web_search_api_key"])  # type: ignore[assignment]
    web_search_base_url: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["web_search_base_url"])  # type: ignore[assignment]

    sandbox_mode: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["sandbox_mode"])  # type: ignore[assignment]
    sandbox_docker_image: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["sandbox_docker_image"])  # type: ignore[assignment]
    sandbox_timeout_seconds: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["sandbox_timeout_seconds"])  # type: ignore[assignment]
    sandbox_memory_limit: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["sandbox_memory_limit"])  # type: ignore[assignment]
    sandbox_cpu_limit: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["sandbox_cpu_limit"])  # type: ignore[assignment]
    sandbox_pids_limit: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["sandbox_pids_limit"])  # type: ignore[assignment]
    sandbox_output_dir: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["sandbox_output_dir"])  # type: ignore[assignment]

    playbook_distill_min_memories: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["playbook_distill_min_memories"])  # type: ignore[assignment]
    playbook_distill_max_memories: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["playbook_distill_max_memories"])  # type: ignore[assignment]
    playbook_max_active_rules: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["playbook_max_active_rules"])  # type: ignore[assignment]
    playbook_prompt_max_chars: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["playbook_prompt_max_chars"])  # type: ignore[assignment]
    memory_obs_days_short: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["memory_obs_days_short"])  # type: ignore[assignment]
    memory_obs_days_medium: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["memory_obs_days_medium"])  # type: ignore[assignment]
    memory_obs_days_long: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["memory_obs_days_long"])  # type: ignore[assignment]
    memory_rag_max_items: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["memory_rag_max_items"])  # type: ignore[assignment]

    auto_settle_enabled: bool = _DynamicSetting(SETTING_SPECS_BY_ATTR["auto_settle_enabled"])  # type: ignore[assignment]
    auto_settle_time: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["auto_settle_time"])  # type: ignore[assignment]
    auto_settle_auto_approve: bool = _DynamicSetting(SETTING_SPECS_BY_ATTR["auto_settle_auto_approve"])  # type: ignore[assignment]

    embedding_model: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["embedding_model"])  # type: ignore[assignment]
    embedding_api_base: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["embedding_api_base"])  # type: ignore[assignment]
    embedding_api_key: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["embedding_api_key"])  # type: ignore[assignment]

    context_window_tokens: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["context_window_tokens"])  # type: ignore[assignment]
    max_dispatch_steps: int = _DynamicSetting(SETTING_SPECS_BY_ATTR["max_dispatch_steps"])  # type: ignore[assignment]

    langfuse_public_key: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["langfuse_public_key"])  # type: ignore[assignment]
    langfuse_secret_key: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["langfuse_secret_key"])  # type: ignore[assignment]
    langfuse_host: str = _DynamicSetting(SETTING_SPECS_BY_ATTR["langfuse_host"])  # type: ignore[assignment]


settings = Settings()
