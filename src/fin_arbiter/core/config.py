"""配置管理模块。"""

import functools
import os
from typing import Any

import requests
from dotenv import load_dotenv

load_dotenv()

# 国内金融数据接口直连配置
os.environ.setdefault("NO_PROXY", "*")

DEFAULT_HTTP_TIMEOUT = 20.0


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


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


class Settings:
    openai_api_base: str | None = os.getenv("OPENAI_API_BASE")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    quick_model: str = os.getenv("QUICK_MODEL_NAME", "")
    deep_model: str = os.getenv("DEEP_MODEL_NAME", "")
    deep_api_base: str | None = os.getenv("DEEP_API_BASE", "").strip() or None
    deep_api_key: str = os.getenv("DEEP_API_KEY", "").strip()
    deep_reasoning_effort: str = os.getenv("DEEP_REASONING_EFFORT", "").strip()

    # 持仓账本与数据库配置
    database_url: str | None = os.getenv("DATABASE_URL")
    portfolio_account_id: str | None = os.getenv("PORTFOLIO_ACCOUNT_ID")

    # FtShare 全维度结构化金融数据配置
    ftshare_base_url: str = os.getenv("FTSHARE_BASE_URL", "https://market.ft.tech/gateway/").strip()
    ftshare_api_key: str = os.getenv("FTSHARE_API_KEY", "").strip()

    # 同花顺 Financial-API 资讯归因与财务指标配置
    hithink_base_url: str = os.getenv("HITHINK_FINANCE_BASE_URL", "https://fuyao.aicubes.cn").strip()
    hithink_api_key: str = os.getenv("HITHINK_FINANCE_API_KEY", "").strip()

    # 联网资讯检索可选配置（baidu / bocha）
    web_search_provider: str = os.getenv("WEB_SEARCH_PROVIDER", "")
    web_search_api_key: str = os.getenv("WEB_SEARCH_API_KEY", "")
    web_search_base_url: str = os.getenv("WEB_SEARCH_BASE_URL", "")

    # 轻量 Docker 计算与绘图沙箱配置
    sandbox_docker_image: str = os.getenv("SANDBOX_DOCKER_IMAGE", "fin-arbiter-sandbox:latest")
    sandbox_timeout_seconds: int = _env_int("SANDBOX_TIMEOUT_SECONDS", 30)
    sandbox_memory_limit: str = os.getenv("SANDBOX_MEMORY_LIMIT", "512m")
    sandbox_cpu_limit: str = os.getenv("SANDBOX_CPU_LIMIT", "1.0")
    sandbox_pids_limit: int = _env_int("SANDBOX_PIDS_LIMIT", 64)
    sandbox_output_dir: str = os.getenv("SANDBOX_OUTPUT_DIR", "charts/sandbox")

    # Playbook 全局反思准则治理配置
    playbook_distill_min_memories: int = max(1, _env_int("PLAYBOOK_DISTILL_MIN_MEMORIES", 3))
    playbook_distill_max_memories: int = max(1, _env_int("PLAYBOOK_DISTILL_MAX_MEMORIES", 15))
    playbook_max_active_rules: int = max(1, _env_int("PLAYBOOK_MAX_ACTIVE_RULES", 8))
    playbook_prompt_max_chars: int = max(200, _env_int("PLAYBOOK_PROMPT_MAX_CHARS", 1600))

    # 混合语义反思记忆 RAG 可选 Embedding 配置（留空时自动降级为词法与结构化混合评分）
    embedding_model: str = os.getenv("EMBEDDING_MODEL_NAME", "")
    embedding_api_base: str = os.getenv("EMBEDDING_API_BASE", "")
    embedding_api_key: str = os.getenv("EMBEDDING_API_KEY", "")

    # 上下文窗口预算配置
    context_window_tokens: int = max(4096, _env_int("CONTEXT_WINDOW_TOKENS", 128000))

    # 主控调度步数上限配置
    max_dispatch_steps: int = max(1, _env_int("MAX_DISPATCH_STEPS", 8))

    # Langfuse 可选 LLM 链路可观测性配置（留空时不启用）
    langfuse_public_key: str = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
    langfuse_secret_key: str = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
    langfuse_host: str = (
        os.getenv("LANGFUSE_HOST", "").strip()
        or os.getenv("LANGFUSE_BASE_URL", "").strip()
    )


settings = Settings()
