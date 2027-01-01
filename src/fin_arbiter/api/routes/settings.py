"""运行时配置管理与系统连通性自检路由。"""

from __future__ import annotations

import asyncio
import importlib.util
import logging
import shutil
import subprocess
import time
from collections.abc import Generator, Mapping
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, Any, Literal

import requests
from fastapi import APIRouter, Depends, HTTPException, status
from openai import APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError, OpenAI
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from fin_arbiter.api.dto.base import ApiResponse
from fin_arbiter.core.config import (
    EDITABLE_SETTING_KEYS,
    SETTING_SPECS,
    SETTING_SPECS_BY_KEY,
    SettingSource,
    get_settings_version,
    is_masked_placeholder,
    mask_secret,
    resolve_setting_with_source,
    save_runtime_settings_to_db,
    settings,
)
from fin_arbiter.core.database import (
    DatabaseUnavailableError,
    DatabaseUnconfiguredError,
    get_db_session,
)
from fin_arbiter.research.data.ftshare import ftshare_client
from fin_arbiter.research.data.hithink import hithink_client
from fin_arbiter.research.data.web_search import HttpSearchProvider, is_web_search_configured
from fin_arbiter.research.sandbox import _minimal_host_env

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/settings", tags=["系统配置"])

FTSHARE_DOCS_URL = "https://ftai.chat/api-keys"
HITHINK_DOCS_URL = "https://fuyao.aicubes.cn/admin/"

ModuleStatusKind = Literal["ready", "fallback", "unconfigured", "disabled", "unavailable"]
ProbeStatusKind = Literal["ok", "error", "skipped"]
TestTarget = Literal[
    "llm_quick",
    "llm_deep",
    "ftshare",
    "hithink",
    "free_sources",
    "web_search",
    "embedding",
    "sandbox",
    "langfuse",
]

ALL_TEST_TARGETS: tuple[TestTarget, ...] = (
    "llm_quick",
    "llm_deep",
    "ftshare",
    "hithink",
    "free_sources",
    "web_search",
    "embedding",
    "sandbox",
    "langfuse",
)


class SettingItemView(BaseModel):
    """单项配置脱敏视图。"""

    key: str
    value: str
    configured: bool
    secret: bool
    source: SettingSource
    group: str


class ModuleStatusView(BaseModel):
    """单个功能模块当前就绪状态。"""

    status: ModuleStatusKind
    label: str
    detail: str


class SettingsSnapshotResponse(BaseModel):
    """GET / PUT /api/v1/settings 返回的配置与模块就绪快照。"""

    version: int
    db_configured: bool
    needs_onboarding: bool
    items: dict[str, SettingItemView]
    modules: dict[str, ModuleStatusView]
    links: dict[str, str]


class SettingsUpdateRequest(BaseModel):
    """PUT /api/v1/settings 请求载荷。"""

    values: dict[str, str | None] = Field(
        default_factory=dict,
        description="待更新的配置键值对；值为 null 时恢复环境变量/默认值，敏感项传脱敏掩码时保持原值不变",
    )


class SettingsTestRequest(BaseModel):
    """POST /api/v1/settings/test 连通性自检请求载荷。"""

    targets: list[TestTarget] | None = Field(
        default=None,
        description="需要探测的模块列表；留空时执行全量探测",
    )
    overrides: dict[str, str | None] | None = Field(
        default=None,
        description="可选的临时表单覆盖值，支持保存前先测试连通性",
    )


class ProbeResultItem(BaseModel):
    """单个模块的连通性探测结果。"""

    target: TestTarget
    name: str
    status: ProbeStatusKind
    latency_ms: int | None = None
    ttft_ms: int | None = None
    message: str


class SettingsTestResponse(BaseModel):
    """POST /api/v1/settings/test 探测结果集合。"""

    overall_ok: bool
    results: list[ProbeResultItem]


ModelFetchTarget = Literal["quick", "deep", "embedding"]


class SettingsModelsRequest(BaseModel):
    """POST /api/v1/settings/models 模型列表拉取请求。"""

    target: ModelFetchTarget = "quick"
    overrides: dict[str, str | None] | None = Field(
        default=None,
        description="可选的临时表单覆盖值，支持保存前按当前输入的地址与 Key 拉取",
    )


class SettingsModelsResponse(BaseModel):
    """POST /api/v1/settings/models 返回的可用模型列表。"""

    ok: bool
    models: list[str] = Field(default_factory=list)
    message: str


def get_settings_db() -> Generator[Session]:
    """获取配置持久化数据库会话，未配置或不可用时映射为 503。"""
    try:
        yield from get_db_session()
    except (DatabaseUnconfiguredError, DatabaseUnavailableError, SQLAlchemyError) as exc:
        detail = str(exc) if isinstance(exc, DatabaseUnconfiguredError) else "数据库服务不可用"
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=detail,
        ) from exc


def _probe_sandbox_status(mode: str, image: str) -> tuple[ModuleStatusKind, str]:
    """按当前沙箱模式检测可用性（local 检测本地 Python 绘图依赖，docker 检测守护进程与镜像）。"""
    if (mode or "docker").strip().lower() == "local":
        missing = [
            pkg
            for pkg in ("pandas", "matplotlib")
            if importlib.util.find_spec(pkg) is None
        ]
        if missing:
            return "unavailable", f"本地子进程沙箱缺少依赖：{', '.join(missing)}"
        return "ready", "本地受限子进程沙箱已就绪（支持 Python 计算与绘图）"
    return _probe_docker_sandbox_status(image)


def _probe_docker_sandbox_status(image: str) -> tuple[ModuleStatusKind, str]:
    """检测本机 Docker 守护进程与沙箱镜像状态。"""
    if shutil.which("docker") is None:
        return "unavailable", "未检测到 docker CLI，计算与绘图沙箱暂不可用"
    env = _minimal_host_env()
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", image],
            capture_output=True,
            text=True,
            timeout=2.5,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "unavailable", "Docker 守护进程响应超时，请确认 Docker 已启动"
    except Exception as exc:
        return "unavailable", f"Docker 检测异常：{exc}"

    if proc.returncode == 0:
        return "ready", f"沙箱镜像 {image} 已就绪"
    stderr = (proc.stderr or "").lower()
    if any(
        token in stderr
        for token in (
            "cannot connect",
            "daemon",
            "pipe/docker_engine",
            "error during connect",
            "is the docker daemon running",
        )
    ):
        return "unavailable", "Docker 服务未启动，请先启动 Docker Desktop / dockerd"
    return (
        "unavailable",
        f"未找到沙箱镜像 {image}，可执行 docker build -f docker/sandbox.Dockerfile -t {image} .",
    )


def _build_modules_status(*, check_docker: bool = True) -> dict[str, ModuleStatusView]:
    has_llm_key = bool(settings.openai_api_key.strip())
    has_quick = bool(settings.quick_model.strip())
    has_deep = bool(settings.deep_model.strip())
    if has_llm_key and has_quick:
        deep_desc = f" / 深度 {settings.deep_model}" if has_deep else ""
        llm_view = ModuleStatusView(
            status="ready",
            label="已就绪",
            detail=f"快速模型 {settings.quick_model}{deep_desc}",
        )
    elif has_llm_key and not has_quick:
        llm_view = ModuleStatusView(
            status="unconfigured",
            label="缺少模型名",
            detail="已填写 API Key，但尚未设置 QUICK_MODEL_NAME",
        )
    else:
        llm_view = ModuleStatusView(
            status="unconfigured",
            label="未配置",
            detail="请填写 OPENAI_API_KEY 与模型名以启用投研分析",
        )

    has_ft = ftshare_client.is_enabled
    has_ht = hithink_client.is_enabled

    if has_ft:
        market_view = ModuleStatusView(
            status="ready",
            label="FtShare 主源",
            detail="已启用 FtShare 全维度行情与历史 PIT 选股，异常时自动回退免费源",
        )
    else:
        market_view = ModuleStatusView(
            status="fallback",
            label="免费源兜底",
            detail="当前使用 AkShare + 腾讯/新浪免费行情（实时分析可用；历史回测与 PIT 选股建议配置 FtShare）",
        )

    if has_ft and has_ht:
        fin_view = ModuleStatusView(
            status="ready",
            label="FtShare + 同花顺",
            detail="三大报表、预计算财务指标、异动归因与权威财经资讯均已就绪",
        )
    elif has_ft:
        fin_view = ModuleStatusView(
            status="ready",
            label="FtShare 主源",
            detail="已启用 FtShare 财报与估值数据；补充同花顺 Key 可增强异动归因与权威资讯",
        )
    elif has_ht:
        fin_view = ModuleStatusView(
            status="ready",
            label="同花顺 + 免费兜底",
            detail="已启用同花顺财务指标、权威新闻与历史公告，三表/估值走 AkShare 免费兜底",
        )
    else:
        fin_view = ModuleStatusView(
            status="fallback",
            label="免费源兜底",
            detail="当前通过 AkShare 免费获取三表、估值、新闻与巨潮公告，填写 FtShare/同花顺可获更高稳定性",
        )

    if is_web_search_configured():
        web_view = ModuleStatusView(
            status="ready",
            label=f"已启用 ({settings.web_search_provider.strip().lower()})",
            detail="已开启通用全网扩展检索，用于补充垂直接口外的政策与产业长尾动态",
        )
    else:
        web_view = ModuleStatusView(
            status="disabled",
            label="按需选配",
            detail="内置同花顺/东财/巨潮已覆盖个股新闻、公告与快讯；无需此项亦可正常运行",
        )

    embed_model = settings.embedding_model.strip()
    embed_key = settings.embedding_api_key.strip() or settings.openai_api_key.strip()
    if embed_model and embed_key:
        embed_view = ModuleStatusView(
            status="ready",
            label="向量语义检索",
            detail=f"已启用 {embed_model} 混合语义反思记忆召回",
        )
    else:
        embed_view = ModuleStatusView(
            status="fallback",
            label="词法降级模式",
            detail="未配置 Embedding 模型，反思记忆自动使用 BM25 与结构化评分召回",
        )

    if (settings.sandbox_mode or "docker").strip().lower() == "local":
        sbx_status, sbx_detail = _probe_sandbox_status("local", settings.sandbox_docker_image)
    elif check_docker:
        sbx_status, sbx_detail = _probe_docker_sandbox_status(settings.sandbox_docker_image)
    else:
        sbx_status, sbx_detail = "unavailable", "未执行本机 Docker 检测"
    sandbox_view = ModuleStatusView(
        status=sbx_status,
        label="已就绪" if sbx_status == "ready" else "未就绪",
        detail=sbx_detail,
    )

    if settings.langfuse_public_key.strip() and settings.langfuse_secret_key.strip():
        host = settings.langfuse_host.strip() or "https://cloud.langfuse.com"
        langfuse_view = ModuleStatusView(
            status="ready",
            label="已启用",
            detail=f"LLM 链路追踪已接入 {host}",
        )
    else:
        langfuse_view = ModuleStatusView(
            status="disabled",
            label="未启用",
            detail="可选功能，填写 Langfuse 公钥与私钥后开启全链路 Trace 上报",
        )

    return {
        "llm": llm_view,
        "market_data": market_view,
        "financial_data": fin_view,
        "web_search": web_view,
        "embedding": embed_view,
        "sandbox": sandbox_view,
        "langfuse": langfuse_view,
    }


def build_settings_snapshot(*, check_docker: bool = True) -> SettingsSnapshotResponse:
    """构建脱敏后的运行时配置与各模块就绪状态快照。"""
    items: dict[str, SettingItemView] = {}
    for spec in SETTING_SPECS:
        if not spec.editable:
            continue
        val, src = resolve_setting_with_source(spec.env_key)
        if isinstance(val, bool):
            raw_str = "true" if val else "false"
        else:
            raw_str = "" if val is None else str(val)
        configured = bool(raw_str.strip())
        display = mask_secret(raw_str) if spec.secret else raw_str
        items[spec.env_key] = SettingItemView(
            key=spec.env_key,
            value=display,
            configured=configured,
            secret=spec.secret,
            source=src,
            group=spec.group,
        )

    needs_onboarding = not (
        bool(settings.openai_api_key.strip()) and bool(settings.quick_model.strip())
    )
    return SettingsSnapshotResponse(
        version=get_settings_version(),
        db_configured=bool(settings.database_url),
        needs_onboarding=needs_onboarding,
        items=items,
        modules=_build_modules_status(check_docker=check_docker),
        links={
            "ftshare_docs": FTSHARE_DOCS_URL,
            "hithink_docs": HITHINK_DOCS_URL,
        },
    )


def _resolve_effective_probe_value(
    env_key: str,
    overrides: Mapping[str, str | None] | None,
) -> str:
    """解析探测用配置值：支持未保存的表单覆盖，且自动跳过脱敏掩码占位符。"""
    spec = SETTING_SPECS_BY_KEY[env_key]
    current_val, _ = resolve_setting_with_source(env_key)
    current_str = "" if current_val is None else str(current_val).strip()

    if not overrides or env_key not in overrides:
        return current_str

    raw = overrides[env_key]
    if raw is None:
        return current_str
    candidate = str(raw).strip()
    if spec.secret and is_masked_placeholder(candidate, current_str):
        return current_str
    return candidate


def _format_openai_error(exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return "API Key 鉴权失败（HTTP 401），请检查密钥是否正确或已失效"
    if isinstance(exc, APITimeoutError):
        return "请求超时，请检查网络连接、代理设置或 API Base 地址是否可达"
    if isinstance(exc, APIConnectionError):
        return f"无法连接到模型服务端点，请检查 API Base 地址与网络：{exc}"
    if isinstance(exc, APIStatusError):
        code = exc.status_code
        if code == 403:
            return "无权访问该模型或接口（HTTP 403），请检查账号权限或区域限制"
        if code == 404:
            return "模型不存在或端点路径有误（HTTP 404），请核对模型名与 API Base"
        if code == 429:
            return "触发限流或额度不足（HTTP 429），请检查供应商账户余额与速率配额"
        return f"模型接口返回异常（HTTP {code}）：{exc.message}"
    return f"模型调用失败：{exc}"


def _probe_llm(
    *,
    target: Literal["llm_quick", "llm_deep"],
    name: str,
    model_name: str,
    api_key: str,
    base_url: str,
    reasoning_effort: str = "",
) -> ProbeResultItem:
    if not model_name:
        return ProbeResultItem(
            target=target,
            name=name,
            status="skipped" if target == "llm_deep" else "error",
            message="未配置深度模型名（留空将复用快速模型）" if target == "llm_deep" else "未配置模型名称（QUICK_MODEL_NAME）",
        )
    if not api_key:
        return ProbeResultItem(
            target=target,
            name=name,
            status="error",
            message="未配置 API Key，无法发起模型连通性测试",
        )

    started = time.perf_counter()
    ttft_ms: int | None = None
    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url or None,
            timeout=15.0,
            max_retries=0,
        )
        req_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": "请仅回复 OK"}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": True,
        }
        if reasoning_effort:
            req_kwargs["reasoning_effort"] = reasoning_effort

        stream = client.chat.completions.create(**req_kwargs)
        chunks = 0
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if choices:
                delta = getattr(choices[0], "delta", None)
                has_token = bool(
                    getattr(delta, "content", None)
                    or getattr(delta, "reasoning_content", None)
                    or getattr(delta, "reasoning", None)
                )
                if has_token and ttft_ms is None:
                    ttft_ms = int((time.perf_counter() - started) * 1000)
                    chunks += 1
                    break
        total_ms = int((time.perf_counter() - started) * 1000)
        if ttft_ms is None:
            ttft_ms = total_ms
        return ProbeResultItem(
            target=target,
            name=name,
            status="ok",
            latency_ms=total_ms,
            ttft_ms=ttft_ms,
            message=f"连通正常（模型 {model_name}，首字延迟 {ttft_ms} ms）",
        )
    except Exception as exc:
        total_ms = int((time.perf_counter() - started) * 1000)
        return ProbeResultItem(
            target=target,
            name=name,
            status="error",
            latency_ms=total_ms,
            message=_format_openai_error(exc),
        )


def _probe_ftshare(api_key: str, base_url: str) -> ProbeResultItem:
    if not api_key:
        return ProbeResultItem(
            target="ftshare",
            name="FtShare 数据源",
            status="skipped",
            message="未填写 FTSHARE_API_KEY（当前使用免费兜底源，实时分析不受影响）",
        )
    url = (
        (base_url or "https://market.ft.tech/gateway/").rstrip("/")
        + "/api/v1/market/data/time/get-nth-trade-date"
    )
    started = time.perf_counter()
    try:
        resp = requests.get(
            url,
            headers={"FTSHARE_API_KEY": api_key},
            params={"n": 1},
            timeout=10.0,
        )
        latency = int((time.perf_counter() - started) * 1000)
        if resp.status_code in (401, 403):
            return ProbeResultItem(
                target="ftshare",
                name="FtShare 数据源",
                status="error",
                latency_ms=latency,
                message=f"FtShare Key 无效或无接口权限（HTTP {resp.status_code}）",
            )
        if resp.status_code == 429:
            return ProbeResultItem(
                target="ftshare",
                name="FtShare 数据源",
                status="error",
                latency_ms=latency,
                message="FtShare 接口触发限流（HTTP 429），请稍后重试",
            )
        resp.raise_for_status()
        body = resp.json()
        code = body.get("code") if isinstance(body, dict) else None
        if code not in (None, 0, 200):
            err_msg = body.get("message") or body.get("msg") or "请检查 Key 有效性"
            return ProbeResultItem(
                target="ftshare",
                name="FtShare 数据源",
                status="error",
                latency_ms=latency,
                message=f"FtShare 接口返回错误 [{code}]：{err_msg}",
            )
        return ProbeResultItem(
            target="ftshare",
            name="FtShare 数据源",
            status="ok",
            latency_ms=latency,
            message=f"Key 有效，行情接口响应正常（{latency} ms）",
        )
    except requests.Timeout:
        return ProbeResultItem(
            target="ftshare",
            name="FtShare 数据源",
            status="error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            message="连接 FtShare 网关超时，请检查本地网络",
        )
    except Exception as exc:
        return ProbeResultItem(
            target="ftshare",
            name="FtShare 数据源",
            status="error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=f"FtShare 连通性异常：{exc}",
        )


def _probe_hithink(api_key: str, base_url: str) -> ProbeResultItem:
    if not api_key:
        return ProbeResultItem(
            target="hithink",
            name="同花顺 Financial-API",
            status="skipped",
            message="未填写 HITHINK_FINANCE_API_KEY（当前使用免费兜底源）",
        )
    url = (base_url or "https://fuyao.aicubes.cn").rstrip("/") + "/api/news/stock/timeline-list"
    started = time.perf_counter()
    try:
        resp = requests.get(
            url,
            headers={"X-api-key": api_key},
            params={"thscode": "600519.SH", "offset": "first", "size": 1},
            timeout=10.0,
        )
        latency = int((time.perf_counter() - started) * 1000)
        if resp.status_code in (401, 403):
            return ProbeResultItem(
                target="hithink",
                name="同花顺 Financial-API",
                status="error",
                latency_ms=latency,
                message=f"同花顺 API Key 无效或未授权（HTTP {resp.status_code}）",
            )
        if resp.status_code == 429:
            return ProbeResultItem(
                target="hithink",
                name="同花顺 Financial-API",
                status="error",
                latency_ms=latency,
                message="同花顺接口触发限流（HTTP 429），请稍后重试",
            )
        resp.raise_for_status()
        body = resp.json()
        code = body.get("code") if isinstance(body, dict) else None
        if code != 0:
            return ProbeResultItem(
                target="hithink",
                name="同花顺 Financial-API",
                status="error",
                latency_ms=latency,
                message=f"同花顺接口校验失败 [{code}]：{body.get('message') or '请核对 API Key'}",
            )
        return ProbeResultItem(
            target="hithink",
            name="同花顺 Financial-API",
            status="ok",
            latency_ms=latency,
            message=f"Key 有效，资讯接口响应正常（{latency} ms）",
        )
    except requests.Timeout:
        return ProbeResultItem(
            target="hithink",
            name="同花顺 Financial-API",
            status="error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            message="连接同花顺 Financial-API 超时，请检查本地网络",
        )
    except Exception as exc:
        return ProbeResultItem(
            target="hithink",
            name="同花顺 Financial-API",
            status="error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=f"同花顺连通性异常：{exc}",
        )


def _probe_free_sources() -> ProbeResultItem:
    """实测免费兜底行情网络连通性（腾讯行情 + 新浪行情双源快检）。"""
    probes = (
        ("腾讯行情", "https://qt.gtimg.cn/q=sh600519", None),
        (
            "新浪行情",
            "https://hq.sinajs.cn/list=sh600519",
            {"Referer": "https://finance.sina.com.cn"},
        ),
    )
    started = time.perf_counter()
    ok_sources: list[str] = []
    errors: list[str] = []
    for label, url, headers in probes:
        try:
            resp = requests.get(url, headers=headers or {}, timeout=6.0)
            if resp.status_code == 200 and "600519" in resp.text:
                ok_sources.append(label)
            else:
                errors.append(f"{label} HTTP {resp.status_code}")
        except Exception as exc:
            errors.append(f"{label} 不可达({type(exc).__name__})")

    latency = int((time.perf_counter() - started) * 1000)
    if ok_sources:
        note = f"；异常项：{'，'.join(errors)}" if errors else ""
        return ProbeResultItem(
            target="free_sources",
            name="免费兜底数据源",
            status="ok",
            latency_ms=latency,
            message=f"直连可用（{' / '.join(ok_sources)} 正常，{latency} ms）{note}",
        )
    return ProbeResultItem(
        target="free_sources",
        name="免费兜底数据源",
        status="error",
        latency_ms=latency,
        message=f"免费行情源均无法直连（{'；'.join(errors)}），请检查网络或代理设置",
    )


def _probe_web_search(provider: str, api_key: str, base_url: str) -> ProbeResultItem:
    if not provider or not api_key:
        return ProbeResultItem(
            target="web_search",
            name="通用全网扩展检索",
            status="skipped",
            message="未配置通用全网扩展检索（高级选配，留空不影响内置财经新闻与公告）",
        )
    started = time.perf_counter()
    try:
        client = HttpSearchProvider(provider_name=provider, api_key=api_key, base_url=base_url)
        hits = client.search("A股 宏观经济", max_results=1)
        latency = int((time.perf_counter() - started) * 1000)
        return ProbeResultItem(
            target="web_search",
            name="通用全网扩展检索",
            status="ok",
            latency_ms=latency,
            message=f"{provider.lower()} 检索正常，命中 {len(hits)} 条结果（{latency} ms）",
        )
    except Exception as exc:
        return ProbeResultItem(
            target="web_search",
            name="通用全网扩展检索",
            status="error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=f"全网检索探测失败：{exc}",
        )


def _probe_embedding(model_name: str, api_key: str, base_url: str) -> ProbeResultItem:
    if not model_name:
        return ProbeResultItem(
            target="embedding",
            name="Embedding 向量模型",
            status="skipped",
            message="未配置 Embedding 模型（当前自动使用 BM25 词法降级）",
        )
    if not api_key:
        return ProbeResultItem(
            target="embedding",
            name="Embedding 向量模型",
            status="error",
            message="已填写 Embedding 模型名，但缺少 Embedding 或默认 LLM API Key",
        )
    started = time.perf_counter()
    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url or None,
            timeout=10.0,
            max_retries=0,
        )
        resp = client.embeddings.create(model=model_name, input=["FinArbiter connectivity check"])
        dim = len(resp.data[0].embedding) if resp.data else 0
        latency = int((time.perf_counter() - started) * 1000)
        return ProbeResultItem(
            target="embedding",
            name="Embedding 向量模型",
            status="ok",
            latency_ms=latency,
            message=f"向量接口正常（{model_name}，维度 {dim}，{latency} ms）",
        )
    except Exception as exc:
        return ProbeResultItem(
            target="embedding",
            name="Embedding 向量模型",
            status="error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=f"Embedding 探测失败：{_format_openai_error(exc)}",
        )


def _probe_sandbox(mode: str, image: str) -> ProbeResultItem:
    started = time.perf_counter()
    resolved_mode = (mode or "docker").strip().lower()
    st, detail = _probe_sandbox_status(resolved_mode, image or "fin-arbiter-sandbox:latest")
    latency = int((time.perf_counter() - started) * 1000)
    return ProbeResultItem(
        target="sandbox",
        name="本地 Python 计算与绘图沙箱" if resolved_mode == "local" else "Docker 计算与绘图沙箱",
        status="ok" if st == "ready" else "error",
        latency_ms=latency,
        message=detail,
    )


def _probe_langfuse(public_key: str, secret_key: str, host: str) -> ProbeResultItem:
    if not public_key or not secret_key:
        return ProbeResultItem(
            target="langfuse",
            name="Langfuse 链路追踪",
            status="skipped",
            message="未配置 Langfuse 公私钥（可选增强功能）",
        )
    base = (host or "https://cloud.langfuse.com").rstrip("/")
    started = time.perf_counter()
    try:
        resp = requests.get(
            f"{base}/api/public/projects",
            auth=(public_key, secret_key),
            timeout=8.0,
        )
        latency = int((time.perf_counter() - started) * 1000)
        if resp.status_code in (401, 403):
            return ProbeResultItem(
                target="langfuse",
                name="Langfuse 链路追踪",
                status="error",
                latency_ms=latency,
                message=f"Langfuse 公私钥鉴权失败（HTTP {resp.status_code}）",
            )
        resp.raise_for_status()
        return ProbeResultItem(
            target="langfuse",
            name="Langfuse 链路追踪",
            status="ok",
            latency_ms=latency,
            message=f"Langfuse 认证通过（{base}，{latency} ms）",
        )
    except requests.Timeout:
        return ProbeResultItem(
            target="langfuse",
            name="Langfuse 链路追踪",
            status="error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=f"连接 Langfuse 超时（{base}）",
        )
    except Exception as exc:
        return ProbeResultItem(
            target="langfuse",
            name="Langfuse 链路追踪",
            status="error",
            latency_ms=int((time.perf_counter() - started) * 1000),
            message=f"Langfuse 探测失败：{exc}",
        )


def _run_single_probe(
    target: TestTarget,
    overrides: Mapping[str, str | None] | None,
) -> ProbeResultItem:
    def val(k: str) -> str:
        return _resolve_effective_probe_value(k, overrides)

    if target == "llm_quick":
        return _probe_llm(
            target="llm_quick",
            name="LLM 快速模型",
            model_name=val("QUICK_MODEL_NAME"),
            api_key=val("OPENAI_API_KEY"),
            base_url=val("OPENAI_API_BASE"),
            reasoning_effort=val("QUICK_REASONING_EFFORT"),
        )
    if target == "llm_deep":
        return _probe_llm(
            target="llm_deep",
            name="LLM 深度模型",
            model_name=val("DEEP_MODEL_NAME"),
            api_key=val("DEEP_API_KEY") or val("OPENAI_API_KEY"),
            base_url=val("DEEP_API_BASE") or val("OPENAI_API_BASE"),
            reasoning_effort=val("DEEP_REASONING_EFFORT"),
        )
    if target == "ftshare":
        return _probe_ftshare(val("FTSHARE_API_KEY"), val("FTSHARE_BASE_URL"))
    if target == "hithink":
        return _probe_hithink(val("HITHINK_FINANCE_API_KEY"), val("HITHINK_FINANCE_BASE_URL"))
    if target == "free_sources":
        return _probe_free_sources()
    if target == "web_search":
        return _probe_web_search(
            val("WEB_SEARCH_PROVIDER"),
            val("WEB_SEARCH_API_KEY"),
            val("WEB_SEARCH_BASE_URL"),
        )
    if target == "embedding":
        return _probe_embedding(
            val("EMBEDDING_MODEL_NAME"),
            val("EMBEDDING_API_KEY") or val("OPENAI_API_KEY"),
            val("EMBEDDING_API_BASE") or val("OPENAI_API_BASE"),
        )
    if target == "sandbox":
        return _probe_sandbox(val("SANDBOX_MODE"), val("SANDBOX_DOCKER_IMAGE"))
    return _probe_langfuse(
        val("LANGFUSE_PUBLIC_KEY"),
        val("LANGFUSE_SECRET_KEY"),
        val("LANGFUSE_HOST"),
    )


@router.get("", response_model=ApiResponse[SettingsSnapshotResponse])
async def get_settings() -> ApiResponse[SettingsSnapshotResponse]:
    """获取脱敏后的运行时配置及各功能模块就绪状态。"""
    snapshot = await asyncio.to_thread(build_settings_snapshot, check_docker=True)
    return ApiResponse(code=200, message="获取系统配置成功", data=snapshot)


@router.put("", response_model=ApiResponse[SettingsSnapshotResponse])
async def update_settings(
    req: SettingsUpdateRequest,
    session: Annotated[Session, Depends(get_settings_db)],
) -> ApiResponse[SettingsSnapshotResponse]:
    """持久化运行时配置到 PostgreSQL 并立即热刷新内存与客户端状态。"""
    unknown = [k for k in req.values if k not in EDITABLE_SETTING_KEYS]
    if unknown:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"包含不支持动态修改的配置项：{', '.join(unknown)}",
        )
    try:
        save_runtime_settings_to_db(session, req.values)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except SQLAlchemyError as exc:
        logger.exception("保存运行时配置失败")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="保存配置失败，数据库服务异常",
        ) from exc

    snapshot = await asyncio.to_thread(build_settings_snapshot, check_docker=True)
    return ApiResponse(code=200, message="配置已保存并热生效", data=snapshot)


def _fetch_provider_models(
    *,
    target: ModelFetchTarget,
    overrides: Mapping[str, str | None] | None,
) -> SettingsModelsResponse:
    def val(k: str) -> str:
        return _resolve_effective_probe_value(k, overrides)

    if target == "deep":
        api_key = val("DEEP_API_KEY") or val("OPENAI_API_KEY")
        base_url = val("DEEP_API_BASE") or val("OPENAI_API_BASE")
    elif target == "embedding":
        api_key = val("EMBEDDING_API_KEY") or val("OPENAI_API_KEY")
        base_url = val("EMBEDDING_API_BASE") or val("OPENAI_API_BASE")
    else:
        api_key = val("OPENAI_API_KEY")
        base_url = val("OPENAI_API_BASE")

    if not api_key:
        return SettingsModelsResponse(
            ok=False,
            models=[],
            message="请先填写 API Key 再拉取模型列表",
        )

    try:
        client = OpenAI(
            api_key=api_key,
            base_url=base_url or None,
            timeout=12.0,
            max_retries=0,
        )
        page = client.models.list()
        raw_items = getattr(page, "data", None) or list(page)
        seen: set[str] = set()
        models: list[str] = []
        for item in raw_items:
            mid = str(getattr(item, "id", "") or "").strip()
            if not mid:
                continue
            mid = mid.removeprefix("models/")
            if mid and mid not in seen:
                seen.add(mid)
                models.append(mid)
        models.sort(key=str.lower)
        if not models:
            return SettingsModelsResponse(
                ok=True,
                models=[],
                message="接口连接成功，但未返回可用模型列表，请手动填写模型名",
            )
        return SettingsModelsResponse(
            ok=True,
            models=models,
            message=f"已获取 {len(models)} 个可用模型",
        )
    except Exception as exc:
        return SettingsModelsResponse(
            ok=False,
            models=[],
            message=_format_openai_error(exc),
        )


@router.post("/models", response_model=ApiResponse[SettingsModelsResponse])
async def list_provider_models(
    req: SettingsModelsRequest | None = None,
) -> ApiResponse[SettingsModelsResponse]:
    """根据当前配置或临时输入的 API 地址与 Key 拉取供应商可用模型列表。"""
    payload = req or SettingsModelsRequest()
    res = await asyncio.to_thread(
        _fetch_provider_models,
        target=payload.target,
        overrides=payload.overrides,
    )
    return ApiResponse(code=200, message=res.message, data=res)


@router.post("/test", response_model=ApiResponse[SettingsTestResponse])
async def test_settings(
    req: SettingsTestRequest | None = None,
) -> ApiResponse[SettingsTestResponse]:
    """并发探测各模块连通性与凭证有效性（支持保存前携带临时表单值预检）。"""
    payload = req or SettingsTestRequest()
    targets: list[TestTarget] = list(dict.fromkeys(payload.targets or ALL_TEST_TARGETS))

    def _run_all() -> list[ProbeResultItem]:
        with ThreadPoolExecutor(max_workers=min(len(targets), 6)) as pool:
            futs = [pool.submit(_run_single_probe, t, payload.overrides) for t in targets]
            return [f.result() for f in futs]

    results = await asyncio.to_thread(_run_all)
    overall_ok = all(item.status != "error" for item in results)
    return ApiResponse(
        code=200,
        message="系统自检完成" if overall_ok else "部分模块连通性存在异常",
        data=SettingsTestResponse(overall_ok=overall_ok, results=results),
    )
