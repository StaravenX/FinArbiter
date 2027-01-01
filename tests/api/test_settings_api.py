"""运行时配置持久化、热生效与连通性自检 API 单元测试。"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import requests
from fastapi.testclient import TestClient

from fin_arbiter.api.app import create_app
from fin_arbiter.api.routes import settings as settings_route
from fin_arbiter.core.config import (
    clear_runtime_overrides,
    load_runtime_settings_from_db,
    mask_secret,
    resolve_setting_with_source,
    save_runtime_settings_to_db,
    settings,
)
from fin_arbiter.core.llm import get_chat_model
from fin_arbiter.core.observability import is_langfuse_enabled
from fin_arbiter.research.data.ftshare import ftshare_client
from fin_arbiter.research.data.hithink import hithink_client
from fin_arbiter.research.data.web_search import is_web_search_configured


@pytest.fixture
def settings_client(sqlite_session_factory, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    """绑定内存 SQLite 的配置路由测试客户端。"""

    def _override_db():
        session = sqlite_session_factory()
        try:
            yield session
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    monkeypatch.setattr(settings, "database_url", "configured")
    monkeypatch.setattr(
        settings_route,
        "_probe_docker_sandbox_status",
        lambda _img: ("ready", "沙箱镜像 fin-arbiter-sandbox:latest 已就绪"),
    )

    app = create_app()
    app.dependency_overrides[settings_route.get_settings_db] = _override_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()


def test_runtime_config_priority_db_over_env_over_default(
    db_session,
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.delenv("FTSHARE_BASE_URL", raising=False)
    clear_runtime_overrides()

    # 1. 默认值
    val, src = resolve_setting_with_source("FTSHARE_BASE_URL")
    assert val == "https://market.ft.tech/gateway/"
    assert src == "default"

    # 2. 环境变量覆盖默认值
    monkeypatch.setenv("FTSHARE_BASE_URL", "https://env.ft.tech/gateway/")
    val, src = resolve_setting_with_source("FTSHARE_BASE_URL")
    assert val == "https://env.ft.tech/gateway/"
    assert src == "env"
    assert settings.ftshare_base_url == "https://env.ft.tech/gateway/"

    # 3. DB 运行时配置覆盖环境变量
    save_runtime_settings_to_db(db_session, {"FTSHARE_BASE_URL": "https://db.ft.tech/gateway/"})
    val, src = resolve_setting_with_source("FTSHARE_BASE_URL")
    assert val == "https://db.ft.tech/gateway/"
    assert src == "db"
    assert settings.ftshare_base_url == "https://db.ft.tech/gateway/"

    # 4. 清除内存后从 DB 重新加载可完整恢复
    clear_runtime_overrides()
    assert settings.ftshare_base_url == "https://env.ft.tech/gateway/"
    load_runtime_settings_from_db(db_session)
    assert settings.ftshare_base_url == "https://db.ft.tech/gateway/"

    # 5. 传 None 删除 DB 覆盖后回退环境变量
    save_runtime_settings_to_db(db_session, {"FTSHARE_BASE_URL": None})
    val, src = resolve_setting_with_source("FTSHARE_BASE_URL")
    assert val == "https://env.ft.tech/gateway/"
    assert src == "env"


def test_put_settings_hot_reloads_clients_and_preserves_masked_secrets(
    settings_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    # 移除 conftest 的实例级 monkeypatch，让描述符读取动态覆盖层
    monkeypatch.delattr(settings, "ftshare_api_key", raising=False)
    monkeypatch.delattr(settings, "hithink_api_key", raising=False)
    monkeypatch.delattr(settings, "langfuse_public_key", raising=False)
    monkeypatch.delattr(settings, "langfuse_secret_key", raising=False)
    monkeypatch.setenv("FTSHARE_API_KEY", "")
    monkeypatch.setenv("HITHINK_FINANCE_API_KEY", "")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("QUICK_MODEL_NAME", "")
    monkeypatch.setenv("WEB_SEARCH_PROVIDER", "")
    monkeypatch.setenv("WEB_SEARCH_API_KEY", "")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    clear_runtime_overrides()

    # 1. 未配置 LLM 时 needs_onboarding 为 True，数据源处于免费兜底模式
    resp0 = settings_client.get("/api/v1/settings")
    assert resp0.status_code == 200
    data0 = resp0.json()["data"]
    assert data0["needs_onboarding"] is True
    assert data0["modules"]["llm"]["status"] == "unconfigured"
    assert data0["modules"]["market_data"]["status"] == "fallback"
    assert data0["modules"]["web_search"]["status"] == "disabled"
    assert data0["links"]["ftshare_docs"] == "https://ftai.chat/api-keys"
    assert data0["links"]["hithink_docs"] == "https://fuyao.aicubes.cn/admin/"

    # 预先往客户端缓存塞入脏数据，验证热更新自动清理
    ftshare_client._cache[("dummy",)] = (9999999999.0, "stale")
    hithink_client._cache[("dummy",)] = (9999999999.0, "stale")

    # 2. 保存新配置并验证立即热生效
    put_resp = settings_client.put(
        "/api/v1/settings",
        json={
            "values": {
                "OPENAI_API_BASE": "https://api.example.com/v1",
                "OPENAI_API_KEY": "sk-live-1234567890abcdef",
                "QUICK_MODEL_NAME": "deepseek-chat",
                "DEEP_MODEL_NAME": "deepseek-reasoner",
                "FTSHARE_API_KEY": "ft-secret-9988776655",
                "HITHINK_FINANCE_API_KEY": "ht-secret-1122334455",
                "WEB_SEARCH_PROVIDER": "baidu",
                "WEB_SEARCH_API_KEY": "bd-secret-5566778899",
                "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
                "LANGFUSE_SECRET_KEY": "sk-lf-secret-9999",
            }
        },
    )
    assert put_resp.status_code == 200
    data1 = put_resp.json()["data"]
    assert data1["needs_onboarding"] is False
    assert data1["modules"]["llm"]["status"] == "ready"
    assert data1["modules"]["market_data"]["status"] == "ready"
    assert data1["modules"]["financial_data"]["status"] == "ready"
    assert data1["modules"]["web_search"]["status"] == "ready"
    assert data1["modules"]["langfuse"]["status"] == "ready"

    # 脱敏返回值不得泄露原文
    assert data1["items"]["OPENAI_API_KEY"]["value"] == mask_secret("sk-live-1234567890abcdef")
    assert "1234567890" not in data1["items"]["OPENAI_API_KEY"]["value"]

    # 客户端立即感知热生效并清理旧缓存
    assert ftshare_client.is_enabled is True
    assert ftshare_client.api_key == "ft-secret-9988776655"
    assert len(ftshare_client._cache) == 0
    assert hithink_client.is_enabled is True
    assert hithink_client.api_key == "ht-secret-1122334455"
    assert len(hithink_client._cache) == 0
    assert is_web_search_configured() is True
    assert is_langfuse_enabled() is True

    llm = get_chat_model()
    assert llm.model_name == "deepseek-chat"

    # 3. 再次 PUT 传入脱敏占位符，真实密钥保持不变
    masked_key = data1["items"]["OPENAI_API_KEY"]["value"]
    put_resp2 = settings_client.put(
        "/api/v1/settings",
        json={
            "values": {
                "OPENAI_API_KEY": masked_key,
                "QUICK_MODEL_NAME": "qwen-plus",
            }
        },
    )
    assert put_resp2.status_code == 200
    assert settings.openai_api_key == "sk-live-1234567890abcdef"
    assert settings.quick_model == "qwen-plus"


def test_put_settings_validation_and_db_unconfigured(
    settings_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    bad_key = settings_client.put("/api/v1/settings", json={"values": {"DATABASE_URL": "x"}})
    assert bad_key.status_code == 422

    bad_provider = settings_client.put(
        "/api/v1/settings",
        json={"values": {"WEB_SEARCH_PROVIDER": "unknown_engine"}},
    )
    assert bad_provider.status_code == 422

    bad_int = settings_client.put(
        "/api/v1/settings",
        json={"values": {"SANDBOX_TIMEOUT_SECONDS": "not_an_int"}},
    )
    assert bad_int.status_code == 422

    bad_effort = settings_client.put(
        "/api/v1/settings",
        json={"values": {"QUICK_REASONING_EFFORT": "ultra"}},
    )
    assert bad_effort.status_code == 422

    ok_effort = settings_client.put(
        "/api/v1/settings",
        json={"values": {"QUICK_REASONING_EFFORT": "low", "DEEP_REASONING_EFFORT": ""}},
    )
    assert ok_effort.status_code == 200
    assert settings.quick_reasoning_effort == "low"
    assert settings.deep_reasoning_effort == ""

    # 未配置数据库时返回 503
    app = create_app()
    monkeypatch.setattr(settings, "database_url", None)
    with TestClient(app) as raw_client:
        res = raw_client.put("/api/v1/settings", json={"values": {"QUICK_MODEL_NAME": "gpt-4o-mini"}})
        assert res.status_code == 503


def test_settings_probe_endpoint_llm_ttft_and_data_sources(
    settings_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    # 模拟 OpenAI 流式响应测出 TTFT
    fake_chunk = SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content="OK", reasoning_content=None))]
    )

    class _FakeOpenAI:
        def __init__(self, **_kwargs):
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=lambda **_kw: iter([fake_chunk]))
            )

    monkeypatch.setattr(settings_route, "OpenAI", _FakeOpenAI)

    def _fake_get(url: str, **_kwargs):
        resp = MagicMock()
        if "market.ft.tech" in url:
            resp.status_code = 401
            return resp
        if "fuyao.aicubes.cn" in url:
            resp.status_code = 200
            resp.raise_for_status.return_value = None
            resp.json.return_value = {"code": 0, "data": {"items": []}}
            return resp
        if "qt.gtimg.cn" in url or "hq.sinajs.cn" in url:
            resp.status_code = 200
            resp.text = 'v_sh600519="1~贵州茅台~600519~1530.00";'
            return resp
        raise requests.ConnectionError("unreachable")

    monkeypatch.setattr(settings_route.requests, "get", _fake_get)

    resp = settings_client.post(
        "/api/v1/settings/test",
        json={
            "targets": ["llm_quick", "ftshare", "hithink", "free_sources", "sandbox"],
            "overrides": {
                "OPENAI_API_BASE": "https://api.example.com/v1",
                "OPENAI_API_KEY": "sk-test-override",
                "QUICK_MODEL_NAME": "deepseek-chat",
                "FTSHARE_API_KEY": "bad-ft-key",
                "HITHINK_FINANCE_API_KEY": "good-ht-key",
            },
        },
    )
    assert resp.status_code == 200
    payload = resp.json()["data"]
    assert payload["overall_ok"] is False

    by_target = {item["target"]: item for item in payload["results"]}
    assert by_target["llm_quick"]["status"] == "ok"
    assert by_target["llm_quick"]["ttft_ms"] is not None
    assert "首字延迟" in by_target["llm_quick"]["message"]

    assert by_target["ftshare"]["status"] == "error"
    assert "401" in by_target["ftshare"]["message"]

    assert by_target["hithink"]["status"] == "ok"
    assert by_target["free_sources"]["status"] == "ok"
    assert by_target["sandbox"]["status"] == "ok"


def test_settings_models_endpoint_fetches_and_normalizes_list(
    settings_client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    seen: list[dict[str, object]] = []

    class _FakeOpenAI:
        def __init__(self, **kwargs):
            seen.append(kwargs)
            self.models = SimpleNamespace(
                list=lambda: SimpleNamespace(
                    data=[
                        SimpleNamespace(id="models/gemini-2.5-pro"),
                        SimpleNamespace(id="deepseek-chat"),
                        SimpleNamespace(id="deepseek-chat"),
                    ]
                )
            )

    monkeypatch.setattr(settings_route, "OpenAI", _FakeOpenAI)

    # 1. 未配置 Key 时提示错误
    no_key = settings_client.post(
        "/api/v1/settings/models",
        json={"target": "quick", "overrides": {"OPENAI_API_KEY": ""}},
    )
    assert no_key.status_code == 200
    assert no_key.json()["data"]["ok"] is False

    # 2. 携带临时输入的 Base URL 与 Key 拉取并去重归一化
    ok_resp = settings_client.post(
        "/api/v1/settings/models",
        json={
            "target": "quick",
            "overrides": {
                "OPENAI_API_BASE": "https://api.example.com/v1",
                "OPENAI_API_KEY": "sk-live-fetch",
            },
        },
    )
    assert ok_resp.status_code == 200
    data = ok_resp.json()["data"]
    assert data["ok"] is True
    assert data["models"] == ["deepseek-chat", "gemini-2.5-pro"]
    assert seen[-1]["base_url"] == "https://api.example.com/v1"
    assert seen[-1]["api_key"] == "sk-live-fetch"
