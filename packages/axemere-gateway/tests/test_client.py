"""Tests for the core axemere-gateway client, config, and headers."""

from __future__ import annotations

import os
from unittest import mock

import httpx
import pytest

from axemere.gateway import (
    AiGatewayClient,
    AiGatewayConfig,
    GatewayError,
    PolicyDeniedError,
    QuotaExceededError,
    ai_gateway_headers,
)


# ---------------------------------------------------------------------------
# AiGatewayConfig environment resolution
# ---------------------------------------------------------------------------


def test_config_reads_url_and_token_from_env():
    env = {
        "AXEMERE_GATEWAY_URL": "https://gw.example.com",
        "AXEMERE_GATEWAY_TOKEN": "tok-abc",
    }
    with mock.patch.dict(os.environ, env, clear=True):
        cfg = AiGatewayConfig()
    assert cfg.gateway_url == "https://gw.example.com"
    assert cfg.gateway_token == "tok-abc"


def test_config_falls_back_to_workload_token():
    env = {"AXEMERE_WORKLOAD_TOKEN": "legacy-tok"}
    with mock.patch.dict(os.environ, env, clear=True):
        cfg = AiGatewayConfig()
    assert cfg.gateway_token == "legacy-tok"


def test_config_gateway_token_takes_precedence_over_workload_token():
    env = {
        "AXEMERE_GATEWAY_TOKEN": "primary",
        "AXEMERE_WORKLOAD_TOKEN": "legacy",
    }
    with mock.patch.dict(os.environ, env, clear=True):
        cfg = AiGatewayConfig()
    assert cfg.gateway_token == "primary"


def test_config_defaults_when_env_absent():
    with mock.patch.dict(os.environ, {}, clear=True):
        cfg = AiGatewayConfig()
    assert cfg.gateway_url == "http://localhost:7080"
    assert cfg.gateway_token is None
    assert cfg.timeout == 120.0


def test_from_env_matches_bare_constructor():
    env = {"AXEMERE_GATEWAY_URL": "https://gw", "AXEMERE_GATEWAY_TOKEN": "t"}
    with mock.patch.dict(os.environ, env, clear=True):
        assert AiGatewayConfig.from_env() == AiGatewayConfig()


# ---------------------------------------------------------------------------
# Header building
# ---------------------------------------------------------------------------


def test_headers_include_auth_when_token_set():
    cfg = AiGatewayConfig(gateway_url="http://gw", gateway_token="tok-xyz")
    headers = ai_gateway_headers(cfg, target_host="api.openai.com")
    assert headers["Authorization"] == "Bearer tok-xyz"
    assert headers["X-MVGC-Target-Host"] == "api.openai.com"


def test_headers_omit_auth_when_token_empty():
    cfg = AiGatewayConfig(gateway_url="http://gw", gateway_token=None)
    headers = ai_gateway_headers(cfg)
    assert "Authorization" not in headers


def test_client_build_headers_includes_and_omits_auth():
    with_token = AiGatewayClient(AiGatewayConfig(gateway_token="tok-1"))
    assert with_token._build_headers()["Authorization"] == "Bearer tok-1"

    without_token = AiGatewayClient(AiGatewayConfig(gateway_token=None))
    assert "Authorization" not in without_token._build_headers()


# ---------------------------------------------------------------------------
# execute_sync error handling
# ---------------------------------------------------------------------------


def _response(status_code: int, payload: dict) -> httpx.Response:
    return httpx.Response(
        status_code,
        json=payload,
        request=httpx.Request("POST", "http://gw/v1/actions:execute"),
    )


def _patch_async_client(response: httpx.Response):
    """Patch httpx.AsyncClient so execute_sync returns *response* without I/O."""

    class _FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return response

    return mock.patch("axemere.gateway._client.httpx.AsyncClient", _FakeAsyncClient)


def _call_execute_sync(client: AiGatewayClient) -> None:
    client.execute_sync(
        provider="openai",
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
    )


def test_execute_sync_raises_gateway_error_when_url_empty():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="", gateway_token="t"))
    with pytest.raises(GatewayError):
        _call_execute_sync(client)


def test_execute_sync_4xx_raises_gateway_error():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    resp = _response(400, {"result": {"status_code": 400, "body": {"error": "bad request"}}})
    with _patch_async_client(resp):
        with pytest.raises(GatewayError) as exc_info:
            _call_execute_sync(client)
    assert exc_info.value.status_code == 400


def test_execute_sync_403_raises_policy_denied():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    resp = _response(403, {"decision": "deny", "decision_trace": {"reason": "blocked by policy"}})
    with _patch_async_client(resp):
        with pytest.raises(PolicyDeniedError) as exc_info:
            _call_execute_sync(client)
    assert exc_info.value.reason == "blocked by policy"


def test_execute_sync_429_raises_quota_exceeded():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    resp = _response(429, {"decision": "allow", "message": "over budget", "upgrade_url": "https://up"})
    with _patch_async_client(resp):
        with pytest.raises(QuotaExceededError) as exc_info:
            _call_execute_sync(client)
    assert exc_info.value.upgrade_url == "https://up"


def test_execute_sync_success_returns_content():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_1",
        "result": {
            "status_code": 200,
            "body": {
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "hello there"}}],
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider="openai",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert result.content == "hello there"
    assert result.record_id == "rec_1"


# ---------------------------------------------------------------------------
# Provider routing table
#
# Host/path values must match the MVGC gateway's provider registry
# (internal/types/provider_registry.go Hosts[0]) and openai_compat profiles
# exactly, or requests either get denied by auto-policy (wrong host) or 404
# upstream (wrong path).
# ---------------------------------------------------------------------------

# provider -> (host, path, format)
_EXPECTED_ROUTES = {
    "openai": ("api.openai.com", "/v1/chat/completions", "openai"),
    "anthropic": ("api.anthropic.com", "/v1/messages", "anthropic"),
    "gemini": ("generativelanguage.googleapis.com", "/v1beta/models/{model}:generateContent", "gemini"),
    "google": ("generativelanguage.googleapis.com", "/v1beta/models/{model}:generateContent", "gemini"),
    "cohere": ("api.cohere.com", "/v2/chat", "openai"),
    "deepseek": ("api.deepseek.com", "/v1/chat/completions", "openai"),
    "mistral": ("api.mistral.ai", "/v1/chat/completions", "openai"),
    "perplexity": ("api.perplexity.ai", "/chat/completions", "openai"),
    "xai": ("api.x.ai", "/v1/chat/completions", "openai"),
    "groq": ("api.groq.com", "/openai/v1/chat/completions", "openai"),
    "together": ("api.together.ai", "/v1/chat/completions", "openai"),
    "fireworks": ("api.fireworks.ai", "/inference/v1/chat/completions", "openai"),
    "openrouter": ("openrouter.ai", "/api/v1/chat/completions", "openai"),
    "nvidia-nim": ("integrate.api.nvidia.com", "/v1/chat/completions", "openai"),
    "upstage": ("api.upstage.ai", "/v1/chat/completions", "openai"),
    "qwen": ("dashscope-intl.aliyuncs.com", "/v1/chat/completions", "openai"),
    "moonshot": ("api.moonshot.ai", "/v1/chat/completions", "openai"),
    "minimax": ("api.minimax.io", "/v1/chat/completions", "openai"),
    "bytedance": ("ark.cn-beijing.volces.com", "/api/v3/chat/completions", "openai"),
    "stepfun": ("api.stepfun.com", "/v1/chat/completions", "openai"),
    "zhipu": ("api.z.ai", "/api/paas/v4/chat/completions", "openai"),
    "bedrock": ("bedrock-runtime.us-east-1.amazonaws.com", "", "openai"),
    "vertex": ("us-central1-aiplatform.googleapis.com", "", "openai"),
    "azure_openai": ("", "/v1/chat/completions", "openai"),
}


def test_provider_routes_cover_full_registry():
    from axemere.gateway import PROVIDER_ROUTES

    assert set(PROVIDER_ROUTES) == set(_EXPECTED_ROUTES)
    for provider, (host, path, fmt) in _EXPECTED_ROUTES.items():
        route = PROVIDER_ROUTES[provider]
        assert route["host"] == host, f"{provider}: expected host {host!r}, got {route['host']!r}"
        assert route["path"] == path, f"{provider}: expected path {path!r}, got {route['path']!r}"
        assert route["format"] == fmt, f"{provider}: expected format {fmt!r}, got {route['format']!r}"


@pytest.mark.parametrize(
    "provider",
    [
        # Previously wrong: Python core derived the path from a body-format
        # branch, so every non-anthropic/gemini provider got the OpenAI path
        # regardless of what it actually expects.
        "cohere",
        "groq",
        "fireworks",
        "openrouter",
        "perplexity",
        "zhipu",
        # Previously wrong host (api.minimax.chat) and path
        # (/v1/text/chatcompletion_v2 in Node/Go; here it inherited the
        # generic OpenAI path but the wrong host).
        "minimax",
    ],
)
def test_build_payload_uses_correct_path_for_previously_broken_providers(provider):
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = client._build_payload(
        provider=provider,
        model="some-model",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={},
    )
    expected_host, expected_path, _ = _EXPECTED_ROUTES[provider]
    assert payload["action"]["target_host"] == expected_host
    assert payload["action"]["target_path"] == expected_path


def test_build_payload_raises_on_unknown_provider():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    with pytest.raises(GatewayError, match="unknown provider"):
        client._build_payload(
            provider="not-a-real-provider",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=256,
            temperature=None,
            system=None,
            target_host=None,
            extra_params={},
        )


def test_build_payload_azure_openai_requires_target_host():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    with pytest.raises(GatewayError, match="target_host"):
        client._build_payload(
            provider="azure_openai",
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=256,
            temperature=None,
            system=None,
            target_host=None,
            extra_params={},
        )


def test_build_payload_target_host_override():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = client._build_payload(
        provider="azure_openai",
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host="my-resource.openai.azure.com",
        extra_params={},
    )
    assert payload["action"]["target_host"] == "my-resource.openai.azure.com"
    assert payload["action"]["target_path"] == "/v1/chat/completions"


def test_build_payload_project_id_override():
    client = AiGatewayClient(
        AiGatewayConfig(gateway_url="http://gw", gateway_token="t", project_id="prj_config")
    )
    payload = client._build_payload(
        provider="openai",
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        project_id="prj_override",
        extra_params={},
    )
    assert payload["attribution"]["project_id"] == "prj_override"


def test_build_payload_project_id_falls_back_to_config():
    client = AiGatewayClient(
        AiGatewayConfig(gateway_url="http://gw", gateway_token="t", project_id="prj_config")
    )
    payload = client._build_payload(
        provider="openai",
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={},
    )
    assert payload["attribution"]["project_id"] == "prj_config"


def test_execute_sync_threads_project_id_override_into_payload():
    """Regression test: project_id passed to execute()/execute_sync() must reach
    the request payload, not just be silently accepted and ignored."""
    client = AiGatewayClient(
        AiGatewayConfig(gateway_url="http://gw", gateway_token="t", project_id="prj_config")
    )
    payload = {
        "decision": "allow",
        "record_id": "rec_1",
        "result": {
            "status_code": 200,
            "body": {
                "model": "gpt-4o-mini",
                "choices": [{"message": {"role": "assistant", "content": "hi"}}],
            },
        },
    }
    resp = _response(200, payload)
    captured: dict = {}

    class _CapturingAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            captured["json"] = kwargs.get("json")
            return resp

    with mock.patch("axemere.gateway._client.httpx.AsyncClient", _CapturingAsyncClient):
        client.execute_sync(
            provider="openai",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hi"}],
            project_id="prj_call_override",
        )
    assert captured["json"]["attribution"]["project_id"] == "prj_call_override"


def test_build_payload_sends_ai_infer_action_type():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = client._build_payload(
        provider="openai",
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={},
    )
    assert payload["action"]["type"] == "ai.infer"
