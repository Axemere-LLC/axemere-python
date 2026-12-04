"""Tests for the core axemere-gateway client, config, and headers."""

from __future__ import annotations

import json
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


def test_execute_sync_anthropic_concatenates_multiple_text_blocks():
    # Direct coverage for AiGatewayClient._extract_content's "anthropic"
    # branch: a response can carry multiple text blocks (e.g. interleaved
    # thinking), and every one of them must be joined, not just the first.
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_ant_1",
        "result": {
            "status_code": 200,
            "body": {
                "model": "claude-3-5-sonnet-20241022",
                "content": [
                    {"type": "thinking", "thinking": "reasoning..."},
                    {"type": "text", "text": "a"},
                    {"type": "text", "text": "b"},
                ],
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider="anthropic",
            model="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert result.content == "ab"


def test_execute_sync_openai_tool_calls_pass_through():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_tc_openai",
        "result": {
            "status_code": 200,
            "body": {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc123",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                            }
                        ],
                    }
                }],
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider="openai",
            model="gpt-4o",
            messages=[{"role": "user", "content": "weather in NYC?"}],
        )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "call_abc123"
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments == '{"city": "NYC"}'


@pytest.mark.parametrize("provider", ["bedrock", "vertex"])
def test_execute_sync_bedrock_vertex_tool_calls_pass_through(provider):
    # Pins mvgc#619's fix: bedrock/vertex rewrite native (Claude-on-Bedrock,
    # Claude/Gemini-on-Vertex) responses into OpenAI chat-completion shape
    # server-side, now including tool_calls — so these providers route
    # through the same OpenAI-shape extraction branch as native openai.
    # Shape taken verbatim from a real gateway response and independently
    # live-verified through this SDK's own execute_sync() (not just the
    # proxy route) once mvgc#633 (the Execute-path request-construction
    # gap) was fixed — see test_live_bedrock_vertex_tool_calls in
    # test_live.py for the live round-trip; this one just pins client-side
    # parsing with a mock server.
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_tc_bedrock",
        "result": {
            "status_code": 200,
            "body": {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [{
                            "id": "tooluse_UC3P3eQqEs631dzYUXuobf",
                            "type": "function",
                            "function": {"name": "get_weather", "arguments": '{"location":"Boston"}'},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider=provider,
            model="us.anthropic.claude-haiku-4-5-20251001-v1:0",
            messages=[{"role": "user", "content": "weather in Boston?"}],
        )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "tooluse_UC3P3eQqEs631dzYUXuobf"
    assert result.tool_calls[0].name == "get_weather"
    assert json.loads(result.tool_calls[0].arguments) == {"location": "Boston"}


def test_execute_sync_cohere_extracts_content_from_message_block():
    # Fixture-verified: this is mvgc's own captured response
    # (internal/connectors/cohere/testdata/chat_plain.json). Cohere's v2
    # /v2/chat has NO "choices" array — message sits at the top level, and
    # its content is an array of blocks (like Anthropic), not a plain
    # string like OpenAI. Before this fix, PROVIDER_ROUTES labeled cohere
    # "openai"-shape for response parsing, so this silently returned "".
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_cohere_1",
        "result": {
            "status_code": 200,
            "body": {
                "id": "7f657b27-0a03-4b3a-bd46-a43359a8d0a7",
                "message": {
                    "role": "assistant",
                    "content": [{"type": "text", "text": "Hello there, human!"}],
                },
                "finish_reason": "COMPLETE",
                "usage": {
                    "billed_units": {"input_tokens": 7, "output_tokens": 5},
                    "tokens": {"input_tokens": 208, "output_tokens": 6},
                },
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider="cohere",
            model="command-r",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert result.content == "Hello there, human!"


def test_execute_sync_cohere_tool_calls_extracted_from_message_block():
    # NOT fixture-verified (no live Cohere credential was available to
    # capture a real tool-calling response) — based on Cohere's documented
    # v2 API, which deliberately mirrors OpenAI's tool_calls shape at
    # message.tool_calls[]. Re-verify against a live response if this ever
    # becomes available; see axemere-sdks#11 Group C.
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_cohere_tc",
        "result": {
            "status_code": 200,
            "body": {
                "message": {
                    "role": "assistant",
                    "tool_plan": "I will check the weather.",
                    "tool_calls": [{
                        "id": "get_weather_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"location":"Boston"}'},
                    }],
                },
                "finish_reason": "TOOL_CALL",
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider="cohere",
            model="command-r",
            messages=[{"role": "user", "content": "weather in Boston?"}],
        )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "get_weather_1"
    assert result.tool_calls[0].name == "get_weather"
    assert result.tool_calls[0].arguments == '{"location":"Boston"}'


def test_execute_sync_anthropic_tool_use_blocks_extracted():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_tc_ant",
        "result": {
            "status_code": 200,
            "body": {
                "content": [
                    {"type": "text", "text": "Let me check."},
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "NYC"}},
                ],
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider="anthropic",
            model="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "weather in NYC?"}],
        )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id == "toolu_1"
    assert result.tool_calls[0].name == "get_weather"
    assert json.loads(result.tool_calls[0].arguments) == {"city": "NYC"}


@pytest.mark.parametrize("provider", ["gemini", "google"])
def test_execute_sync_gemini_function_call_extracted_with_id_synthesized(provider):
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_tc_gem",
        "result": {
            "status_code": 200,
            "body": {
                "candidates": [
                    {"content": {"parts": [
                        {"functionCall": {"name": "get_weather", "args": {"city": "NYC"}}},
                    ]}},
                ],
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider=provider,
            model="gemini-2.0-flash",
            messages=[{"role": "user", "content": "weather in NYC?"}],
        )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].id.startswith("call_")
    assert result.tool_calls[0].name == "get_weather"
    assert json.loads(result.tool_calls[0].arguments) == {"city": "NYC"}


def test_execute_sync_gemini_function_call_preserves_existing_id():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_tc_gem_id",
        "result": {
            "status_code": 200,
            "body": {
                "candidates": [
                    {"content": {"parts": [
                        {"functionCall": {"id": "gem_call_1", "name": "get_weather", "args": {}}},
                    ]}},
                ],
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider="gemini",
            model="gemini-2.0-flash",
            messages=[{"role": "user", "content": "weather?"}],
        )
    assert result.tool_calls[0].id == "gem_call_1"


def test_execute_sync_no_tool_calls_returns_empty_list():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_no_tc",
        "result": {
            "status_code": 200,
            "body": {"choices": [{"message": {"role": "assistant", "content": "hello"}}]},
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider="openai",
            model="gpt-4o",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert result.tool_calls == []


# ---------------------------------------------------------------------------
# Gemini request-side tools translation
# ---------------------------------------------------------------------------


def test_build_payload_gemini_translates_openai_shaped_tools():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = client._build_payload(
        provider="gemini",
        model="gemini-2.0-flash",
        messages=[{"role": "user", "content": "weather?"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
            }]
        },
    )
    tools = payload["action"]["params"]["tools"]
    assert len(tools) == 1
    declarations = tools[0]["functionDeclarations"]
    assert len(declarations) == 1
    assert declarations[0]["name"] == "get_weather"
    assert declarations[0]["description"] == "Get the weather"
    assert "additionalProperties" not in declarations[0]["parameters"]
    assert declarations[0]["parameters"]["properties"]["city"]["type"] == "string"


def test_build_payload_gemini_strips_unsupported_schema_fields_recursively():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = client._build_payload(
        provider="gemini",
        model="gemini-2.0-flash",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={
            "tools": [{
                "type": "function",
                "function": {
                    "name": "nested",
                    "parameters": {
                        "type": "object",
                        "additionalProperties": False,
                        "strict": True,
                        "properties": {
                            "address": {
                                "type": "object",
                                "additionalProperties": False,
                                "properties": {"city": {"type": "string"}},
                            }
                        },
                    },
                },
            }]
        },
    )
    params = payload["action"]["params"]["tools"][0]["functionDeclarations"][0]["parameters"]
    assert "additionalProperties" not in params
    assert "strict" not in params
    assert "additionalProperties" not in params["properties"]["address"]


def test_build_payload_gemini_leaves_native_tool_blocks_unchanged():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    native_tool = {"functionDeclarations": [{"name": "already_native"}]}
    payload = client._build_payload(
        provider="gemini",
        model="gemini-2.0-flash",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={"tools": [native_tool]},
    )
    assert payload["action"]["params"]["tools"] == [native_tool]


@pytest.mark.parametrize(
    "openai_choice,gemini_config",
    [
        ("auto", {"mode": "AUTO"}),
        ("required", {"mode": "ANY"}),
        ("none", {"mode": "NONE"}),
        (
            {"type": "function", "function": {"name": "get_weather"}},
            {"mode": "ANY", "allowedFunctionNames": ["get_weather"]},
        ),
    ],
)
def test_build_payload_gemini_translates_tool_choice_into_tool_config(openai_choice, gemini_config):
    # Live-verified: Gemini's real API rejects a top-level tool_choice field
    # outright with a 400 ("Unknown name \"tool_choice\": Cannot find
    # field."). All four values live-verified to produce the expected
    # behavior, including "none" genuinely suppressing tool use (unlike
    # Anthropic's tool_choice="none", which doesn't).
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = client._build_payload(
        provider="gemini",
        model="gemini-3.8-flash",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={"tool_choice": openai_choice},
    )
    params = payload["action"]["params"]
    assert "tool_choice" not in params
    assert params["toolConfig"] == {"functionCallingConfig": gemini_config}


def test_build_payload_non_gemini_tools_pass_through_untouched():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    openai_tool = {"type": "function", "function": {"name": "get_weather", "parameters": {}}}
    payload = client._build_payload(
        provider="openai",
        model="gpt-4o",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={"tools": [openai_tool]},
    )
    assert payload["action"]["params"]["tools"] == [openai_tool]


# ---------------------------------------------------------------------------
# Anthropic request-side tools/tool_choice translation
# ---------------------------------------------------------------------------


def test_build_payload_anthropic_translates_openai_shaped_tools():
    # Live-verified: Anthropic's real API rejects OpenAI-shaped tools
    # outright with a 400 ("Input tag 'function' ... does not match any of
    # the expected tags"). This translation is what makes a real tool call
    # work at all.
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = client._build_payload(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        messages=[{"role": "user", "content": "weather?"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }]
        },
    )
    tools = payload["action"]["params"]["tools"]
    assert tools == [{
        "name": "get_weather",
        "description": "Get the weather",
        "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
    }]


def test_build_payload_anthropic_leaves_native_tool_blocks_unchanged():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    native_tool = {"name": "already_native", "input_schema": {"type": "object"}}
    payload = client._build_payload(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={"tools": [native_tool]},
    )
    assert payload["action"]["params"]["tools"] == [native_tool]


@pytest.mark.parametrize(
    "openai_choice,anthropic_choice",
    [
        ("auto", {"type": "auto"}),
        ("required", {"type": "any"}),
        ("none", {"type": "none"}),
        ({"type": "function", "function": {"name": "get_weather"}}, {"type": "tool", "name": "get_weather"}),
    ],
)
def test_build_payload_anthropic_translates_tool_choice(openai_choice, anthropic_choice):
    # "auto" and "required"/force-specific are live-verified to produce the
    # expected behavior; "none" is live-verified only as syntactically
    # accepted (no 400) — see _translate_anthropic_tool_choice's docstring.
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = client._build_payload(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={"tool_choice": openai_choice},
    )
    assert payload["action"]["params"]["tool_choice"] == anthropic_choice


def test_build_payload_anthropic_tool_choice_passthrough_when_already_native():
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    native_choice = {"type": "tool", "name": "get_weather"}
    payload = client._build_payload(
        provider="anthropic",
        model="claude-haiku-4-5-20251001",
        messages=[{"role": "user", "content": "hi"}],
        max_tokens=256,
        temperature=None,
        system=None,
        target_host=None,
        extra_params={"tool_choice": native_choice},
    )
    assert payload["action"]["params"]["tool_choice"] == native_choice


@pytest.mark.parametrize("provider", ["gemini", "google"])
def test_execute_sync_gemini_extracts_content_from_candidates(provider):
    # Direct coverage for AiGatewayClient._extract_content's "gemini"/"google"
    # branch, and that both provider-name aliases route through it.
    client = AiGatewayClient(AiGatewayConfig(gateway_url="http://gw", gateway_token="t"))
    payload = {
        "decision": "allow",
        "record_id": "rec_gem_1",
        "result": {
            "status_code": 200,
            "body": {
                "candidates": [
                    {"content": {"parts": [{"text": "Hello "}, {"text": "from Gemini"}]}},
                ],
            },
        },
    }
    resp = _response(200, payload)
    with _patch_async_client(resp):
        result = client.execute_sync(
            provider=provider,
            model="gemini-1.5-pro",
            messages=[{"role": "user", "content": "hi"}],
        )
    assert result.content == "Hello from Gemini"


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
    "azure_openai": ("", "/openai/deployments/{model}/chat/completions?api-version=2024-12-01-preview", "openai"),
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
    assert payload["action"]["target_path"] == "/openai/deployments/gpt-4o/chat/completions?api-version=2024-12-01-preview"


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
