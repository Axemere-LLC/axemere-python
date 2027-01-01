"""Live integration tests — require real gateway credentials.

These tests run against the managed Axemere AI Gateway and are skipped
automatically when AXEMERE_GATEWAY_TOKEN is not set. To run them:

    source tests/.env
    pytest python/packages/axemere-gateway/tests/test_live.py -v

The gateway URL defaults to https://us.gw.axemere.ai unless
AXEMERE_GATEWAY_URL is set.
"""

from __future__ import annotations

import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("AXEMERE_GATEWAY_TOKEN"),
    reason="AXEMERE_GATEWAY_TOKEN not set — skipping live gateway tests",
)

_GATEWAY_URL = os.environ.get("AXEMERE_GATEWAY_URL", "https://us.gw.axemere.ai")
_PROVIDER = "anthropic"
_MODEL = "claude-haiku-4-5-20251001"

# Substrings of a PolicyDeniedError reason that mean "this gateway test
# account's environment doesn't have this provider set up" rather than a
# real regression -- seen in practice: "credential not available: ..." (no
# credential stored) and "no route configured for this target host" (no
# route/connector wired up at all, distinct from a missing credential).
_ENV_GAP_REASON_MARKERS = ("credential", "no route configured")


def _skip_if_env_gap(exc, provider):
    """Skips the current test if exc is an environment-configuration gap
    (axemere-sdks#65), re-raises otherwise. exc must be a PolicyDeniedError."""
    reason = exc.reason or ""
    if any(marker in reason for marker in _ENV_GAP_REASON_MARKERS):
        pytest.skip(f"no {provider} route/credential configured on this gateway test account: {exc}")
    raise exc


def _make_client(labels=None):
    from axemere.gateway import AiGatewayClient, AiGatewayConfig

    cfg = AiGatewayConfig(
        gateway_url=_GATEWAY_URL,
        gateway_token=os.environ["AXEMERE_GATEWAY_TOKEN"],
        labels=labels or {},
    )
    return AiGatewayClient(cfg)


# ---------------------------------------------------------------------------
# Basic completion
# ---------------------------------------------------------------------------


def test_live_basic_completion():
    """Execute a minimal completion and verify non-empty content is returned."""
    client = _make_client()
    result = client.execute_sync(
        provider=_PROVIDER,
        model=_MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        max_tokens=10,
    )
    assert result.content, "Expected non-empty content from live gateway"
    assert result.record_id, "Expected a record_id from live gateway"
    assert result.metering is not None, "Expected metering data from live gateway"
    assert result.metering.tokens_out > 0, "Expected tokens_out > 0"


# ---------------------------------------------------------------------------
# Basic completion across providers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "provider,model,max_tokens,target_host",
    [
        ("openai", "gpt-4o-mini", 10, None),
        # gemini-3.8-flash spends part of its token budget on invisible
        # "thinking" tokens before producing visible output; 10 is consumed
        # entirely by thinking, leaving nothing for the actual reply.
        ("gemini", "gemini-3.8-flash", 200, None),
        ("cohere", "command-a-03-2025", 10, None),
        # azure_openai has no static host and no gateway-side path rewriting
        # (internal/connectors/azure_openai/connector.go just concatenates
        # host+TargetPath verbatim) — this is the one case that exercises
        # PROVIDER_ROUTES' Azure-specific deployment path, not just a bare
        # model name in a generic path.
        ("azure_openai", "gpt-4o", 10, "mvgc-provider-testing.openai.azure.com"),
    ],
)
def test_live_basic_completion_across_providers(provider, model, max_tokens, target_host):
    """Exercises providers beyond Anthropic.

    The request/response shaping fixed in axemere-sdks#14 (Gemini's
    "contents" shape) and axemere-sdks#12 (Gemini content extraction) only
    matter once something actually calls Gemini live; Anthropic alone
    doesn't catch provider-specific shaping bugs since it was already
    correct before those fixes landed.
    """
    from axemere.gateway import PolicyDeniedError

    client = _make_client()
    try:
        result = client.execute_sync(
            provider=provider,
            model=model,
            target_host=target_host,
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
            max_tokens=max_tokens,
        )
    except PolicyDeniedError as exc:
        # This gateway test account may have no credential or no route at
        # all for some providers; that's an account/environment-configuration
        # gap, not a code regression — skip rather than fail. A real
        # request/response shaping bug would surface as a different error
        # (an upstream 4xx) once the provider is actually set up.
        _skip_if_env_gap(exc, provider)
    assert result.content, "Expected non-empty content from live gateway"
    assert result.record_id, "Expected a record_id from live gateway"


# ---------------------------------------------------------------------------
# bedrock/vertex tool calls
# ---------------------------------------------------------------------------

_GET_WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a location",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string", "description": "City name"}},
            "required": ["location"],
        },
    },
}


@pytest.mark.parametrize(
    "provider,model,plain_max_tokens",
    [
        ("bedrock", "us.anthropic.claude-haiku-4-5-20251001-v1:0", 10),
        # gemini-3.8-flash spends part of its token budget on invisible
        # "thinking" tokens before producing visible output; 10 is consumed
        # entirely by thinking, leaving nothing for the actual reply.
        ("vertex", "gemini-3.8-flash", 200),
    ],
)
def test_live_bedrock_vertex_tool_calls(provider, model, plain_max_tokens):
    """Exercises bedrock/vertex through execute_sync() itself, plain and with tools.

    These previously failed on every request, tools or not, due to mvgc#633
    (neither connector built its upstream request from the explicit action
    API's params at all). Fixed and independently re-verified live; this
    pins the fix against a regression.
    """
    from axemere.gateway import PolicyDeniedError

    client = _make_client()

    try:
        plain = client.execute_sync(
            provider=provider,
            model=model,
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
            max_tokens=plain_max_tokens,
        )
    except PolicyDeniedError as exc:
        _skip_if_env_gap(exc, provider)
    assert plain.content, "Expected non-empty content from live gateway"

    with_tools = client.execute_sync(
        provider=provider,
        model=model,
        messages=[{"role": "user", "content": "What is the weather in Boston?"}],
        max_tokens=200,
        tools=[_GET_WEATHER_TOOL],
    )
    assert len(with_tools.tool_calls) == 1
    assert with_tools.tool_calls[0].name == "get_weather"


def test_live_cohere_tool_calls():
    """Cohere's explicit-mode connector used to drop every param besides
    model/messages/max_tokens, so tools/tool_choice never reached Cohere at
    all (mvgc#624). Fixed server-side and independently re-verified live
    against /v1/actions:execute (not proxy mode, which mvgc's own fix
    verification used); this pins the fix against a regression.
    """
    client = _make_client()
    result = client.execute_sync(
        provider="cohere",
        model="command-a-03-2025",
        messages=[{"role": "user", "content": "What is the weather in Boston? You MUST call the get_weather function."}],
        max_tokens=200,
        tools=[_GET_WEATHER_TOOL],
        tool_choice="required",
    )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"


# ---------------------------------------------------------------------------
# Anthropic tool-definition translation
# ---------------------------------------------------------------------------


def test_live_anthropic_openai_shaped_tools_translated():
    """Anthropic's real API rejects OpenAI-shaped tools outright with a 400.

    This pins the fix (_translate_anthropic_tools/_translate_anthropic_tool_choice)
    against a real response: an OpenAI-shaped tool definition and a
    tool_choice="required" both get translated into Anthropic's native
    shape, and the model actually calls the tool.
    """
    client = _make_client()
    result = client.execute_sync(
        provider="anthropic",
        model=_MODEL,
        messages=[{"role": "user", "content": "What is the weather in Boston?"}],
        max_tokens=200,
        tools=[_GET_WEATHER_TOOL],
        tool_choice="required",
    )
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"


# ---------------------------------------------------------------------------
# Gemini tool_choice translation
# ---------------------------------------------------------------------------


def test_live_gemini_tool_choice_none_suppresses_tool_use():
    """Gemini's real API rejects a top-level tool_choice field outright with
    a 400. This pins the fix (_translate_gemini_tool_choice) against a real
    response: tool_choice="none" is moved into toolConfig.functionCallingConfig
    and genuinely suppresses tool use (unlike Anthropic's tool_choice="none",
    which doesn't)."""
    from axemere.gateway import PolicyDeniedError

    client = _make_client()
    try:
        result = client.execute_sync(
            provider="gemini",
            model="gemini-3.8-flash",
            messages=[{"role": "user", "content": "What is the weather in Boston?"}],
            max_tokens=200,
            tools=[_GET_WEATHER_TOOL],
            tool_choice="none",
        )
    except PolicyDeniedError as exc:
        _skip_if_env_gap(exc, "gemini")
    assert result.tool_calls == []
    assert result.content


def test_live_gemini_tool_choice_required_forces_tool_use():
    from axemere.gateway import PolicyDeniedError

    client = _make_client()
    try:
        result = client.execute_sync(
            provider="gemini",
            model="gemini-3.8-flash",
            messages=[{"role": "user", "content": "What is the weather in Boston?"}],
            max_tokens=200,
            tools=[_GET_WEATHER_TOOL],
            tool_choice="required",
        )
    except PolicyDeniedError as exc:
        _skip_if_env_gap(exc, "gemini")
    assert len(result.tool_calls) == 1
    assert result.tool_calls[0].name == "get_weather"


# ---------------------------------------------------------------------------
# Streaming
# ---------------------------------------------------------------------------


def test_live_streaming():
    """Stream a short response and verify chunks arrive with final metering."""
    import asyncio

    client = _make_client()

    async def _run():
        chunks = []
        async for chunk in await client.stream(
            provider=_PROVIDER,
            model=_MODEL,
            messages=[{"role": "user", "content": "Count to three: 1, 2, 3."}],
            max_tokens=20,
        ):
            chunks.append(chunk)
        return chunks

    chunks = asyncio.run(_run())
    assert chunks, "Expected at least one streaming chunk"

    content_chunks = [c for c in chunks if not c.is_final]
    final_chunks = [c for c in chunks if c.is_final]

    assert content_chunks, "Expected at least one content chunk before final"
    assembled = "".join(c.content for c in content_chunks)
    assert assembled, "Expected assembled content to be non-empty"

    assert final_chunks, "Expected a final chunk marking end of stream"
    final = final_chunks[-1]
    assert final.metering is not None, "Expected metering data on final streaming chunk"


# ---------------------------------------------------------------------------
# labels_dropped (X-MVGC-Labels-Dropped) — both ingress paths
#
# Covers the Action API (execute_sync/stream_sync) and proxy mode (raw HTTP
# via the gateway's header-based routing). over_cap is used as the canary for
# "the gateway dropped something and reported it correctly" — the gateway
# applies the identical cap/validation/reporting rule to invalid keys/values,
# which the mocked unit tests already cover exhaustively; a second paid live
# case here would duplicate that signal without adding confidence.
# ---------------------------------------------------------------------------


def test_live_labels_dropped_action_api_normal_call_has_no_drop():
    """A normal label set must not trigger a drop on the Action API."""
    client = _make_client(labels={"env": "sdk-live-test"})
    result = client.execute_sync(
        provider=_PROVIDER,
        model=_MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        max_tokens=10,
    )
    assert result.content
    assert result.labels_dropped is None


def test_live_labels_dropped_action_api_over_cap():
    """Sending 101 labels through execute_sync() must report exactly one over_cap drop."""
    labels = {f"label_{i}": f"v{i}" for i in range(101)}
    client = _make_client(labels=labels)
    result = client.execute_sync(
        provider=_PROVIDER,
        model=_MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        max_tokens=10,
    )
    assert result.content, "The call must still succeed when labels are dropped"
    assert result.labels_dropped is not None
    assert result.labels_dropped.count == 1
    assert result.labels_dropped.reasons == ["over_cap"]
    assert len(result.labels_dropped.keys) == 1


def test_live_labels_dropped_action_api_over_cap_streaming():
    """The same over_cap drop must be reported on stream_sync()'s final chunk."""
    labels = {f"label_{i}": f"v{i}" for i in range(101)}
    client = _make_client(labels=labels)
    chunks = client.stream_sync(
        provider=_PROVIDER,
        model=_MODEL,
        messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        max_tokens=10,
    )
    non_final = [c for c in chunks if not c.is_final]
    final = [c for c in chunks if c.is_final]
    assert all(c.labels_dropped is None for c in non_final)
    assert len(final) == 1
    assert final[0].labels_dropped is not None
    assert final[0].labels_dropped.count == 1
    assert final[0].labels_dropped.reasons == ["over_cap"]


def test_live_labels_dropped_proxy_mode_malformed_header():
    """Proxy mode (header-based routing) must report malformed_header for invalid JSON.

    Exercises the same header-based routing the wrapper packages use
    (X-MVGC-Target-Host + X-MVGC-Labels), via a raw httpx call rather than a
    sibling wrapper package — axemere-gateway has no runtime or test
    dependency on axemere-gateway-anthropic, and shouldn't gain one just for
    this test. ``ai_gateway_headers()`` is the same helper those wrappers use.
    """
    import httpx

    from axemere.gateway import AiGatewayConfig, PLACEHOLDER_API_KEY, ai_gateway_headers

    cfg = AiGatewayConfig(gateway_url=_GATEWAY_URL, gateway_token=os.environ["AXEMERE_GATEWAY_TOKEN"])
    headers = ai_gateway_headers(cfg, target_host="api.anthropic.com")
    headers["anthropic-version"] = "2023-06-01"
    headers["x-api-key"] = PLACEHOLDER_API_KEY
    headers["X-MVGC-Labels"] = "{not-valid-json"

    resp = httpx.post(
        f"{_GATEWAY_URL}/v1/messages",
        headers=headers,
        json={
            "model": _MODEL,
            "max_tokens": 10,
            "messages": [{"role": "user", "content": "Reply with the single word: pong"}],
        },
        timeout=30.0,
    )
    assert resp.headers.get("X-MVGC-Labels-Dropped") == "0; reasons=malformed_header"
    body = resp.json()
    assert body["content"][0]["text"]


# ---------------------------------------------------------------------------
# Error on bad token
# ---------------------------------------------------------------------------


def test_live_bad_token_raises_error():
    """A request with an invalid token must raise a GatewayError."""
    from axemere.gateway import AiGatewayClient, AiGatewayConfig, GatewayError

    cfg = AiGatewayConfig(
        gateway_url=_GATEWAY_URL,
        gateway_token="axm_k_invalid_token_for_testing",
    )
    client = AiGatewayClient(cfg)

    with pytest.raises(GatewayError):
        client.execute_sync(
            provider=_PROVIDER,
            model=_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
        )
