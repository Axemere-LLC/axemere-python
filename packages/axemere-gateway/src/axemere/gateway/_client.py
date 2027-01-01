"""AiGatewayClient: framework-independent async client for the Axemere AI Gateway."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, AsyncIterator, Dict, List, Optional, TypedDict

import httpx

from axemere.gateway._config import AiGatewayConfig
from axemere.gateway._errors import (
    GatewayError,
    GatewayTimeoutError,
    PolicyDeniedError,
    QuotaExceededError,
)
from axemere.gateway._types import (
    CostBreakdownItem,
    ExecuteResponse,
    LabelsDropped,
    Metering,
    StreamChunk,
    ToolCall,
)

_logger = logging.getLogger("axemere.gateway")

# Response header the gateway sets when it drops one or more attribution
# labels (over the per-call cap, invalid key/value, or an unparseable labels
# header on the request).
_LABELS_DROPPED_HEADER = "X-MVGC-Labels-Dropped"


def _extract_openai_format_text(content: Any) -> str:
    """Extracts plain text from an OpenAI-format ``content`` field, which is
    usually a string but can be a list of typed blocks for reasoning models
    (e.g. mistral-large-latest sends ``{"type": "thinking", ...}`` alongside
    ``{"type": "text", ...}``). Returns "" for anything else rather than the
    raw value, so callers never get a non-string where a string is promised.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        )
    return ""


def _parse_labels_dropped_header(raw: Optional[str]) -> Optional[LabelsDropped]:
    """Parses the X-MVGC-Labels-Dropped response header, formatted as
    "<count>; reasons=<csv>; keys=<csv>" (keys only -- label values are never
    included). Returns None when raw is empty (nothing was dropped).

    Parsing is lenient: an unparseable count defaults to 0 rather than
    discarding the whole header, since the gateway is the sole producer of
    this format and a strict parser would only turn a minor server-side
    formatting change into a client-side crash.
    """
    if not raw:
        return None

    dropped = LabelsDropped()
    for i, part in enumerate(raw.split(";")):
        part = part.strip()
        if not part:
            continue
        if i == 0:
            try:
                dropped.count = int(part)
            except ValueError:
                dropped.count = 0
            continue
        key, sep, value = part.partition("=")
        if not sep:
            continue
        items = [item.strip() for item in value.split(",") if item.strip()]
        if key.strip() == "reasons":
            dropped.reasons = items
        elif key.strip() == "keys":
            dropped.keys = items
    return dropped


def _log_labels_dropped(dropped: Optional[LabelsDropped]) -> None:
    """Logs a warning when the gateway reports dropped labels, so a caller who
    never reads ExecuteResponse.labels_dropped / StreamChunk.labels_dropped
    still sees it surfaced somewhere.
    """
    if dropped is None:
        return
    _logger.warning(
        "axemere gateway dropped %d attribution label(s): reasons=%s keys=%s",
        dropped.count,
        ",".join(dropped.reasons),
        ",".join(dropped.keys),
    )

# ------------------------------------------------------------------
# Provider routing table
#
# Maps provider name -> {host, path, format}. Kept in sync with the MVGC
# gateway's provider registry (internal/types/provider_registry.go) and
# openai_compat profiles (internal/connectors/openai_compat/profiles.go).
# This is the single source of truth for routing across the SDK; the
# LangChain package imports PROVIDER_ROUTES rather than keeping its own copy.
#
# "format" controls how the request body and response are shaped:
#   "openai"    - OpenAI Chat Completions format. Used by every
#                 openai_compat provider too, since the gateway routes
#                 them all identically.
#   "anthropic" - Anthropic Messages format (system prompt split out).
#   "gemini"    - Google Gemini generateContent format.
#
# "path" may contain {model} as a placeholder, substituted at call time.
# bedrock/vertex/custom derive routing server-side from the credential and
# never read target_path; their host exists only to satisfy gateway policy
# (custom's is a pure placeholder -- there's no real host to pick the way
# bedrock/vertex can pick a representative region).
# azure_openai has no static host - callers must supply target_host.
# ------------------------------------------------------------------
class ProviderRoute(TypedDict):
    host: str
    path: str
    format: str


PROVIDER_ROUTES: Dict[str, ProviderRoute] = {
    "openai": {"host": "api.openai.com", "path": "/v1/chat/completions", "format": "openai"},
    "anthropic": {"host": "api.anthropic.com", "path": "/v1/messages", "format": "anthropic"},
    "gemini": {
        "host": "generativelanguage.googleapis.com",
        "path": "/v1beta/models/{model}:generateContent",
        "format": "gemini",
    },
    "google": {
        "host": "generativelanguage.googleapis.com",
        "path": "/v1beta/models/{model}:generateContent",
        "format": "gemini",
    },
    "cohere": {"host": "api.cohere.com", "path": "/v2/chat", "format": "openai"},
    "deepseek": {"host": "api.deepseek.com", "path": "/v1/chat/completions", "format": "openai"},
    "mistral": {"host": "api.mistral.ai", "path": "/v1/chat/completions", "format": "openai"},
    "perplexity": {"host": "api.perplexity.ai", "path": "/chat/completions", "format": "openai"},
    "xai": {"host": "api.x.ai", "path": "/v1/chat/completions", "format": "openai"},
    "groq": {"host": "api.groq.com", "path": "/openai/v1/chat/completions", "format": "openai"},
    "together": {"host": "api.together.ai", "path": "/v1/chat/completions", "format": "openai"},
    "fireworks": {
        "host": "api.fireworks.ai",
        "path": "/inference/v1/chat/completions",
        "format": "openai",
    },
    "openrouter": {"host": "openrouter.ai", "path": "/api/v1/chat/completions", "format": "openai"},
    "nvidia-nim": {
        "host": "integrate.api.nvidia.com",
        "path": "/v1/chat/completions",
        "format": "openai",
    },
    "upstage": {"host": "api.upstage.ai", "path": "/v1/chat/completions", "format": "openai"},
    "qwen": {
        "host": "dashscope-intl.aliyuncs.com",
        "path": "/v1/chat/completions",
        "format": "openai",
    },
    "moonshot": {"host": "api.moonshot.ai", "path": "/v1/chat/completions", "format": "openai"},
    "minimax": {"host": "api.minimax.io", "path": "/v1/chat/completions", "format": "openai"},
    "stepfun": {"host": "api.stepfun.com", "path": "/v1/chat/completions", "format": "openai"},
    "zhipu": {"host": "api.z.ai", "path": "/api/paas/v4/chat/completions", "format": "openai"},
    "bedrock": {
        "host": "bedrock-runtime.us-east-1.amazonaws.com",
        "path": "",
        "format": "openai",
    },
    # The 5 regional hosts "vertex" used to carry were removed from the MVGC
    # registry 2026-12-03 (mvgc#632): every one of them 404s for every Gemini
    # generation. aiplatform.googleapis.com (no region prefix) is the only
    # host that's ever actually live.
    "vertex": {
        "host": "aiplatform.googleapis.com",
        "path": "",
        "format": "openai",
    },
    # Azure's own REST shape, not the generic OpenAI-compatible path: the
    # deployment name goes in the path (not "model" in the body, though we
    # still send that too — Azure ignores it) and api-version is a required
    # query parameter the azure_openai connector never adds itself
    # (internal/connectors/azure_openai/connector.go just concatenates
    # host+TargetPath verbatim, no rewriting).
    "azure_openai": {
        "host": "",
        "path": "/openai/deployments/{model}/chat/completions?api-version=2024-12-01-preview",
        "format": "openai",
    },
    # BYOC/catalog routing (mvgc's DynamicConnector). Like bedrock/vertex,
    # the real destination is resolved server-side from the credential
    # (connector_id "custom:<id>"), not from anything in this table --
    # "host" is a pure placeholder (matching the registry's own
    # Hosts[0], "custom.proxy.mvgc.internal") and "path" is never read.
    # "format": "openai" is just the default body shape (plain messages
    # pass-through); a caller whose custom endpoint needs something else
    # can already override any field via **extra_params.
    "custom": {
        "host": "custom.proxy.mvgc.internal",
        "path": "",
        "format": "openai",
    },
}


def _strip_unsupported_schema_fields(schema: Any) -> Any:
    """Recursively strip JSON Schema fields Gemini's API rejects (e.g. additionalProperties, strict)."""
    if isinstance(schema, dict):
        return {
            k: _strip_unsupported_schema_fields(v)
            for k, v in schema.items()
            if k not in ("additionalProperties", "strict")
        }
    if isinstance(schema, list):
        return [_strip_unsupported_schema_fields(v) for v in schema]
    return schema


def _translate_gemini_tools(tools: Any) -> Any:
    """Convert OpenAI-shaped function tools into Gemini's functionDeclarations shape.

    Native Gemini tool blocks (already containing "functionDeclarations") pass
    through unchanged, so callers who already speak Gemini's format directly
    aren't double-converted.
    """
    if not isinstance(tools, list):
        return tools

    declarations = []
    passthrough = []
    for tool in tools:
        if not isinstance(tool, dict) or "functionDeclarations" in tool:
            passthrough.append(tool)
            continue
        fn = tool.get("function")
        if tool.get("type") != "function" or not isinstance(fn, dict):
            passthrough.append(tool)
            continue
        declaration: Dict[str, Any] = {"name": fn.get("name", "")}
        if "description" in fn:
            declaration["description"] = fn["description"]
        if "parameters" in fn:
            declaration["parameters"] = _strip_unsupported_schema_fields(fn["parameters"])
        declarations.append(declaration)

    result = list(passthrough)
    if declarations:
        result.append({"functionDeclarations": declarations})
    return result


def _translate_gemini_tool_choice(tool_choice: Any) -> Any:
    """Convert OpenAI-shaped tool_choice into Gemini's toolConfig shape.

    Gemini's real API has no top-level ``tool_choice`` field at all — sending
    one gets a flat 400 ("Unknown name \"tool_choice\": Cannot find field.").
    Tool-use steering lives at ``toolConfig.functionCallingConfig.mode``
    (``AUTO`` | ``ANY`` | ``NONE``), plus ``allowedFunctionNames`` to force a
    specific tool. The caller of this function is responsible for moving the
    *key* from ``tool_choice`` to ``toolConfig`` in the outgoing params — this
    only translates the *value*. A dict already shaped like Gemini's (having
    "functionCallingConfig") passes through unchanged.
    """
    if tool_choice == "auto":
        return {"functionCallingConfig": {"mode": "AUTO"}}
    if tool_choice == "required":
        return {"functionCallingConfig": {"mode": "ANY"}}
    if tool_choice == "none":
        return {"functionCallingConfig": {"mode": "NONE"}}
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and "name" in fn:
            return {
                "functionCallingConfig": {
                    "mode": "ANY",
                    "allowedFunctionNames": [fn["name"]],
                }
            }
    return tool_choice


def _translate_anthropic_tools(tools: Any) -> Any:
    """Convert OpenAI-shaped function tools into Anthropic's custom-tool shape.

    Anthropic's ``type`` field is a discriminator for its own built-in tools
    (``bash_20250124``, ``web_search_20250305``, etc.) plus ``custom`` — it has
    no ``"type": "function"`` convention, and its schema field is
    ``input_schema``, not ``parameters``. A caller sending OpenAI-shaped tools
    gets a hard 400 from Anthropic's API today. Native Anthropic tool blocks
    (anything without ``"type": "function"``) pass through unchanged, so
    callers who already speak Anthropic's format directly aren't
    double-converted.
    """
    if not isinstance(tools, list):
        return tools

    translated = []
    for tool in tools:
        if not isinstance(tool, dict):
            translated.append(tool)
            continue
        fn = tool.get("function")
        if tool.get("type") != "function" or not isinstance(fn, dict):
            translated.append(tool)
            continue
        entry: Dict[str, Any] = {"name": fn.get("name", "")}
        if "description" in fn:
            entry["description"] = fn["description"]
        if "parameters" in fn:
            entry["input_schema"] = fn["parameters"]
        translated.append(entry)
    return translated


def _translate_anthropic_tool_choice(tool_choice: Any) -> Any:
    """Convert OpenAI-shaped tool_choice into Anthropic's shape.

    OpenAI: ``"auto"`` | ``"required"`` | ``"none"`` |
    ``{"type": "function", "function": {"name": ...}}``.
    Anthropic: ``{"type": "auto"}`` | ``{"type": "any"}`` | ``{"type": "none"}`` |
    ``{"type": "tool", "name": ...}``. A dict already shaped like Anthropic's
    (no ``"function"`` key) passes through unchanged.

    ``"auto"``, ``"required"``, and forcing a specific tool are live-verified:
    Anthropic returns the expected tool_use behavior for each. ``"none"`` is
    syntactically accepted by Anthropic's API (no error) but, in testing,
    did NOT suppress tool use the way OpenAI's "none" does — the model still
    called the tool. That looks like a real semantic difference on
    Anthropic's side (it may not support true tool suppression while tools
    are listed), not a bug in this translation, but treat "none" as
    best-effort until confirmed further.
    """
    if tool_choice == "auto":
        return {"type": "auto"}
    if tool_choice == "required":
        return {"type": "any"}
    if tool_choice == "none":
        return {"type": "none"}
    if isinstance(tool_choice, dict) and tool_choice.get("type") == "function":
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and "name" in fn:
            return {"type": "tool", "name": fn["name"]}
    return tool_choice


class AiGatewayClient:
    """Framework-independent async client for the Axemere AI Gateway.

    This client uses the gateway's explicit ``/v1/actions:execute`` endpoint.
    It is provider-agnostic: you specify the provider and model, and the client
    builds the correct request payload and target routing.

    Example::

        from axemere.gateway import AiGatewayClient, AiGatewayConfig

        config = AiGatewayConfig.from_env()
        client = AiGatewayClient(config)

        response = await client.execute(
            provider="openai",
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Hello!"}],
        )
        print(response.content)
    """

    def __init__(self, config: Optional[AiGatewayConfig] = None) -> None:
        self._config = config or AiGatewayConfig.from_env()

    async def execute(
        self,
        *,
        provider: str,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: Optional[float] = None,
        system: Optional[str] = None,
        target_host: Optional[str] = None,
        project_id: Optional[str] = None,
        workload_id: Optional[str] = None,
        account_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        labels: Optional[Dict[str, str]] = None,
        **extra_params: Any,
    ) -> ExecuteResponse:
        """Send a chat completion request through the gateway.

        Args:
            provider: Provider name (e.g. ``"openai"``, ``"anthropic"``).
            model: Model identifier.
            messages: List of chat messages in OpenAI format
                (``[{"role": "user", "content": "..."}]``).
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature. Omitted if ``None``.
            system: System prompt (extracted automatically for Anthropic).
            target_host: Overrides the routing table's host. Required for
                ``azure_openai``, which has no static host.
            project_id: Per-call attribution project, overriding
                ``config.project_id`` for this request only. Falls back to
                ``config.project_id`` when omitted.
            workload_id: Per-call attribution workload, overriding
                ``config.workload_id`` for this request only.
            account_id: Per-call attribution account, overriding
                ``config.account_id`` for this request only.
            customer_id: Per-call attribution customer, overriding
                ``config.customer_id`` for this request only.
            labels: Per-call attribution labels, merged on top of
                ``config.labels`` for this request only -- per-call keys win
                on conflict, but config-only keys are kept, not discarded.
            **extra_params: Additional parameters forwarded to the provider.

        Returns:
            An :class:`ExecuteResponse` with ``content``, ``record_id``,
            ``metering``, and the raw ``provider_response``.

        Raises:
            PolicyDeniedError: The request was denied by policy.
            QuotaExceededError: A budget or quota was exceeded.
            GatewayTimeoutError: The connector timed out.
            GatewayError: Any other gateway or HTTP error.
        """
        payload = self._build_payload(
            provider=provider,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            target_host=target_host,
            project_id=project_id,
            workload_id=workload_id,
            account_id=account_id,
            customer_id=customer_id,
            labels=labels,
            extra_params=extra_params,
        )
        headers = self._build_headers()
        url = f"{self._config.gateway_url}/v1/actions:execute"

        async with httpx.AsyncClient(timeout=float(self._config.timeout)) as client:
            try:
                resp = await client.post(url, json=payload, headers=headers)
            except httpx.TimeoutException as exc:
                raise GatewayTimeoutError() from exc
            except httpx.RequestError as exc:
                raise GatewayError(f"Gateway connection failed: {exc}") from exc

        return self._parse_response(resp, provider=provider)

    async def _stream(
        self,
        *,
        provider: str,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: Optional[float] = None,
        system: Optional[str] = None,
        target_host: Optional[str] = None,
        project_id: Optional[str] = None,
        workload_id: Optional[str] = None,
        account_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        labels: Optional[Dict[str, str]] = None,
        **extra_params: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a chat completion from the gateway (SSE).

        Yields :class:`StreamChunk` objects. The final chunk has
        ``is_final=True`` and carries ``metering`` and ``record_id``.
        """
        payload = self._build_payload(
            provider=provider,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            target_host=target_host,
            project_id=project_id,
            workload_id=workload_id,
            account_id=account_id,
            customer_id=customer_id,
            labels=labels,
            extra_params={**extra_params, "stream": True},
        )
        headers = self._build_headers()
        url = f"{self._config.gateway_url}/v1/actions:execute"

        metering: Optional[Metering] = None
        record_id: str = ""
        labels_dropped: Optional[LabelsDropped] = None

        async with httpx.AsyncClient(timeout=float(self._config.timeout)) as client:
            async with client.stream("POST", url, json=payload, headers=headers) as resp:
                if resp.status_code >= 400:
                    raw_body = await resp.aread()
                    try:
                        data = json.loads(raw_body)
                    except Exception as exc:
                        raise GatewayError(
                            f"Invalid JSON from gateway (status={resp.status_code}): {exc}",
                            status_code=resp.status_code,
                        ) from exc
                    self._raise_for_error_status(resp.status_code, data)

                # The dropped-labels header arrives with the initial response
                # (it is not a per-event field), so it's parsed once here and
                # attached only to the final chunk, matching how metering
                # already works.
                labels_dropped = _parse_labels_dropped_header(resp.headers.get(_LABELS_DROPPED_HEADER))
                _log_labels_dropped(labels_dropped)

                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        yield StreamChunk(
                            content="", is_final=True, record_id=record_id, metering=metering,
                            labels_dropped=labels_dropped,
                        )
                        return
                    try:
                        chunk = json.loads(data)
                    except Exception:
                        continue

                    chunk_type = chunk.get("type", "")

                    if chunk_type == "mvgc_metering":
                        record_id = chunk.get("record_id", "")
                        metering = self._parse_metering(chunk.get("metering"))
                        continue

                    # Anthropic end-of-stream signal
                    if chunk_type == "message_stop":
                        yield StreamChunk(
                            content="", is_final=True, record_id=record_id, metering=metering,
                            labels_dropped=labels_dropped,
                        )
                        return

                    # Anthropic streaming delta
                    if chunk_type == "content_block_delta":
                        delta = chunk.get("delta", {})
                        if isinstance(delta, dict) and delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            if text:
                                yield StreamChunk(content=text)
                        continue

                    # OpenAI-compatible streaming delta
                    choices = chunk.get("choices")
                    if choices and isinstance(choices, list):
                        choice = choices[0] if choices else {}
                        if isinstance(choice, dict):
                            delta = choice.get("delta", {})
                            raw_content = delta.get("content", "") if isinstance(delta, dict) else ""
                            content = _extract_openai_format_text(raw_content)
                            finish_reason = choice.get("finish_reason")
                            if content:
                                yield StreamChunk(content=content)
                            if finish_reason and finish_reason != "null":
                                yield StreamChunk(
                                    content="", is_final=True, record_id=record_id, metering=metering,
                                    labels_dropped=labels_dropped,
                                )
                                return

        # Stream closed without an explicit terminator
        yield StreamChunk(
            content="", is_final=True, record_id=record_id, metering=metering,
            labels_dropped=labels_dropped,
        )

    def execute_sync(
        self,
        *,
        provider: str,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: Optional[float] = None,
        system: Optional[str] = None,
        target_host: Optional[str] = None,
        project_id: Optional[str] = None,
        workload_id: Optional[str] = None,
        account_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        labels: Optional[Dict[str, str]] = None,
        **extra_params: Any,
    ) -> ExecuteResponse:
        """Synchronous wrapper around :meth:`execute`.

        Runs the coroutine in a new event loop. Do not use inside an already-
        running async context — use ``await execute()`` there instead.
        """
        return asyncio.run(
            self.execute(
                provider=provider,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                target_host=target_host,
                    project_id=project_id,
                workload_id=workload_id,
                account_id=account_id,
                customer_id=customer_id,
                labels=labels,
                **extra_params,
            )
        )

    async def stream(
        self,
        *,
        provider: str,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: Optional[float] = None,
        system: Optional[str] = None,
        target_host: Optional[str] = None,
        project_id: Optional[str] = None,
        workload_id: Optional[str] = None,
        account_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        labels: Optional[Dict[str, str]] = None,
        **extra_params: Any,
    ) -> AsyncIterator[StreamChunk]:
        """Stream a chat completion through the gateway.

        Returns an async iterator of :class:`StreamChunk` objects. The final
        chunk has ``is_final=True`` and carries ``metering`` and ``record_id``.

        Example::

            async for chunk in await client.stream(provider="anthropic", model="...", messages=[...]):
                if not chunk.is_final:
                    print(chunk.content, end="", flush=True)

        Args:
            provider: Provider name (e.g. ``"anthropic"``, ``"openai"``).
            model: Model identifier.
            messages: List of chat messages in OpenAI format.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature. Omitted if ``None``.
            system: System prompt.
            target_host: Overrides the routing table's host. Required for
                ``azure_openai``, which has no static host.
            project_id: Per-call attribution project, overriding
                ``config.project_id`` for this request only.
            workload_id: Per-call attribution workload, overriding
                ``config.workload_id`` for this request only.
            account_id: Per-call attribution account, overriding
                ``config.account_id`` for this request only.
            customer_id: Per-call attribution customer, overriding
                ``config.customer_id`` for this request only.
            labels: Per-call attribution labels, merged on top of
                ``config.labels`` for this request only -- per-call keys win.
            **extra_params: Additional parameters forwarded to the provider.

        Returns:
            An async iterator of :class:`StreamChunk` objects.

        Raises:
            PolicyDeniedError: The request was denied by policy.
            GatewayError: On network failure or non-OK gateway status.
        """
        return self._stream(
            provider=provider,
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
            system=system,
            target_host=target_host,
            project_id=project_id,
            workload_id=workload_id,
            account_id=account_id,
            customer_id=customer_id,
            labels=labels,
            **extra_params,
        )

    def stream_sync(
        self,
        *,
        provider: str,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: Optional[float] = None,
        system: Optional[str] = None,
        target_host: Optional[str] = None,
        project_id: Optional[str] = None,
        workload_id: Optional[str] = None,
        account_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        labels: Optional[Dict[str, str]] = None,
        **extra_params: Any,
    ) -> List[StreamChunk]:
        """Synchronous wrapper around :meth:`stream`.

        Collects all chunks and returns them as a list. Do not call inside an
        already-running async context — use ``async for chunk in await stream()`` there.

        Returns:
            A list of :class:`StreamChunk` objects; the last entry has ``is_final=True``.

        Raises:
            PolicyDeniedError: The request was denied by policy.
            GatewayError: On network failure or non-OK gateway status.
        """
        async def _collect() -> List[StreamChunk]:
            return [chunk async for chunk in self._stream(
                provider=provider,
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                system=system,
                target_host=target_host,
                    project_id=project_id,
                workload_id=workload_id,
                account_id=account_id,
                customer_id=customer_id,
                labels=labels,
                **extra_params,
            )]

        return asyncio.run(_collect())

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _build_payload(
        self,
        *,
        provider: str,
        model: str,
        messages: List[Dict[str, Any]],
        max_tokens: int,
        temperature: Optional[float],
        system: Optional[str],
        target_host: Optional[str],
        extra_params: Dict[str, Any],
        project_id: Optional[str] = None,
        workload_id: Optional[str] = None,
        account_id: Optional[str] = None,
        customer_id: Optional[str] = None,
        labels: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        route = PROVIDER_ROUTES.get(provider)
        if route is None:
            raise GatewayError(f"unknown provider: {provider}")

        host = target_host or route["host"]
        if not host:
            raise GatewayError(
                f"provider {provider!r} has no default host; pass target_host explicitly"
            )
        target_path = route["path"].replace("{model}", model)
        fmt = route["format"]

        if fmt == "anthropic":
            # Anthropic separates system prompt from messages
            anthropic_messages = [m for m in messages if m.get("role") != "system"]
            if system is None:
                system_msgs = [m["content"] for m in messages if m.get("role") == "system"]
                system = system_msgs[0] if system_msgs else None
            params: Dict[str, Any] = {
                "model": model,
                "messages": anthropic_messages,
                "max_tokens": max_tokens,
            }
            if system:
                params["system"] = system
            if temperature is not None:
                params["temperature"] = temperature
            params.update(extra_params)
            if "tools" in params:
                params["tools"] = _translate_anthropic_tools(params["tools"])
            if "tool_choice" in params:
                params["tool_choice"] = _translate_anthropic_tool_choice(params["tool_choice"])
        elif fmt == "gemini":
            gemini_msgs = []
            for m in messages:
                role = m.get("role", "user")
                gemini_role = "user" if role in ("user", "system") else "model"
                gemini_msgs.append({"role": gemini_role, "parts": [{"text": str(m.get("content", ""))}]})
            params = {"contents": gemini_msgs}
            if temperature is not None:
                params["generationConfig"] = {"temperature": temperature, "maxOutputTokens": max_tokens}
            params.update(extra_params)
            if "tools" in params:
                params["tools"] = _translate_gemini_tools(params["tools"])
            if "tool_choice" in params:
                # Gemini has no top-level tool_choice field — moving it to
                # toolConfig (not just reshaping the value) is what the
                # real API actually expects.
                params["toolConfig"] = _translate_gemini_tool_choice(params.pop("tool_choice"))
        else:
            # OpenAI-compatible format (OpenAI, Groq, Mistral, Together, etc.)
            params = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
            }
            if temperature is not None:
                params["temperature"] = temperature
            params.update(extra_params)

        cfg = self._config

        # Merge labels: config base, then per-call overrides -- matching the
        # Go SDK and the sdk-interface-contract spec exactly (per-call keys
        # win, config-only keys survive). Not a full replace: a caller
        # passing one label per call shouldn't blow away every config-level
        # label in the process.
        merged_labels = {**cfg.labels, **(labels or {})}

        return {
            "schema": "mvgc.action_request.v2",
            "request_id": str(uuid.uuid4()),
            "org_id": "",
            "caller_id": "axemere-gateway-python",
            "workload_id": workload_id or cfg.workload_id or None,
            "ingress_mode": "explicit_action_request",
            "action": {
                "type": "ai.infer",
                "method": "POST",
                "target_host": host,
                "target_path": target_path,
                "params": params,
            },
            "attribution": {
                "project_id": project_id or cfg.project_id,
                "customer_id": customer_id or cfg.customer_id,
                "account_id": account_id or cfg.account_id,
                "labels": merged_labels,
            },
        }

    def _build_headers(self) -> Dict[str, str]:
        headers: Dict[str, str] = {"Content-Type": "application/json"}
        if self._config.gateway_token:
            headers["Authorization"] = f"Bearer {self._config.gateway_token}"
        return headers

    @staticmethod
    def _raise_for_error_status(status_code: int, data: Dict[str, Any]) -> None:
        """Raises the typed error matching status_code/data, or returns if
        status_code is not an error. Shared by the buffered and streaming
        paths (axemere-sdks#66) so both raise the same specific error for
        the same condition, instead of streaming falling back to a generic
        GatewayError for everything.
        """
        # Default to "allow" when the gateway omits a decision: an explicit
        # policy denial always sets decision="deny" (or returns HTTP 403), so a
        # missing field means a normal response, not a silent deny.
        decision = data.get("decision", "allow")
        if decision == "deny" or status_code == 403:
            trace = data.get("decision_trace", {})
            reason = trace.get("reason") or data.get("reason") or "Policy denied the request"
            raise PolicyDeniedError(reason, reason=reason, trace=trace, record_id=data.get("record_id", ""))

        if status_code == 429:
            raise QuotaExceededError(
                data.get("message", "Quota exceeded"),
                upgrade_url=data.get("upgrade_url", ""),
                code=data.get("code", ""),
            )

        if status_code == 504:
            raise GatewayTimeoutError()

        if status_code >= 400:
            raise GatewayError(
                f"Gateway returned HTTP {status_code}",
                status_code=status_code,
                response_body=data,
            )

    @staticmethod
    def _parse_response(resp: httpx.Response, *, provider: str) -> ExecuteResponse:
        try:
            data = resp.json()
        except Exception as exc:
            raise GatewayError(
                f"Invalid JSON from gateway (status={resp.status_code}): {exc}",
                status_code=resp.status_code,
            ) from exc

        AiGatewayClient._raise_for_error_status(resp.status_code, data)

        metering = AiGatewayClient._parse_metering(data.get("metering"))
        result_dto = data.get("result", {})
        body = result_dto.get("body", {})

        # Check for upstream errors surfaced inside result
        upstream_status = result_dto.get("status_code", 200)
        if isinstance(upstream_status, int) and upstream_status >= 400:
            err_msg = AiGatewayClient._extract_error_message(body)
            raise GatewayError(
                f"Upstream {provider} returned {upstream_status}: {err_msg}",
                status_code=upstream_status,
                response_body=body,
            )

        content = AiGatewayClient._extract_content(body, provider=provider)
        tool_calls = AiGatewayClient._extract_tool_calls(body, provider=provider)
        model = ""
        if isinstance(body, dict):
            model = body.get("model", "")

        labels_dropped = _parse_labels_dropped_header(resp.headers.get(_LABELS_DROPPED_HEADER))
        _log_labels_dropped(labels_dropped)

        return ExecuteResponse(
            content=content,
            record_id=data.get("record_id", ""),
            metering=metering,
            provider=provider,
            model=model,
            record_hash=data.get("record_hash", ""),
            provider_response=body if isinstance(body, dict) else None,
            tool_calls=tool_calls,
            labels_dropped=labels_dropped,
        )

    @staticmethod
    def _parse_metering(raw: Any) -> Optional[Metering]:
        if not isinstance(raw, dict):
            return None
        breakdowns = []
        for item in raw.get("cost_breakdown", []):
            breakdowns.append(CostBreakdownItem(
                label=item.get("label", ""),
                tokens=int(item.get("tokens", 0)),
                rate_per_million=float(item.get("rate_per_million", 0)),
                subtotal_usd=float(item.get("subtotal_usd", 0)),
            ))
        return Metering(
            cost_usd=float(raw.get("cost_usd", 0) or 0),
            tokens_in=int(raw.get("tokens_in", 0) or 0),
            tokens_out=int(raw.get("tokens_out", 0) or 0),
            bytes_in=int(raw.get("bytes_in", 0) or 0),
            bytes_out=int(raw.get("bytes_out", 0) or 0),
            cache_hit_tokens=int(raw.get("cache_hit_tokens", 0) or 0),
            cache_miss_tokens=int(raw.get("cache_miss_tokens", 0) or 0),
            cache_creation_tokens=int(raw.get("cache_creation_tokens", 0) or 0),
            reasoning_tokens=int(raw.get("reasoning_tokens", 0) or 0),
            pricing_config_version=str(raw.get("pricing_config_version", "")),
            org_pricing_config_version=str(raw.get("org_pricing_config_version", "")),
            markup_multiplier_applied=float(raw.get("markup_multiplier_applied", 1.0) or 1.0),
            cost_breakdown=breakdowns,
        )

    @staticmethod
    def _extract_content(body: Any, *, provider: str) -> str:
        if not isinstance(body, dict):
            return str(body) if body else ""
        if provider == "anthropic":
            blocks = body.get("content", [])
            return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        elif provider in ("google", "gemini"):
            candidates = body.get("candidates", [])
            if not candidates:
                return ""
            parts = candidates[0].get("content", {}).get("parts", [])
            return "".join(p.get("text", "") for p in parts)
        elif provider == "cohere":
            # Cohere's v2 /v2/chat has no "choices" array at all — the message
            # sits at the top level, and its content is an array of blocks
            # (like Anthropic), not a plain string like OpenAI. Confirmed
            # against a real captured response (mvgc's own
            # internal/connectors/cohere/testdata/chat_plain.json); the
            # connector is pure passthrough, so this is exactly what callers
            # receive.
            msg = body.get("message", {})
            blocks = msg.get("content", []) if isinstance(msg, dict) else []
            if not isinstance(blocks, list):
                return ""
            return "".join(b.get("text", "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        else:
            choices = body.get("choices", [])
            if not choices:
                return ""
            msg = choices[0].get("message", {})
            return _extract_openai_format_text(msg.get("content"))

    @staticmethod
    def _extract_tool_calls(body: Any, *, provider: str) -> List[ToolCall]:
        if not isinstance(body, dict):
            return []
        if provider == "anthropic":
            blocks = body.get("content", [])
            return [
                ToolCall(
                    id=b.get("id", ""),
                    name=b.get("name", ""),
                    arguments=json.dumps(b.get("input", {})),
                )
                for b in blocks
                if isinstance(b, dict) and b.get("type") == "tool_use"
            ]
        elif provider in ("google", "gemini"):
            candidates = body.get("candidates", [])
            if not candidates:
                return []
            parts = candidates[0].get("content", {}).get("parts", [])
            calls = []
            for p in parts:
                fc = p.get("functionCall") if isinstance(p, dict) else None
                if not isinstance(fc, dict):
                    continue
                calls.append(
                    ToolCall(
                        id=fc.get("id") or f"call_{uuid.uuid4().hex[:28]}",
                        name=fc.get("name", ""),
                        arguments=json.dumps(fc.get("args", {})),
                    )
                )
            return calls
        elif provider == "cohere":
            # Cohere's documented v2 tool-calling shape mirrors OpenAI's at
            # message.tool_calls[] = {id, type:"function", function:{name,
            # arguments}} — unlike the content shape above, this is NOT
            # verified against a captured fixture in this codebase (no
            # Cohere credential was available to generate one). Re-verify
            # against a live response before treating this as settled.
            msg = body.get("message", {})
            raw_calls = (msg.get("tool_calls") or []) if isinstance(msg, dict) else []
            return [
                ToolCall(
                    id=c.get("id", ""),
                    name=c.get("function", {}).get("name", ""),
                    arguments=c.get("function", {}).get("arguments", ""),
                )
                for c in raw_calls
                if isinstance(c, dict)
            ]
        else:
            choices = body.get("choices", [])
            if not choices:
                return []
            msg = choices[0].get("message", {})
            raw_calls = msg.get("tool_calls") or []
            return [
                ToolCall(
                    id=c.get("id", ""),
                    name=c.get("function", {}).get("name", ""),
                    arguments=c.get("function", {}).get("arguments", ""),
                )
                for c in raw_calls
                if isinstance(c, dict)
            ]

    @staticmethod
    def _extract_error_message(body: Any) -> str:
        if not isinstance(body, dict):
            return str(body)
        err = body.get("error", {})
        if isinstance(err, dict):
            return err.get("message", str(err))
        return str(err) if err else str(body)
