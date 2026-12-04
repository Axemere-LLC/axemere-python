"""Unit tests for axemere.gateway.anthropic._client.

These instantiate the real anthropic.* client classes (construction only, no
network I/O) rather than mocking the anthropic module, since the wrappers'
entire job is to be correct drop-in subclasses of them.
"""
from __future__ import annotations

import pytest

from axemere.gateway import AiGatewayConfig, PLACEHOLDER_API_KEY
from axemere.gateway.anthropic import AsyncAnthropic, Anthropic


def _make_config(**overrides: object) -> AiGatewayConfig:
    defaults: dict = {
        "gateway_url": "https://us.gw.axemere.ai",
        "gateway_token": "tok_test",
        "workload_id": "wl_test",
        "project_id": "",
        "account_id": "",
        "customer_id": "",
    }
    defaults.update(overrides)
    return AiGatewayConfig(**defaults)


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


def test_default_base_url_is_gateway_url() -> None:
    client = Anthropic(config=_make_config())
    assert str(client.base_url).rstrip("/") == "https://us.gw.axemere.ai"


def test_sets_placeholder_api_key_by_default() -> None:
    client = Anthropic(config=_make_config())
    assert client.api_key == PLACEHOLDER_API_KEY


def test_caller_can_override_api_key() -> None:
    client = Anthropic(config=_make_config(), api_key="sk-ant-caller-supplied")
    assert client.api_key == "sk-ant-caller-supplied"


def test_caller_can_override_base_url() -> None:
    client = Anthropic(config=_make_config(), base_url="https://custom.endpoint")
    assert str(client.base_url).rstrip("/") == "https://custom.endpoint"


def test_sets_authorization_and_target_host_headers() -> None:
    client = Anthropic(config=_make_config(gateway_token="tok_abc"))
    assert client._custom_headers.get("Authorization") == "Bearer tok_abc"
    assert client._custom_headers.get("X-MVGC-Target-Host") == "api.anthropic.com"


def test_caller_headers_merged_with_gateway_headers() -> None:
    client = Anthropic(config=_make_config(), default_headers={"X-Custom": "yes"})
    assert client._custom_headers.get("X-Custom") == "yes"
    assert "Authorization" in client._custom_headers


def test_caller_headers_win_on_conflict() -> None:
    client = Anthropic(
        config=_make_config(gateway_token="tok_abc"),
        default_headers={"Authorization": "Bearer caller-wins"},
    )
    assert client._custom_headers.get("Authorization") == "Bearer caller-wins"


def test_reads_env_vars_when_no_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AXEMERE_GATEWAY_URL", "https://env.gw.axemere.ai")
    monkeypatch.setenv("AXEMERE_GATEWAY_TOKEN", "env_tok")
    client = Anthropic()
    assert str(client.base_url).rstrip("/") == "https://env.gw.axemere.ai"
    assert client._custom_headers.get("Authorization") == "Bearer env_tok"


# ---------------------------------------------------------------------------
# AsyncAnthropic
# ---------------------------------------------------------------------------


def test_async_default_base_url_is_gateway_url() -> None:
    client = AsyncAnthropic(config=_make_config())
    assert str(client.base_url).rstrip("/") == "https://us.gw.axemere.ai"


def test_async_sets_placeholder_api_key_by_default() -> None:
    client = AsyncAnthropic(config=_make_config())
    assert client.api_key == PLACEHOLDER_API_KEY


def test_async_sets_target_host_header() -> None:
    client = AsyncAnthropic(config=_make_config())
    assert client._custom_headers.get("X-MVGC-Target-Host") == "api.anthropic.com"


def test_async_caller_headers_win_on_conflict() -> None:
    client = AsyncAnthropic(
        config=_make_config(gateway_token="tok_abc"),
        default_headers={"Authorization": "Bearer caller-wins"},
    )
    assert client._custom_headers.get("Authorization") == "Bearer caller-wins"
