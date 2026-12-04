"""Unit tests for axemere.gateway.openai._client.

These instantiate the real openai.* client classes (construction only, no
network I/O) rather than mocking the openai module, since the wrappers'
entire job is to be correct drop-in subclasses of them.
"""
from __future__ import annotations


import pytest

from axemere.gateway import AiGatewayConfig, PLACEHOLDER_API_KEY
from axemere.gateway.openai import AsyncAzureOpenAI, AsyncOpenAI, AzureOpenAI, OpenAI
from axemere.gateway.openai._client import _extract_azure_hostname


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
# OpenAI
# ---------------------------------------------------------------------------


def test_openai_default_base_url_is_gateway_v1() -> None:
    client = OpenAI(config=_make_config())
    assert client.base_url == "https://us.gw.axemere.ai/v1/"


def test_openai_sets_placeholder_api_key_by_default() -> None:
    client = OpenAI(config=_make_config())
    assert client.api_key == PLACEHOLDER_API_KEY


def test_openai_caller_can_override_api_key() -> None:
    client = OpenAI(config=_make_config(), api_key="sk-caller-supplied")
    assert client.api_key == "sk-caller-supplied"


def test_openai_caller_can_override_base_url() -> None:
    client = OpenAI(config=_make_config(), base_url="https://custom.endpoint/v1")
    assert client.base_url == "https://custom.endpoint/v1/"


def test_openai_sets_authorization_and_target_host_headers() -> None:
    client = OpenAI(config=_make_config(gateway_token="tok_abc"))
    assert client._custom_headers.get("Authorization") == "Bearer tok_abc"
    assert client._custom_headers.get("X-MVGC-Target-Host") == "api.openai.com"


def test_openai_caller_headers_merged_with_gateway_headers() -> None:
    client = OpenAI(config=_make_config(), default_headers={"X-Custom": "yes"})
    assert client._custom_headers.get("X-Custom") == "yes"
    assert "Authorization" in client._custom_headers


def test_openai_caller_headers_win_on_conflict() -> None:
    client = OpenAI(
        config=_make_config(gateway_token="tok_abc"),
        default_headers={"Authorization": "Bearer caller-wins"},
    )
    assert client._custom_headers.get("Authorization") == "Bearer caller-wins"


def test_openai_reads_env_vars_when_no_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AXEMERE_GATEWAY_URL", "https://env.gw.axemere.ai")
    monkeypatch.setenv("AXEMERE_GATEWAY_TOKEN", "env_tok")
    client = OpenAI()
    assert client.base_url == "https://env.gw.axemere.ai/v1/"
    assert client._custom_headers.get("Authorization") == "Bearer env_tok"


# ---------------------------------------------------------------------------
# AsyncOpenAI
# ---------------------------------------------------------------------------


def test_async_openai_default_base_url_is_gateway_v1() -> None:
    client = AsyncOpenAI(config=_make_config())
    assert client.base_url == "https://us.gw.axemere.ai/v1/"


def test_async_openai_sets_placeholder_api_key_by_default() -> None:
    client = AsyncOpenAI(config=_make_config())
    assert client.api_key == PLACEHOLDER_API_KEY


def test_async_openai_sets_target_host_header() -> None:
    client = AsyncOpenAI(config=_make_config())
    assert client._custom_headers.get("X-MVGC-Target-Host") == "api.openai.com"


# ---------------------------------------------------------------------------
# _extract_azure_hostname
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "endpoint,expected",
    [
        ("", ""),
        ("my-resource.openai.azure.com", "my-resource.openai.azure.com"),
        ("https://my-resource.openai.azure.com", "my-resource.openai.azure.com"),
        ("https://my-resource.openai.azure.com/", "my-resource.openai.azure.com"),
        ("https://my-resource.openai.azure.com/openai/v1", "my-resource.openai.azure.com"),
        ("http://my-resource.openai.azure.com", "my-resource.openai.azure.com"),
    ],
)
def test_extract_azure_hostname(endpoint: str, expected: str) -> None:
    assert _extract_azure_hostname(endpoint) == expected


# ---------------------------------------------------------------------------
# AzureOpenAI
# ---------------------------------------------------------------------------


def test_azure_openai_defaults_endpoint_to_gateway_url() -> None:
    client = AzureOpenAI(config=_make_config(), azure_target_host="my-resource.openai.azure.com")
    assert str(client.base_url).startswith("https://us.gw.axemere.ai")


def test_azure_openai_defaults_api_version() -> None:
    client = AzureOpenAI(config=_make_config(), azure_target_host="my-resource.openai.azure.com")
    assert client._api_version == "2024-06-01"


def test_azure_openai_caller_can_override_api_version() -> None:
    client = AzureOpenAI(
        config=_make_config(),
        azure_target_host="my-resource.openai.azure.com",
        api_version="2023-05-15",
    )
    assert client._api_version == "2023-05-15"


def test_azure_openai_sets_placeholder_api_key_by_default() -> None:
    client = AzureOpenAI(config=_make_config(), azure_target_host="my-resource.openai.azure.com")
    assert client.api_key == PLACEHOLDER_API_KEY


def test_azure_openai_target_host_from_explicit_param() -> None:
    client = AzureOpenAI(config=_make_config(), azure_target_host="my-resource.openai.azure.com")
    assert client._custom_headers.get("X-MVGC-Target-Host") == "my-resource.openai.azure.com"


def test_azure_openai_target_host_from_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AXEMERE_AZURE_ENDPOINT", "https://env-resource.openai.azure.com/")
    client = AzureOpenAI(config=_make_config())
    assert client._custom_headers.get("X-MVGC-Target-Host") == "env-resource.openai.azure.com"


def test_azure_openai_explicit_param_overrides_env_var(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AXEMERE_AZURE_ENDPOINT", "https://env-resource.openai.azure.com/")
    client = AzureOpenAI(config=_make_config(), azure_target_host="explicit-resource.openai.azure.com")
    assert client._custom_headers.get("X-MVGC-Target-Host") == "explicit-resource.openai.azure.com"


def test_azure_openai_falls_back_to_literal_default_when_no_target_host(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AXEMERE_AZURE_ENDPOINT", raising=False)
    client = AzureOpenAI(config=_make_config())
    assert client._custom_headers.get("X-MVGC-Target-Host") == "openai.azure.com"


# ---------------------------------------------------------------------------
# AsyncAzureOpenAI
# ---------------------------------------------------------------------------


def test_async_azure_openai_defaults_api_version() -> None:
    client = AsyncAzureOpenAI(config=_make_config(), azure_target_host="my-resource.openai.azure.com")
    assert client._api_version == "2024-06-01"


def test_async_azure_openai_sets_placeholder_api_key_by_default() -> None:
    client = AsyncAzureOpenAI(config=_make_config(), azure_target_host="my-resource.openai.azure.com")
    assert client.api_key == PLACEHOLDER_API_KEY


def test_async_azure_openai_target_host_from_explicit_param() -> None:
    client = AsyncAzureOpenAI(config=_make_config(), azure_target_host="my-resource.openai.azure.com")
    assert client._custom_headers.get("X-MVGC-Target-Host") == "my-resource.openai.azure.com"
