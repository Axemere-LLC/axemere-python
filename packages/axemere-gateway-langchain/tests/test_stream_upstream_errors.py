"""Tests for _stream()'s gateway-level (not upstream-provider) error surfacing.

axemere-sdks#72: ChatAiGateway has its own independent HTTP/error-handling
(doesn't delegate to AiGatewayClient) and never raised QuotaExceededError for
the gateway's own top-level 429, in either _generate() or _stream().
"""

import json
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import HumanMessage

from axemere.gateway.langchain._client import ChatAiGateway
from axemere.gateway._errors import PolicyDeniedError, QuotaExceededError

MESSAGES = [HumanMessage(content="hello")]


def _make_chat_ai_gateway(provider: str = "openai") -> ChatAiGateway:
    cfg = MagicMock()
    cfg.gateway_url = "http://localhost:7080"
    cfg.gateway_token = None
    cfg.workload_id = "wl_test"
    cfg.labels = {}
    cfg.timeout = 120
    return ChatAiGateway(provider=provider, model="test-model", config=cfg)


def _mock_stream_response(status_code: int, payload: dict) -> MagicMock:
    """Build a mock httpx.Response usable as the `with client.stream(...) as response:` target."""
    resp = MagicMock()
    resp.status_code = status_code
    resp.read.return_value = json.dumps(payload).encode()
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


class TestStreamGatewayLevelErrors:
    def test_429_raises_quota_exceeded(self):
        llm = _make_chat_ai_gateway()
        payload = {
            "error": "quota_exceeded",
            "message": "Axemere quota for organization org_x: ...",
            "upgrade_url": "https://up",
            "code": "rate_limited",
        }
        resp = _mock_stream_response(429, payload)
        with patch("httpx.Client.stream", return_value=resp):
            with pytest.raises(QuotaExceededError) as exc_info:
                list(llm._stream(MESSAGES))
        assert exc_info.value.upgrade_url == "https://up"
        assert exc_info.value.code == "rate_limited"

    def test_403_raises_policy_denied(self):
        llm = _make_chat_ai_gateway()
        payload = {"decision": "deny", "reason": "budget exceeded"}
        resp = _mock_stream_response(403, payload)
        with patch("httpx.Client.stream", return_value=resp):
            with pytest.raises(PolicyDeniedError) as exc_info:
                list(llm._stream(MESSAGES))
        assert exc_info.value.reason == "budget exceeded"
