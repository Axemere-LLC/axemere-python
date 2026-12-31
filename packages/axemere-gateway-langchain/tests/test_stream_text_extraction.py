"""Tests for ChatAiGateway._extract_stream_text() (axemere-sdks#56).

Reasoning models can send delta.content as a list of typed blocks instead of
a plain string; the openai-format branch previously returned that raw list,
silently dropping all streamed text for callers expecting str content.
"""

from axemere.gateway import AiGatewayConfig
from axemere.gateway.langchain._client import ChatAiGateway


def _llm() -> ChatAiGateway:
    cfg = AiGatewayConfig(gateway_url="http://localhost:7080", gateway_token=None)
    return ChatAiGateway(provider="openai", model="test-model", config=cfg)


class TestOpenAIFormatStreamText:
    def test_plain_string_content_still_works(self):
        llm = _llm()
        chunk = {"choices": [{"delta": {"content": "hello"}}]}
        assert llm._extract_stream_text("openai", chunk) == "hello"

    def test_missing_content_returns_empty_string(self):
        llm = _llm()
        chunk = {"choices": [{"delta": {}}]}
        assert llm._extract_stream_text("openai", chunk) == ""

    def test_no_choices_returns_empty_string(self):
        llm = _llm()
        assert llm._extract_stream_text("openai", {"choices": []}) == ""

    def test_list_content_with_only_thinking_blocks_yields_no_text(self):
        llm = _llm()
        chunk = {
            "choices": [
                {
                    "delta": {
                        "content": [
                            {"type": "thinking", "thinking": [{"type": "text", "text": "reasoning..."}]},
                        ]
                    }
                }
            ]
        }
        assert llm._extract_stream_text("openai", chunk) == ""

    def test_list_content_extracts_text_block_and_skips_thinking_block(self):
        llm = _llm()
        chunk = {
            "choices": [
                {
                    "delta": {
                        "content": [
                            {"type": "thinking", "thinking": [{"type": "text", "text": "reasoning..."}]},
                            {"type": "text", "text": "Hello there!"},
                        ]
                    }
                }
            ]
        }
        assert llm._extract_stream_text("openai", chunk) == "Hello there!"

    def test_list_content_concatenates_multiple_text_blocks(self):
        llm = _llm()
        chunk = {
            "choices": [
                {
                    "delta": {
                        "content": [
                            {"type": "text", "text": "Hello "},
                            {"type": "text", "text": "there!"},
                        ]
                    }
                }
            ]
        }
        assert llm._extract_stream_text("openai", chunk) == "Hello there!"
