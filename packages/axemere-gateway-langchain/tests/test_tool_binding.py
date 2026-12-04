"""Tests for ChatAiGateway.bind_tools() and its provider-specific wire shape.

Pins a real bug: bind_tools() produced OpenAI-shaped tool dicts regardless
of provider, and _build_action_request's "gemini" branch never added
bound_tools to params at all, so a tool call bound via bind_tools() was
silently dropped for every Gemini request. The "anthropic" branch did add
bound_tools, but in OpenAI shape, which Anthropic's real API rejects.
"""

from langchain_core.messages import HumanMessage
from langchain_core.tools import tool

from axemere.gateway import AiGatewayConfig
from axemere.gateway.langchain._client import ChatAiGateway

MESSAGES = [HumanMessage(content="What is the weather in Boston?")]


def _config() -> AiGatewayConfig:
    return AiGatewayConfig(gateway_url="http://localhost:7080", project_id="prj_test")


@tool
def get_weather(location: str) -> str:
    """Get the current weather for a location."""
    return f"sunny in {location}"


class TestBindToolsProducesOpenAIShape:
    """bind_tools() itself always produces OpenAI-shaped dicts — the
    provider-specific translation happens later, in _build_action_request,
    so behavior can't fork between what bind_tools() does and what the raw
    AiGatewayClient does."""

    def test_langchain_tool_becomes_openai_shaped_dict(self):
        cfg = _config()
        llm = ChatAiGateway(provider="gemini", model="gemini-3.8-flash", config=cfg)
        bound = llm.bind_tools([get_weather])

        tools = bound.kwargs["tools"]
        assert tools[0]["type"] == "function"
        assert tools[0]["function"]["name"] == "get_weather"


class TestGeminiToolTranslation:
    def test_openai_shaped_tools_are_translated_into_function_declarations(self):
        cfg = _config()
        llm = ChatAiGateway(provider="gemini", model="gemini-3.8-flash", config=cfg)
        openai_shaped_tool = {
            "type": "function",
            "function": {"name": "get_weather", "description": "Get the weather", "parameters": {}},
        }

        action_request = llm._build_action_request(MESSAGES, cfg, [openai_shaped_tool])
        tools = action_request["action"]["params"]["tools"]

        assert len(tools) == 1
        declarations = tools[0]["functionDeclarations"]
        assert declarations[0]["name"] == "get_weather"

    def test_native_gemini_tool_blocks_pass_through_unchanged(self):
        cfg = _config()
        native_tool = {"functionDeclarations": [{"name": "get_weather"}]}
        llm = ChatAiGateway(provider="gemini", model="gemini-3.8-flash", config=cfg)

        action_request = llm._build_action_request(MESSAGES, cfg, [native_tool])
        assert action_request["action"]["params"]["tools"] == [native_tool]


class TestAnthropicToolTranslation:
    def test_openai_shaped_tools_are_translated_into_custom_tool_shape(self):
        cfg = _config()
        llm = ChatAiGateway(provider="anthropic", model="claude-haiku-4-5-20251001", config=cfg)
        openai_shaped_tool = {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object", "properties": {"location": {"type": "string"}}},
            },
        }

        action_request = llm._build_action_request(MESSAGES, cfg, [openai_shaped_tool])
        tools = action_request["action"]["params"]["tools"]

        assert tools == [{
            "name": "get_weather",
            "description": "Get the weather",
            "input_schema": {"type": "object", "properties": {"location": {"type": "string"}}},
        }]

    def test_native_anthropic_tool_blocks_pass_through_unchanged(self):
        cfg = _config()
        native_tool = {"name": "get_weather", "input_schema": {"type": "object"}}
        llm = ChatAiGateway(provider="anthropic", model="claude-haiku-4-5-20251001", config=cfg)

        action_request = llm._build_action_request(MESSAGES, cfg, [native_tool])
        assert action_request["action"]["params"]["tools"] == [native_tool]


class TestOpenAIToolTranslation:
    def test_openai_shaped_tools_stay_untouched(self):
        cfg = _config()
        openai_shaped_tool = {
            "type": "function",
            "function": {"name": "get_weather", "parameters": {}},
        }
        llm = ChatAiGateway(provider="openai", model="gpt-4o-mini", config=cfg)

        action_request = llm._build_action_request(MESSAGES, cfg, [openai_shaped_tool])
        assert action_request["action"]["params"]["tools"] == [openai_shaped_tool]


class TestGeminiResponseToolCallParsing:
    """The request-side fix alone isn't enough — the response side never
    looked for functionCall parts either, so even with tools correctly
    forwarded, a real Gemini tool call would still come back with an empty
    AIMessage.tool_calls list."""

    def test_function_call_part_becomes_a_tool_call(self):
        cfg = _config()
        llm = ChatAiGateway(provider="gemini", model="gemini-3.8-flash", config=cfg)
        body = {
            "candidates": [{
                "content": {
                    "parts": [{"functionCall": {"name": "get_weather", "args": {"location": "Boston"}}}],
                },
            }],
        }

        message = llm._parse_gemini_response(body)

        assert len(message.tool_calls) == 1
        assert message.tool_calls[0]["name"] == "get_weather"
        assert message.tool_calls[0]["args"] == {"location": "Boston"}

    def test_text_only_response_has_no_tool_calls(self):
        cfg = _config()
        llm = ChatAiGateway(provider="gemini", model="gemini-3.8-flash", config=cfg)
        body = {"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}

        message = llm._parse_gemini_response(body)

        assert message.content == "hello"
        assert message.tool_calls == []
