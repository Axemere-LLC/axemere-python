"""Example 21: Gemini via Explicit Mode

Demonstrates:
- Sending a message to Gemini via ChatAiGateway (explicit mode, /v1/actions:execute)
- Tool calling: binding a LangChain tool and getting a structured tool_call back

Proxy mode for Gemini (google-genai SDK pointed at the gateway) is already
covered in 10_gemini_sdk.py and works today — this example fills the other
half of the pair: explicit mode, which previously had no Gemini coverage at
all in any of the three SDKs.

Run:
    python 21_gemini_explicit.py
"""

import sys

from langchain_core.tools import tool

from axemere.gateway.langchain import ChatAiGateway
from axemere.gateway import AiGatewayConfig, PolicyDeniedError, GatewayError


@tool
def get_weather(location: str) -> str:
    """Get the current weather for a location."""
    return f"It's sunny in {location}."


def demo_single_turn(cfg: AiGatewayConfig) -> None:
    print("\n--- Gemini via Axemere AI Gateway (explicit mode) ---")
    llm = ChatAiGateway(
        provider="gemini",
        model="gemini-3.8-flash",
        max_tokens=200,
        config=cfg,
    )
    response = llm.invoke("What is 2 + 2? Answer in one sentence.")
    print(f"Response: {response.content}")


def demo_tool_calling(cfg: AiGatewayConfig) -> None:
    """Binds an OpenAI-shaped LangChain tool; ChatAiGateway translates it into
    Gemini's native functionDeclarations shape before sending it upstream."""
    print("\n--- Gemini tool calling (explicit mode) ---")
    llm = ChatAiGateway(
        provider="gemini",
        model="gemini-3.8-flash",
        max_tokens=200,
        config=cfg,
    )
    bound = llm.bind_tools([get_weather])
    response = bound.invoke("What is the weather in Boston?")
    if response.tool_calls:
        call = response.tool_calls[0]
        print(f"Tool call: {call['name']}({call['args']})")
    else:
        print(f"No tool call made. Response: {response.content}")


def main() -> None:
    cfg = AiGatewayConfig.from_env()
    print(f"Gateway: {cfg.gateway_url}")
    print(f"Workload: {cfg.workload_id}  Project: {cfg.project_id}")

    try:
        demo_single_turn(cfg)
        demo_tool_calling(cfg)
    except PolicyDeniedError as exc:
        print(f"\nPolicy denied: {exc}")
        print("Check that your gateway policies allow this workload/project.")
        sys.exit(1)
    except GatewayError as exc:
        msg = str(exc).lower()
        if "connection" in msg or "connect" in msg or "refused" in msg:
            print(f"\nConnectivity error: {exc}")
            print("Is the Axemere AI Gateway running? Try: docker compose up -d")
        else:
            print(f"\nGateway error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
