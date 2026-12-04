"""Example 12: LlamaIndex Integration

Demonstrates:
- Pointing LlamaIndex's OpenAI LLM at the Axemere AI Gateway via openai_client=
- Single completion via complete()
- Multi-turn chat via chat()
- Error handling for connectivity and policy errors

No axemere.gateway.llamaindex wrapper exists (same situation as Cohere in
example 15 — no dedicated wrapper, use the right existing tool instead).
LlamaIndex's own OpenAI LLM class accepts a pre-built openai.OpenAI client via
openai_client=, so axemere.gateway.openai.OpenAI (already a drop-in for that)
is reused directly instead of building new gateway-routing infrastructure.

Run:
    python 12_llamaindex_sdk.py
"""

import sys

from dotenv import load_dotenv
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.llms.openai import OpenAI as LlamaIndexOpenAI

from axemere.gateway.openai import OpenAI as AxemereOpenAI
from axemere.gateway import AiGatewayConfig


def demo_complete(llm: LlamaIndexOpenAI) -> None:
    print("\n--- Single completion ---")
    response = llm.complete("What is 2 + 2? Answer in one sentence.")
    print(f"Response: {response.text}")


def demo_chat(llm: LlamaIndexOpenAI) -> None:
    print("\n--- Chat conversation ---")
    messages = [
        ChatMessage(role=MessageRole.USER, content="Name the three primary colors."),
    ]
    first = llm.chat(messages)
    assistant_reply = first.message.content
    print(f"Round 1 -- Assistant: {assistant_reply}")

    messages.append(ChatMessage(role=MessageRole.ASSISTANT, content=assistant_reply))
    messages.append(
        ChatMessage(
            role=MessageRole.USER,
            content="Which of those do you get by mixing red and blue?",
        )
    )
    second = llm.chat(messages)
    print(f"Round 2 -- Assistant: {second.message.content}")


def main() -> None:
    load_dotenv()

    cfg = AiGatewayConfig.from_env()
    print(f"Gateway: {cfg.gateway_url}")
    print(f"Workload: {cfg.workload_id}  Project: {cfg.project_id}")

    gateway_client = AxemereOpenAI(config=cfg)
    llm = LlamaIndexOpenAI(model="gpt-4o-mini", openai_client=gateway_client)

    try:
        demo_complete(llm)
        demo_chat(llm)
    except Exception as exc:
        msg = str(exc).lower()
        if "connection" in msg or "connect" in msg or "refused" in msg:
            print(f"\nConnectivity error: {exc}")
            print("Is the Axemere AI Gateway running? Try: docker compose up -d")
        else:
            print(f"\nError: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
