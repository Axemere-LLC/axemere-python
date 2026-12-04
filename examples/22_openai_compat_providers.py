"""Example 22: OpenAI-Compatible Providers (Generic Pattern)

Demonstrates:
- Explicit mode (ChatAiGateway) against two openai_compat providers
- Proxy mode (raw openai.OpenAI SDK) against the same two providers
- That both patterns are provider-agnostic: swap PROVIDER + MODEL and the
  same code works for any of the openai_compat providers below

All of these share OpenAI's exact request/response shape server-side
(internal/connectors/openai_compat), so a single pattern covers all of
them rather than needing one example per provider:

    deepseek, mistral, xai, perplexity, groq, together, fireworks,
    openrouter, nvidia-nim, upstage, qwen, moonshot, minimax, bytedance,
    stepfun, zhipu

Run:
    python 22_openai_compat_providers.py
"""

import sys

import openai as raw_openai
from dotenv import load_dotenv

from axemere.gateway import AiGatewayConfig, PROVIDER_ROUTES, PLACEHOLDER_API_KEY, ai_gateway_headers
from axemere.gateway.langchain import ChatAiGateway

# Pick any two from the docstring's list — the code below doesn't change.
PROVIDERS = [
    ("deepseek", "deepseek-chat"),
    ("mistral", "mistral-small-latest"),
]


def demo_explicit_mode(cfg: AiGatewayConfig, provider: str, model: str) -> None:
    print(f"\n--- Explicit mode: {provider}/{model} ---")
    llm = ChatAiGateway(provider=provider, model=model, max_tokens=64, config=cfg)
    response = llm.invoke("Say 'explicit mode works' in one sentence.")
    print(f"Response: {response.content}")


def demo_proxy_mode(cfg: AiGatewayConfig, provider: str, model: str) -> None:
    print(f"\n--- Proxy mode: {provider}/{model} ---")
    # No dedicated wrapper exists for openai_compat providers (same situation
    # as Cohere) — the official openai SDK works directly since these
    # providers all speak OpenAI's exact request/response shape. Point it at
    # the gateway's bare URL with X-MVGC-Target-Host set to the provider's
    # real host, the same way axemere.gateway.openai.OpenAI does internally.
    target_host = PROVIDER_ROUTES[provider]["host"]
    client = raw_openai.OpenAI(
        base_url=f"{cfg.gateway_url}/v1",
        api_key=PLACEHOLDER_API_KEY,
        default_headers=ai_gateway_headers(cfg, target_host=target_host),
    )
    response = client.chat.completions.create(
        model=model,
        max_tokens=64,
        messages=[{"role": "user", "content": "Say 'proxy mode works' in one sentence."}],
    )
    print(f"Response: {response.choices[0].message.content}")


def main() -> None:
    load_dotenv()

    cfg = AiGatewayConfig.from_env()
    print(f"Gateway: {cfg.gateway_url}")
    print(f"Workload: {cfg.workload_id}  Project: {cfg.project_id}")

    try:
        for provider, model in PROVIDERS:
            demo_explicit_mode(cfg, provider, model)
            demo_proxy_mode(cfg, provider, model)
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
