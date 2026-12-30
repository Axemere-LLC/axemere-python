# axemere-gateway-openai

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

Drop-in replacement for the OpenAI Python SDK that routes every request through the [Axemere AI Gateway](https://axemere.ai).

Change one import — all existing OpenAI code works unchanged. The gateway adds cost controls, policy enforcement, and an append-only audit ledger to every call.

## Install

```bash
pip install axemere-gateway-openai
```

## Usage

```python
# Before
from openai import OpenAI

# After — one line change
from axemere.gateway.openai import OpenAI

client = OpenAI()  # reads AXEMERE_GATEWAY_URL + AXEMERE_GATEWAY_TOKEN
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)
```

Streaming, async (`AsyncOpenAI`), and Azure OpenAI (`AzureOpenAI`, `AsyncAzureOpenAI`) are all supported.

## Configuration

| Env var | Description |
|---------|-------------|
| `AXEMERE_GATEWAY_URL` | Gateway base URL, e.g. `http://localhost:7080` |
| `AXEMERE_GATEWAY_TOKEN` | Bearer token issued by the gateway |

## Labels

This package routes through the gateway's proxy mode, which doesn't read response headers back —
so if the gateway drops attribution labels (over the 100/call cap, or invalid), the
`X-MVGC-Labels-Dropped` header isn't surfaced automatically here. Read it yourself via the
OpenAI SDK's own raw-response escape hatch:

```python
raw = client.chat.completions.with_raw_response.create(
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello"}],
)
print(raw.headers.get("X-MVGC-Labels-Dropped"))
response = raw.parse()
```

If you need `labels_dropped` on every call without this, use `axemere-gateway`'s `AiGatewayClient` instead.

## Links

- [Axemere AI Gateway](https://axemere.ai)
- [Documentation](https://axemere.ai/docs/sdks/python)
- [GitHub](https://github.com/Axemere-LLC/axemere-python)

## License

MIT
