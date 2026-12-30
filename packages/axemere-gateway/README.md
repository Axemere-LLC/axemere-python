# axemere-gateway

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](../../LICENSE)

Framework-independent Python client for the [Axemere AI Gateway](https://axemere.ai).

Use this package when you want explicit control over every request, or when you are not using OpenAI, Anthropic, or another supported SDK. If you are already using one of those SDKs, install the matching drop-in wrapper instead (`axemere-gateway-openai`, `axemere-gateway-anthropic`, etc.) — it requires no code changes beyond the import.

## Install

```bash
pip install axemere-gateway
```

## Usage

```python
from axemere.gateway import AiGatewayClient, AiGatewayConfig

config = AiGatewayConfig()  # reads AXEMERE_GATEWAY_URL + AXEMERE_GATEWAY_TOKEN
client = AiGatewayClient(config)

# execute() is async; execute_sync() is the synchronous entry point.
result = client.execute_sync(
    provider="openai",
    model="gpt-4o-mini",
    messages=[{"role": "user", "content": "Hello"}],
)
print(result.content)
if result.metering:
    print(result.metering.cost_usd)  # float USD, e.g. 0.000042
```

## Configuration

| Env var | Description |
|---------|-------------|
| `AXEMERE_GATEWAY_URL` | Gateway base URL, e.g. `http://localhost:7080` |
| `AXEMERE_GATEWAY_TOKEN` | Bearer token issued by the gateway (legacy `AXEMERE_WORKLOAD_TOKEN` still accepted) |
| `AXEMERE_WORKLOAD_ID` | Workload identifier for attribution |
| `AXEMERE_PROJECT_ID` | Project identifier for spend grouping |

`workload_id`, `project_id`, `account_id`, `customer_id`, and `labels` can all be overridden
per call too — pass them to `execute()`/`execute_sync()`/`stream()`/`stream_sync()` directly and
they take precedence over the config value for that request only (`labels` merges instead of
replacing; see below).

## Labels

Attribution labels (`AiGatewayConfig.labels` / `execute()`'s per-call `labels`) are capped at 100
per call. A per-call `labels` dict is merged on top of `AiGatewayConfig.labels`, not a replacement
for it — per-call keys win on conflict, but config-only keys are kept. Labels over the cap (after
merging), or with an invalid key/value (over 128 characters, or characters
outside letters, digits, `-`, `_`, `.`), are dropped — the call still succeeds. When any are
dropped, `ExecuteResponse.labels_dropped` (and the final `StreamChunk.labels_dropped` when
streaming) reports the count, reasons, and up to 10 of the dropped keys (never values), and a
warning is logged via the standard `logging` module (`logging.getLogger("axemere.gateway")`).

In proxy mode (the wrapper packages, or `AiGatewayHttpClient`/`AsyncAiGatewayHttpClient` for raw
HTTP access), this package doesn't intercept response headers — read `X-MVGC-Labels-Dropped` off
the response yourself. `AiGatewayHttpClient`/`AsyncAiGatewayHttpClient` already return the raw
`httpx.Response`, so `response.headers.get("X-MVGC-Labels-Dropped")` works directly; the drop-in
wrapper packages need the underlying provider SDK's own raw-response feature (e.g.
`.with_raw_response.create()` on the OpenAI/Anthropic Python SDKs).

## Links

- [Axemere AI Gateway](https://axemere.ai)
- [Documentation](https://axemere.ai/docs/sdks/python)
- [GitHub](https://github.com/Axemere-LLC/axemere-python)

## License

MIT
