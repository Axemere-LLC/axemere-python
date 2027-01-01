# Changelog

All notable changes to the Axemere Python SDK are documented here.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
Versioning follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Fixed
- `axemere-gateway-langchain`'s `ChatAiGateway` now raises `QuotaExceededError` for the gateway's
  own HTTP 429, in both `_generate()` and `_stream()`, matching `PolicyDeniedError`'s existing
  correct behavior there. `ChatAiGateway` has its own independent error-handling (doesn't delegate
  to `AiGatewayClient`) and had never raised this specific type, in any version. A caller catching
  `GatewayError` (the shared base class) is unaffected; one catching `QuotaExceededError`
  specifically around a `ChatAiGateway` call previously never matched — it does now.

---

## [2.0.2] - 2027-01-01

### Fixed
- `stream()`/`stream_sync()` now raise the same typed `QuotaExceededError` (429) and
  `PolicyDeniedError` (policy deny) the buffered `execute()`/`execute_sync()` already raise,
  instead of a generic `GatewayError` for every 4xx. A caller catching `GatewayError` (the shared
  base class) is unaffected; one catching `QuotaExceededError`/`PolicyDeniedError` specifically
  around a streamed call previously never matched — it does now.

---

## [2.0.1] - 2026-12-31

### Fixed
- `axemere-gateway` and `axemere-gateway-langchain`: an OpenAI-format `message.content`/
  `delta.content` that's a list of typed blocks (reasoning models, e.g. `mistral-large-latest`,
  send `{"type": "thinking", ...}` alongside `{"type": "text", ...}`) was returned raw instead of
  as text — silently dropping all visible output for both buffered and streaming calls, with no
  error. Now extracts and concatenates only `{"type": "text", ...}` blocks, matching how the
  `anthropic`/`cohere` branches already handled block-shaped content.

---

## [2.0.0] - 2026-12-30

### Changed
- Version synchronized with the Node and Go SDKs at `2.0.0` — all three support identical
  functionality, and version numbers will be kept in sync going forward.
- **BREAKING:** `AXEMERE_LABELS` is now actually read — `AiGatewayConfig()` previously ignored it
  entirely, so labels set via that environment variable were silently never sent. Two behavior
  changes for existing callers: labels that were silently dropped now actually reach the gateway,
  and a malformed value that previously succeeded with empty labels now raises `ValueError`
  instead.

### Fixed
- `vertex`'s host was the regional `us-central1-aiplatform.googleapis.com`, which the gateway
  removed from its own registry (404s for every Gemini generation) — now the correct
  `aiplatform.googleapis.com`.

### Removed
- `bytedance` was never actually added to the gateway's provider registry — every call to it was
  routing to a provider the gateway doesn't recognize. Removed from the provider table.

### Added
- `execute()`, `execute_sync()`, `stream()`, and `stream_sync()` now accept per-call `workload_id`,
  `account_id`, `customer_id`, and `labels`, overriding `AiGatewayConfig` for that request only —
  matching the Go and Node SDKs. `labels` specifically merges on top of the config value rather
  than replacing it; per-call keys win on conflict, but config-only keys are kept.
- `custom` provider support (BYOC/catalog routing) — needs no `target_host`, matching
  `bedrock`/`vertex`; the real destination is resolved server-side from the credential.
- `QuotaExceededError.code` — `"no_subscription"` (the organization has no active subscription,
  or a trial ran out of capacity) or `"rate_limited"` (an actual usage-based limit), when the
  gateway sends one.
- `ExecuteResponse.labels_dropped` and the final `StreamChunk.labels_dropped` now report when the
  gateway drops attribution labels (over the per-call cap, or invalid), with a warning logged via
  the standard `logging` module.

---

## [0.4.1] - 2026-12-05

### Fixed
- Cohere now fully supports tool calling — the upstream gateway fix landed, closing the gap called
  out in the 0.4.0 Known Issues.

---

## [0.4.0] - 2026-12-04

### Added
- One consistent way to use tool/function calling with every provider — OpenAI, Anthropic,
  Gemini, Bedrock, Vertex, and Cohere all return the same normalized `tool_calls` list, so you
  write your integration once instead of per provider.
- Write your tool definitions once, in the standard OpenAI format, and use them with Anthropic
  and Gemini too — no more hand-converting schemas per provider.

### Fixed
- Azure OpenAI requests work correctly again.
- Cohere responses no longer come back empty.
- Tool calling now works correctly for Gemini and Anthropic through the LangChain integration.
- Fixed a Gemini error when combining tool calling with `tool_choice`.

### Known Issues
- Cohere tool calling isn't available yet in explicit mode — this depends on an upstream gateway
  fix and will land in a future release. Plain-text Cohere requests are unaffected.

---

## [0.3.0] - 2026-08-19

### Added
- `axemere-gateway`: `execute()`, `execute_sync()`, `stream()`, and `stream_sync()` accept an optional per-call `project_id` override, matching the existing `workload_id` override. Falls back to `AiGatewayConfig.project_id` when omitted. Mirrors the Node SDK's `ExecuteParams.project_id`, which already supported this.
- `axemere-gateway-langchain`: `ChatAiGateway` accepts a `project_id` constructor field, letting one `AiGatewayConfig` be reused across multiple `ChatAiGateway` instances that each attribute to a different project — the same pattern the existing `workload_id` field already supported.

---

## [0.2.1] - 2026-08-12

### Fixed
- CI lint checks now use a pinned, explicit rule set instead of an unpinned `ruff` install picking up whatever rules the latest release defaults to — this was causing spurious CI failures unrelated to any code change.
- A failing lint check now actually blocks publishing to PyPI; previously the publish workflow skipped linting entirely and could ship a release even while CI was red.

---

## [0.2.0] - 2026-08-12

### Fixed
- Requests to `minimax`, `cohere`, and `together` no longer fail with a policy denial — their upstream hosts were incorrect (`api.minimax.chat` → `api.minimax.io`, `api.cohere.ai` → `api.cohere.com`, `api.together.xyz` → `api.together.ai`).
- Requests to `cohere`, `groq`, `fireworks`, `openrouter`, `perplexity`, and `zhipu` no longer 404 — each provider now routes to its correct API path instead of the generic OpenAI-compatible path.
- The `bedrock` provider now points at the correct region-scoped host (`bedrock-runtime.us-east-1.amazonaws.com`).
- An unrecognized `provider` now raises `GatewayError` instead of silently guessing a host that the gateway would reject.

### Added
- Support for three previously-missing providers: `qwen`, `bytedance`, `stepfun`.
- `execute()`, `execute_sync()`, `stream()`, and `stream_sync()` accept an optional `target_host` override, letting callers point a request at a specific host — required for `azure_openai`, which has no default host.
- `PROVIDER_ROUTES` is now part of the public API (`from axemere.gateway import PROVIDER_ROUTES`).

---

## [0.1.7] - 2026-07-03

### Fixed
- READMEs now link to the Python-specific docs page (`/docs/sdks/python`) instead of the generic docs root.

---

## [0.1.6] - 2026-06-25

### Fixed
- `axemere-gateway`: `stream()` and `stream_sync()` are now properly public methods. Previously the streaming implementation was private (`_stream()`). The implementation now also correctly parses gateway metering events (`mvgc_metering`) and handles provider stream terminators (`message_stop` for Anthropic), so the final chunk carries token usage and cost data.
- `axemere-gateway-google`: added unit tests for `genai_client()` covering gateway URL, auth header, target-host header, placeholder API key, `x-goog-api-key` stripping, and private-API failure warning.

---

## [0.1.5] - 2026-06-25

### Added
- `axemere-gateway`: framework-independent async client (`AiGatewayClient`) for the Axemere AI Gateway Action API (`/v1/actions:execute`) supporting OpenAI-compatible, Anthropic, and Gemini providers.
- `axemere-gateway`: proxy mode URL builder (`AiGatewayConfig.proxy_url()`) that produces a drop-in base URL for existing provider SDKs without changing any other client code.
- `axemere-gateway`: unified `ExecuteResponse` with `content`, `metering` (cost, token counts), and `record_id` regardless of which provider was used.
- `axemere-gateway`: `stream()` / `stream_sync()` methods that return an async/sync iterable of text chunks with a final chunk carrying record ID and metering data.
- `axemere-gateway`: per-request and config-level attribution fields (`workload_id`, `project_id`, `account_id`, `customer_id`, `labels`) forwarded to the gateway for cost allocation and reporting.
- `axemere-gateway`: structured errors (`PolicyDeniedError`, `QuotaExceededError`, `TimeoutError`) with typed fields so callers can handle each case explicitly.
- `axemere-gateway-openai`: drop-in `openai.OpenAI` subclass that routes all requests through the gateway using proxy mode; swap the import and no other code changes are needed.
- `axemere-gateway-anthropic`: drop-in `anthropic.Anthropic` subclass that routes all requests through the gateway using proxy mode.
- `axemere-gateway-google`: `genai_client()` factory that returns a `google.genai.Client` configured to route through the gateway.
- `axemere-gateway-langchain`: `chat_openai()` and `chat_anthropic()` factories returning LangChain `ChatOpenAI`/`ChatAnthropic` subclasses pre-wired to the gateway, compatible with LangChain chains and agents.
- Support for 20+ providers via proxy mode: openai, anthropic, gemini, cohere, mistral, groq, deepseek, together, fireworks, perplexity, openrouter, xai, nvidia-nim, upstage, moonshot, minimax, zhipu, and more.
- All five packages carry `py.typed` markers for full type-checker visibility.

[Unreleased]: https://github.com/Axemere-LLC/axemere-python/compare/v2.0.2...HEAD
[2.0.2]: https://github.com/Axemere-LLC/axemere-python/compare/v2.0.1...v2.0.2
[2.0.1]: https://github.com/Axemere-LLC/axemere-python/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/Axemere-LLC/axemere-python/compare/v0.4.1...v2.0.0
[0.4.1]: https://github.com/Axemere-LLC/axemere-python/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/Axemere-LLC/axemere-python/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/Axemere-LLC/axemere-python/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/Axemere-LLC/axemere-python/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/Axemere-LLC/axemere-python/compare/v0.1.7...v0.2.0
[0.1.7]: https://github.com/Axemere-LLC/axemere-python/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/Axemere-LLC/axemere-python/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/Axemere-LLC/axemere-python/releases/tag/v0.1.5
