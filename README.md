# tgr

Fast, single-binary Rust LLM router with **refusal replay**, **quota-aware sticky routing**, and **native OpenAI / Google Gemini provider support**.

Clients talk to `tgr` using the standard OpenAI `/v1/chat/completions` API. `tgr` handles retries, refusals, rate-limit parking, context/vision filtering, per-client API keys, Prometheus observability, and HA state sharing over Redis — without needing a heavy Python gateway in the request path.

## Features

- **Provider-native mode (`mode = "native"`):** routes directly to OpenAI-compatible endpoints and native Google Gemini (`generativelanguage` v1beta, including streaming, tool calls, and Gemini 3 `thoughtSignature` round-tripping + foreign tool-call fallback). Also supports `mode = "gateway"` to front an existing OpenAI-compatible gateway.
- **Refusal replay ladders (`[[ladder]]`):** holds back the start of each non-final streamed response (`hold_chars`) to detect refusals (wording rules + optional LLM judge), empty streams, 429s, 5xxs, or context/image rejections — dropping failed attempts and replaying seamlessly on the next rung so the client only ever sees one clean answer.
- **Quota-aware sticky routing (`[[smart]]`, e.g. `model = "auto"`):**
  - Filters candidates by estimated prompt fit (`context_window`) and image support (`vision`).
  - Polls Prometheus (`ai_quota_remaining_percent`, `ai_quota_status`) to rank healthy candidates by `remaining_quota% + [smart.bonus]` (with optional `[smart.hard_bonus]` / `[smart.light_bonus]` + `stick_upgrade` for tier-aware model selection across multiple models per provider), pushing low (`< low_pct` or any window at `0%`), reserved (`[[smart.reserve]]`), and week-spent providers behind healthy ones, with `local` always last.
  - **Sticky per conversation** (`stick_minutes`, shared across nodes via Redis) so multi-turn sessions keep their provider prompt cache instead of hopping mid-conversation.
- **429 parking & concurrency caps:** parses upstream reset durations (`retryDelay`, `resets in ...`, `resetAt`, concurrency 429s), shares parks across instances via Redis, and enforces per-deployment `max_parallel` caps.
- **Security routing (`[security]`, opt-in, disabled by default):** scans non-system messages (user prompts, assistant replies, tool outputs, tool-call arguments) for high-confidence credentials (PEM private keys, cloud/API/Bearer tokens, JWTs, URL credentials, secret assignments, plus custom `extra_patterns` / `ignore_patterns`) and routes matches exclusively to `security.target` with **no cloud fallbacks** (`on_unavailable = "block"` fails closed with 503; `on_unavailable = "redact"` anonymises matched secrets to `<REDACTED:rule#N>` and re-verifies clean before falling back to cloud). Secret values are never logged; emits `x-tgr-security-reroute` / `x-tgr-security-redacted` and `tgr_security_reroute_total{rule,outcome}`.
- **Request rewrites (`[rewrite]`):** older-image trimming, compaction/summarization rerouting (with automatic fallback to the originating lane if the summary target fails), and output-budget floors for reasoning models.
- **Operational safety:**
  - Named per-client API keys (`[[client]]`) with `client="<name>"` attribution across metrics and logs.
  - Local/private host health guard (`host_guard`) and deliberate GPU pause gate (`pause_metric` + `[pause_providers]`).
  - Built-in 30s runtime + mutex liveness watchdog that aborts on deadlock for systemd `Restart=always`.
  - Optional `/v1/search/brave-search` and `/v1/search/tavily-search` endpoints (with Brave rate pacing).
- **Prometheus metrics & readiness:** `/metrics`, `/readyz`, `/healthz`, including `tgr_config_info{sha,routing_sha}` for drift detection across HA nodes, `tgr_tokens_total`, `tgr_responses_total`, `tgr_upstream_ttft_seconds`, `tgr_request_duration_seconds`, `tgr_smart_stick_total`, `tgr_smart_served_total`, `tgr_smart_tier_total`, and `tgr_smart_rank` (the live candidate order). `[[smart]].rung_timeouts` gives a model a decision timeout inside that smart alias only (it overrides the deployment `timeout_secs`); `[[smart]].skip_provider_after_timeouts` skips the rest of a stuck provider's models within one request; quota is judged by a provider's emptiest window (`low_pct` for new conversations, `stick_low_pct` for running ones); `[security].skip_target_over_tokens` redacts secrets and skips the local target once the prompt is too large for local to answer in time.

## Quick start

```bash
cargo build --release
cp tgr.example.toml tgr.toml   # edit providers, keys, and routes
TGR_CLIENT_CLI="sk-my-client-key" ./target/release/tgr tgr.toml
```

Test with any OpenAI-compatible client:

```bash
curl -s http://127.0.0.1:4090/v1/chat/completions \
  -H "Authorization: Bearer sk-my-client-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"Hello"}]}'
```

Response headers include:
- `x-tgr-rung` — model group that served the response
- `x-tgr-target` — `provider/model` target that answered
- `x-tgr-skipped` — targets skipped or failed before delivery (if any)
- `x-tgr-smart-stick` — `new`, `stay`, `move_quota`, or `move_unusable` (for `[[smart]]` aliases)
- `x-tgr-summary-fallback` — set when a rerouted summarization fell back to its originating lane

## Offline token estimator

`tgr score` reads one OpenAI-shaped JSON request per line from stdin and prints its estimated token count using the same estimator `tgr` uses for context-window checks:

```bash
echo '{"messages":[{"role":"user","content":"hello"}]}' | ./target/release/tgr score
```

## Development & testing

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test --release
python3 tests/e2e/run.py
python3 tests/e2e/native.py
python3 tests/e2e/smart.py   # requires redis-server on PATH
```

## License

[MIT](LICENSE)
