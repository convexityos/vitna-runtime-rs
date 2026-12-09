# vitna-runtime-rs

[![CI](https://github.com/convexityos/vitna-runtime-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/convexityos/vitna-runtime-rs/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/convexityos/vitna-runtime-rs?style=flat-square)](https://github.com/convexityos/vitna-runtime-rs/releases)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg?style=flat-square)](LICENSE)

Single-binary Apache-2.0 Rust LLM gateway data plane for `vitna-runtime` and
`vitna-route`.

## Install

```bash
# Homebrew (macOS and Linux)
brew install convexityos/tap/vitna-runtime-rs
```

Prebuilt SHA-256 verified single binaries are also published on [GitHub Releases](https://github.com/convexityos/vitna-runtime-rs/releases) for Linux (`x86_64`, `aarch64`), macOS (`aarch64`, `x86_64`), and Windows (`x86_64`).

Or build from source (Rust 1.85+):

`vitna-runtime-rs` is a wire-compatible drop-in data plane for the Node.js
`vitna-runtime` and `vitna-route` servers. It verifies Aperture-signed policies
offline against `VITNA_PUBLIC_KEY`, executes deterministic cache-sticky
auto-routing and lane-based policy routing, proxies OpenAI and Anthropic
endpoints (streaming and non-streaming), enforces the exact loopback and
off-loopback front-door invariants, and appends text-free JSONL ledger rows.

It never calls `vitna.ai`, takes zero markup on provider tokens, and never
writes prompt or completion text to disk.

## Build

```bash
cargo build --locked --release
```

The stripped `--release` binary is written to
`target/release/vitna-runtime-rs` (`vitna-runtime-rs.exe` on
Windows, 8.26 MiB / 8,659,456 bytes).

## CLI commands

### Verify a signed policy offline

Supports both `vitna-routing-policy-v1` (lane-based policies) and
`vitna-auto-route-policy-v1` (`vitna-route` policies), including comma-separated
key rotation sets in `VITNA_PUBLIC_KEY`. Exits `0` on valid signature and
constraints, `2` on CLI misuse, and `3` on cryptographic, digest, or policy
failure.

```bash
VITNA_PUBLIC_KEY="<base64-spki-der>" \
  vitna-runtime-rs verify --policy auto-route-policy.json --org acme --decision 42 --require-mode route --json

VITNA_PUBLIC_KEY="<base64-spki-der>" \
  vitna-runtime-rs verify --policy lane-policy.json --org acme --json
```

### Explain a decision locally

Evaluates one JSON request from a file or stdin without making upstream calls or
writing ledger rows.

```bash
vitna-runtime-rs explain --policy auto-route-policy.json --public-key "<base64-spki-der>" --json request.json
```

### Serve the HTTP gateway

```bash
# Auto-route mode (requires signed vitna-auto-route-policy-v1 + VITNA_PUBLIC_KEY)
VITNA_ROUTE_POLICY=./auto-route-policy.json \
VITNA_PUBLIC_KEY="<base64-spki-der>" \
VITNA_LEDGER=./ledger.jsonl \
OPENROUTER_API_KEY=... \
OPENAI_API_KEY=... \
ANTHROPIC_API_KEY=... \
  vitna-runtime-rs serve

# Instant rollback to shadow serving without editing or re-signing the policy file
VITNA_ROUTE_POLICY=./auto-route-policy.json \
VITNA_PUBLIC_KEY="<base64-spki-der>" \
  vitna-runtime-rs serve --shadow

# Lane-policy mode (vitna-routing-policy-v1)
VITNA_POLICY=./lane-policy.json \
VITNA_PUBLIC_KEY="<base64-spki-der>" \
VITNA_LEDGER=./ledger.jsonl \
  vitna-runtime-rs serve
```

## HTTP endpoints

- `GET /healthz`: liveness check (`{ "ok": true, "version": "0.5.0" }`).
- `GET /metrics`: Prometheus text exposition metrics (requires inbound auth when locked).
- `GET /health`, `GET /status`: minimal liveness body when locked and
  unauthenticated; full policy, mode, allowlist, conversation, and ledger status
  when authenticated or on unlocked loopback.
- `GET /v1/models`: lists `auto`, `vitna/auto`, and provider-allowed configured
  models (or `vitna/<alias>` lanes in lane-policy mode).
- `POST /v1/chat/completions`: OpenAI chat completions dialect, SSE streaming
  and non-streaming, with deterministic `auto` / `vitna/auto` selection,
  prompt-cache-sticky multi-turn tracking, upstream failover, named-model
  passthrough, and OpenAI-to-Anthropic direct translation in lane-policy mode.
- `POST /v1/messages`: Anthropic Messages API dialect, SSE streaming and
  non-streaming passthrough with feature extraction, conversation tracking, and
  ledger attribution.
- `POST /v1/route/explain`: pure decision introspection with no upstream calls
  and no ledger writes.

## Security invariants

- **Signed route mode**: unsigned configurations are restricted to `shadow`
  mode. Booting an unsigned config with `"mode": "route"` fails closed unless
  `--shadow` is passed.
- **Off-loopback authentication**: binding any non-loopback address (such as
  `0.0.0.0`) refuses to start unless `VITNA_INBOUND_KEY` or
  `VITNA_ROUTE_API_KEYS` is configured. Keys are verified in constant time over
  SHA-256 digests (`Authorization: Bearer ...` and `x-api-key`).
- **Loopback browser guards**: when running unlocked on loopback, missing or
  non-loopback `Host` headers, `POST /v1/*` requests carrying an `Origin`
  header, and `POST /v1/*` requests whose `Content-Type` is not
  `application/json` are rejected with `403`.
- **Provider allowlist**: `VITNA_ALLOW_PROVIDERS` restricts auto-routed tiers,
  shadow serving, named-model passthrough, `/v1/messages`, `/v1/models`, and
  lane resolution.
- **Text-free append-only ledger**: `VITNA_LEDGER` records numeric feature
  counts, decision reasons, policy digest, latency, and reported token counts
  in canonical `vitna-runtime` JSONL format (compatible with `unitProfiles`),
  and never writes prompt or completion text.
- **Fail-static SIGHUP reload (Unix)**: reloads the signed policy on disk; any
  tampered, truncated, or untrusted reload is refused while the active verified
  policy stays in place.

## Bounded-window feature inspection

For prompts up to 16 KB, lexical cues, code lines, math signals, and constraint
counts inspect the entire prompt identically to Node `vitna-route`. For larger
prompts (such as 200 KB coding or log-analysis contexts), exact full-prompt
character, word, line, and token counts are computed in a single linear pass
while lexical and regex inspection runs over a bounded 16 KB window (first
12 KB head + last 4 KB tail on valid UTF-8 boundaries), keeping per-request CPU
overhead bounded in O(1) time.

## Head-to-head loopback benchmark

Measured locally with `node runtime-rs/bench/compare.mjs` (apples-to-apples:
both `vitna-runtime-rs --release` and Node `vitna-route` serving the same
Ed25519-signed `route` policy against the same loopback mock upstream, each
writing one append-only JSONL ledger row per request on an open file
descriptor; Windows x86_64, `rustc 1.98.1`, `Node v24.19.0`, stripped release
binary `8,659,456` bytes / `8.26 MiB`):

| Scenario | Payload | Gateway | Throughput | Mean | p50 | p95 | p99 | Speedup |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 KB (`c=16`, `N=600`) | 1,006 B | `vitna-runtime-rs` | 1,761.6 req/s | 8.99 ms | 8.14 ms | 16.40 ms | 25.51 ms | **2.45x** |
| 1 KB (`c=16`, `N=600`) | 1,006 B | Node `vitna-route` | 720.5 req/s | 21.99 ms | 19.44 ms | 41.27 ms | 51.49 ms | 1.00x |
| 200 KB (`c=1`, `N=120`) | 207,226 B | `vitna-runtime-rs` | 245.1 req/s | 4.03 ms | 4.01 ms | 4.67 ms | 4.80 ms | **4.19x** |
| 200 KB (`c=1`, `N=120`) | 207,226 B | Node `vitna-route` | 58.5 req/s | 17.05 ms | 15.67 ms | 26.66 ms | 30.29 ms | 1.00x |
| 200 KB (`c=4`, `N=200`) | 207,226 B | `vitna-runtime-rs` | 939.8 req/s | 4.22 ms | 3.82 ms | 6.56 ms | 10.44 ms | **13.33x** |
| 200 KB (`c=4`, `N=200`) | 207,226 B | Node `vitna-route` | 70.5 req/s | 56.63 ms | 54.13 ms | 79.11 ms | 89.43 ms | 1.00x |

## Testing

```bash
cargo test --locked
cargo clippy --locked --all-targets -- -D warnings
```

## License

Apache License, Version 2.0. See [LICENSE](LICENSE).
