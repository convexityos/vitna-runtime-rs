use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::Router;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use ed25519_dalek::{Signer, SigningKey};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use uuid::Uuid;

use vitna_runtime_rs::crypto::{encode_spki_public_key, sha256_hex};
use vitna_runtime_rs::default_config::default_route_config_value;
use vitna_runtime_rs::policy::{
    canonical_auto_route_body, canonical_lane_policy_body, Lane, LaneFallback, LaneRule,
    LaneRuleValues, PolicySource, PolicyStore, AUTO_ROUTE_CANONICAL, AUTO_ROUTE_STATEMENT,
    LANE_CANONICAL, LANE_STATEMENT,
};
use vitna_runtime_rs::server::{build_router, GatewayState, ServeOptions};

struct MockUpstreamState {
    fail_once: AtomicBool,
    calls: AtomicUsize,
}

async fn mock_openai_chat(
    State(st): State<Arc<MockUpstreamState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    st.calls.fetch_add(1, Ordering::SeqCst);
    let _auth = headers.get(http::header::AUTHORIZATION);
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let model = parsed
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("unknown")
        .to_string();
    let is_stream = parsed.get("stream").and_then(Value::as_bool) == Some(true);

    if st.fail_once.swap(false, Ordering::SeqCst) {
        return (
            StatusCode::SERVICE_UNAVAILABLE,
            [(http::header::CONTENT_TYPE, "application/json")],
            json!({ "error": { "message": "overloaded", "type": "overloaded" } }).to_string(),
        )
            .into_response();
    }

    if is_stream {
        let ev1 = format!(
            "data: {}\n\n",
            json!({
                "id": "chatcmpl_stream_1",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [{ "index": 0, "delta": { "content": "COMPLETION_SECRET_STREAM_77" }, "finish_reason": "stop" }]
            })
        );
        let ev2 = format!(
            "data: {}\n\n",
            json!({
                "id": "chatcmpl_stream_1",
                "object": "chat.completion.chunk",
                "model": model,
                "choices": [],
                "usage": { "prompt_tokens": 44, "completion_tokens": 11, "cost": 0.0001 }
            })
        );
        let payload = format!("{ev1}{ev2}data: [DONE]\n\n");
        return Response::builder()
            .status(StatusCode::OK)
            .header(http::header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .body(Body::from(payload))
            .unwrap();
    }

    let resp = json!({
        "id": "chatcmpl_1",
        "object": "chat.completion",
        "model": model,
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "COMPLETION_CANARY_NONSTREAM_99" },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 120,
            "completion_tokens": 35,
            "prompt_tokens_details": { "cached_tokens": 20 },
            "cost": 0.0011
        }
    });
    (
        StatusCode::OK,
        [(http::header::CONTENT_TYPE, "application/json")],
        resp.to_string(),
    )
        .into_response()
}

async fn mock_anthropic_messages(
    State(st): State<Arc<MockUpstreamState>>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> Response {
    st.calls.fetch_add(1, Ordering::SeqCst);
    let _api_key = headers.get("x-api-key");
    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    let model = parsed
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or("claude-sonnet-5")
        .to_string();
    let is_stream = parsed.get("stream").and_then(Value::as_bool) == Some(true);

    if is_stream {
        let ev1 = format!(
            "event: message_start\ndata: {}\n\n",
            json!({
                "type": "message_start",
                "message": {
                    "id": "msg_stream_1",
                    "type": "message",
                    "role": "assistant",
                    "model": model,
                    "usage": { "input_tokens": 80, "output_tokens": 1, "cache_read_input_tokens": 10 }
                }
            })
        );
        let ev2 = format!(
            "event: content_block_delta\ndata: {}\n\n",
            json!({
                "type": "content_block_delta",
                "index": 0,
                "delta": { "type": "text_delta", "text": "ANTHROPIC_STREAM_SECRET_55" }
            })
        );
        let ev3 = format!(
            "event: message_delta\ndata: {}\n\n",
            json!({
                "type": "message_delta",
                "delta": { "stop_reason": "end_turn" },
                "usage": { "output_tokens": 24 }
            })
        );
        let ev4 = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        let payload = format!("{ev1}{ev2}{ev3}{ev4}");
        return Response::builder()
            .status(StatusCode::OK)
            .header(http::header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .body(Body::from(payload))
            .unwrap();
    }

    let resp = json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": model,
        "stop_reason": "end_turn",
        "content": [{ "type": "text", "text": "ANTHROPIC_BODY_SECRET_44" }],
        "usage": { "input_tokens": 90, "output_tokens": 30, "cache_read_input_tokens": 15 }
    });
    (
        StatusCode::OK,
        [(http::header::CONTENT_TYPE, "application/json")],
        resp.to_string(),
    )
        .into_response()
}

async fn spawn_mock_upstream() -> (String, Arc<MockUpstreamState>) {
    let st = Arc::new(MockUpstreamState {
        fail_once: AtomicBool::new(false),
        calls: AtomicUsize::new(0),
    });
    let app = Router::new()
        .route("/v1/chat/completions", post(mock_openai_chat))
        .route("/v1/messages", post(mock_anthropic_messages))
        .with_state(Arc::clone(&st));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}/v1"), st)
}

fn sign_auto_route_policy(
    signing_key: &SigningKey,
    upstream_v1_url: &str,
    mode: &str,
    decision_id: &str,
) -> (String, String, String) {
    let pub_b64 = encode_spki_public_key(&signing_key.verifying_key());
    let mut cfg = default_route_config_value();
    cfg["mode"] = json!(mode);
    cfg["upstreams"]["openrouter"]["baseUrl"] = json!(upstream_v1_url);
    cfg["upstreams"]["openai"]["baseUrl"] = json!(upstream_v1_url);
    cfg["upstreams"]["anthropic"]["baseUrl"] = json!(upstream_v1_url);
    let body = canonical_auto_route_body(&cfg).unwrap();
    let digest = sha256_hex(body.as_bytes());
    let generated = "2026-11-21T12:00:00.000Z";
    let stmt = [
        AUTO_ROUTE_STATEMENT,
        "acme",
        AUTO_ROUTE_CANONICAL,
        generated,
        decision_id,
        mode,
        &digest,
    ]
    .join("\n");
    let sig_b64 = BASE64.encode(signing_key.sign(stmt.as_bytes()).to_bytes());
    let doc = json!({
        "statement": AUTO_ROUTE_STATEMENT,
        "canonical": AUTO_ROUTE_CANONICAL,
        "org": "acme",
        "generated": generated,
        "decision": decision_id,
        "mode": mode,
        "config": cfg,
        "digest": digest,
        "signature": sig_b64,
        "publicKey": pub_b64,
    });
    (doc.to_string(), pub_b64, digest)
}

fn sign_lane_policy(signing_key: &SigningKey) -> (String, String, String) {
    let pub_b64 = encode_spki_public_key(&signing_key.verifying_key());
    let lane = Lane {
        alias: "assistant".to_string(),
        model: "claude-sonnet-5".to_string(),
        provider: "anthropic".to_string(),
        openrouter: "anthropic/claude-sonnet-5".to_string(),
        sku: "anthropic/claude-sonnet-5".to_string(),
        workload: "acme/assistant".to_string(),
        decision: "55".to_string(),
        decided: "2026-11-21T11:00:00.000Z".to_string(),
        outcome: "switch".to_string(),
        fallbacks: vec![LaneFallback {
            position: "1".to_string(),
            model: "gpt-6-sol".to_string(),
            provider: "openai".to_string(),
            openrouter: "openai/gpt-6-sol".to_string(),
            sku: "openai/gpt-6-sol".to_string(),
            under: "55".to_string(),
        }],
        rules: vec![LaneRule {
            position: "1".to_string(),
            mode: "route".to_string(),
            kind: "context_chars_over".to_string(),
            params: "threshold=500".to_string(),
            values: LaneRuleValues::ContextCharsOver { threshold: 500 },
            model: "gpt-6-luna".to_string(),
            provider: "openai".to_string(),
            openrouter: "openai/gpt-6-luna".to_string(),
            sku: "openai/gpt-6-luna".to_string(),
            under: "55".to_string(),
        }],
        sellers: vec![],
        upstream_timeout_ms: Some(15000),
    };
    let body = canonical_lane_policy_body(&[lane]);
    let digest = sha256_hex(body.as_bytes());
    let generated = "2026-11-21T12:00:00.000Z";
    let stmt = [LANE_STATEMENT, "acme", LANE_CANONICAL, generated, "1", &digest].join("\n");
    let sig_b64 = BASE64.encode(signing_key.sign(stmt.as_bytes()).to_bytes());
    let doc = json!({
        "statement": LANE_STATEMENT,
        "canonical": LANE_CANONICAL,
        "org": "acme",
        "generated": generated,
        "lanes": [{
            "alias": "assistant",
            "model": "claude-sonnet-5",
            "provider": "anthropic",
            "openrouter": "anthropic/claude-sonnet-5",
            "sku": "anthropic/claude-sonnet-5",
            "workload": "acme/assistant",
            "decision": "55",
            "decided": "2026-11-21T11:00:00.000Z",
            "outcome": "switch",
            "fallbacks": [{
                "position": "1",
                "model": "gpt-6-sol",
                "provider": "openai",
                "openrouter": "openai/gpt-6-sol",
                "sku": "openai/gpt-6-sol",
                "under": "55"
            }],
            "rules": [{
                "position": "1",
                "mode": "route",
                "kind": "context_chars_over",
                "params": "threshold=500",
                "model": "gpt-6-luna",
                "provider": "openai",
                "openrouter": "openai/gpt-6-luna",
                "sku": "openai/gpt-6-luna",
                "under": "55"
            }],
            "upstreamTimeoutMs": 15000
        }],
        "digest": digest,
        "signature": sig_b64,
        "publicKey": pub_b64,
    });
    (doc.to_string(), pub_b64, digest)
}

fn temp_dir(prefix: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("{prefix}-{}", Uuid::new_v4().simple()));
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test]
async fn auto_route_gateway_end_to_end_streaming_stickiness_failover_and_text_free_ledger() {
    let (upstream_url, upstream_state) = spawn_mock_upstream().await;
    let dir = temp_dir("vitna-rs-e2e");
    let sk = SigningKey::from_bytes(&[33u8; 32]);
    let (policy_text, pub_b64, digest) =
        sign_auto_route_policy(&sk, &upstream_url, "route", "dec-99");
    let policy_path = dir.join("auto-policy.json");
    fs::write(&policy_path, &policy_text).unwrap();
    let ledger_path = dir.join("ledger.jsonl");

    let mut env = HashMap::new();
    env.insert("VITNA_ROUTE_API_KEYS".to_string(), "ci:client-secret-1".to_string());
    env.insert("OPENROUTER_API_KEY".to_string(), "or-test".to_string());
    env.insert("OPENAI_API_KEY".to_string(), "oa-test".to_string());
    env.insert("ANTHROPIC_API_KEY".to_string(), "ant-test".to_string());
    env.insert(
        "VITNA_ROUTE_HASH_KEY".to_string(),
        "0123456789abcdef0123456789abcdef".to_string(),
    );

    let state = GatewayState::build(ServeOptions {
        policy_source: Some(PolicySource::File(policy_path.display().to_string())),
        public_key: Some(pub_b64),
        config_path: None,
        force_shadow: false,
        host: Some("127.0.0.1".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: Some(ledger_path.clone()),
        env,
    })
    .expect("build gateway state");

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = listener.local_addr().unwrap();
    let base = format!("http://{gw_addr}");
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = reqwest::Client::new();

    // 1. /healthz & unauthenticated /status do not leak policy details; authenticated /status exposes them.
    let hz: Value = client
        .get(format!("{base}/healthz"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(hz["ok"], true);
    assert!(hz.get("mode").is_none());

    let st_unauth: Value = client
        .get(format!("{base}/status"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(st_unauth.get("policy").is_none());

    let st_auth: Value = client
        .get(format!("{base}/status"))
        .header("authorization", "Bearer client-secret-1")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(st_auth["policy"], digest);
    assert_eq!(st_auth["decision"], "dec-99");
    assert_eq!(st_auth["mode"], "route");

    // /v1/models requires auth and exposes auto + vitna/auto.
    assert_eq!(
        client.get(format!("{base}/v1/models")).send().await.unwrap().status(),
        StatusCode::UNAUTHORIZED
    );
    let models: Value = client
        .get(format!("{base}/v1/models"))
        .header("authorization", "Bearer client-secret-1")
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert!(models["data"].as_array().unwrap().iter().any(|m| m["id"] == "auto"));
    assert!(models["data"].as_array().unwrap().iter().any(|m| m["id"] == "vitna/auto"));

    // 2. Hard analysis request (>= 280 chars) routes with canary prompt text.
    let canary = "PROMPT_CANARY_SECRET_123456";
    let hard_msg = format!(
        "Analyze and design a distributed database migration strategy for multi-region production traffic at scale with zero downtime, strict schema invariants, read-replica lag budgets, dual-write backfill verification, and rollback safety across shards. Reference token: {canary}"
    );
    let turn1 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", "Bearer client-secret-1")
        .header("x-vitna-request-id", "trace-1")
        .header("x-vitna-agent", "agent-alpha")
        .header("x-vitna-run", "run-1")
        .json(&json!({
            "model": "vitna/auto",
            "messages": [{ "role": "user", "content": hard_msg }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(turn1.status(), StatusCode::OK);
    assert_eq!(turn1.headers().get("x-vitna-policy").unwrap(), &digest);
    assert_eq!(turn1.headers().get("x-vitna-decision").unwrap(), "dec-99");
    assert_eq!(turn1.headers().get("x-vitna-route-stickiness").unwrap(), "new");
    let served_turn1 = turn1
        .headers()
        .get("x-vitna-served-model")
        .unwrap()
        .to_str()
        .unwrap()
        .to_string();

    // 3. Multi-turn follow-up keeps warm conversation sticky on same model.
    let turn2 = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", "Bearer client-secret-1")
        .json(&json!({
            "model": "auto",
            "messages": [
                { "role": "user", "content": hard_msg },
                { "role": "assistant", "content": "Here is the phased plan." },
                { "role": "user", "content": "And what about schema locks?" }
            ]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(turn2.status(), StatusCode::OK);
    assert_eq!(turn2.headers().get("x-vitna-route-stickiness").unwrap(), "sticky");
    assert_eq!(
        turn2.headers().get("x-vitna-served-model").unwrap().to_str().unwrap(),
        served_turn1
    );

    // 4. Primary 503 fails over cleanly to next model on tier.
    upstream_state.fail_once.store(true, Ordering::SeqCst);
    let fb = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", "Bearer client-secret-1")
        .json(&json!({
            "model": "auto",
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(fb.status(), StatusCode::OK);

    // 5. OpenAI SSE streaming drops injected usage-only chunk before forwarding.
    let stream_res = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", "Bearer client-secret-1")
        .json(&json!({
            "model": "gpt-6-luna",
            "stream": true,
            "messages": [{ "role": "user", "content": "ping" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_res.status(), StatusCode::OK);
    let stream_text = stream_res.text().await.unwrap();
    assert!(stream_text.contains("COMPLETION_SECRET_STREAM_77"));
    assert!(!stream_text.contains("\"choices\":[]"));
    assert!(stream_text.contains("data: [DONE]"));

    // 6. Anthropic /v1/messages non-streaming AND SSE streaming via x-api-key.
    let ant_res = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", "client-secret-1")
        .json(&json!({
            "model": "claude-sonnet-5",
            "max_tokens": 100,
            "messages": [{ "role": "user", "content": format!("hello {canary}") }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ant_res.status(), StatusCode::OK);
    assert_eq!(ant_res.headers().get("x-vitna-policy").unwrap(), &digest);

    let ant_stream = client
        .post(format!("{base}/v1/messages"))
        .header("x-api-key", "client-secret-1")
        .json(&json!({
            "model": "claude-sonnet-5",
            "max_tokens": 100,
            "stream": true,
            "messages": [{ "role": "user", "content": "stream please" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ant_stream.status(), StatusCode::OK);
    let ant_stream_body = ant_stream.text().await.unwrap();
    assert!(ant_stream_body.contains("ANTHROPIC_STREAM_SECRET_55"));

    // 7. x-vitna-run without x-vitna-agent rejected with 400.
    let bad_run = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", "Bearer client-secret-1")
        .header("x-vitna-run", "run-only")
        .json(&json!({
            "model": "gpt-6-luna",
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(bad_run.status(), StatusCode::BAD_REQUEST);

    // Give background streaming tasks a brief moment to flush final ledger rows.
    tokio::time::sleep(std::time::Duration::from_millis(50)).await;

    // 8. Verify text-free append-only JSONL ledger integrity!
    let ledger_text = fs::read_to_string(&ledger_path).unwrap();
    assert!(!ledger_text.contains(canary), "prompt canary must NEVER appear in ledger");
    assert!(
        !ledger_text.contains("COMPLETION_CANARY_NONSTREAM_99"),
        "completion text must NEVER appear in ledger"
    );
    assert!(
        !ledger_text.contains("COMPLETION_SECRET_STREAM_77"),
        "streamed completion text must NEVER appear in ledger"
    );
    assert!(
        !ledger_text.contains("ANTHROPIC_STREAM_SECRET_55"),
        "Anthropic streamed completion text must NEVER appear in ledger"
    );
    assert!(
        !ledger_text.contains("ANTHROPIC_BODY_SECRET_44"),
        "Anthropic completion text must NEVER appear in ledger"
    );

    let rows: Vec<Value> = ledger_text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert!(rows.len() >= 6, "expected >= 6 ledger rows, got {}", rows.len());
    assert_eq!(rows[0]["policy"], digest);
    assert_eq!(rows[0]["requestId"], "trace-1");
    assert_eq!(rows[0]["agentId"], "agent-alpha");
    assert_eq!(rows[0]["runId"], "run-1");
    assert!(rows[0]["features"]["promptChars"].as_u64().unwrap() > 200);
    assert!(rows[0]["decisionReasons"].as_array().unwrap().len() >= 2);
    assert_eq!(rows[0]["inputTokens"], 120);
    assert_eq!(rows[0]["outputTokens"], 35);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn security_boundaries_refuse_unsigned_route_off_loopback_browser_headers_and_disallowed_providers() {
    let (upstream_url, _) = spawn_mock_upstream().await;
    let dir = temp_dir("vitna-rs-sec");
    let sk = SigningKey::from_bytes(&[44u8; 32]);
    let (policy_text, pub_b64, _) =
        sign_auto_route_policy(&sk, &upstream_url, "route", "dec-10");
    let policy_path = dir.join("signed.json");
    fs::write(&policy_path, &policy_text).unwrap();

    // 1. Unsigned config in route mode refuses boot.
    let unsigned_path = dir.join("unsigned-route.json");
    let mut raw_route = default_route_config_value();
    raw_route["mode"] = json!("route");
    fs::write(&unsigned_path, raw_route.to_string()).unwrap();
    let err = GatewayState::build(ServeOptions {
        policy_source: None,
        public_key: None,
        config_path: Some(unsigned_path),
        force_shadow: false,
        host: Some("127.0.0.1".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: None,
        env: HashMap::new(),
    })
    .err()
    .expect("unsigned route mode must fail closed");
    assert!(err.contains("Aperture-signed"));

    // 2. Non-loopback bind without inbound keys refuses boot.
    let err = GatewayState::build(ServeOptions {
        policy_source: Some(PolicySource::File(policy_path.display().to_string())),
        public_key: Some(pub_b64.clone()),
        config_path: None,
        force_shadow: false,
        host: Some("0.0.0.0".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: None,
        env: HashMap::new(),
    })
    .err()
    .expect("0.0.0.0 without inbound key must refuse boot");
    assert!(err.contains("VITNA_INBOUND_KEY"));

    // 3. --shadow instant rollback downgrades signed route policy to shadow.
    let mut env = HashMap::new();
    env.insert("VITNA_ALLOW_PROVIDERS".to_string(), "openai,openrouter".to_string());
    env.insert("OPENAI_API_KEY".to_string(), "oa-test".to_string());
    env.insert("OPENROUTER_API_KEY".to_string(), "or-test".to_string());
    env.insert("ANTHROPIC_API_KEY".to_string(), "ant-test".to_string());

    let state = GatewayState::build(ServeOptions {
        policy_source: Some(PolicySource::File(policy_path.display().to_string())),
        public_key: Some(pub_b64),
        config_path: None,
        force_shadow: false,
        host: Some("127.0.0.1".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: None,
        env,
    })
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = listener.local_addr().unwrap();
    let base = format!("http://{gw_addr}");
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = reqwest::Client::new();

    // Browser Origin header rejected on unlocked loopback with 403.
    let origin_res = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .header("origin", "https://evil.example")
        .body(json!({ "model": "auto", "messages": [{ "role": "user", "content": "hi" }] }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(origin_res.status(), StatusCode::FORBIDDEN);

    // Non-JSON text/plain POST rejected with 403.
    let plain_res = client
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "text/plain")
        .body(json!({ "model": "auto", "messages": [{ "role": "user", "content": "hi" }] }).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(plain_res.status(), StatusCode::FORBIDDEN);

    // Forged non-loopback Host header rejected with 403.
    let host_res = client
        .get(format!("{base}/healthz"))
        .header("host", "evil.example:8787")
        .send()
        .await
        .unwrap();
    assert_eq!(host_res.status(), StatusCode::FORBIDDEN);

    // VITNA_ALLOW_PROVIDERS=openai,openrouter selects openai/* on auto and blocks /v1/messages (422).
    let auto_res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({ "model": "auto", "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(auto_res.status(), StatusCode::OK);
    assert!(auto_res
        .headers()
        .get("x-vitna-served-model")
        .unwrap()
        .to_str()
        .unwrap()
        .starts_with("openai/"));

    let ant_blocked = client
        .post(format!("{base}/v1/messages"))
        .json(&json!({
            "model": "claude-sonnet-5",
            "max_tokens": 10,
            "messages": [{ "role": "user", "content": "hi" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(ant_blocked.status(), StatusCode::UNPROCESSABLE_ENTITY);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn lane_policy_mode_translates_openai_to_anthropic_and_routes_rules() {
    let (upstream_url, _) = spawn_mock_upstream().await;
    let dir = temp_dir("vitna-rs-lane");
    let sk = SigningKey::from_bytes(&[55u8; 32]);
    let (policy_text, pub_b64, digest) = sign_lane_policy(&sk);
    let policy_path = dir.join("lane-policy.json");
    fs::write(&policy_path, &policy_text).unwrap();
    let ledger_path = dir.join("lane-ledger.jsonl");

    let mut env = HashMap::new();
    env.insert("ANTHROPIC_API_KEY".to_string(), "ant-test".to_string());
    env.insert("OPENAI_API_KEY".to_string(), "oa-test".to_string());
    env.insert("ANTHROPIC_BASE_URL".to_string(), upstream_url.clone());
    env.insert("OPENAI_BASE_URL".to_string(), upstream_url);

    let state = GatewayState::build(ServeOptions {
        policy_source: Some(PolicySource::File(policy_path.display().to_string())),
        public_key: Some(pub_b64),
        config_path: None,
        force_shadow: false,
        host: Some("127.0.0.1".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: Some(ledger_path.clone()),
        env,
    })
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gw_addr = listener.local_addr().unwrap();
    let base = format!("http://{gw_addr}");
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = reqwest::Client::new();

    // Short prompt hits primary (direct Anthropic, translated from OpenAI dialect).
    let short_res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "vitna/assistant",
            "messages": [{ "role": "user", "content": "hello lane" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(short_res.status(), StatusCode::OK);
    assert_eq!(short_res.headers().get("x-vitna-lane").unwrap(), "assistant");
    assert_eq!(short_res.headers().get("x-vitna-policy").unwrap(), &digest);
    assert_eq!(short_res.headers().get("x-vitna-sku").unwrap(), "anthropic/claude-sonnet-5");
    let body: Value = short_res.json().await.unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "ANTHROPIC_BODY_SECRET_44");

    // Streaming OpenAI -> Anthropic direct translation.
    let stream_res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "vitna/assistant",
            "stream": true,
            "messages": [{ "role": "user", "content": "hello stream" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(stream_res.status(), StatusCode::OK);
    let stream_body = stream_res.text().await.unwrap();
    assert!(stream_body.contains("ANTHROPIC_STREAM_SECRET_55"));
    assert!(stream_body.contains("data: [DONE]"));

    // Long prompt (> 500 chars) matches context_chars_over rule -> routes to openai/gpt-6-luna.
    let long_prompt = "a".repeat(600);
    let rule_res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "vitna/assistant",
            "messages": [{ "role": "user", "content": long_prompt }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(rule_res.status(), StatusCode::OK);
    assert_eq!(rule_res.headers().get("x-vitna-sku").unwrap(), "openai/gpt-6-luna");

    // Non-Anthropic lane-mode SSE streaming returns text/event-stream (not buffered JSON).
    let openai_stream_res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "vitna/assistant",
            "stream": true,
            "messages": [{ "role": "user", "content": long_prompt }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(openai_stream_res.status(), StatusCode::OK);
    assert_eq!(
        openai_stream_res.headers().get("x-vitna-sku").unwrap(),
        "openai/gpt-6-luna"
    );
    let ct = openai_stream_res
        .headers()
        .get(http::header::CONTENT_TYPE)
        .unwrap()
        .to_str()
        .unwrap();
    assert!(
        ct.contains("text/event-stream"),
        "expected SSE content-type, got {ct}"
    );
    let openai_stream_body = openai_stream_res.text().await.unwrap();
    assert!(openai_stream_body.contains("COMPLETION_SECRET_STREAM_77"));
    assert!(openai_stream_body.contains("data: [DONE]"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn to_anthropic_request_translates_tools_and_tool_choice() {
    use vitna_runtime_rs::dialect::{is_anthropic_credit_exhausted, to_anthropic_request};

    let req = json!({
        "model": "vitna/assistant",
        "messages": [{ "role": "user", "content": "check weather" }],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Lookup city weather",
                    "parameters": {
                        "type": "object",
                        "properties": { "city": { "type": "string" } },
                        "required": ["city"]
                    }
                }
            }
        ],
        "tool_choice": { "type": "function", "function": { "name": "get_weather" } },
        "parallel_tool_calls": false
    });
    let shaped = to_anthropic_request(&req, "claude-sonnet-5").expect("translates tools");
    let tools = shaped["tools"].as_array().expect("tools emitted");
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["name"], "get_weather");
    assert_eq!(tools[0]["description"], "Lookup city weather");
    assert_eq!(tools[0]["input_schema"]["required"][0], "city");
    assert_eq!(shaped["tool_choice"]["type"], "tool");
    assert_eq!(shaped["tool_choice"]["name"], "get_weather");
    assert_eq!(shaped["tool_choice"]["disable_parallel_tool_use"], true);

    // Empty tools omitted; parallel_tool_calls=false alone synthesizes auto tool_choice.
    let req2 = json!({
        "model": "vitna/assistant",
        "messages": [{ "role": "user", "content": "hi" }],
        "tools": [],
        "parallel_tool_calls": false
    });
    let shaped2 = to_anthropic_request(&req2, "claude-sonnet-5").unwrap();
    assert!(shaped2.get("tools").is_none());
    assert_eq!(shaped2["tool_choice"]["type"], "auto");
    assert_eq!(shaped2["tool_choice"]["disable_parallel_tool_use"], true);

    // Credit exhaustion helper matches Anthropic 400 billing/credit messages only.
    assert!(is_anthropic_credit_exhausted(
        400,
        r#"{"error":{"message":"Your credit balance is too low to access the Anthropic API"}}"#
    ));
    assert!(!is_anthropic_credit_exhausted(
        400,
        r#"{"error":{"message":"max_tokens must be positive"}}"#
    ));
    assert!(!is_anthropic_credit_exhausted(
        401,
        r#"{"error":{"message":"credit balance"}}"#
    ));
}

#[test]
fn policy_store_supports_key_rotation_and_fail_static_reload() {
    let dir = temp_dir("vitna-rs-reload");
    let key_a = SigningKey::from_bytes(&[1u8; 32]);
    let key_b = SigningKey::from_bytes(&[2u8; 32]);
    let (text_a, pub_a, digest_a) =
        sign_auto_route_policy(&key_a, "http://127.0.0.1:1/v1", "route", "dec-1");
    let (text_b, pub_b, digest_b) =
        sign_auto_route_policy(&key_b, "http://127.0.0.1:1/v1", "shadow", "dec-2");

    let path = dir.join("policy.json");
    fs::write(&path, &text_a).unwrap();

    let store = PolicyStore::new(
        PolicySource::File(path.display().to_string()),
        format!("{pub_a}, {pub_b}"),
    );
    assert!(store.load().is_ok());
    assert_eq!(store.policy().unwrap().digest(), digest_a);

    // Corrupt file -> fail-static keeps digest_a and increments rejected_reloads.
    fs::write(&path, "{not valid json").unwrap();
    assert!(store.load().is_err());
    assert_eq!(store.rejected_reloads(), 1);
    assert_eq!(store.policy().unwrap().digest(), digest_a);

    // Rotate to policy signed by key_b -> succeeds.
    fs::write(&path, &text_b).unwrap();
    assert!(store.load().is_ok());
    assert_eq!(store.policy().unwrap().digest(), digest_b);

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn virtual_keys_enforce_auth_lanes_rpm_and_spend_caps_end_to_end() {
    use vitna_runtime_rs::virtual_keys::hash_virtual_key;

    let (upstream_url, _) = spawn_mock_upstream().await;
    let dir = temp_dir("vitna-rs-vkeys");
    let sk = SigningKey::from_bytes(&[77u8; 32]);
    let (policy_text, pub_b64, _) =
        sign_auto_route_policy(&sk, &upstream_url, "route", "dec-vk");
    let policy_path = dir.join("signed.json");
    fs::write(&policy_path, &policy_text).unwrap();

    let raw_key = "vk_ent_live_987654321";
    let key_hash = hash_virtual_key(raw_key);
    let mut env = HashMap::new();
    env.insert("OPENAI_API_KEY".to_string(), "oa-test".to_string());
    env.insert("OPENROUTER_API_KEY".to_string(), "or-test".to_string());
    env.insert("ANTHROPIC_API_KEY".to_string(), "ant-test".to_string());
    env.insert(
        "VITNA_VIRTUAL_KEYS".to_string(),
        json!({
            key_hash: {
                "id": "eng-prod",
                "allowedLanes": ["auto"],
                "maxDailyUsd": 0.000001,
                "rpm": 5
            }
        })
        .to_string(),
    );
    // Give the mock models explicit Witness rates so spend tracking triggers after 1 call.
    env.insert(
        "VITNA_COST_RATES".to_string(),
        json!({
            "openai/gpt-5.4-nano": { "input": 100.0, "output": 100.0 },
            "openai/gpt-5.4-mini": { "input": 100.0, "output": 100.0 },
            "openai/gpt-5.4": { "input": 100.0, "output": 100.0 },
            "anthropic/claude-sonnet-4.6": { "input": 100.0, "output": 100.0 },
            "anthropic/claude-opus-4.6": { "input": 100.0, "output": 100.0 }
        })
        .to_string(),
    );

    let state = GatewayState::build(ServeOptions {
        policy_source: Some(PolicySource::File(policy_path.display().to_string())),
        public_key: Some(pub_b64),
        config_path: None,
        force_shadow: false,
        host: Some("127.0.0.1".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: None,
        env,
    })
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = reqwest::Client::new();

    // 1. Missing bearer key rejected with 401.
    let unauth = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({ "model": "auto", "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(unauth.status(), StatusCode::UNAUTHORIZED);

    // 2. Disallowed passthrough model rejected with 403 lane_not_allowed.
    let forbidden = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", format!("Bearer {raw_key}"))
        .json(&json!({ "model": "openai/gpt-5.4", "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(forbidden.status(), StatusCode::FORBIDDEN);
    let fbody: Value = forbidden.json().await.unwrap();
    assert_eq!(fbody["error"]["code"], "lane_not_allowed");

    // 3. First allowed `auto` request succeeds with x-vitna-virtual-key header and records spend.
    let ok = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", format!("Bearer {raw_key}"))
        .json(&json!({ "model": "auto", "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(ok.status(), StatusCode::OK);
    assert_eq!(
        ok.headers().get("x-vitna-virtual-key").and_then(|v| v.to_str().ok()),
        Some("eng-prod")
    );

    // 4. Second request exceeds maxDailyUsd ($0.0001) and is refused with 402 spend_cap_exceeded.
    let capped = client
        .post(format!("{base}/v1/chat/completions"))
        .header("authorization", format!("Bearer {raw_key}"))
        .json(&json!({ "model": "auto", "messages": [{ "role": "user", "content": "hi again" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(capped.status(), StatusCode::PAYMENT_REQUIRED);
    let cbody: Value = capped.json().await.unwrap();
    assert_eq!(cbody["error"]["code"], "spend_cap_exceeded");

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn prometheus_metrics_and_otlp_exporter_end_to_end() {
    use std::sync::Mutex;

    let (upstream_url, _) = spawn_mock_upstream().await;

    // Spawn mock OTLP HTTP/JSON trace collector on 127.0.0.1:0.
    type OtlpBatch = Vec<(Option<String>, Value)>;
    let otlp_received: Arc<Mutex<OtlpBatch>> = Arc::new(Mutex::new(Vec::new()));
    let otlp_state = otlp_received.clone();
    let otlp_app = Router::new().route(
        "/v1/traces",
        post(
            move |headers: HeaderMap, body: axum::body::Bytes| {
                let store = otlp_state.clone();
                async move {
                    let tok = headers
                        .get("x-otlp-token")
                        .and_then(|v| v.to_str().ok())
                        .map(ToOwned::to_owned);
                    let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                    store.lock().unwrap().push((tok, parsed));
                    StatusCode::OK
                }
            },
        ),
    );
    let otlp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let otlp_base = format!("http://{}", otlp_listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(otlp_listener, otlp_app).await;
    });

    let dir = temp_dir("vitna-rs-telemetry");
    let sk = SigningKey::from_bytes(&[88u8; 32]);
    let (policy_text, pub_b64, _) =
        sign_auto_route_policy(&sk, &upstream_url, "route", "dec-tel");
    let policy_path = dir.join("signed.json");
    fs::write(&policy_path, &policy_text).unwrap();

    let mut env = HashMap::new();
    env.insert("OPENAI_API_KEY".to_string(), "oa-test".to_string());
    env.insert("OPENROUTER_API_KEY".to_string(), "or-test".to_string());
    env.insert("ANTHROPIC_API_KEY".to_string(), "ant-test".to_string());
    env.insert("VITNA_METRICS_TOKEN".to_string(), "prom-secret-1".to_string());
    env.insert("OTEL_EXPORTER_OTLP_ENDPOINT".to_string(), otlp_base);
    env.insert(
        "OTEL_EXPORTER_OTLP_HEADERS".to_string(),
        "x-otlp-token=secret-99".to_string(),
    );
    env.insert("OTEL_SERVICE_NAME".to_string(), "vitna-e2e".to_string());

    let state = GatewayState::build(ServeOptions {
        policy_source: Some(PolicySource::File(policy_path.display().to_string())),
        public_key: Some(pub_b64),
        config_path: None,
        force_shadow: false,
        host: Some("127.0.0.1".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: None,
        env,
    })
    .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener, build_router(state)).await;
    });

    let client = reqwest::Client::new();

    // Unauthenticated /metrics refused with 401 when VITNA_METRICS_TOKEN is set.
    let unauth_metrics = client.get(format!("{base}/metrics")).send().await.unwrap();
    assert_eq!(unauth_metrics.status(), StatusCode::UNAUTHORIZED);

    // Send a real chat completion with canary prompt text.
    let res = client
        .post(format!("{base}/v1/chat/completions"))
        .json(&json!({
            "model": "auto",
            "messages": [{ "role": "user", "content": "PROMPT_NEVER_EXPORT_OTLP_77" }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(res.status(), StatusCode::OK);

    // Wait briefly for the async OTLP exporter to deliver the span.
    for _ in 0..40 {
        if !otlp_received.lock().unwrap().is_empty() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(25)).await;
    }

    // Scrape /metrics with VITNA_METRICS_TOKEN.
    let metrics_res = client
        .get(format!("{base}/metrics"))
        .header("authorization", "Bearer prom-secret-1")
        .send()
        .await
        .unwrap();
    assert_eq!(metrics_res.status(), StatusCode::OK);
    let metrics_text = metrics_res.text().await.unwrap();
    assert!(metrics_text.contains("vitna_gateway_requests_total{"));
    assert!(metrics_text.contains("vitna_gateway_tokens_total{"));
    assert!(metrics_text.contains("vitna_gateway_request_duration_ms_count 1"));
    assert!(metrics_text.contains("vitna_gateway_otlp_exports_total{outcome=\"ok\"} 1"));

    // Verify OTLP span payload and strict zero-text-retention.
    let spans = otlp_received.lock().unwrap();
    assert_eq!(spans.len(), 1);
    assert_eq!(spans[0].0.as_deref(), Some("secret-99"));
    let serialized = serde_json::to_string(&spans[0].1).unwrap();
    assert!(serialized.contains("vitna-e2e"));
    assert!(serialized.contains("gen_ai.system"));
    assert!(serialized.contains("gen_ai.usage.input_tokens"));
    assert!(!serialized.contains("PROMPT_NEVER_EXPORT_OTLP_77"));
    assert!(!serialized.contains("COMPLETION_CANARY_NONSTREAM_99"));

    let _ = fs::remove_dir_all(&dir);
}

#[tokio::test]
async fn egress_guardrails_redact_and_block_end_to_end() {
    use std::sync::Mutex;

    let captured_bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let cap_clone = captured_bodies.clone();
    let capture_upstream = Router::new().route(
        "/v1/chat/completions",
        post(move |body: axum::body::Bytes| {
            let store = cap_clone.clone();
            async move {
                let parsed: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let model = parsed["model"].as_str().unwrap_or("unknown").to_string();
                store.lock().unwrap().push(parsed);
                (
                    StatusCode::OK,
                    [(http::header::CONTENT_TYPE, "application/json")],
                    json!({
                        "id": "chatcmpl_guard",
                        "object": "chat.completion",
                        "model": model,
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "safe reply" },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 20, "completion_tokens": 5 }
                    })
                    .to_string(),
                )
                    .into_response()
            }
        }),
    );
    let up_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let up_url = format!("http://{}/v1", up_listener.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(up_listener, capture_upstream).await;
    });

    let dir = temp_dir("vitna-rs-guardrails");
    let sk = SigningKey::from_bytes(&[91u8; 32]);
    let (policy_text, pub_b64, _) =
        sign_auto_route_policy(&sk, &up_url, "route", "dec-guard");
    let policy_path = dir.join("signed.json");
    fs::write(&policy_path, &policy_text).unwrap();

    // 1. Redact mode masks secrets and PII before upstream dispatch.
    let mut env_redact = HashMap::new();
    env_redact.insert("OPENAI_API_KEY".to_string(), "oa-test".to_string());
    env_redact.insert("OPENROUTER_API_KEY".to_string(), "or-test".to_string());
    env_redact.insert("ANTHROPIC_API_KEY".to_string(), "ant-test".to_string());
    env_redact.insert("VITNA_GUARDRAILS_MODE".to_string(), "redact".to_string());

    let state_redact = GatewayState::build(ServeOptions {
        policy_source: Some(PolicySource::File(policy_path.display().to_string())),
        public_key: Some(pub_b64.clone()),
        config_path: None,
        force_shadow: false,
        host: Some("127.0.0.1".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: None,
        env: env_redact,
    })
    .unwrap();
    let listener_r = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_r = format!("http://{}", listener_r.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener_r, build_router(state_redact)).await;
    });

    let client = reqwest::Client::new();
    let redact_res = client
        .post(format!("{base_r}/v1/chat/completions"))
        .json(&json!({
            "model": "auto",
            "messages": [{
                "role": "user",
                "content": "Deploy with AKIAIOSFODNN7EXAMPLE and SSN 123-45-6789"
            }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(redact_res.status(), StatusCode::OK);
    assert_eq!(
        redact_res
            .headers()
            .get("x-vitna-guardrail")
            .and_then(|v| v.to_str().ok()),
        Some("redact:aws_access_key,ssn")
    );
    {
        let sent = captured_bodies.lock().unwrap();
        assert_eq!(sent.len(), 1);
        let upstream_prompt = sent[0]["messages"][0]["content"].as_str().unwrap();
        assert!(!upstream_prompt.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!upstream_prompt.contains("123-45-6789"));
        assert!(upstream_prompt.contains("[REDACTED:AWS_ACCESS_KEY]"));
        assert!(upstream_prompt.contains("[REDACTED:SSN]"));
    }

    let metrics_r = client
        .get(format!("{base_r}/metrics"))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics_r.contains("vitna_gateway_guardrail_events_total{action=\"redact\",rule=\"aws_access_key\"} 1"));
    assert!(metrics_r.contains("vitna_gateway_guardrail_events_total{action=\"redact\",rule=\"ssn\"} 1"));

    // 2. Block mode refuses before touching upstream and never echoes the leaked secret.
    let mut env_block = HashMap::new();
    env_block.insert("OPENAI_API_KEY".to_string(), "oa-test".to_string());
    env_block.insert("OPENROUTER_API_KEY".to_string(), "or-test".to_string());
    env_block.insert("ANTHROPIC_API_KEY".to_string(), "ant-test".to_string());
    env_block.insert("VITNA_GUARDRAILS_MODE".to_string(), "block".to_string());

    let state_block = GatewayState::build(ServeOptions {
        policy_source: Some(PolicySource::File(policy_path.display().to_string())),
        public_key: Some(pub_b64),
        config_path: None,
        force_shadow: false,
        host: Some("127.0.0.1".to_string()),
        port: Some(0),
        data_dir: None,
        ledger_path: None,
        env: env_block,
    })
    .unwrap();
    let listener_b = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_b = format!("http://{}", listener_b.local_addr().unwrap());
    tokio::spawn(async move {
        let _ = axum::serve(listener_b, build_router(state_block)).await;
    });

    let secret_key = "sk-ant-api03-abcdefghijklmnopqrstuvwxyz12345";
    let block_res = client
        .post(format!("{base_b}/v1/chat/completions"))
        .json(&json!({
            "model": "auto",
            "messages": [{ "role": "user", "content": format!("Here is my key {secret_key}") }]
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(block_res.status(), StatusCode::BAD_REQUEST);
    assert_eq!(
        block_res
            .headers()
            .get("x-vitna-guardrail")
            .and_then(|v| v.to_str().ok()),
        Some("block:anthropic_api_key")
    );
    let block_text = block_res.text().await.unwrap();
    assert!(!block_text.contains(secret_key));
    let block_json: Value = serde_json::from_str(&block_text).unwrap();
    assert_eq!(block_json["error"]["code"], "guardrail_violation");
    // Upstream was never called for the blocked request.
    assert_eq!(captured_bodies.lock().unwrap().len(), 1);

    let _ = fs::remove_dir_all(&dir);
}
