use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode, Uri};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::Router;
use bytes::Bytes;
use chrono::Utc;
use futures::StreamExt;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::conversation::{
    chain_hashes, chain_seed, conversation_key, load_hash_key, ConversationState,
    ConversationStore, TrackedModel,
};
use crate::cost::{attach_served_cost, normalise_anthropic_usage, normalise_openai_usage};
use crate::default_config::{default_route_config_value, parse_route_config, RouteConfig};
use crate::dialect::{
    anthropic_to_chat_shape, error_label, from_anthropic_response, inspect_anthropic_event,
    inspect_openai_event, is_anthropic_credit_exhausted, may_fall_through,
    shape_route_request_in_place, to_anthropic_request, AnthropicStreamAcc,
    AnthropicToOpenAiStream, SseSplitter, ANTHROPIC_VERSION,
};
use crate::features::{extract_features, FEATURES_VERSION};
use crate::guardrails::{GuardrailEngine, GuardrailReport};
use crate::lane::{
    passthrough_route, read_model_field, request_attributes, resolve_lane, LaneRuntimeConfig,
    ModelField,
};
use crate::ledger::{LedgerRow, LedgerWriter};
use crate::policy::{policy_age_seconds, PolicySource, PolicyStore, VerifiedPolicy};
use crate::route_policy::{
    attempts_for, clamp_effort, decide, is_auto_model, missing_for, parse_constraints,
    provider_allowed, upstream_for, AttemptPlan, PrevTurn, RouteConstraints,
};
use crate::score::SCORER_VERSION;
use crate::security::{
    caller_ids_from, is_loopback_host, parse_allowed_providers, request_from_browser, AuthVerdict,
    InboundAuth,
};
use subtle::ConstantTimeEq;

use crate::telemetry::{OtlpConfig, TelemetryRecorder, PROMETHEUS_CONTENT_TYPE};
use crate::virtual_keys::{
    VirtualKeyAuthVerdict, VirtualKeyPolicy, VirtualKeyRefusal, VirtualKeyStore,
};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");
const DEFAULT_MAX_BODY: usize = 32 * 1024 * 1024;
const STREAM_HEADERS_TIMEOUT: Duration = Duration::from_secs(120);
const TOTAL_TIMEOUT: Duration = Duration::from_secs(600);

#[derive(Debug, Clone)]
pub struct ServeOptions {
    pub policy_source: Option<PolicySource>,
    pub public_key: Option<String>,
    pub config_path: Option<PathBuf>,
    pub force_shadow: bool,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub data_dir: Option<PathBuf>,
    pub ledger_path: Option<PathBuf>,
    pub env: HashMap<String, String>,
}

pub enum GatewayEngine {
    AutoRoute {
        store: Option<Arc<PolicyStore>>,
        fallback_config: Option<Box<RouteConfig>>,
        force_shadow: bool,
        conv_store: Arc<ConversationStore>,
        hash_key: Vec<u8>,
    },
    Lane {
        store: Arc<PolicyStore>,
        lane_cfg: LaneRuntimeConfig,
    },
}

pub struct GatewayState {
    pub engine: GatewayEngine,
    pub auth: InboundAuth,
    pub virtual_keys: Option<Arc<VirtualKeyStore>>,
    pub guardrails: GuardrailEngine,
    pub telemetry: Arc<TelemetryRecorder>,
    pub metrics_token: Option<String>,
    pub allow_providers: Option<Vec<String>>,
    pub ledger: Arc<LedgerWriter>,
    pub client: reqwest::Client,
    pub env: HashMap<String, String>,
    pub max_body_bytes: usize,
    pub host: String,
    pub port: u16,
}

impl GatewayState {
    pub fn is_locked(&self) -> bool {
        self.auth.is_locked() || self.virtual_keys.is_some()
    }

    pub fn build(opts: ServeOptions) -> Result<Arc<Self>, String> {
        let allow_providers =
            parse_allowed_providers(opts.env.get("VITNA_ALLOW_PROVIDERS").map(String::as_str));

        let auth = InboundAuth::from_env(
            opts.env.get("VITNA_INBOUND_KEY").map(String::as_str),
            opts.env.get("VITNA_ROUTE_API_KEYS").map(String::as_str),
        )?;
        let virtual_keys = VirtualKeyStore::from_env(
            opts.env.get("VITNA_VIRTUAL_KEYS").map(String::as_str),
            opts.env.get("VITNA_COST_RATES").map(String::as_str),
        )?
        .map(Arc::new);

        let (engine, cfg_host, cfg_port, max_body_bytes) = if let Some(policy_src) =
            opts.policy_source
        {
            if opts.config_path.is_some() {
                return Err(
                    "Pass either --policy <signed.json> or --config <raw.json>, not both."
                        .to_string(),
                );
            }
            let pinned_key = opts
                .public_key
                .or_else(|| opts.env.get("VITNA_PUBLIC_KEY").cloned())
                .unwrap_or_default();
            if pinned_key.trim().is_empty() {
                return Err(
                    "VITNA_PUBLIC_KEY is unset, so the signed policy cannot be verified."
                        .to_string(),
                );
            }
            let store = Arc::new(PolicyStore::new(policy_src, pinned_key));
            let initial = store.load().map_err(|reason| {
                format!("the policy was refused, so nothing is being served: {reason}")
            })?;

            match initial {
                VerifiedPolicy::AutoRoute(ap) => {
                    let max_body = ap
                        .config
                        .server
                        .as_ref()
                        .and_then(|s| s.max_body_bytes)
                        .unwrap_or(DEFAULT_MAX_BODY);
                    let cfg_h = ap.config.server.as_ref().and_then(|s| s.host.clone());
                    let cfg_p = ap.config.server.as_ref().and_then(|s| s.port);
                    let conv_store = Arc::new(ConversationStore::new(
                        ap.config.policy.stickiness.max_entries,
                        ap.config.policy.stickiness.max_age_seconds,
                    ));
                    let hash_key = load_hash_key(
                        opts.env.get("VITNA_ROUTE_HASH_KEY").map(String::as_str),
                        opts.data_dir.as_deref(),
                    )?;
                    (
                        GatewayEngine::AutoRoute {
                            store: Some(store),
                            fallback_config: None,
                            force_shadow: opts.force_shadow,
                            conv_store,
                            hash_key,
                        },
                        cfg_h,
                        cfg_p,
                        max_body,
                    )
                }
                VerifiedPolicy::Lane(_) => {
                    let lane_cfg = LaneRuntimeConfig::from_env(&opts.env, allow_providers.clone())
                        .map_err(|errs| errs.join("; "))?;
                    (
                        GatewayEngine::Lane { store, lane_cfg },
                        None,
                        None,
                        8 * 1024 * 1024,
                    )
                }
            }
        } else {
            let raw_cfg: Value = match &opts.config_path {
                Some(path) => {
                    let text = std::fs::read_to_string(path)
                        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
                    serde_json::from_str(&text)
                        .map_err(|e| format!("invalid JSON in {}: {e}", path.display()))?
                }
                None => default_route_config_value(),
            };
            let parsed = parse_route_config(&raw_cfg, None)?;
            if parsed.mode == "route" && !opts.force_shadow {
                return Err(
                    "route mode requires a verified Aperture-signed auto-route policy (VITNA_ROUTE_POLICY + VITNA_PUBLIC_KEY)."
                        .to_string(),
                );
            }
            let effective = if opts.force_shadow {
                parse_route_config(&raw_cfg, Some("shadow"))?
            } else {
                parsed
            };
            let max_body = effective
                .server
                .as_ref()
                .and_then(|s| s.max_body_bytes)
                .unwrap_or(DEFAULT_MAX_BODY);
            let cfg_h = effective.server.as_ref().and_then(|s| s.host.clone());
            let cfg_p = effective.server.as_ref().and_then(|s| s.port);
            let conv_store = Arc::new(ConversationStore::new(
                effective.policy.stickiness.max_entries,
                effective.policy.stickiness.max_age_seconds,
            ));
            let hash_key = load_hash_key(
                opts.env.get("VITNA_ROUTE_HASH_KEY").map(String::as_str),
                opts.data_dir.as_deref(),
            )?;
            (
                GatewayEngine::AutoRoute {
                    store: None,
                    fallback_config: Some(Box::new(effective)),
                    force_shadow: opts.force_shadow,
                    conv_store,
                    hash_key,
                },
                cfg_h,
                cfg_p,
                max_body,
            )
        };

        let host = opts
            .host
            .or_else(|| {
                opts.env
                    .get("VITNA_HOST")
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .or(cfg_host)
            .unwrap_or_else(|| "127.0.0.1".to_string());

        let port = match opts.port {
            Some(p) => p,
            None => match opts
                .env
                .get("VITNA_PORT")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
            {
                Some(raw) => raw
                    .parse::<u16>()
                    .map_err(|_| format!("port {raw:?} is not a valid TCP port."))?,
                None => cfg_port.unwrap_or(8787),
            },
        };

        if !is_loopback_host(&host) && !auth.is_locked() && virtual_keys.is_none() {
            return Err(format!(
                "VITNA_HOST={host} is reachable from a network and none of VITNA_INBOUND_KEY, VITNA_ROUTE_API_KEYS, or VITNA_VIRTUAL_KEYS is set, so anybody who reached this address could spend your provider keys."
            ));
        }

        let guardrails = GuardrailEngine::from_env(&opts.env)?;
        let otlp_cfg = OtlpConfig::from_env(&opts.env)?;
        let metrics_token = opts
            .env
            .get("VITNA_METRICS_TOKEN")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let client = reqwest::Client::builder()
            .pool_max_idle_per_host(64)
            .tcp_nodelay(true)
            .connect_timeout(Duration::from_secs(15))
            .build()
            .map_err(|e| format!("failed to construct HTTP client: {e}"))?;

        let telemetry = TelemetryRecorder::new(otlp_cfg, Some(client.clone()));

        let ledger_path = opts.ledger_path.or_else(|| {
            opts.env
                .get("VITNA_LEDGER")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        });
        if let Some(lp) = &ledger_path {
            LedgerWriter::ensure_path_creatable(lp)?;
        }
        let daily_dir = opts.data_dir.map(|d| d.join("ledger"));
        let ledger = Arc::new(LedgerWriter::new_with_hooks(
            ledger_path,
            daily_dir,
            virtual_keys.clone(),
            Some(telemetry.clone()),
        ));

        Ok(Arc::new(Self {
            engine,
            auth,
            virtual_keys,
            guardrails,
            telemetry,
            metrics_token,
            allow_providers,
            ledger,
            client,
            env: opts.env,
            max_body_bytes,
            host,
            port,
        }))
    }

    pub fn policy_store(&self) -> Option<Arc<PolicyStore>> {
        match &self.engine {
            GatewayEngine::AutoRoute { store, .. } => store.clone(),
            GatewayEngine::Lane { store, .. } => Some(store.clone()),
        }
    }
}

pub fn build_router(state: Arc<GatewayState>) -> Router {
    Router::new()
        .route("/healthz", get(handle_healthz))
        .route("/health", get(handle_status))
        .route("/status", get(handle_status))
        .route("/metrics", get(handle_metrics))
        .route("/v1/models", get(handle_models))
        .route("/v1/chat/completions", post(handle_chat_completions))
        .route("/v1/messages", post(handle_messages))
        .route("/v1/route/explain", post(handle_explain))
        .fallback(handle_not_found)
        .with_state(state)
}

fn json_error(status: StatusCode, message: impl Into<String>, err_type: &str) -> Response {
    let body = json!({
        "error": {
            "message": message.into(),
            "type": err_type,
            "code": null
        }
    });
    json_response(status, body, &[])
}

fn json_response(status: StatusCode, body: Value, extra_headers: &[(&str, String)]) -> Response {
    let bytes = serde_json::to_vec(&body).unwrap_or_else(|_| b"{}".to_vec());
    let mut builder = Response::builder()
        .status(status)
        .header(http::header::CONTENT_TYPE, "application/json");
    for (k, v) in extra_headers {
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            builder = builder.header(name, val);
        }
    }
    builder.body(Body::from(bytes)).unwrap_or_else(|_| {
        StatusCode::INTERNAL_SERVER_ERROR.into_response()
    })
}

fn vk_refusal_response(state: &GatewayState, refusal: VirtualKeyRefusal) -> Response {
    state.telemetry.record_vk_refusal(refusal.code);
    let mut headers = Vec::new();
    if let Some(secs) = refusal.retry_after_secs {
        headers.push(("retry-after", secs.to_string()));
    }
    let body = json!({
        "error": {
            "message": refusal.message,
            "type": refusal.code,
            "code": refusal.code
        }
    });
    json_response(refusal.status, body, &headers)
}

fn apply_guardrails(state: &GatewayState, body: &mut Value) -> Result<GuardrailReport, Response> {
    let report = state.guardrails.apply(body);
    for rule in &report.matched_rules {
        state
            .telemetry
            .record_guardrail_event(report.mode.as_str(), rule);
    }
    if report.blocked {
        let mut headers = Vec::new();
        if let Some(hdr) = report.header_value() {
            headers.push(("x-vitna-guardrail", hdr));
        }
        let message = format!(
            "Request blocked by egress guardrail rules: {}. Remove sensitive credentials or PII before dispatching upstream.",
            report.matched_rules.join(", ")
        );
        return Err(json_response(
            StatusCode::BAD_REQUEST,
            json!({
                "error": {
                    "message": message,
                    "type": "guardrail_violation",
                    "code": "guardrail_violation",
                    "rules": report.matched_rules,
                }
            }),
            &headers,
        ));
    }
    Ok(report)
}

enum RequestAuth {
    Admitted {
        client: String,
        virtual_key: Option<VirtualKeyPolicy>,
    },
    Absent,
    Refused,
}

fn authenticate_request(state: &GatewayState, headers: &HeaderMap) -> RequestAuth {
    if !state.is_locked() {
        return RequestAuth::Admitted {
            client: "anonymous".to_string(),
            virtual_key: None,
        };
    }

    let mut saw_any_credential = false;
    if let Some(vk_store) = &state.virtual_keys {
        match vk_store.verify_headers(headers) {
            VirtualKeyAuthVerdict::Admitted(policy) => {
                return RequestAuth::Admitted {
                    client: policy.id.clone(),
                    virtual_key: Some(policy),
                };
            }
            VirtualKeyAuthVerdict::Refused => saw_any_credential = true,
            VirtualKeyAuthVerdict::Absent => {}
        }
    }

    if state.auth.is_locked() {
        match state.auth.check_headers(headers) {
            AuthVerdict::Admitted(client) => {
                return RequestAuth::Admitted {
                    client,
                    virtual_key: None,
                };
            }
            AuthVerdict::Refused => saw_any_credential = true,
            AuthVerdict::Absent => {}
        }
    }

    if saw_any_credential {
        RequestAuth::Refused
    } else {
        RequestAuth::Absent
    }
}

fn check_browser_guard(
    state: &GatewayState,
    headers: &HeaderMap,
    method: &Method,
    path: &str,
) -> Option<Response> {
    if state.is_locked() {
        return None;
    }
    let host = headers
        .get(http::header::HOST)
        .and_then(|v| v.to_str().ok());
    let has_origin = headers.contains_key(http::header::ORIGIN);
    let content_type = headers
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok());
    let is_v1_post = *method == Method::POST && path.starts_with("/v1/");
    request_from_browser(host, has_origin, content_type, is_v1_post)
        .map(|reason| json_error(StatusCode::FORBIDDEN, reason, "invalid_request_error"))
}

async fn handle_healthz(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    if let Some(resp) = check_browser_guard(&state, &headers, &Method::GET, "/healthz") {
        return resp;
    }
    json_response(
        StatusCode::OK,
        json!({ "ok": true, "version": VERSION }),
        &[],
    )
}

async fn handle_metrics(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    if let Some(resp) = check_browser_guard(&state, &headers, &Method::GET, "/metrics") {
        return resp;
    }

    if let Some(expected_token) = &state.metrics_token {
        let presented = headers
            .get(http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.trim().strip_prefix("Bearer "))
            .map(str::trim);
        let ok = presented.is_some_and(|tok| {
            tok.len() == expected_token.len()
                && bool::from(tok.as_bytes().ct_eq(expected_token.as_bytes()))
        });
        if !ok {
            return json_error(
                StatusCode::UNAUTHORIZED,
                "missing or unknown metrics bearer token",
                "authentication_error",
            );
        }
    } else if state.is_locked()
        && !matches!(
            authenticate_request(&state, &headers),
            RequestAuth::Admitted { .. }
        )
    {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "missing or unknown bearer key",
            "authentication_error",
        );
    }

    let body = state.telemetry.render_prometheus();
    Response::builder()
        .status(StatusCode::OK)
        .header(http::header::CONTENT_TYPE, PROMETHEUS_CONTENT_TYPE)
        .header(http::header::CACHE_CONTROL, "no-store")
        .body(Body::from(body))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

async fn handle_status(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    uri: Uri,
) -> Response {
    if let Some(resp) = check_browser_guard(&state, &headers, &Method::GET, uri.path()) {
        return resp;
    }
    if state.is_locked() {
        match authenticate_request(&state, &headers) {
            RequestAuth::Refused => {
                return json_error(
                    StatusCode::UNAUTHORIZED,
                    "missing or unknown bearer key",
                    "authentication_error",
                );
            }
            RequestAuth::Absent => {
                return json_response(
                    StatusCode::OK,
                    json!({ "ok": true, "version": VERSION }),
                    &[],
                );
            }
            RequestAuth::Admitted { .. } => {}
        }
    }

    let ledger_status = state.ledger.status();
    match &state.engine {
        GatewayEngine::AutoRoute {
            store,
            fallback_config,
            force_shadow,
            conv_store,
            ..
        } => {
            let (cfg, policy_digest, decision_id, org_id, policy_mode, rejected) =
                match active_auto_route(store.as_deref(), fallback_config.as_deref(), *force_shadow) {
                    Ok(v) => v,
                    Err(e) => {
                        return json_error(StatusCode::INTERNAL_SERVER_ERROR, e, "internal");
                    }
                };
            let mode = if *force_shadow {
                "shadow".to_string()
            } else {
                cfg.mode.clone()
            };
            json_response(
                StatusCode::OK,
                json!({
                    "ok": true,
                    "version": VERSION,
                    "engine": "vitna-runtime-rs",
                    "mode": mode,
                    "config": cfg.digest,
                    "policy": policy_digest,
                    "decision": decision_id,
                    "org": org_id,
                    "policyMode": policy_mode,
                    "rejectedReloads": rejected,
                    "allowProviders": state.allow_providers,
                    "conversations": conv_store.len(),
                    "ledger": ledger_status,
                }),
                &[],
            )
        }
        GatewayEngine::Lane { store, .. } => {
            let policy = store.policy();
            let (digest, org, generated, lanes) = match policy {
                Some(VerifiedPolicy::Lane(lp)) => (
                    Some(lp.digest),
                    Some(lp.org_id),
                    Some(lp.generated_at),
                    lp.lanes.len(),
                ),
                _ => (None, None, None, 0),
            };
            json_response(
                StatusCode::OK,
                json!({
                    "ok": true,
                    "version": VERSION,
                    "engine": "vitna-runtime-rs",
                    "mode": "policy",
                    "policy": digest,
                    "org": org,
                    "generated": generated,
                    "lanes": lanes,
                    "rejectedReloads": store.rejected_reloads(),
                    "allowProviders": state.allow_providers,
                    "ledger": ledger_status,
                }),
                &[],
            )
        }
    }
}

async fn handle_models(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
) -> Response {
    if let Some(resp) = check_browser_guard(&state, &headers, &Method::GET, "/v1/models") {
        return resp;
    }
    if state.is_locked()
        && !matches!(authenticate_request(&state, &headers), RequestAuth::Admitted { .. })
    {
        return json_error(
            StatusCode::UNAUTHORIZED,
            "missing or unknown bearer key",
            "authentication_error",
        );
    }

    match &state.engine {
        GatewayEngine::AutoRoute {
            store,
            fallback_config,
            force_shadow,
            ..
        } => {
            let Ok((cfg, ..)) =
                active_auto_route(store.as_deref(), fallback_config.as_deref(), *force_shadow)
            else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "no route policy loaded",
                    "service_unavailable",
                );
            };
            let mut data = vec![
                json!({ "id": "auto", "object": "model", "owned_by": "vitna-route" }),
                json!({ "id": "vitna/auto", "object": "model", "owned_by": "vitna-route" }),
            ];
            let mut model_ids: Vec<&String> = cfg.models.keys().collect();
            model_ids.sort();
            for id in model_ids {
                if provider_allowed(&cfg, id, state.allow_providers.as_deref()) {
                    let vendor = &cfg.models[id].vendor;
                    data.push(json!({ "id": id, "object": "model", "owned_by": vendor }));
                }
            }
            json_response(StatusCode::OK, json!({ "object": "list", "data": data }), &[])
        }
        GatewayEngine::Lane { store, .. } => {
            let Some(VerifiedPolicy::Lane(lp)) = store.policy() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "no lane policy loaded",
                    "service_unavailable",
                );
            };
            let data: Vec<Value> = lp
                .lanes
                .iter()
                .map(|l| {
                    json!({
                        "id": format!("vitna/{}", l.alias),
                        "object": "model",
                        "owned_by": l.provider,
                    })
                })
                .collect();
            json_response(StatusCode::OK, json!({ "object": "list", "data": data }), &[])
        }
    }
}

async fn handle_not_found(
    State(state): State<Arc<GatewayState>>,
    method: Method,
    uri: Uri,
    headers: HeaderMap,
) -> Response {
    if let Some(resp) = check_browser_guard(&state, &headers, &method, uri.path()) {
        return resp;
    }
    json_error(
        StatusCode::NOT_FOUND,
        format!("no route for {} {}", method, uri.path()),
        "not_found",
    )
}

#[allow(clippy::type_complexity)]
fn active_auto_route(
    store: Option<&PolicyStore>,
    fallback: Option<&RouteConfig>,
    force_shadow: bool,
) -> Result<
    (
        RouteConfig,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        u64,
    ),
    String,
> {
    if let Some(st) = store {
        match st.policy() {
            Some(VerifiedPolicy::AutoRoute(ap)) => {
                let mut cfg = ap.config.clone();
                if force_shadow {
                    cfg.mode = "shadow".to_string();
                }
                Ok((
                    cfg,
                    Some(ap.digest.clone()),
                    Some(ap.decision_id.clone()),
                    Some(ap.org_id.clone()),
                    Some(ap.mode.clone()),
                    st.rejected_reloads(),
                ))
            }
            _ => Err("policy store holds no verified auto-route policy".to_string()),
        }
    } else if let Some(fb) = fallback {
        let mut cfg = fb.clone();
        if force_shadow {
            cfg.mode = "shadow".to_string();
        }
        Ok((cfg, None, None, None, Some(fb.mode.clone()), 0))
    } else {
        Err("no route configuration available".to_string())
    }
}

async fn read_body_limited(body: Body, limit: usize) -> Result<Bytes, Response> {
    axum::body::to_bytes(body, limit).await.map_err(|_| {
        json_error(
            StatusCode::PAYLOAD_TOO_LARGE,
            format!("request body over {limit} bytes"),
            "invalid_request_error",
        )
    })
}

fn new_request_id() -> String {
    format!("req_{}", &Uuid::new_v4().simple().to_string()[..12])
}

async fn handle_explain(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if let Some(resp) = check_browser_guard(&state, &headers, &Method::POST, "/v1/route/explain") {
        return resp;
    }
    let client_name = match authenticate_request(&state, &headers) {
        RequestAuth::Admitted { client, .. } => client,
        _ => {
            return json_error(
                StatusCode::UNAUTHORIZED,
                "missing or unknown bearer key",
                "authentication_error",
            );
        }
    };
    if let Err(reason) = caller_ids_from(&headers) {
        return json_error(StatusCode::BAD_REQUEST, reason, "invalid_request_error");
    }
    let raw = match read_body_limited(body, state.max_body_bytes).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let parsed: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "body is not valid JSON",
                "invalid_request_error",
            );
        }
    };
    if !parsed.is_object()
        || !parsed
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|m| !m.is_empty())
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            "`messages` must be a non-empty array",
            "invalid_request_error",
        );
    }

    match &state.engine {
        GatewayEngine::AutoRoute {
            store,
            fallback_config,
            force_shadow,
            conv_store,
            hash_key,
        } => {
            let Ok((cfg, policy_digest, policy_decision, ..)) =
                active_auto_route(store.as_deref(), fallback_config.as_deref(), *force_shadow)
            else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "no policy loaded",
                    "service_unavailable",
                );
            };
            let constraints = match parse_constraints(parsed.get("router"), &cfg) {
                Ok(c) => c,
                Err(e) => return json_error(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
            };
            let now_ms = Utc::now().timestamp_millis();
            let features = extract_features(&parsed);
            let messages = parsed["messages"].as_array().expect("checked");
            let seed = chain_seed(&client_name, &parsed);
            let hashes = chain_hashes(messages, &seed, hash_key);
            let conv_key = conversation_key(messages, &hashes);
            let found = conv_store.lookup(&hashes, now_ms);
            let effective_mode = if *force_shadow {
                "shadow"
            } else {
                cfg.mode.as_str()
            };
            let prev = found.as_ref().and_then(|f| {
                let track = if effective_mode == "route" {
                    Some(&f.state.served)
                } else {
                    f.state.decided.as_ref()
                }?;
                Some(PrevTurn {
                    model: track.model.clone(),
                    effort: track.effort.clone(),
                    task_class: track.task_class.clone(),
                    difficulty: track.difficulty,
                    served_at_ms: f.state.served_at_ms,
                    prompt_tokens: f.state.prompt_tokens,
                })
            });
            let decision = decide(
                &features,
                &cfg,
                &constraints,
                prev.as_ref(),
                now_ms,
                state.allow_providers.as_deref(),
            );
            let attempts = match &decision.final_pick {
                Some(fp) => attempts_for(
                    &cfg,
                    &AttemptPlan {
                        model: fp.model.clone(),
                        effort: fp.effort.clone(),
                    },
                    &features,
                    &decision.needs,
                    &constraints,
                    state.allow_providers.as_deref(),
                ),
                None => Vec::new(),
            };
            let requested = parsed
                .get("model")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("auto");
            json_response(
                StatusCode::OK,
                json!({
                    "object": "vitna.route.decision",
                    "mode": effective_mode,
                    "policy": policy_digest,
                    "policyDecision": policy_decision,
                    "requested": requested,
                    "decision": if decision.ok {
                        let fp = decision.final_pick.as_ref().unwrap();
                        json!({
                            "tier": fp.tier,
                            "model": fp.model,
                            "effort": fp.effort,
                            "stickiness": decision.stickiness,
                            "fresh": decision.fresh,
                            "estimate": decision.estimate,
                            "reasons": decision.reasons,
                        })
                    } else {
                        json!({ "error": decision.error, "reasons": decision.reasons })
                    },
                    "attempts": attempts,
                    "scores": {
                        "taskClass": decision.scores.task_class,
                        "difficulty": decision.scores.difficulty,
                        "adjusted": decision.difficulty,
                        "precision": decision.scores.precision,
                        "basis": decision.scores.basis,
                        "reasons": decision.scores.reasons,
                        "precisionReasons": decision.scores.precision_reasons,
                    },
                    "conversation": {
                        "key": conv_key,
                        "depth": found.as_ref().map_or(0, |f| f.depth),
                        "turn": found.as_ref().map_or(1, |f| f.state.turn + 1),
                        "elapsedMs": found.as_ref().map(|f| now_ms - f.state.served_at_ms),
                        "prev": prev.as_ref().map(|p| json!({ "model": p.model, "effort": p.effort })),
                    },
                    "features": features,
                    "versions": {
                        "features": FEATURES_VERSION,
                        "scorer": SCORER_VERSION,
                        "config": cfg.digest,
                    },
                }),
                &[],
            )
        }
        GatewayEngine::Lane { store, lane_cfg } => {
            let Some(VerifiedPolicy::Lane(lp)) = store.policy() else {
                return json_error(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "no lane policy loaded",
                    "service_unavailable",
                );
            };
            let model_str = parsed.get("model").and_then(Value::as_str);
            let cohort_hdr = headers.get("x-vitna-cohort").and_then(|v| v.to_str().ok());
            let attrs = request_attributes(&parsed, cohort_hdr);
            match read_model_field(model_str) {
                ModelField::Refusal(r) => {
                    json_error(StatusCode::BAD_REQUEST, r, "invalid_request_error")
                }
                ModelField::Passthrough(m) => {
                    let route = passthrough_route(lane_cfg);
                    json_response(
                        StatusCode::OK,
                        json!({
                            "object": "vitna.lane.decision",
                            "policy": lp.digest,
                            "org": lp.org_id,
                            "kind": "passthrough",
                            "model": m,
                            "route": route.ok().map(|(via, prov)| json!({ "via": via, "provider": prov })),
                            "attributes": attrs,
                        }),
                        &[],
                    )
                }
                ModelField::Lane(alias) => match resolve_lane(&lp, &alias, lane_cfg, Some(&attrs)) {
                    Ok(res) => json_response(
                        StatusCode::OK,
                        json!({
                            "object": "vitna.lane.decision",
                            "policy": lp.digest,
                            "org": lp.org_id,
                            "kind": "lane",
                            "lane": alias,
                            "attempts": res.attempts,
                            "unreachable": res.unreachable,
                            "shadow": res.shadow,
                            "attributes": attrs,
                        }),
                        &[],
                    ),
                    Err(e) => json_error(
                        StatusCode::from_u16(e.status).unwrap_or(StatusCode::UNPROCESSABLE_ENTITY),
                        e.reason,
                        "lane_resolution_error",
                    ),
                },
            }
        }
    }
}

async fn handle_chat_completions(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if let Some(resp) = check_browser_guard(
        &state,
        &headers,
        &Method::POST,
        "/v1/chat/completions",
    ) {
        return resp;
    }
    let (client_name, virtual_key) = match authenticate_request(&state, &headers) {
        RequestAuth::Admitted {
            client,
            virtual_key,
        } => (client, virtual_key),
        _ => {
            return json_error(
                StatusCode::UNAUTHORIZED,
                "missing or unknown bearer key",
                "authentication_error",
            );
        }
    };

    match &state.engine {
        GatewayEngine::AutoRoute { .. } => {
            handle_chat_auto_route(state, headers, body, client_name, virtual_key).await
        }
        GatewayEngine::Lane { .. } => {
            handle_chat_lane_policy(state, headers, body, client_name, virtual_key).await
        }
    }
}

async fn handle_chat_auto_route(
    state: Arc<GatewayState>,
    headers: HeaderMap,
    body: Body,
    client_name: String,
    virtual_key: Option<VirtualKeyPolicy>,
) -> Response {
    let t0 = Instant::now();
    let started_ms = Utc::now().timestamp_millis();
    let started_iso = Utc::now().to_rfc3339();
    let req_id = new_request_id();

    let GatewayEngine::AutoRoute {
        store,
        fallback_config,
        force_shadow,
        conv_store,
        hash_key,
    } = &state.engine
    else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "invalid engine state", "internal");
    };

    let (cfg, policy_digest, policy_decision, _policy_org, _policy_mode, _rejected) =
        match active_auto_route(store.as_deref(), fallback_config.as_deref(), *force_shadow) {
            Ok(v) => v,
            Err(e) => {
                return json_error(StatusCode::SERVICE_UNAVAILABLE, e, "service_unavailable");
            }
        };
    let policy_age = store.as_ref().and_then(|st| {
        st.policy()
            .and_then(|p| policy_age_seconds(p.generated_at(), started_ms))
    });
    let effective_mode = if *force_shadow {
        "shadow"
    } else {
        cfg.mode.as_str()
    };

    let mut resp_headers: Vec<(&str, String)> = vec![
        ("x-vitna-request-id", req_id.clone()),
        ("x-vitna-route-mode", effective_mode.to_string()),
    ];
    if let Some(pd) = &policy_digest {
        resp_headers.push(("x-vitna-policy", pd.clone()));
    }
    if let Some(dec) = &policy_decision {
        resp_headers.push(("x-vitna-decision", dec.clone()));
    }

    let caller_ids = match caller_ids_from(&headers) {
        Ok(ids) => ids,
        Err(reason) => {
            return json_error(StatusCode::BAD_REQUEST, reason, "invalid_request_error");
        }
    };

    let raw = match read_body_limited(body, state.max_body_bytes).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let mut parsed: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "body is not valid JSON",
                "invalid_request_error",
            );
        }
    };
    if !parsed.is_object()
        || !parsed
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|m| !m.is_empty())
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            "`messages` must be a non-empty array",
            "invalid_request_error",
        );
    }

    let guardrail_report = match apply_guardrails(&state, &mut parsed) {
        Ok(report) => report,
        Err(resp) => return resp,
    };
    if let Some(hdr) = guardrail_report.header_value() {
        resp_headers.push(("x-vitna-guardrail", hdr));
    }

    let requested = parsed
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .unwrap_or("auto")
        .to_string();
    let is_auto = is_auto_model(&requested);
    let is_stream = parsed.get("stream").and_then(Value::as_bool) == Some(true);

    let constraints = match parse_constraints(parsed.get("router"), &cfg) {
        Ok(c) => c,
        Err(e) => return json_error(StatusCode::BAD_REQUEST, e, "invalid_request_error"),
    };

    let features = extract_features(&parsed);
    let messages_slice = parsed["messages"].as_array().expect("checked");
    let seed = chain_seed(&client_name, &parsed);
    let hashes = chain_hashes(messages_slice, &seed, hash_key);
    let conv_key = conversation_key(messages_slice, &hashes);
    let head_hash = hashes.last().cloned();
    let found = conv_store.lookup(&hashes, started_ms);
    let prev = found.as_ref().and_then(|f| {
        let track = if effective_mode == "route" {
            Some(&f.state.served)
        } else {
            f.state.decided.as_ref()
        }?;
        Some(PrevTurn {
            model: track.model.clone(),
            effort: track.effort.clone(),
            task_class: track.task_class.clone(),
            difficulty: track.difficulty,
            served_at_ms: f.state.served_at_ms,
            prompt_tokens: f.state.prompt_tokens,
        })
    });

    let decision = decide(
        &features,
        &cfg,
        &constraints,
        prev.as_ref(),
        started_ms,
        state.allow_providers.as_deref(),
    );

    if let Some(fp) = &decision.final_pick {
        resp_headers.push((
            "x-vitna-route-decision",
            format!(
                "{};effort={};tier={}",
                fp.model,
                fp.effort.as_deref().unwrap_or("none"),
                fp.tier
            ),
        ));
    }
    if let Some(st) = &decision.stickiness {
        resp_headers.push(("x-vitna-route-stickiness", st.clone()));
    }

    // Build serve plan.
    let (attempts, apply_effort): (Vec<AttemptPlan>, bool) = if is_auto && effective_mode == "route"
    {
        if !decision.ok {
            let err_msg = decision
                .error
                .clone()
                .unwrap_or_else(|| "no eligible model".to_string());
            let status = if state.allow_providers.is_some() && err_msg.contains("allowlist") {
                StatusCode::UNPROCESSABLE_ENTITY
            } else {
                StatusCode::BAD_REQUEST
            };
            let row = build_auto_ledger_row(AutoLedgerInput {
                at: started_iso,
                model: requested,
                is_auto,
                mode: effective_mode.to_string(),
                client: client_name,
                policy: policy_digest,
                decision_id: policy_decision,
                policy_age,
                serve: "primary".to_string(),
                outcome: "refused".to_string(),
                status: Some(status.as_u16()),
                latency_ms: t0.elapsed().as_millis() as u64,
                usage: None,
                caller_ids: &caller_ids,
                error: Some("no_eligible_model".to_string()),
                decision: &decision,
                features: &features,
                provider: None,
                via: None,
            });
            state.ledger.write(&row);
            return json_response(
                status,
                json!({ "error": { "message": err_msg, "type": "no_eligible_model", "code": null } }),
                &resp_headers,
            );
        }
        let fp = decision.final_pick.as_ref().unwrap();
        (
            attempts_for(
                &cfg,
                &AttemptPlan {
                    model: fp.model.clone(),
                    effort: fp.effort.clone(),
                },
                &features,
                &decision.needs,
                &constraints,
                state.allow_providers.as_deref(),
            ),
            true,
        )
    } else if is_auto {
        // Shadow mode: serve configured shadow incumbent while recording auto decision.
        let inc = &cfg.shadow.serve;
        if !provider_allowed(&cfg, &inc.model, state.allow_providers.as_deref()) {
            let msg = format!(
                "shadow model {} is outside VITNA_ALLOW_PROVIDERS ({})",
                inc.model,
                state.allow_providers.as_deref().unwrap_or(&[]).join(", ")
            );
            return json_response(
                StatusCode::UNPROCESSABLE_ENTITY,
                json!({ "error": { "message": msg, "type": "provider_not_allowed", "code": null } }),
                &resp_headers,
            );
        }
        let inc_cfg = &cfg.models[&inc.model];
        let miss = missing_for(inc_cfg, &decision.needs);
        if !miss.is_empty() {
            let msg = format!(
                "the shadow model {} cannot serve this request (lacks {})",
                inc.model,
                miss.join(", ")
            );
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({ "error": { "message": msg, "type": "no_eligible_model", "code": null } }),
                &resp_headers,
            );
        }
        let eff = clamp_effort(inc_cfg, inc.effort.as_deref(), &features);
        let atts = attempts_for(
            &cfg,
            &AttemptPlan {
                model: inc.model.clone(),
                effort: eff,
            },
            &features,
            &decision.needs,
            &RouteConstraints::default(),
            state.allow_providers.as_deref(),
        );
        (atts, true)
    } else {
        // Named-model passthrough.
        let up_name = upstream_for(&cfg, &requested);
        let up_cfg = cfg.upstreams.get(&up_name);
        if up_cfg.is_some_and(|u| u.dialect == "anthropic") {
            return json_response(
                StatusCode::BAD_REQUEST,
                json!({ "error": { "message": format!("{requested} is served in Anthropic's own format, at /v1/messages"), "type": "invalid_request_error", "code": null } }),
                &resp_headers,
            );
        }
        if let Some(allow) = &state.allow_providers {
            if cfg.models.contains_key(&requested) {
                if !provider_allowed(&cfg, &requested, Some(allow)) {
                    let msg = format!(
                        "VITNA_ALLOW_PROVIDERS ({}) excludes {requested}",
                        allow.join(", ")
                    );
                    return json_response(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        json!({ "error": { "message": msg, "type": "provider_not_allowed", "code": null } }),
                        &resp_headers,
                    );
                }
            } else {
                let route_prov = up_cfg
                    .map(|u| {
                        if u.dialect == "openrouter" {
                            "openrouter"
                        } else {
                            up_name.as_str()
                        }
                    })
                    .unwrap_or(up_name.as_str())
                    .to_ascii_lowercase();
                if !allow.iter().any(|a| a == &route_prov) {
                    let msg = format!(
                        "VITNA_ALLOW_PROVIDERS ({}) excludes route {route_prov}",
                        allow.join(", ")
                    );
                    return json_response(
                        StatusCode::UNPROCESSABLE_ENTITY,
                        json!({ "error": { "message": msg, "type": "provider_not_allowed", "code": null } }),
                        &resp_headers,
                    );
                }
            }
        }
        (
            vec![AttemptPlan {
                model: requested.clone(),
                effort: None,
            }],
            false,
        )
    };

    if let (Some(vk_store), Some(vk)) = (&state.virtual_keys, &virtual_key) {
        let lane_hint = if is_auto { Some("auto") } else { None };
        let model_hint = attempts.first().map(|a| a.model.as_str());
        let policy_priced = model_hint.is_some_and(|m| cfg.models.contains_key(m));
        if let Err(refusal) =
            vk_store.check_admission(vk, lane_hint, model_hint, policy_priced, started_ms)
        {
            return vk_refusal_response(&state, refusal);
        }
        resp_headers.push(("x-vitna-virtual-key", vk.id.clone()));
    }

    // Preserve original caller reasoning fields only if there are fallback attempts.
    let multi_attempt = attempts.len() > 1;
    let backup_body = if multi_attempt {
        Some(parsed.clone())
    } else {
        None
    };

    let caller_effort = parsed
        .get("reasoning")
        .and_then(|r| r.get("effort"))
        .and_then(Value::as_str)
        .or_else(|| parsed.get("reasoning_effort").and_then(Value::as_str))
        .map(str::to_string);

    for (idx, att) in attempts.iter().enumerate() {
        let model_cfg = cfg.models.get(&att.model);
        let upstream_name = upstream_for(&cfg, &att.model);
        let Some(upstream_cfg) = cfg.upstreams.get(&upstream_name) else {
            continue;
        };
        let next = attempts.get(idx + 1);
        let next_same_upstream = next.is_some_and(|n| upstream_for(&cfg, &n.model) == upstream_name);

        let key = state.env.get(&upstream_cfg.key_env).cloned().unwrap_or_default();
        if key.is_empty() {
            if next.is_some() && !next_same_upstream {
                continue;
            }
            break;
        }

        let mut payload_val = if idx == 0 {
            std::mem::replace(&mut parsed, Value::Null)
        } else {
            backup_body.clone().unwrap_or(Value::Null)
        };
        let injected_usage = shape_route_request_in_place(
            &mut payload_val,
            model_cfg,
            &att.model,
            &upstream_cfg.dialect,
            att.effort.as_deref(),
            apply_effort,
            conv_key.as_deref(),
        );
        let payload_bytes = match serde_json::to_vec(&payload_val) {
            Ok(b) => b,
            Err(e) => {
                return json_error(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to serialize upstream payload: {e}"),
                    "internal",
                );
            }
        };

        let url = format!(
            "{}/chat/completions",
            upstream_cfg.base_url.trim_end_matches('/')
        );
        let mut req_builder = state
            .client
            .post(&url)
            .header(http::header::CONTENT_TYPE, "application/json")
            .header(http::header::AUTHORIZATION, format!("Bearer {key}"))
            .timeout(if is_stream {
                STREAM_HEADERS_TIMEOUT
            } else {
                TOTAL_TIMEOUT
            })
            .body(payload_bytes);
        if upstream_cfg.dialect == "openrouter" {
            req_builder = req_builder.header("x-title", "vitna-runtime-rs");
        }

        let upstream_res = match req_builder.send().await {
            Ok(r) => r,
            Err(_) => {
                if next.is_some() && may_fall_through(0, next_same_upstream) {
                    continue;
                }
                break;
            }
        };

        let status_code = upstream_res.status();
        if !status_code.is_success() {
            let ct = upstream_res
                .headers()
                .get(http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            let err_text = upstream_res.text().await.unwrap_or_default();
            let err_lbl = error_label(status_code.as_u16(), &err_text);
            if next.is_some() && may_fall_through(status_code.as_u16(), next_same_upstream) {
                continue;
            }
            let row = build_auto_ledger_row(AutoLedgerInput {
                at: started_iso,
                model: att.model.clone(),
                is_auto,
                mode: effective_mode.to_string(),
                client: client_name,
                policy: policy_digest,
                decision_id: policy_decision,
                policy_age,
                serve: if idx == 0 {
                    "primary".to_string()
                } else {
                    format!("fallback:{idx}")
                },
                outcome: if status_code.as_u16() < 500 {
                    "refused".to_string()
                } else {
                    "failed".to_string()
                },
                status: Some(status_code.as_u16()),
                latency_ms: t0.elapsed().as_millis() as u64,
                usage: None,
                caller_ids: &caller_ids,
                error: Some(err_lbl),
                decision: &decision,
                features: &features,
                provider: model_cfg.map(|m| m.vendor.clone()),
                via: Some(upstream_cfg.dialect.clone()),
            });
            state.ledger.write(&row);
            let mut b = Response::builder()
                .status(status_code)
                .header(http::header::CONTENT_TYPE, ct);
            for (k, v) in &resp_headers {
                if let (Ok(hn), Ok(hv)) = (
                    HeaderName::from_bytes(k.as_bytes()),
                    HeaderValue::from_str(v),
                ) {
                    b = b.header(hn, hv);
                }
            }
            return b
                .body(Body::from(err_text))
                .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
        }

        let served_effort = if apply_effort {
            att.effort.clone()
        } else {
            caller_effort.clone()
        };
        let mut served_headers = resp_headers.clone();
        served_headers.push(("x-vitna-served-model", att.model.clone()));
        served_headers.push((
            "x-vitna-served-effort",
            served_effort.clone().unwrap_or_else(|| "none".to_string()),
        ));

        let upstream_ct = upstream_res
            .headers()
            .get(http::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("application/json")
            .to_string();
        let is_sse = upstream_ct.contains("text/event-stream");
        let serve_label = if idx == 0 {
            "primary".to_string()
        } else {
            format!("fallback:{idx}")
        };
        let prev_turn_num = found.as_ref().map_or(0, |f| f.state.turn);
        let prev_decided = found.as_ref().and_then(|f| f.state.decided.clone());

        if is_stream && is_sse {
            let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
            let ledger = Arc::clone(&state.ledger);
            let conv_store = Arc::clone(conv_store);
            let model_name = att.model.clone();
            let model_cfg_owned = model_cfg.cloned();
            let vendor_owned = model_cfg.map(|m| m.vendor.clone());
            let via_owned = Some(upstream_cfg.dialect.clone());
            let effective_mode_owned = effective_mode.to_string();
            let decision_owned = decision.clone();
            let features_owned = features.clone();
            let caller_ids_owned = caller_ids.clone();
            let head_hash_owned = head_hash.clone();

            tokio::spawn(async move {
                let mut stream = upstream_res.bytes_stream();
                let mut splitter = SseSplitter::default();
                let mut usage_val: Option<Value> = None;
                let mut stream_err: Option<String> = None;

                while let Some(chunk_res) = stream.next().await {
                    match chunk_res {
                        Ok(chunk) => {
                            let text = String::from_utf8_lossy(&chunk);
                            for ev in splitter.push(&text) {
                                let info = inspect_openai_event(&ev, injected_usage);
                                if let Some(u) = info.usage {
                                    usage_val = Some(u);
                                }
                                if let Some(e) = info.error {
                                    stream_err = Some(e);
                                }
                                if info.forward {
                                    let frame = format!("{ev}\n\n");
                                    if tx.send(Ok(Bytes::from(frame))).await.is_err() {
                                        // Client disconnected.
                                        return;
                                    }
                                }
                            }
                        }
                        Err(_) => {
                            stream_err = Some("stream_interrupted".to_string());
                            break;
                        }
                    }
                }
                for ev in splitter.flush() {
                    let info = inspect_openai_event(&ev, injected_usage);
                    if let Some(u) = info.usage {
                        usage_val = Some(u);
                    }
                    if let Some(e) = info.error {
                        stream_err = Some(e);
                    }
                    if info.forward {
                        let _ = tx.send(Ok(Bytes::from(format!("{ev}\n\n")))).await;
                    }
                }
                drop(tx);

                let norm_usage = normalise_openai_usage(usage_val.as_ref())
                    .map(|u| attach_served_cost(model_cfg_owned.as_ref(), u));
                let ok_status = stream_err.is_none();

                if ok_status {
                    if let Some(hh) = head_hash_owned {
                        let decided_track = decision_owned.final_pick.as_ref().map(|fp| {
                            TrackedModel {
                                model: fp.model.clone(),
                                effort: fp.effort.clone(),
                                task_class: decision_owned.scores.task_class.clone(),
                                difficulty: decision_owned.scores.difficulty,
                            }
                        });
                        conv_store.set(
                            hh,
                            ConversationState {
                                served_at_ms: started_ms,
                                prompt_tokens: features_owned.prompt_tokens,
                                turn: prev_turn_num + 1,
                                decided: decided_track.or(prev_decided),
                                served: TrackedModel {
                                    model: model_name.clone(),
                                    effort: served_effort.clone(),
                                    task_class: decision_owned.scores.task_class.clone(),
                                    difficulty: decision_owned.scores.difficulty,
                                },
                            },
                        );
                    }
                }

                let row = build_auto_ledger_row(AutoLedgerInput {
                    at: started_iso,
                    model: model_name,
                    is_auto,
                    mode: effective_mode_owned,
                    client: client_name,
                    policy: policy_digest,
                    decision_id: policy_decision,
                    policy_age,
                    serve: serve_label,
                    outcome: if ok_status {
                        "served".to_string()
                    } else {
                        "failed".to_string()
                    },
                    status: Some(200),
                    latency_ms: t0.elapsed().as_millis() as u64,
                    usage: norm_usage,
                    caller_ids: &caller_ids_owned,
                    error: stream_err.map(|e| format!("mid_stream:{e}")),
                    decision: &decision_owned,
                    features: &features_owned,
                    provider: vendor_owned,
                    via: via_owned,
                });
                ledger.write(&row);
            });

            let stream = futures::stream::unfold(rx, |mut rx| async move {
                rx.recv().await.map(|item| (item, rx))
            });
            let mut b = Response::builder()
                .status(StatusCode::OK)
                .header(http::header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                .header(http::header::CACHE_CONTROL, "no-cache")
                .header("x-accel-buffering", "no");
            for (k, v) in &served_headers {
                if let (Ok(hn), Ok(hv)) = (
                    HeaderName::from_bytes(k.as_bytes()),
                    HeaderValue::from_str(v),
                ) {
                    b = b.header(hn, hv);
                }
            }
            return b
                .body(Body::from_stream(stream))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        } else {
            let body_bytes = match upstream_res.bytes().await {
                Ok(b) => b,
                Err(_) => {
                    if next.is_some() && may_fall_through(0, next_same_upstream) {
                        continue;
                    }
                    break;
                }
            };
            let usage_val = serde_json::from_slice::<Value>(&body_bytes)
                .ok()
                .and_then(|v| v.get("usage").cloned());
            let norm_usage =
                normalise_openai_usage(usage_val.as_ref()).map(|u| attach_served_cost(model_cfg, u));

            if let Some(hh) = head_hash {
                let decided_track = decision.final_pick.as_ref().map(|fp| TrackedModel {
                    model: fp.model.clone(),
                    effort: fp.effort.clone(),
                    task_class: decision.scores.task_class.clone(),
                    difficulty: decision.scores.difficulty,
                });
                conv_store.set(
                    hh,
                    ConversationState {
                        served_at_ms: started_ms,
                        prompt_tokens: features.prompt_tokens,
                        turn: prev_turn_num + 1,
                        decided: decided_track.or(prev_decided),
                        served: TrackedModel {
                            model: att.model.clone(),
                            effort: served_effort.clone(),
                            task_class: decision.scores.task_class.clone(),
                            difficulty: decision.scores.difficulty,
                        },
                    },
                );
            }

            let row = build_auto_ledger_row(AutoLedgerInput {
                at: started_iso,
                model: att.model.clone(),
                is_auto,
                mode: effective_mode.to_string(),
                client: client_name,
                policy: policy_digest,
                decision_id: policy_decision,
                policy_age,
                serve: serve_label,
                outcome: "served".to_string(),
                status: Some(200),
                latency_ms: t0.elapsed().as_millis() as u64,
                usage: norm_usage,
                caller_ids: &caller_ids,
                error: None,
                decision: &decision,
                features: &features,
                provider: model_cfg.map(|m| m.vendor.clone()),
                via: Some(upstream_cfg.dialect.clone()),
            });
            state.ledger.write(&row);

            let mut b = Response::builder()
                .status(StatusCode::OK)
                .header(http::header::CONTENT_TYPE, upstream_ct);
            for (k, v) in &served_headers {
                if let (Ok(hn), Ok(hv)) = (
                    HeaderName::from_bytes(k.as_bytes()),
                    HeaderValue::from_str(v),
                ) {
                    b = b.header(hn, hv);
                }
            }
            return b
                .body(Body::from(body_bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
        }
    }

    let row = build_auto_ledger_row(AutoLedgerInput {
        at: started_iso,
        model: requested,
        is_auto,
        mode: effective_mode.to_string(),
        client: client_name,
        policy: policy_digest,
        decision_id: policy_decision,
        policy_age,
        serve: "primary".to_string(),
        outcome: "failed".to_string(),
        status: Some(502),
        latency_ms: t0.elapsed().as_millis() as u64,
        usage: None,
        caller_ids: &caller_ids,
        error: Some("upstream_unavailable".to_string()),
        decision: &decision,
        features: &features,
        provider: None,
        via: None,
    });
    state.ledger.write(&row);

    json_response(
        StatusCode::BAD_GATEWAY,
        json!({ "error": { "message": "every upstream attempt failed", "type": "upstream_unavailable", "code": null } }),
        &resp_headers,
    )
}

async fn handle_chat_lane_policy(
    state: Arc<GatewayState>,
    headers: HeaderMap,
    body: Body,
    client_name: String,
    virtual_key: Option<VirtualKeyPolicy>,
) -> Response {
    let t0 = Instant::now();
    let started_ms = Utc::now().timestamp_millis();
    let started_iso = Utc::now().to_rfc3339();
    let req_id = new_request_id();

    let GatewayEngine::Lane { store, lane_cfg } = &state.engine else {
        return json_error(StatusCode::INTERNAL_SERVER_ERROR, "invalid engine state", "internal");
    };
    let Some(VerifiedPolicy::Lane(lp)) = store.policy() else {
        return json_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "no lane policy loaded",
            "service_unavailable",
        );
    };
    let policy_age = policy_age_seconds(&lp.generated_at, started_ms);
    let caller_ids = match caller_ids_from(&headers) {
        Ok(ids) => ids,
        Err(reason) => return json_error(StatusCode::BAD_REQUEST, reason, "invalid_request_error"),
    };

    let mut raw = match read_body_limited(body, state.max_body_bytes).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let mut parsed: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "body is not valid JSON",
                "invalid_request_error",
            );
        }
    };
    if !parsed.is_object() {
        return json_error(
            StatusCode::BAD_REQUEST,
            "body must be a JSON object",
            "invalid_request_error",
        );
    }

    let guardrail_report = match apply_guardrails(&state, &mut parsed) {
        Ok(report) => report,
        Err(resp) => return resp,
    };
    if guardrail_report.redacted {
        raw = Bytes::from(serde_json::to_vec(&parsed).unwrap_or_else(|_| raw.to_vec()));
    }
    let guardrail_header = guardrail_report.header_value();

    let cohort_hdr = headers.get("x-vitna-cohort").and_then(|v| v.to_str().ok());
    let attrs = request_attributes(&parsed, cohort_hdr);
    let is_stream = parsed.get("stream").and_then(Value::as_bool) == Some(true);

    match read_model_field(parsed.get("model").and_then(Value::as_str)) {
        ModelField::Refusal(r) => json_error(StatusCode::BAD_REQUEST, r, "invalid_request_error"),
        ModelField::Passthrough(model_name) => {
            if let (Some(vk_store), Some(vk)) = (&state.virtual_keys, &virtual_key) {
                if let Err(refusal) =
                    vk_store.check_admission(vk, None, Some(&model_name), false, started_ms)
                {
                    return vk_refusal_response(&state, refusal);
                }
            }
            let (via, provider) = match passthrough_route(lane_cfg) {
                Ok(v) => v,
                Err(reason) => {
                    return json_error(StatusCode::UNPROCESSABLE_ENTITY, reason, "provider_not_allowed");
                }
            };
            let (url, api_key) = lane_endpoint(&state.env, via, provider);
            let mut req_b = state
                .client
                .post(&url)
                .header(http::header::CONTENT_TYPE, "application/json")
                .header(http::header::AUTHORIZATION, format!("Bearer {api_key}"))
                .body(raw);
            if via == "openrouter" {
                req_b = req_b
                    .header("http-referer", "https://vitna.ai")
                    .header("x-title", "Vitna Runtime");
            }
            let Ok(up_res) = req_b.send().await else {
                return json_error(StatusCode::BAD_GATEWAY, "upstream unavailable", "upstream_unavailable");
            };
            let status = up_res.status();
            let ct = up_res
                .headers()
                .get(http::header::CONTENT_TYPE)
                .and_then(|v| v.to_str().ok())
                .unwrap_or("application/json")
                .to_string();
            if is_stream && status.is_success() && ct.contains("text/event-stream") {
                let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
                let ledger = Arc::clone(&state.ledger);
                let model_owned = model_name.clone();
                let provider_owned = provider.to_string();
                let via_owned = via.to_string();
                let digest_owned = lp.digest.clone();
                let caller_ids_owned = caller_ids.clone();
                let client_owned = client_name.clone();

                tokio::spawn(async move {
                    let mut stream = up_res.bytes_stream();
                    let mut splitter = SseSplitter::default();
                    let mut usage_val: Option<Value> = None;
                    let mut stream_err: Option<String> = None;

                    while let Some(chunk_res) = stream.next().await {
                        match chunk_res {
                            Ok(chunk) => {
                                let text = String::from_utf8_lossy(&chunk);
                                for ev in splitter.push(&text) {
                                    let info = inspect_openai_event(&ev, false);
                                    if let Some(u) = info.usage {
                                        usage_val = Some(u);
                                    }
                                    if let Some(e) = info.error {
                                        stream_err = Some(e);
                                    }
                                    if info.forward
                                        && tx.send(Ok(Bytes::from(format!("{ev}\n\n")))).await.is_err()
                                    {
                                        return;
                                    }
                                }
                            }
                            Err(_) => {
                                stream_err = Some("stream_interrupted".to_string());
                                break;
                            }
                        }
                    }
                    for ev in splitter.flush() {
                        let info = inspect_openai_event(&ev, false);
                        if let Some(u) = info.usage {
                            usage_val = Some(u);
                        }
                        if let Some(e) = info.error {
                            stream_err = Some(e);
                        }
                        if info.forward {
                            let _ = tx.send(Ok(Bytes::from(format!("{ev}\n\n")))).await;
                        }
                    }
                    drop(tx);

                    let usage = normalise_openai_usage(usage_val.as_ref());
                    let ok_status = stream_err.is_none();
                    ledger.write(&LedgerRow {
                        at: started_iso,
                        model: model_owned,
                        units: u64::from(ok_status),
                        lane: None,
                        sku: None,
                        provider: Some(provider_owned),
                        via: Some(via_owned),
                        decision: None,
                        policy: Some(digest_owned),
                        policy_age_seconds: policy_age,
                        routed: false,
                        serve: "primary".to_string(),
                        shadow_rule: None,
                        shadow_sku: None,
                        sellers: None,
                        cohort: None,
                        outcome: if ok_status { "served" } else { "failed" }.to_string(),
                        status: Some(200),
                        latency_ms: t0.elapsed().as_millis() as u64,
                        input_tokens: usage.as_ref().map(|u| u.prompt_tokens),
                        output_tokens: usage.as_ref().map(|u| u.completion_tokens),
                        cache_read_tokens: usage.as_ref().map(|u| u.cached_tokens),
                        cache_write_tokens: usage.as_ref().map(|u| u.cache_write_tokens),
                        cache_write_5m_tokens: None,
                        cache_write_1h_tokens: None,
                        request_id: caller_ids_owned.request_id,
                        agent_id: caller_ids_owned.agent_id,
                        run_id: caller_ids_owned.run_id,
                        error: stream_err.map(|e| format!("mid_stream:{e}")),
                        mode: Some("policy".to_string()),
                        client: Some(client_owned),
                        task_class: None,
                        difficulty: None,
                        precision: None,
                        stickiness: None,
                        decision_reasons: None,
                        features: None,
                        cost_usd: None,
                    });
                });

                let stream = futures::stream::unfold(rx, |mut rx| async move {
                    rx.recv().await.map(|item| (item, rx))
                });
                return Response::builder()
                    .status(StatusCode::OK)
                    .header(http::header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                    .header(http::header::CACHE_CONTROL, "no-cache")
                    .header("x-accel-buffering", "no")
                    .header("x-vitna-policy", lp.digest)
                    .header("x-vitna-request-id", req_id)
                    .body(Body::from_stream(stream))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
            }
            let bytes = up_res.bytes().await.unwrap_or_default();
            let usage = serde_json::from_slice::<Value>(&bytes)
                .ok()
                .and_then(|v| normalise_openai_usage(v.get("usage")));
            state.ledger.write(&LedgerRow {
                at: started_iso,
                model: model_name,
                units: u64::from(status.is_success()),
                lane: None,
                sku: None,
                provider: Some(provider.to_string()),
                via: Some(via.to_string()),
                decision: None,
                policy: Some(lp.digest.clone()),
                policy_age_seconds: policy_age,
                routed: false,
                serve: "primary".to_string(),
                shadow_rule: None,
                shadow_sku: None,
                sellers: None,
                cohort: None,
                outcome: if status.is_success() { "served" } else { "failed" }.to_string(),
                status: Some(status.as_u16()),
                latency_ms: t0.elapsed().as_millis() as u64,
                input_tokens: usage.as_ref().map(|u| u.prompt_tokens),
                output_tokens: usage.as_ref().map(|u| u.completion_tokens),
                cache_read_tokens: usage.as_ref().map(|u| u.cached_tokens),
                cache_write_tokens: usage.as_ref().map(|u| u.cache_write_tokens),
                cache_write_5m_tokens: None,
                cache_write_1h_tokens: None,
                request_id: caller_ids.request_id,
                agent_id: caller_ids.agent_id,
                run_id: caller_ids.run_id,
                error: if status.is_success() { None } else { Some(format!("http_{}", status.as_u16())) },
                mode: Some("policy".to_string()),
                client: Some(client_name),
                task_class: None,
                difficulty: None,
                precision: None,
                stickiness: None,
                decision_reasons: None,
                features: None,
                cost_usd: None,
            });
            let mut b = Response::builder()
                .status(status)
                .header(http::header::CONTENT_TYPE, ct)
                .header("x-vitna-policy", lp.digest)
                .header("x-vitna-request-id", req_id);
            if let Some(gh) = &guardrail_header {
                if let Ok(hv) = HeaderValue::from_str(gh) {
                    b = b.header("x-vitna-guardrail", hv);
                }
            }
            b.body(Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        ModelField::Lane(alias) => {
            let resolved = match resolve_lane(&lp, &alias, lane_cfg, Some(&attrs)) {
                Ok(r) => r,
                Err(e) => {
                    return json_error(
                        StatusCode::from_u16(e.status).unwrap_or(StatusCode::UNPROCESSABLE_ENTITY),
                        e.reason,
                        "lane_resolution_error",
                    );
                }
            };
            if let (Some(vk_store), Some(vk)) = (&state.virtual_keys, &virtual_key) {
                let model_hint = resolved.attempts.first().map(|a| a.model.as_str());
                if let Err(refusal) =
                    vk_store.check_admission(vk, Some(&alias), model_hint, false, started_ms)
                {
                    return vk_refusal_response(&state, refusal);
                }
            }
            let timeout = resolved
                .lane
                .upstream_timeout_ms
                .map(Duration::from_millis)
                .unwrap_or(TOTAL_TIMEOUT);

            for (idx, att) in resolved.attempts.iter().enumerate() {
                let (url, api_key) = lane_endpoint(&state.env, &att.via, &att.provider);
                let translate_anthropic = att.via == "direct" && att.provider == "anthropic";

                let mut injected_usage = false;
                let payload_val = if translate_anthropic {
                    match to_anthropic_request(&parsed, &att.model) {
                        Ok(v) => v,
                        Err(reason) => {
                            return json_error(StatusCode::BAD_REQUEST, reason, "invalid_request_error");
                        }
                    }
                } else {
                    let mut p = parsed.clone();
                    if let Some(obj) = p.as_object_mut() {
                        obj.insert("model".to_string(), Value::String(att.model.clone()));
                        if is_stream && att.via == "direct" && att.provider == "openai" {
                            let already_includes = obj
                                .get("stream_options")
                                .and_then(Value::as_object)
                                .and_then(|so| so.get("include_usage"))
                                .and_then(Value::as_bool)
                                == Some(true);
                            if !already_includes {
                                let mut so = obj
                                    .get("stream_options")
                                    .and_then(Value::as_object)
                                    .cloned()
                                    .unwrap_or_default();
                                so.insert("include_usage".to_string(), Value::Bool(true));
                                obj.insert("stream_options".to_string(), Value::Object(so));
                                injected_usage = true;
                            }
                        }
                        if att.via == "openrouter" && !att.sellers.is_empty() {
                            let order: Vec<Value> = att
                                .sellers
                                .iter()
                                .map(|s| Value::String(s.tag.clone()))
                                .collect();
                            obj.insert(
                                "provider".to_string(),
                                json!({ "order": order, "allow_fallbacks": false }),
                            );
                        }
                    }
                    p
                };

                let mut req_b = state
                    .client
                    .post(&url)
                    .header(http::header::CONTENT_TYPE, "application/json")
                    .timeout(if is_stream { STREAM_HEADERS_TIMEOUT } else { timeout })
                    .json(&payload_val);
                if translate_anthropic {
                    req_b = req_b
                        .header("x-api-key", &api_key)
                        .header("anthropic-version", ANTHROPIC_VERSION);
                } else if !api_key.is_empty() {
                    req_b = req_b.header(http::header::AUTHORIZATION, format!("Bearer {api_key}"));
                    if att.via == "openrouter" {
                        req_b = req_b
                            .header("http-referer", "https://vitna.ai")
                            .header("x-title", "Vitna Runtime");
                    }
                }

                let Ok(up_res) = req_b.send().await else {
                    if idx + 1 < resolved.attempts.len() {
                        continue;
                    }
                    break;
                };
                let status = up_res.status();
                if !status.is_success() {
                    let st_u16 = status.as_u16();
                    let err_text = up_res.text().await.unwrap_or_default();
                    let credit_failover =
                        translate_anthropic && is_anthropic_credit_exhausted(st_u16, &err_text);
                    if (st_u16 == 429 || st_u16 >= 500 || credit_failover)
                        && idx + 1 < resolved.attempts.len()
                    {
                        continue;
                    }
                    return Response::builder()
                        .status(status)
                        .header(http::header::CONTENT_TYPE, "application/json")
                        .header("x-vitna-lane", &alias)
                        .header("x-vitna-sku", &att.sku_id)
                        .header("x-vitna-decision", &att.decision)
                        .header("x-vitna-policy", &lp.digest)
                        .body(Body::from(err_text))
                        .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
                }

                let mut attr_headers: Vec<(&str, String)> = vec![
                    ("x-vitna-lane", alias.clone()),
                    ("x-vitna-sku", att.sku_id.clone()),
                    ("x-vitna-decision", att.decision.clone()),
                    ("x-vitna-policy", lp.digest.clone()),
                    ("x-vitna-request-id", req_id.clone()),
                ];
                if let Some(gh) = &guardrail_header {
                    attr_headers.push(("x-vitna-guardrail", gh.clone()));
                }

                let upstream_ct = up_res
                    .headers()
                    .get(http::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("application/json")
                    .to_string();

                if translate_anthropic && is_stream {
                    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
                    let ledger = Arc::clone(&state.ledger);
                    let model_name = att.model.clone();
                    let alias_owned = alias.clone();
                    let sku_owned = att.sku_id.clone();
                    let prov_owned = att.provider.clone();
                    let via_owned = att.via.clone();
                    let dec_owned = att.decision.clone();
                    let serve_owned = att.serve.clone();
                    let digest_owned = lp.digest.clone();
                    let shadow_owned = resolved.shadow.clone();
                    let caller_ids_owned = caller_ids.clone();
                    let created = Utc::now().timestamp();
                    let stream_id = format!("chatcmpl_{}", &req_id[4..]);

                    tokio::spawn(async move {
                        let mut stream = up_res.bytes_stream();
                        let mut splitter = SseSplitter::default();
                        let mut translator =
                            AnthropicToOpenAiStream::new(stream_id, model_name.clone(), created);
                        while let Some(Ok(chunk)) = stream.next().await {
                            let text = String::from_utf8_lossy(&chunk);
                            for ev in splitter.push(&text) {
                                let translated = translator.translate_event(&ev);
                                if !translated.is_empty()
                                    && tx.send(Ok(Bytes::from(translated))).await.is_err()
                                {
                                    return;
                                }
                            }
                        }
                        for ev in splitter.flush() {
                            let translated = translator.translate_event(&ev);
                            if !translated.is_empty() {
                                let _ = tx.send(Ok(Bytes::from(translated))).await;
                            }
                        }
                        drop(tx);
                        let usage_val = translator.acc.usage.map(Value::Object);
                        let u = normalise_anthropic_usage(usage_val.as_ref());
                        ledger.write(&LedgerRow {
                            at: started_iso,
                            model: model_name,
                            units: 1,
                            lane: Some(alias_owned),
                            sku: Some(sku_owned),
                            provider: Some(prov_owned),
                            via: Some(via_owned),
                            decision: Some(dec_owned),
                            policy: Some(digest_owned),
                            policy_age_seconds: policy_age,
                            routed: true,
                            serve: serve_owned,
                            shadow_rule: shadow_owned.as_ref().map(|s| s.serve.clone()),
                            shadow_sku: shadow_owned.as_ref().map(|s| s.sku.clone()),
                            sellers: None,
                            cohort: Some(attrs.cohort),
                            outcome: "served".to_string(),
                            status: Some(200),
                            latency_ms: t0.elapsed().as_millis() as u64,
                            input_tokens: u.as_ref().map(|x| x.prompt_tokens),
                            output_tokens: u.as_ref().map(|x| x.completion_tokens),
                            cache_read_tokens: u.as_ref().map(|x| x.cached_tokens),
                            cache_write_tokens: u.as_ref().map(|x| x.cache_write_tokens),
                            cache_write_5m_tokens: None,
                            cache_write_1h_tokens: None,
                            request_id: caller_ids_owned.request_id,
                            agent_id: caller_ids_owned.agent_id,
                            run_id: caller_ids_owned.run_id,
                            error: None,
                            mode: Some("policy".to_string()),
                            client: Some(client_name),
                            task_class: None,
                            difficulty: None,
                            precision: None,
                            stickiness: None,
                            decision_reasons: None,
                            features: None,
                            cost_usd: None,
                        });
                    });

                    let stream = futures::stream::unfold(rx, |mut rx| async move {
                        rx.recv().await.map(|item| (item, rx))
                    });
                    let mut b = Response::builder()
                        .status(StatusCode::OK)
                        .header(http::header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                        .header(http::header::CACHE_CONTROL, "no-cache");
                    for (k, v) in &attr_headers {
                        if let (Ok(hn), Ok(hv)) = (
                            HeaderName::from_bytes(k.as_bytes()),
                            HeaderValue::from_str(v),
                        ) {
                            b = b.header(hn, hv);
                        }
                    }
                    return b
                        .body(Body::from_stream(stream))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                }

                if !translate_anthropic && is_stream && upstream_ct.contains("text/event-stream") {
                    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
                    let ledger = Arc::clone(&state.ledger);
                    let model_name = att.model.clone();
                    let alias_owned = alias.clone();
                    let sku_owned = att.sku_id.clone();
                    let prov_owned = att.provider.clone();
                    let via_owned = att.via.clone();
                    let dec_owned = att.decision.clone();
                    let serve_owned = att.serve.clone();
                    let digest_owned = lp.digest.clone();
                    let shadow_owned = resolved.shadow.clone();
                    let sellers_owned: Option<Vec<String>> = if att.sellers.is_empty() {
                        None
                    } else {
                        Some(att.sellers.iter().map(|s| s.tag.clone()).collect())
                    };
                    let caller_ids_owned = caller_ids.clone();

                    tokio::spawn(async move {
                        let mut stream = up_res.bytes_stream();
                        let mut splitter = SseSplitter::default();
                        let mut usage_val: Option<Value> = None;
                        let mut stream_err: Option<String> = None;

                        while let Some(chunk_res) = stream.next().await {
                            match chunk_res {
                                Ok(chunk) => {
                                    let text = String::from_utf8_lossy(&chunk);
                                    for ev in splitter.push(&text) {
                                        let info = inspect_openai_event(&ev, injected_usage);
                                        if let Some(u) = info.usage {
                                            usage_val = Some(u);
                                        }
                                        if let Some(e) = info.error {
                                            stream_err = Some(e);
                                        }
                                        if info.forward
                                            && tx
                                                .send(Ok(Bytes::from(format!("{ev}\n\n"))))
                                                .await
                                                .is_err()
                                        {
                                            return;
                                        }
                                    }
                                }
                                Err(_) => {
                                    stream_err = Some("stream_interrupted".to_string());
                                    break;
                                }
                            }
                        }
                        for ev in splitter.flush() {
                            let info = inspect_openai_event(&ev, injected_usage);
                            if let Some(u) = info.usage {
                                usage_val = Some(u);
                            }
                            if let Some(e) = info.error {
                                stream_err = Some(e);
                            }
                            if info.forward {
                                let _ = tx.send(Ok(Bytes::from(format!("{ev}\n\n")))).await;
                            }
                        }
                        drop(tx);

                        let u = normalise_openai_usage(usage_val.as_ref());
                        let ok_status = stream_err.is_none();
                        ledger.write(&LedgerRow {
                            at: started_iso,
                            model: model_name,
                            units: u64::from(ok_status),
                            lane: Some(alias_owned),
                            sku: Some(sku_owned),
                            provider: Some(prov_owned),
                            via: Some(via_owned),
                            decision: Some(dec_owned),
                            policy: Some(digest_owned),
                            policy_age_seconds: policy_age,
                            routed: true,
                            serve: serve_owned,
                            shadow_rule: shadow_owned.as_ref().map(|s| s.serve.clone()),
                            shadow_sku: shadow_owned.as_ref().map(|s| s.sku.clone()),
                            sellers: sellers_owned,
                            cohort: Some(attrs.cohort),
                            outcome: if ok_status { "served" } else { "failed" }.to_string(),
                            status: Some(200),
                            latency_ms: t0.elapsed().as_millis() as u64,
                            input_tokens: u.as_ref().map(|x| x.prompt_tokens),
                            output_tokens: u.as_ref().map(|x| x.completion_tokens),
                            cache_read_tokens: u.as_ref().map(|x| x.cached_tokens),
                            cache_write_tokens: u.as_ref().map(|x| x.cache_write_tokens),
                            cache_write_5m_tokens: None,
                            cache_write_1h_tokens: None,
                            request_id: caller_ids_owned.request_id,
                            agent_id: caller_ids_owned.agent_id,
                            run_id: caller_ids_owned.run_id,
                            error: stream_err.map(|e| format!("mid_stream:{e}")),
                            mode: Some("policy".to_string()),
                            client: Some(client_name),
                            task_class: None,
                            difficulty: None,
                            precision: None,
                            stickiness: None,
                            decision_reasons: None,
                            features: None,
                            cost_usd: None,
                        });
                    });

                    let stream = futures::stream::unfold(rx, |mut rx| async move {
                        rx.recv().await.map(|item| (item, rx))
                    });
                    let mut b = Response::builder()
                        .status(StatusCode::OK)
                        .header(http::header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
                        .header(http::header::CACHE_CONTROL, "no-cache")
                        .header("x-accel-buffering", "no");
                    for (k, v) in &attr_headers {
                        if let (Ok(hn), Ok(hv)) = (
                            HeaderName::from_bytes(k.as_bytes()),
                            HeaderValue::from_str(v),
                        ) {
                            b = b.header(hn, hv);
                        }
                    }
                    return b
                        .body(Body::from_stream(stream))
                        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
                }

                let bytes = up_res.bytes().await.unwrap_or_default();
                let (out_bytes, usage) = if translate_anthropic {
                    let ans: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                    let u = normalise_anthropic_usage(ans.get("usage"));
                    let translated = from_anthropic_response(
                        &ans,
                        &format!("chatcmpl_{}", &req_id[4..]),
                        &att.model,
                        Utc::now().timestamp(),
                    );
                    (
                        Bytes::from(serde_json::to_vec(&translated).unwrap_or_default()),
                        u,
                    )
                } else {
                    let u = serde_json::from_slice::<Value>(&bytes)
                        .ok()
                        .and_then(|v| normalise_openai_usage(v.get("usage")));
                    (bytes, u)
                };

                state.ledger.write(&LedgerRow {
                    at: started_iso,
                    model: att.model.clone(),
                    units: 1,
                    lane: Some(alias.clone()),
                    sku: Some(att.sku_id.clone()),
                    provider: Some(att.provider.clone()),
                    via: Some(att.via.clone()),
                    decision: Some(att.decision.clone()),
                    policy: Some(lp.digest.clone()),
                    policy_age_seconds: policy_age,
                    routed: true,
                    serve: att.serve.clone(),
                    shadow_rule: resolved.shadow.as_ref().map(|s| s.serve.clone()),
                    shadow_sku: resolved.shadow.as_ref().map(|s| s.sku.clone()),
                    sellers: if att.sellers.is_empty() {
                        None
                    } else {
                        Some(att.sellers.iter().map(|s| s.tag.clone()).collect())
                    },
                    cohort: Some(attrs.cohort),
                    outcome: "served".to_string(),
                    status: Some(200),
                    latency_ms: t0.elapsed().as_millis() as u64,
                    input_tokens: usage.as_ref().map(|u| u.prompt_tokens),
                    output_tokens: usage.as_ref().map(|u| u.completion_tokens),
                    cache_read_tokens: usage.as_ref().map(|u| u.cached_tokens),
                    cache_write_tokens: usage.as_ref().map(|u| u.cache_write_tokens),
                    cache_write_5m_tokens: None,
                    cache_write_1h_tokens: None,
                    request_id: caller_ids.request_id,
                    agent_id: caller_ids.agent_id,
                    run_id: caller_ids.run_id,
                    error: None,
                    mode: Some("policy".to_string()),
                    client: Some(client_name),
                    task_class: None,
                    difficulty: None,
                    precision: None,
                    stickiness: None,
                    decision_reasons: None,
                    features: None,
                    cost_usd: None,
                });

                let mut b = Response::builder()
                    .status(StatusCode::OK)
                    .header(http::header::CONTENT_TYPE, "application/json");
                for (k, v) in &attr_headers {
                    if let (Ok(hn), Ok(hv)) = (
                        HeaderName::from_bytes(k.as_bytes()),
                        HeaderValue::from_str(v),
                    ) {
                        b = b.header(hn, hv);
                    }
                }
                return b
                    .body(Body::from(out_bytes))
                    .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
            }

            json_error(
                StatusCode::BAD_GATEWAY,
                "every upstream attempt failed",
                "upstream_unavailable",
            )
        }
    }
}

fn lane_endpoint(env: &HashMap<String, String>, via: &str, provider: &str) -> (String, String) {
    if via == "local" {
        let url = env
            .get("VITNA_LOCAL_ENGINE_URL")
            .cloned()
            .unwrap_or_default();
        return (url, String::new());
    }
    if via == "openrouter" {
        let base = env
            .get("OPENROUTER_BASE_URL")
            .map(String::as_str)
            .unwrap_or("https://openrouter.ai/api/v1");
        let url = format!("{}/chat/completions", base.trim_end_matches('/'));
        let key = env.get("OPENROUTER_API_KEY").cloned().unwrap_or_default();
        return (url, key);
    }
    if provider == "anthropic" {
        let base = env
            .get("ANTHROPIC_BASE_URL")
            .map(String::as_str)
            .unwrap_or("https://api.anthropic.com/v1");
        let url = format!("{}/messages", base.trim_end_matches('/'));
        let key = env.get("ANTHROPIC_API_KEY").cloned().unwrap_or_default();
        return (url, key);
    }
    let base = env
        .get("OPENAI_BASE_URL")
        .map(String::as_str)
        .unwrap_or("https://api.openai.com/v1");
    let url = format!("{}/chat/completions", base.trim_end_matches('/'));
    let key = env.get("OPENAI_API_KEY").cloned().unwrap_or_default();
    (url, key)
}

async fn handle_messages(
    State(state): State<Arc<GatewayState>>,
    headers: HeaderMap,
    body: Body,
) -> Response {
    if let Some(resp) = check_browser_guard(&state, &headers, &Method::POST, "/v1/messages") {
        return resp;
    }
    let (client_name, virtual_key) = match authenticate_request(&state, &headers) {
        RequestAuth::Admitted {
            client,
            virtual_key,
        } => (client, virtual_key),
        _ => {
            return json_error(
                StatusCode::UNAUTHORIZED,
                "missing or unknown bearer key",
                "authentication_error",
            );
        }
    };

    let t0 = Instant::now();
    let started_ms = Utc::now().timestamp_millis();
    let started_iso = Utc::now().to_rfc3339();
    let req_id = new_request_id();

    if let Some(allow) = &state.allow_providers {
        if !allow.iter().any(|p| p == "anthropic") {
            return json_error(
                StatusCode::UNPROCESSABLE_ENTITY,
                format!(
                    "VITNA_ALLOW_PROVIDERS ({}) excludes anthropic",
                    allow.join(", ")
                ),
                "provider_not_allowed",
            );
        }
    }

    let caller_ids = match caller_ids_from(&headers) {
        Ok(ids) => ids,
        Err(reason) => return json_error(StatusCode::BAD_REQUEST, reason, "invalid_request_error"),
    };

    let mut raw = match read_body_limited(body, state.max_body_bytes).await {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    let mut parsed: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(_) => {
            return json_error(
                StatusCode::BAD_REQUEST,
                "body is not valid JSON",
                "invalid_request_error",
            );
        }
    };
    if !parsed.is_object()
        || !parsed
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|m| !m.is_empty())
    {
        return json_error(
            StatusCode::BAD_REQUEST,
            "`messages` must be a non-empty array",
            "invalid_request_error",
        );
    }

    let guardrail_report = match apply_guardrails(&state, &mut parsed) {
        Ok(report) => report,
        Err(resp) => return resp,
    };
    if guardrail_report.redacted {
        raw = Bytes::from(serde_json::to_vec(&parsed).unwrap_or_else(|_| raw.to_vec()));
    }
    let guardrail_header = guardrail_report.header_value();
    let Some(model_name) = parsed
        .get("model")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    else {
        return json_error(
            StatusCode::BAD_REQUEST,
            "`model` must name a Claude model",
            "invalid_request_error",
        );
    };
    if is_auto_model(&model_name) {
        return json_error(
            StatusCode::BAD_REQUEST,
            "`auto` is routed at /v1/chat/completions; /v1/messages passes a named model through to Anthropic",
            "invalid_request_error",
        );
    }
    if let (Some(vk_store), Some(vk)) = (&state.virtual_keys, &virtual_key) {
        if let Err(refusal) =
            vk_store.check_admission(vk, None, Some(&model_name), false, started_ms)
        {
            return vk_refusal_response(&state, refusal);
        }
    }
    let is_stream = parsed.get("stream").and_then(Value::as_bool) == Some(true);

    // Resolve Anthropic upstream URL + key & optional auto-route attribution.
    let (base_url, key_env, policy_digest, policy_decision, policy_age, effective_mode, model_cfg_opt, decision_opt, features_opt, conv_update) =
        match &state.engine {
            GatewayEngine::AutoRoute {
                store,
                fallback_config,
                force_shadow,
                conv_store,
                hash_key,
            } => {
                let Ok((cfg, pd, dec_id, ..)) =
                    active_auto_route(store.as_deref(), fallback_config.as_deref(), *force_shadow)
                else {
                    return json_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "no policy loaded",
                        "service_unavailable",
                    );
                };
                let eff_mode = if *force_shadow {
                    "shadow".to_string()
                } else {
                    cfg.mode.clone()
                };
                let p_age = store.as_ref().and_then(|st| {
                    st.policy()
                        .and_then(|p| policy_age_seconds(p.generated_at(), started_ms))
                });
                let chat_shape = anthropic_to_chat_shape(&parsed);
                let features = extract_features(&chat_shape);
                let msgs = chat_shape["messages"].as_array().cloned().unwrap_or_default();
                let seed = chain_seed(&client_name, &chat_shape);
                let hashes = chain_hashes(&msgs, &seed, hash_key);
                let found = conv_store.lookup(&hashes, started_ms);
                let prev = found.as_ref().and_then(|f| {
                    let track = if eff_mode == "route" {
                        Some(&f.state.served)
                    } else {
                        f.state.decided.as_ref()
                    }?;
                    Some(PrevTurn {
                        model: track.model.clone(),
                        effort: track.effort.clone(),
                        task_class: track.task_class.clone(),
                        difficulty: track.difficulty,
                        served_at_ms: f.state.served_at_ms,
                        prompt_tokens: f.state.prompt_tokens,
                    })
                });
                let decision = decide(
                    &features,
                    &cfg,
                    &RouteConstraints::default(),
                    prev.as_ref(),
                    started_ms,
                    state.allow_providers.as_deref(),
                );
                let up_name = cfg
                    .models
                    .get(&model_name)
                    .map(|m| m.upstream.as_str())
                    .filter(|u| cfg.upstreams.get(*u).is_some_and(|c| c.dialect == "anthropic"))
                    .or_else(|| {
                        cfg.upstreams
                            .iter()
                            .find(|(_, c)| c.dialect == "anthropic")
                            .map(|(k, _)| k.as_str())
                    });
                let Some(uname) = up_name else {
                    return json_error(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "no anthropic upstream is configured",
                        "upstream_unavailable",
                    );
                };
                let ucfg = &cfg.upstreams[uname];
                let mcfg = cfg
                    .models
                    .get(&model_name)
                    .filter(|m| m.upstream == uname)
                    .cloned();
                (
                    ucfg.base_url.clone(),
                    ucfg.key_env.clone(),
                    pd,
                    dec_id,
                    p_age,
                    eff_mode,
                    mcfg,
                    Some(decision),
                    Some(features),
                    Some((
                        Arc::clone(conv_store),
                        hashes.last().cloned(),
                        found.as_ref().map_or(0, |f| f.state.turn),
                        found.and_then(|f| f.state.decided),
                    )),
                )
            }
            GatewayEngine::Lane { store, .. } => {
                let (pd, p_age) = match store.policy() {
                    Some(VerifiedPolicy::Lane(lp)) => (
                        Some(lp.digest.clone()),
                        policy_age_seconds(&lp.generated_at, started_ms),
                    ),
                    _ => (None, None),
                };
                let base = state
                    .env
                    .get("ANTHROPIC_BASE_URL")
                    .cloned()
                    .unwrap_or_else(|| "https://api.anthropic.com/v1".to_string());
                (
                    base,
                    "ANTHROPIC_API_KEY".to_string(),
                    pd,
                    None,
                    p_age,
                    "policy".to_string(),
                    None,
                    None,
                    None,
                    None,
                )
            }
        };

    let mut resp_headers: Vec<(&str, String)> = vec![
        ("x-vitna-request-id", req_id.clone()),
        ("x-vitna-route-mode", effective_mode.clone()),
    ];
    if let Some(gh) = guardrail_header {
        resp_headers.push(("x-vitna-guardrail", gh));
    }
    if let Some(pd) = &policy_digest {
        resp_headers.push(("x-vitna-policy", pd.clone()));
    }
    if let Some(dec) = &policy_decision {
        resp_headers.push(("x-vitna-decision", dec.clone()));
    }
    if let Some(d) = &decision_opt {
        if let Some(fp) = &d.final_pick {
            resp_headers.push((
                "x-vitna-route-decision",
                format!(
                    "{};effort={};tier={}",
                    fp.model,
                    fp.effort.as_deref().unwrap_or("none"),
                    fp.tier
                ),
            ));
        }
        if let Some(st) = &d.stickiness {
            resp_headers.push(("x-vitna-route-stickiness", st.clone()));
        }
    }

    let api_key = state.env.get(&key_env).cloned().unwrap_or_default();
    if api_key.is_empty() {
        return json_response(
            StatusCode::BAD_GATEWAY,
            json!({ "error": { "message": format!("{key_env} is not set on the router"), "type": "upstream_unavailable", "code": null } }),
            &resp_headers,
        );
    }

    let ant_version = headers
        .get("anthropic-version")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
        .unwrap_or(ANTHROPIC_VERSION);
    let url = format!("{}/messages", base_url.trim_end_matches('/'));
    let mut req_b = state
        .client
        .post(&url)
        .header(http::header::CONTENT_TYPE, "application/json")
        .header("x-api-key", &api_key)
        .header("anthropic-version", ant_version)
        .timeout(if is_stream {
            STREAM_HEADERS_TIMEOUT
        } else {
            TOTAL_TIMEOUT
        })
        .body(raw);
    if let Some(beta) = headers
        .get("anthropic-beta")
        .and_then(|v| v.to_str().ok())
        .filter(|s| !s.is_empty())
    {
        req_b = req_b.header("anthropic-beta", beta);
    }

    let Ok(up_res) = req_b.send().await else {
        return json_response(
            StatusCode::BAD_GATEWAY,
            json!({ "error": { "message": "the Anthropic upstream did not answer", "type": "upstream_unavailable", "code": null } }),
            &resp_headers,
        );
    };

    let status = up_res.status();
    let ct = up_res
        .headers()
        .get(http::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("application/json")
        .to_string();

    if !status.is_success() {
        let err_text = up_res.text().await.unwrap_or_default();
        let err_lbl = error_label(status.as_u16(), &err_text);
        state.ledger.write(&LedgerRow {
            at: started_iso,
            model: model_name,
            units: 0,
            lane: None,
            sku: None,
            provider: Some("anthropic".to_string()),
            via: Some("anthropic".to_string()),
            decision: policy_decision,
            policy: policy_digest,
            policy_age_seconds: policy_age,
            routed: false,
            serve: "primary".to_string(),
            shadow_rule: None,
            shadow_sku: None,
            sellers: None,
            cohort: None,
            outcome: if status.as_u16() < 500 { "refused" } else { "failed" }.to_string(),
            status: Some(status.as_u16()),
            latency_ms: t0.elapsed().as_millis() as u64,
            input_tokens: None,
            output_tokens: None,
            cache_read_tokens: None,
            cache_write_tokens: None,
            cache_write_5m_tokens: None,
            cache_write_1h_tokens: None,
            request_id: caller_ids.request_id,
            agent_id: caller_ids.agent_id,
            run_id: caller_ids.run_id,
            error: Some(err_lbl),
            mode: Some(effective_mode),
            client: Some(client_name),
            task_class: decision_opt.as_ref().map(|d| d.scores.task_class.clone()),
            difficulty: decision_opt.as_ref().map(|d| d.scores.difficulty),
            precision: decision_opt.as_ref().map(|d| d.scores.precision),
            stickiness: decision_opt.as_ref().and_then(|d| d.stickiness.clone()),
            decision_reasons: decision_opt.as_ref().map(|d| d.reasons.clone()),
            features: features_opt,
            cost_usd: None,
        });
        let mut b = Response::builder()
            .status(status)
            .header(http::header::CONTENT_TYPE, ct);
        for (k, v) in &resp_headers {
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(k.as_bytes()),
                HeaderValue::from_str(v),
            ) {
                b = b.header(hn, hv);
            }
        }
        return b
            .body(Body::from(err_text))
            .unwrap_or_else(|_| StatusCode::BAD_GATEWAY.into_response());
    }

    resp_headers.push(("x-vitna-served-model", model_name.clone()));
    resp_headers.push(("x-vitna-served-effort", "none".to_string()));
    let is_sse = ct.contains("text/event-stream");

    if is_stream && is_sse {
        let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(32);
        let ledger = Arc::clone(&state.ledger);
        tokio::spawn(async move {
            let mut stream = up_res.bytes_stream();
            let mut splitter = SseSplitter::default();
            let mut acc = AnthropicStreamAcc::default();
            let mut interrupted = false;

            while let Some(chunk_res) = stream.next().await {
                match chunk_res {
                    Ok(chunk) => {
                        let text = String::from_utf8_lossy(&chunk);
                        for ev in splitter.push(&text) {
                            inspect_anthropic_event(&ev, &mut acc);
                            let frame = format!("{ev}\n\n");
                            if tx.send(Ok(Bytes::from(frame))).await.is_err() {
                                return;
                            }
                        }
                    }
                    Err(_) => {
                        interrupted = true;
                        break;
                    }
                }
            }
            for ev in splitter.flush() {
                inspect_anthropic_event(&ev, &mut acc);
                let _ = tx.send(Ok(Bytes::from(format!("{ev}\n\n")))).await;
            }
            drop(tx);

            let usage_val = acc.usage.map(Value::Object);
            let norm = normalise_anthropic_usage(usage_val.as_ref())
                .map(|u| attach_served_cost(model_cfg_opt.as_ref(), u));
            let ok = acc.error.is_none() && !interrupted;
            if ok {
                if let (Some((cs, Some(hh), prev_turn, prev_dec)), Some(dec), Some(feat)) =
                    (conv_update, &decision_opt, &features_opt)
                {
                    let decided_track = dec.final_pick.as_ref().map(|fp| TrackedModel {
                        model: fp.model.clone(),
                        effort: fp.effort.clone(),
                        task_class: dec.scores.task_class.clone(),
                        difficulty: dec.scores.difficulty,
                    });
                    cs.set(
                        hh,
                        ConversationState {
                            served_at_ms: started_ms,
                            prompt_tokens: feat.prompt_tokens,
                            turn: prev_turn + 1,
                            decided: decided_track.or(prev_dec),
                            served: TrackedModel {
                                model: model_name.clone(),
                                effort: None,
                                task_class: dec.scores.task_class.clone(),
                                difficulty: dec.scores.difficulty,
                            },
                        },
                    );
                }
            }

            ledger.write(&LedgerRow {
                at: started_iso,
                model: model_name,
                units: u64::from(ok),
                lane: None,
                sku: None,
                provider: Some("anthropic".to_string()),
                via: Some("anthropic".to_string()),
                decision: policy_decision,
                policy: policy_digest,
                policy_age_seconds: policy_age,
                routed: false,
                serve: "primary".to_string(),
                shadow_rule: None,
                shadow_sku: None,
                sellers: None,
                cohort: None,
                outcome: if ok { "served" } else { "failed" }.to_string(),
                status: Some(200),
                latency_ms: t0.elapsed().as_millis() as u64,
                input_tokens: norm.as_ref().map(|u| u.prompt_tokens),
                output_tokens: norm.as_ref().map(|u| u.completion_tokens),
                cache_read_tokens: norm.as_ref().map(|u| u.cached_tokens),
                cache_write_tokens: norm.as_ref().map(|u| u.cache_write_tokens),
                cache_write_5m_tokens: None,
                cache_write_1h_tokens: None,
                request_id: caller_ids.request_id,
                agent_id: caller_ids.agent_id,
                run_id: caller_ids.run_id,
                error: if ok {
                    None
                } else {
                    Some(format!(
                        "mid_stream:{}",
                        acc.error.as_deref().unwrap_or("stream_interrupted")
                    ))
                },
                mode: Some(effective_mode),
                client: Some(client_name),
                task_class: decision_opt.as_ref().map(|d| d.scores.task_class.clone()),
                difficulty: decision_opt.as_ref().map(|d| d.scores.difficulty),
                precision: decision_opt.as_ref().map(|d| d.scores.precision),
                stickiness: decision_opt.as_ref().and_then(|d| d.stickiness.clone()),
                decision_reasons: decision_opt.as_ref().map(|d| d.reasons.clone()),
                features: features_opt,
                cost_usd: norm.as_ref().and_then(|u| u.cost_usd),
            });
        });

        let stream = futures::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        let mut b = Response::builder()
            .status(StatusCode::OK)
            .header(http::header::CONTENT_TYPE, "text/event-stream; charset=utf-8")
            .header(http::header::CACHE_CONTROL, "no-cache")
            .header("x-accel-buffering", "no");
        for (k, v) in &resp_headers {
            if let (Ok(hn), Ok(hv)) = (
                HeaderName::from_bytes(k.as_bytes()),
                HeaderValue::from_str(v),
            ) {
                b = b.header(hn, hv);
            }
        }
        return b
            .body(Body::from_stream(stream))
            .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response());
    }

    let bytes = up_res.bytes().await.unwrap_or_default();
    let usage_val = serde_json::from_slice::<Value>(&bytes)
        .ok()
        .and_then(|v| v.get("usage").cloned());
    let norm = normalise_anthropic_usage(usage_val.as_ref())
        .map(|u| attach_served_cost(model_cfg_opt.as_ref(), u));

    if let (Some((cs, Some(hh), prev_turn, prev_dec)), Some(dec), Some(feat)) =
        (conv_update, &decision_opt, &features_opt)
    {
        let decided_track = dec.final_pick.as_ref().map(|fp| TrackedModel {
            model: fp.model.clone(),
            effort: fp.effort.clone(),
            task_class: dec.scores.task_class.clone(),
            difficulty: dec.scores.difficulty,
        });
        cs.set(
            hh,
            ConversationState {
                served_at_ms: started_ms,
                prompt_tokens: feat.prompt_tokens,
                turn: prev_turn + 1,
                decided: decided_track.or(prev_dec),
                served: TrackedModel {
                    model: model_name.clone(),
                    effort: None,
                    task_class: dec.scores.task_class.clone(),
                    difficulty: dec.scores.difficulty,
                },
            },
        );
    }

    state.ledger.write(&LedgerRow {
        at: started_iso,
        model: model_name,
        units: 1,
        lane: None,
        sku: None,
        provider: Some("anthropic".to_string()),
        via: Some("anthropic".to_string()),
        decision: policy_decision,
        policy: policy_digest,
        policy_age_seconds: policy_age,
        routed: false,
        serve: "primary".to_string(),
        shadow_rule: None,
        shadow_sku: None,
        sellers: None,
        cohort: None,
        outcome: "served".to_string(),
        status: Some(200),
        latency_ms: t0.elapsed().as_millis() as u64,
        input_tokens: norm.as_ref().map(|u| u.prompt_tokens),
        output_tokens: norm.as_ref().map(|u| u.completion_tokens),
        cache_read_tokens: norm.as_ref().map(|u| u.cached_tokens),
        cache_write_tokens: norm.as_ref().map(|u| u.cache_write_tokens),
        cache_write_5m_tokens: None,
        cache_write_1h_tokens: None,
        request_id: caller_ids.request_id,
        agent_id: caller_ids.agent_id,
        run_id: caller_ids.run_id,
        error: None,
        mode: Some(effective_mode),
        client: Some(client_name),
        task_class: decision_opt.as_ref().map(|d| d.scores.task_class.clone()),
        difficulty: decision_opt.as_ref().map(|d| d.scores.difficulty),
        precision: decision_opt.as_ref().map(|d| d.scores.precision),
        stickiness: decision_opt.as_ref().and_then(|d| d.stickiness.clone()),
        decision_reasons: decision_opt.as_ref().map(|d| d.reasons.clone()),
        features: features_opt,
        cost_usd: norm.as_ref().and_then(|u| u.cost_usd),
    });

    let mut b = Response::builder()
        .status(StatusCode::OK)
        .header(http::header::CONTENT_TYPE, ct);
    for (k, v) in &resp_headers {
        if let (Ok(hn), Ok(hv)) = (
            HeaderName::from_bytes(k.as_bytes()),
            HeaderValue::from_str(v),
        ) {
            b = b.header(hn, hv);
        }
    }
    b.body(Body::from(bytes))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}

struct AutoLedgerInput<'a> {
    at: String,
    model: String,
    is_auto: bool,
    mode: String,
    client: String,
    policy: Option<String>,
    decision_id: Option<String>,
    policy_age: Option<i64>,
    serve: String,
    outcome: String,
    status: Option<u16>,
    latency_ms: u64,
    usage: Option<crate::cost::NormalisedUsage>,
    caller_ids: &'a crate::security::CallerIds,
    error: Option<String>,
    decision: &'a crate::route_policy::DecisionOutcome,
    features: &'a crate::features::RequestFeatures,
    provider: Option<String>,
    via: Option<String>,
}

fn build_auto_ledger_row(input: AutoLedgerInput<'_>) -> LedgerRow {
    let units = u64::from(input.outcome == "served");
    let routed = input.is_auto && input.mode == "route";
    LedgerRow {
        at: input.at,
        model: input.model,
        units,
        lane: if input.is_auto {
            Some("auto".to_string())
        } else {
            None
        },
        sku: None,
        provider: input.provider,
        via: input.via,
        decision: input.decision_id,
        policy: input.policy,
        policy_age_seconds: input.policy_age,
        routed,
        serve: input.serve,
        shadow_rule: None,
        shadow_sku: None,
        sellers: None,
        cohort: None,
        outcome: input.outcome,
        status: input.status,
        latency_ms: input.latency_ms,
        input_tokens: input.usage.as_ref().map(|u| u.prompt_tokens),
        output_tokens: input.usage.as_ref().map(|u| u.completion_tokens),
        cache_read_tokens: input.usage.as_ref().map(|u| u.cached_tokens),
        cache_write_tokens: input.usage.as_ref().map(|u| u.cache_write_tokens),
        cache_write_5m_tokens: None,
        cache_write_1h_tokens: None,
        request_id: input.caller_ids.request_id.clone(),
        agent_id: input.caller_ids.agent_id.clone(),
        run_id: input.caller_ids.run_id.clone(),
        error: input.error,
        mode: Some(input.mode),
        client: Some(input.client),
        task_class: Some(input.decision.scores.task_class.clone()),
        difficulty: Some(input.decision.scores.difficulty),
        precision: Some(input.decision.scores.precision),
        stickiness: input.decision.stickiness.clone(),
        decision_reasons: Some(input.decision.reasons.clone()),
        features: Some(input.features.clone()),
        cost_usd: input.usage.as_ref().and_then(|u| u.cost_usd),
    }
}
