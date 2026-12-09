use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::ledger::LedgerRow;

pub const PROMETHEUS_CONTENT_TYPE: &str = "text/plain; version=0.0.4; charset=utf-8";

const LATENCY_BUCKETS_MS: &[f64] = &[
    10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 30000.0,
];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OtlpConfig {
    pub traces_endpoint: String,
    pub headers: Vec<(String, String)>,
    pub service_name: String,
}

impl OtlpConfig {
    /// Parse OpenTelemetry OTLP/HTTP configuration from standard `OTEL_*`
    /// environment variables:
    ///   - `OTEL_EXPORTER_OTLP_TRACES_ENDPOINT` (used verbatim)
    ///   - `OTEL_EXPORTER_OTLP_ENDPOINT` (appends `/v1/traces` when absent)
    ///   - `OTEL_EXPORTER_OTLP_HEADERS` (`key=value,key2=value2`)
    ///   - `OTEL_SERVICE_NAME` (defaults to `vitna-runtime-rs`)
    pub fn from_env(env: &HashMap<String, String>) -> Result<Option<Self>, String> {
        let raw_endpoint = env
            .get("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned)
            .or_else(|| {
                env.get("OTEL_EXPORTER_OTLP_ENDPOINT")
                    .map(|s| s.trim())
                    .filter(|s| !s.is_empty())
                    .map(|base| {
                        let trimmed = base.trim_end_matches('/');
                        if trimmed.ends_with("/v1/traces") {
                            trimmed.to_string()
                        } else {
                            format!("{trimmed}/v1/traces")
                        }
                    })
            });

        let Some(endpoint) = raw_endpoint else {
            return Ok(None);
        };

        let parsed = reqwest::Url::parse(&endpoint)
            .map_err(|e| format!("OTEL_EXPORTER_OTLP endpoint {endpoint:?} is not a valid URL: {e}"))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(format!(
                "OTEL_EXPORTER_OTLP endpoint must use http:// or https://; got {}",
                parsed.scheme()
            ));
        }

        let mut headers = Vec::new();
        if let Some(raw_headers) = env.get("OTEL_EXPORTER_OTLP_HEADERS") {
            for pair in raw_headers.split(',') {
                let trimmed = pair.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Some((k, v)) = trimmed.split_once('=') else {
                    return Err(format!(
                        "OTEL_EXPORTER_OTLP_HEADERS entry {trimmed:?} must be formatted as key=value"
                    ));
                };
                let key = k.trim();
                let val = v.trim();
                if key.is_empty() || key.contains('\r') || key.contains('\n') || val.contains('\r') || val.contains('\n') {
                    return Err("OTEL_EXPORTER_OTLP_HEADERS contains an invalid header key or value".to_string());
                }
                headers.push((key.to_string(), val.to_string()));
            }
        }

        let service_name = env
            .get("OTEL_SERVICE_NAME")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .unwrap_or("vitna-runtime-rs")
            .to_string();

        Ok(Some(Self {
            traces_endpoint: endpoint,
            headers,
            service_name,
        }))
    }
}

#[derive(Debug, Default)]
struct MetricsInner {
    /// (provider, model, lane, outcome, status) -> count
    requests: BTreeMap<(String, String, String, String, String), u64>,
    /// (provider, model, direction) -> token count
    tokens: BTreeMap<(String, String, &'static str), u64>,
    /// (provider, model, lane) -> USD spend total
    cost_usd: BTreeMap<(String, String, String), f64>,
    /// Cumulative histogram bucket counts aligned with `LATENCY_BUCKETS_MS`
    latency_buckets: Vec<u64>,
    latency_sum_ms: f64,
    latency_count: u64,
    /// (action, rule) -> count
    guardrails: BTreeMap<(String, String), u64>,
    /// code -> count
    vk_refusals: BTreeMap<String, u64>,
    /// outcome ("ok" | "error" | "dropped") -> count
    otlp_exports: BTreeMap<&'static str, u64>,
}

/// Lock-protected Prometheus metrics store + non-blocking OTLP/HTTP JSON
/// trace dispatcher for `vitna-runtime-rs`.
pub struct TelemetryRecorder {
    started_at: Instant,
    inner: Mutex<MetricsInner>,
    otlp_tx: Option<mpsc::Sender<Value>>,
    service_name: String,
    otlp_enabled: bool,
}

impl TelemetryRecorder {
    pub fn new(otlp: Option<OtlpConfig>, client: Option<reqwest::Client>) -> Arc<Self> {
        let service_name = otlp
            .as_ref()
            .map(|c| c.service_name.clone())
            .unwrap_or_else(|| "vitna-runtime-rs".to_string());
        let otlp_enabled = otlp.is_some();

        let (otlp_tx, otlp_rx) = match (&otlp, &client) {
            (Some(_), Some(_)) => {
                let (tx, rx) = mpsc::channel::<Value>(256);
                (Some(tx), Some(rx))
            }
            _ => (None, None),
        };

        let recorder = Arc::new(Self {
            started_at: Instant::now(),
            inner: Mutex::new(MetricsInner {
                latency_buckets: vec![0; LATENCY_BUCKETS_MS.len()],
                ..MetricsInner::default()
            }),
            otlp_tx,
            service_name,
            otlp_enabled,
        });

        if let (Some(cfg), Some(http_client), Some(mut rx)) = (otlp, client, otlp_rx) {
            let rec_clone = recorder.clone();
            if let Ok(handle) = tokio::runtime::Handle::try_current() {
                handle.spawn(async move {
                    while let Some(payload) = rx.recv().await {
                        let mut req = http_client
                            .post(&cfg.traces_endpoint)
                            .timeout(Duration::from_secs(5))
                            .header("content-type", "application/json");
                        for (k, v) in &cfg.headers {
                            req = req.header(k.as_str(), v.as_str());
                        }
                        match req.json(&payload).send().await {
                            Ok(resp) if resp.status().is_success() => {
                                rec_clone.record_otlp_export("ok");
                            }
                            _ => {
                                rec_clone.record_otlp_export("error");
                            }
                        }
                    }
                });
            }
        }

        recorder
    }

    pub fn otlp_enabled(&self) -> bool {
        self.otlp_enabled
    }

    pub fn record_ledger_row(&self, row: &LedgerRow) {
        let provider = row.provider.as_deref().unwrap_or("unknown").to_string();
        let model = row
            .sku
            .as_deref()
            .filter(|s| !s.is_empty())
            .unwrap_or(row.model.as_str())
            .to_string();
        let lane = row.lane.as_deref().unwrap_or("default").to_string();
        let outcome = row.outcome.clone();
        let status = row
            .status
            .map(|s| s.to_string())
            .unwrap_or_else(|| "0".to_string());

        {
            let mut m = self.inner.lock().expect("telemetry mutex");
            *m.requests
                .entry((provider.clone(), model.clone(), lane.clone(), outcome, status))
                .or_insert(0) += 1;

            if let Some(n) = row.input_tokens {
                if n > 0 {
                    *m.tokens
                        .entry((provider.clone(), model.clone(), "input"))
                        .or_insert(0) += n;
                }
            }
            if let Some(n) = row.output_tokens {
                if n > 0 {
                    *m.tokens
                        .entry((provider.clone(), model.clone(), "output"))
                        .or_insert(0) += n;
                }
            }
            if let Some(n) = row.cache_read_tokens {
                if n > 0 {
                    *m.tokens
                        .entry((provider.clone(), model.clone(), "cache_read"))
                        .or_insert(0) += n;
                }
            }
            if let Some(n) = row.cache_write_tokens {
                if n > 0 {
                    *m.tokens
                        .entry((provider.clone(), model.clone(), "cache_write"))
                        .or_insert(0) += n;
                }
            }
            if let Some(usd) = row.cost_usd {
                if usd.is_finite() && usd > 0.0 {
                    *m.cost_usd.entry((provider, model, lane)).or_insert(0.0) += usd;
                }
            }

            let lat = row.latency_ms as f64;
            m.latency_sum_ms += lat;
            m.latency_count += 1;
            for (idx, bound) in LATENCY_BUCKETS_MS.iter().enumerate() {
                if lat <= *bound {
                    m.latency_buckets[idx] += 1;
                }
            }
        }

        if let Some(tx) = &self.otlp_tx {
            let payload = otlp_payload_for_row(&self.service_name, row);
            if tx.try_send(payload).is_err() {
                self.record_otlp_export("dropped");
            }
        }
    }

    pub fn record_guardrail_event(&self, action: &str, rule: &str) {
        let mut m = self.inner.lock().expect("telemetry mutex");
        *m.guardrails
            .entry((action.to_string(), rule.to_string()))
            .or_insert(0) += 1;
    }

    pub fn record_vk_refusal(&self, code: &str) {
        let mut m = self.inner.lock().expect("telemetry mutex");
        *m.vk_refusals.entry(code.to_string()).or_insert(0) += 1;
    }

    pub fn record_otlp_export(&self, outcome: &'static str) {
        let mut m = self.inner.lock().expect("telemetry mutex");
        *m.otlp_exports.entry(outcome).or_insert(0) += 1;
    }

    /// Render all collected gateway metrics in Prometheus text exposition format 0.0.4.
    pub fn render_prometheus(&self) -> String {
        let m = self.inner.lock().expect("telemetry mutex");
        let mut out = String::with_capacity(2048);

        out.push_str("# HELP vitna_gateway_uptime_seconds Seconds since gateway startup.\n");
        out.push_str("# TYPE vitna_gateway_uptime_seconds gauge\n");
        out.push_str(&format!(
            "vitna_gateway_uptime_seconds {:.3}\n",
            self.started_at.elapsed().as_secs_f64()
        ));

        out.push_str("# HELP vitna_gateway_requests_total Total LLM gateway requests processed.\n");
        out.push_str("# TYPE vitna_gateway_requests_total counter\n");
        for ((provider, model, lane, outcome, status), count) in &m.requests {
            out.push_str(&format!(
                "vitna_gateway_requests_total{{provider=\"{}\",model=\"{}\",lane=\"{}\",outcome=\"{}\",status=\"{}\"}} {}\n",
                escape_prom_label(provider),
                escape_prom_label(model),
                escape_prom_label(lane),
                escape_prom_label(outcome),
                escape_prom_label(status),
                count,
            ));
        }

        out.push_str("# HELP vitna_gateway_tokens_total Total tokens processed by direction.\n");
        out.push_str("# TYPE vitna_gateway_tokens_total counter\n");
        for ((provider, model, direction), count) in &m.tokens {
            out.push_str(&format!(
                "vitna_gateway_tokens_total{{provider=\"{}\",model=\"{}\",direction=\"{}\"}} {}\n",
                escape_prom_label(provider),
                escape_prom_label(model),
                direction,
                count,
            ));
        }

        out.push_str("# HELP vitna_gateway_cost_usd_total Total Witness-priced USD spend.\n");
        out.push_str("# TYPE vitna_gateway_cost_usd_total counter\n");
        for ((provider, model, lane), usd) in &m.cost_usd {
            out.push_str(&format!(
                "vitna_gateway_cost_usd_total{{provider=\"{}\",model=\"{}\",lane=\"{}\"}} {:.8}\n",
                escape_prom_label(provider),
                escape_prom_label(model),
                escape_prom_label(lane),
                usd,
            ));
        }

        out.push_str("# HELP vitna_gateway_request_duration_ms End-to-end gateway request latency in milliseconds.\n");
        out.push_str("# TYPE vitna_gateway_request_duration_ms histogram\n");
        for (idx, bound) in LATENCY_BUCKETS_MS.iter().enumerate() {
            out.push_str(&format!(
                "vitna_gateway_request_duration_ms_bucket{{le=\"{}\"}} {}\n",
                *bound as u64, m.latency_buckets[idx]
            ));
        }
        out.push_str(&format!(
            "vitna_gateway_request_duration_ms_bucket{{le=\"+Inf\"}} {}\n",
            m.latency_count
        ));
        out.push_str(&format!(
            "vitna_gateway_request_duration_ms_sum {:.3}\n",
            m.latency_sum_ms
        ));
        out.push_str(&format!(
            "vitna_gateway_request_duration_ms_count {}\n",
            m.latency_count
        ));

        out.push_str("# HELP vitna_gateway_guardrail_events_total Egress PII and secret guardrail triggers.\n");
        out.push_str("# TYPE vitna_gateway_guardrail_events_total counter\n");
        for ((action, rule), count) in &m.guardrails {
            out.push_str(&format!(
                "vitna_gateway_guardrail_events_total{{action=\"{}\",rule=\"{}\"}} {}\n",
                escape_prom_label(action),
                escape_prom_label(rule),
                count,
            ));
        }

        out.push_str("# HELP vitna_gateway_virtual_key_refusals_total Virtual key admission refusals by error code.\n");
        out.push_str("# TYPE vitna_gateway_virtual_key_refusals_total counter\n");
        for (code, count) in &m.vk_refusals {
            out.push_str(&format!(
                "vitna_gateway_virtual_key_refusals_total{{code=\"{}\"}} {}\n",
                escape_prom_label(code),
                count,
            ));
        }

        out.push_str("# HELP vitna_gateway_otlp_exports_total OTLP HTTP/JSON span export outcomes.\n");
        out.push_str("# TYPE vitna_gateway_otlp_exports_total counter\n");
        for (outcome, count) in &m.otlp_exports {
            out.push_str(&format!(
                "vitna_gateway_otlp_exports_total{{outcome=\"{outcome}\"}} {count}\n"
            ));
        }

        out
    }
}

fn escape_prom_label(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            other => out.push(other),
        }
    }
    out
}

fn kv_string(key: &str, value: &str) -> Value {
    json!({ "key": key, "value": { "stringValue": value } })
}

fn kv_int(key: &str, value: i64) -> Value {
    json!({ "key": key, "value": { "intValue": value.to_string() } })
}

fn kv_double(key: &str, value: f64) -> Value {
    json!({ "key": key, "value": { "doubleValue": value } })
}

/// Build an OpenTelemetry OTLP/HTTP JSON `ExportTraceServiceRequest` for one
/// text-free `LedgerRow`, following OpenTelemetry GenAI semantic conventions
/// (`gen_ai.*`). Never includes prompt or completion content.
pub fn otlp_payload_for_row(service_name: &str, row: &LedgerRow) -> Value {
    let end_nanos: u128 = chrono::DateTime::parse_from_rfc3339(&row.at)
        .ok()
        .and_then(|dt| dt.timestamp_nanos_opt())
        .filter(|n| *n > 0)
        .map(|n| n as u128)
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0)
        });
    let duration_nanos = (row.latency_ms as u128).saturating_mul(1_000_000);
    let start_nanos = end_nanos.saturating_sub(duration_nanos);

    let trace_id = Uuid::new_v4().simple().to_string();
    let span_id_full = Uuid::new_v4().simple().to_string();
    let span_id = &span_id_full[..16];

    let provider = row.provider.as_deref().unwrap_or("unknown");
    let response_model = row
        .sku
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(row.model.as_str());

    let mut attrs = vec![
        kv_string("gen_ai.operation.name", "chat"),
        kv_string("gen_ai.system", provider),
        kv_string("gen_ai.request.model", &row.model),
        kv_string("gen_ai.response.model", response_model),
        kv_string("vitna.serve", &row.serve),
        kv_string("vitna.outcome", &row.outcome),
    ];

    if let Some(lane) = row.lane.as_deref() {
        attrs.push(kv_string("vitna.lane", lane));
    }
    if let Some(status) = row.status {
        attrs.push(kv_int("http.response.status_code", i64::from(status)));
    }
    if let Some(n) = row.input_tokens {
        attrs.push(kv_int("gen_ai.usage.input_tokens", n as i64));
    }
    if let Some(n) = row.output_tokens {
        attrs.push(kv_int("gen_ai.usage.output_tokens", n as i64));
    }
    if let Some(n) = row.cache_read_tokens {
        attrs.push(kv_int("gen_ai.usage.cache_read_input_tokens", n as i64));
    }
    if let Some(n) = row.cache_write_tokens {
        attrs.push(kv_int("gen_ai.usage.cache_creation_input_tokens", n as i64));
    }
    if let Some(usd) = row.cost_usd {
        if usd.is_finite() {
            attrs.push(kv_double("vitna.cost_usd", usd));
        }
    }
    if let Some(agent_id) = row.agent_id.as_deref() {
        attrs.push(kv_string("vitna.agent_id", agent_id));
    }
    if let Some(run_id) = row.run_id.as_deref() {
        attrs.push(kv_string("vitna.run_id", run_id));
    }
    if let Some(req_id) = row.request_id.as_deref() {
        attrs.push(kv_string("vitna.request_id", req_id));
    }

    let status_code = if row.outcome == "ok" { 1 } else { 2 };
    let mut span_status = json!({ "code": status_code });
    if let Some(err) = row.error.as_deref() {
        span_status["message"] = Value::String(err.to_string());
    }

    json!({
        "resourceSpans": [{
            "resource": {
                "attributes": [
                    kv_string("service.name", service_name),
                    kv_string("service.version", env!("CARGO_PKG_VERSION")),
                ]
            },
            "scopeSpans": [{
                "scope": {
                    "name": "vitna-runtime-rs",
                    "version": env!("CARGO_PKG_VERSION"),
                },
                "spans": [{
                    "traceId": trace_id,
                    "spanId": span_id,
                    "name": format!("chat {response_model}"),
                    "kind": 3,
                    "startTimeUnixNano": start_nanos.to_string(),
                    "endTimeUnixNano": end_nanos.to_string(),
                    "attributes": attrs,
                    "status": span_status,
                }]
            }]
        }]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_row() -> LedgerRow {
        LedgerRow {
            at: "2026-12-04T20:00:00.000Z".to_string(),
            model: "auto".to_string(),
            units: 1,
            lane: Some("support".to_string()),
            sku: Some("openai/gpt-4o-mini".to_string()),
            provider: Some("openai".to_string()),
            via: Some("openai".to_string()),
            decision: None,
            policy: Some("pol_123".to_string()),
            policy_age_seconds: Some(12),
            routed: true,
            serve: "primary".to_string(),
            shadow_rule: None,
            shadow_sku: None,
            sellers: None,
            cohort: None,
            outcome: "ok".to_string(),
            status: Some(200),
            latency_ms: 145,
            input_tokens: Some(1200),
            output_tokens: Some(300),
            cache_read_tokens: Some(400),
            cache_write_tokens: None,
            cache_write_5m_tokens: None,
            cache_write_1h_tokens: None,
            request_id: Some("req_1".to_string()),
            agent_id: Some("vk:team-a".to_string()),
            run_id: Some("run_9".to_string()),
            error: None,
            mode: Some("active".to_string()),
            client: None,
            task_class: None,
            difficulty: None,
            precision: None,
            stickiness: None,
            decision_reasons: None,
            features: None,
            cost_usd: Some(0.00036),
        }
    }

    #[test]
    fn otlp_config_parses_base_and_explicit_endpoints_and_headers() {
        let mut env = HashMap::new();
        env.insert(
            "OTEL_EXPORTER_OTLP_ENDPOINT".to_string(),
            "https://otlp.datadoghq.com".to_string(),
        );
        env.insert(
            "OTEL_EXPORTER_OTLP_HEADERS".to_string(),
            "Authorization=Bearer secret, x-team=infra".to_string(),
        );
        env.insert("OTEL_SERVICE_NAME".to_string(), "vitna-prod".to_string());

        let cfg = OtlpConfig::from_env(&env).expect("valid config").expect("present");
        assert_eq!(cfg.traces_endpoint, "https://otlp.datadoghq.com/v1/traces");
        assert_eq!(cfg.service_name, "vitna-prod");
        assert_eq!(
            cfg.headers,
            vec![
                ("Authorization".to_string(), "Bearer secret".to_string()),
                ("x-team".to_string(), "infra".to_string()),
            ]
        );

        let mut bad = HashMap::new();
        bad.insert(
            "OTEL_EXPORTER_OTLP_ENDPOINT".to_string(),
            "ftp://bad.example.com".to_string(),
        );
        assert!(OtlpConfig::from_env(&bad).is_err());
    }

    #[test]
    fn prometheus_exposition_renders_requests_tokens_cost_latency_guardrails_and_vk_refusals() {
        let rec = TelemetryRecorder::new(None, None);
        rec.record_ledger_row(&sample_row());
        rec.record_guardrail_event("redact", "openai_api_key");
        rec.record_vk_refusal("spend_cap_exceeded");

        let body = rec.render_prometheus();
        assert!(body.contains(
            "vitna_gateway_requests_total{provider=\"openai\",model=\"openai/gpt-4o-mini\",lane=\"support\",outcome=\"ok\",status=\"200\"} 1"
        ));
        assert!(body.contains(
            "vitna_gateway_tokens_total{provider=\"openai\",model=\"openai/gpt-4o-mini\",direction=\"input\"} 1200"
        ));
        assert!(body.contains(
            "vitna_gateway_tokens_total{provider=\"openai\",model=\"openai/gpt-4o-mini\",direction=\"cache_read\"} 400"
        ));
        assert!(body.contains(
            "vitna_gateway_cost_usd_total{provider=\"openai\",model=\"openai/gpt-4o-mini\",lane=\"support\"} 0.00036000"
        ));
        assert!(body.contains("vitna_gateway_request_duration_ms_bucket{le=\"100\"} 0"));
        assert!(body.contains("vitna_gateway_request_duration_ms_bucket{le=\"250\"} 1"));
        assert!(body.contains("vitna_gateway_request_duration_ms_count 1"));
        assert!(body.contains(
            "vitna_gateway_guardrail_events_total{action=\"redact\",rule=\"openai_api_key\"} 1"
        ));
        assert!(body.contains(
            "vitna_gateway_virtual_key_refusals_total{code=\"spend_cap_exceeded\"} 1"
        ));
    }

    #[test]
    fn otlp_payload_follows_gen_ai_conventions_and_stays_text_free() {
        let payload = otlp_payload_for_row("vitna-gw", &sample_row());
        let span = &payload["resourceSpans"][0]["scopeSpans"][0]["spans"][0];
        assert_eq!(span["traceId"].as_str().unwrap().len(), 32);
        assert_eq!(span["spanId"].as_str().unwrap().len(), 16);
        assert_eq!(span["name"], "chat openai/gpt-4o-mini");
        assert_eq!(span["status"]["code"], 1);

        let attrs = span["attributes"].as_array().unwrap();
        let find_attr = |k: &str| attrs.iter().find(|a| a["key"] == k).cloned();
        assert_eq!(find_attr("gen_ai.system").unwrap()["value"]["stringValue"], "openai");
        assert_eq!(
            find_attr("gen_ai.usage.input_tokens").unwrap()["value"]["intValue"],
            "1200"
        );
        assert_eq!(
            find_attr("gen_ai.usage.cache_read_input_tokens").unwrap()["value"]["intValue"],
            "400"
        );
        assert!(find_attr("gen_ai.prompt").is_none());
        assert!(find_attr("gen_ai.completion").is_none());
    }
}
