use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::process::ExitCode;

use chrono::{DateTime, Utc};
use clap::{Args, Parser, Subcommand};
use serde_json::{json, Value};

use vitna_runtime_rs::crypto::decode_strict_base64;
use vitna_runtime_rs::default_config::{default_route_config_value, parse_route_config};
use vitna_runtime_rs::features::extract_features;
use vitna_runtime_rs::lane::{
    passthrough_route, read_model_field, request_attributes, resolve_lane, LaneRuntimeConfig,
    ModelField,
};
use vitna_runtime_rs::policy::{
    verify_any_policy, PolicySource, VerifiedPolicy, AUTO_ROUTE_STATEMENT, LANE_STATEMENT,
};
use vitna_runtime_rs::route_policy::{attempts_for, decide, parse_constraints, AttemptPlan};
use vitna_runtime_rs::security::parse_allowed_providers;
use vitna_runtime_rs::server::{build_router, GatewayState, ServeOptions, VERSION};

#[derive(Parser, Debug)]
#[command(
    name = "vitna-runtime-rs",
    version = VERSION,
    about = "Single-binary Apache-2.0 Rust gateway data plane for vitna-runtime and vitna-route"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Start the async HTTP gateway serving OpenAI and Anthropic endpoints
    Serve(ServeArgs),
    /// Offline Ed25519 verification for vitna-routing-policy-v1 and vitna-auto-route-policy-v1
    Verify(VerifyArgs),
    /// Evaluate one JSON request locally with full scoring, tier, effort, or lane details
    Explain(ExplainArgs),
}

#[derive(Args, Debug)]
struct ServeArgs {
    /// Path to a signed policy JSON file (vitna-routing-policy-v1 or vitna-auto-route-policy-v1)
    #[arg(long)]
    policy: Option<PathBuf>,

    /// Path to an unsigned router JSON config (shadow mode only)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Pinned Ed25519 SPKI DER base64 public key(s), comma separated
    #[arg(long = "public-key")]
    public_key: Option<String>,

    /// Instant rollback: force shadow serving without re-signing or editing policy files
    #[arg(long)]
    shadow: bool,

    /// Bind host (default: VITNA_HOST or 127.0.0.1)
    #[arg(long)]
    host: Option<String>,

    /// Bind port (default: VITNA_PORT or 8787)
    #[arg(long)]
    port: Option<u16>,

    /// Optional data directory for daily JSONL ledger and HMAC hash key
    #[arg(long)]
    data: Option<PathBuf>,

    /// Path to append-only text-free JSONL ledger (overrides VITNA_LEDGER)
    #[arg(long)]
    ledger: Option<PathBuf>,
}

#[derive(Args, Debug)]
struct VerifyArgs {
    /// Path to signed policy file (falls back to VITNA_ROUTE_POLICY / VITNA_POLICY)
    #[arg(long)]
    policy: Option<PathBuf>,

    /// Pinned Ed25519 SPKI DER base64 public key(s), comma separated
    #[arg(long = "public-key")]
    public_key: Option<String>,

    /// Assert policy org matches this slug
    #[arg(long)]
    org: Option<String>,

    /// Assert auto-route policy decision id matches this value
    #[arg(long)]
    decision: Option<String>,

    /// Assert auto-route policy mode matches shadow or route
    #[arg(long = "require-mode")]
    require_mode: Option<String>,

    /// Fail if policy generated timestamp is older than N hours
    #[arg(long = "max-age-hours")]
    max_age_hours: Option<f64>,

    /// Emit machine-readable JSON output
    #[arg(long)]
    json: bool,
}

#[derive(Args, Debug)]
struct ExplainArgs {
    /// Path to signed policy JSON file
    #[arg(long)]
    policy: Option<PathBuf>,

    /// Path to unsigned router JSON config (shadow mode only)
    #[arg(long)]
    config: Option<PathBuf>,

    /// Pinned Ed25519 SPKI DER base64 public key(s), comma separated
    #[arg(long = "public-key")]
    public_key: Option<String>,

    /// Force shadow mode for explanation
    #[arg(long)]
    shadow: bool,

    /// Emit machine-readable JSON output
    #[arg(long)]
    json: bool,

    /// Request JSON file path (reads stdin if omitted)
    file: Option<PathBuf>,
}

fn collect_env() -> HashMap<String, String> {
    std::env::vars().collect()
}

fn resolve_policy_source(
    flag_policy: Option<&PathBuf>,
    env: &HashMap<String, String>,
) -> Result<Option<PolicySource>, String> {
    if let Some(p) = flag_policy {
        return Ok(Some(PolicySource::File(p.display().to_string())));
    }

    let route_path = env
        .get("VITNA_ROUTE_POLICY")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let route_b64 = env
        .get("VITNA_ROUTE_POLICY_B64")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    if route_path.is_some() && route_b64.is_some() {
        return Err(
            "VITNA_ROUTE_POLICY and VITNA_ROUTE_POLICY_B64 are both set, so there are two answers to which policy to serve."
                .to_string(),
        );
    }
    if let Some(p) = route_path {
        return Ok(Some(PolicySource::File(p.to_string())));
    }
    if let Some(b64) = route_b64 {
        let decoded = decode_strict_base64(b64, "VITNA_ROUTE_POLICY_B64")?;
        return Ok(Some(PolicySource::Inline {
            label: "VITNA_ROUTE_POLICY_B64".to_string(),
            text: decoded,
        }));
    }

    let lane_path = env
        .get("VITNA_POLICY")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    let lane_b64 = env
        .get("VITNA_POLICY_B64")
        .map(|s| s.trim())
        .filter(|s| !s.is_empty());
    if lane_path.is_some() && lane_b64.is_some() {
        return Err(
            "VITNA_POLICY and VITNA_POLICY_B64 are both set, so there are two answers to which document to serve."
                .to_string(),
        );
    }
    if let Some(p) = lane_path {
        return Ok(Some(PolicySource::File(p.to_string())));
    }
    if let Some(b64) = lane_b64 {
        let decoded = decode_strict_base64(b64, "VITNA_POLICY_B64")?;
        return Ok(Some(PolicySource::Inline {
            label: "VITNA_POLICY_B64".to_string(),
            text: decoded,
        }));
    }

    Ok(None)
}

fn read_policy_source_text(src: &PolicySource) -> Result<(String, String), String> {
    match src {
        PolicySource::File(path) => {
            let text = fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
            Ok((path.clone(), text))
        }
        PolicySource::Inline { label, text } => Ok((label.clone(), text.clone())),
    }
}

fn run_verify(args: VerifyArgs, env: &HashMap<String, String>) -> ExitCode {
    let source = match resolve_policy_source(args.policy.as_ref(), env) {
        Ok(Some(s)) => s,
        Ok(None) => {
            let msg =
                "Pass --policy <file> or set VITNA_ROUTE_POLICY / VITNA_POLICY (or *_B64).";
            emit_verify_err(args.json, "missing_policy", msg);
            return ExitCode::from(2);
        }
        Err(reason) => {
            emit_verify_err(args.json, "ambiguous_policy_source", &reason);
            return ExitCode::from(2);
        }
    };

    let pinned_key = args
        .public_key
        .or_else(|| env.get("VITNA_PUBLIC_KEY").cloned())
        .unwrap_or_default();
    if pinned_key.trim().is_empty() {
        let msg = "Pass --public-key <base64-spki> or set VITNA_PUBLIC_KEY.";
        emit_verify_err(args.json, "missing_public_key", msg);
        return ExitCode::from(2);
    }

    if let Some(req_mode) = &args.require_mode {
        if req_mode != "shadow" && req_mode != "route" {
            let msg = format!("--require-mode must be shadow or route, not {req_mode:?}");
            emit_verify_err(args.json, "invalid_flag", &msg);
            return ExitCode::from(2);
        }
    }
    if let Some(max_h) = args.max_age_hours {
        if !max_h.is_finite() || max_h <= 0.0 {
            let msg = format!("--max-age-hours must be a positive number, not {max_h}");
            emit_verify_err(args.json, "invalid_flag", &msg);
            return ExitCode::from(2);
        }
    }

    let (label, text) = match read_policy_source_text(&source) {
        Ok(v) => v,
        Err(reason) => {
            emit_verify_err(args.json, "invalid_policy", &reason);
            return ExitCode::from(3);
        }
    };

    let verified = match verify_any_policy(&text, &pinned_key, &label) {
        Ok(v) => v,
        Err(reason) => {
            emit_verify_err(args.json, "invalid_policy", &reason);
            return ExitCode::from(3);
        }
    };

    let mut violations: Vec<Value> = Vec::new();
    if let Some(expected_org) = &args.org {
        if verified.org_id() != expected_org {
            violations.push(json!({
                "code": "org_mismatch",
                "message": format!("Policy org is {:?}, expected {:?}.", verified.org_id(), expected_org)
            }));
        }
    }

    if let Some(max_h) = args.max_age_hours {
        if let Ok(gen_dt) = DateTime::parse_from_rfc3339(verified.generated_at()) {
            let age_ms = (Utc::now().timestamp_millis() - gen_dt.timestamp_millis()).max(0);
            if (age_ms as f64) > max_h * 3_600_000.0 {
                let hours = ((age_ms as f64 / 3_600_000.0) * 100.0).round() / 100.0;
                violations.push(json!({
                    "code": "stale_policy",
                    "message": format!("Policy generated at {} is {}h old, exceeding --max-age-hours {}.", verified.generated_at(), hours, max_h)
                }));
            }
        }
    }

    match &verified {
        VerifiedPolicy::AutoRoute(ap) => {
            if let Some(expected_dec) = &args.decision {
                if &ap.decision_id != expected_dec {
                    violations.push(json!({
                        "code": "decision_mismatch",
                        "message": format!("Policy decision is {:?}, expected {:?}.", ap.decision_id, expected_dec)
                    }));
                }
            }
            if let Some(req_mode) = &args.require_mode {
                if &ap.mode != req_mode {
                    violations.push(json!({
                        "code": "mode_mismatch",
                        "message": format!("Policy mode is {:?}, expected {:?}.", ap.mode, req_mode)
                    }));
                }
            }
        }
        VerifiedPolicy::Lane(_) => {
            if args.require_mode.is_some() {
                violations.push(json!({
                    "code": "mode_mismatch",
                    "message": format!("--require-mode applies to {AUTO_ROUTE_STATEMENT}, but file is {LANE_STATEMENT}.")
                }));
            }
            if args.decision.is_some() {
                violations.push(json!({
                    "code": "decision_mismatch",
                    "message": format!("--decision applies to {AUTO_ROUTE_STATEMENT}, but file is {LANE_STATEMENT}.")
                }));
            }
        }
    }

    if !violations.is_empty() {
        let reason = violations
            .iter()
            .filter_map(|v| v.get("message").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("; ");
        if args.json {
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "ok": false,
                    "exitCode": 3,
                    "reason": reason,
                    "violations": violations
                }))
                .unwrap()
            );
        } else {
            for v in &violations {
                eprintln!(
                    "FAILED [{}]: {}",
                    v["code"].as_str().unwrap_or("violation"),
                    v["message"].as_str().unwrap_or("")
                );
            }
        }
        return ExitCode::from(3);
    }

    match verified {
        VerifiedPolicy::AutoRoute(ap) => {
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "exitCode": 0,
                        "statement": AUTO_ROUTE_STATEMENT,
                        "org": ap.org_id,
                        "decision": ap.decision_id,
                        "mode": ap.mode,
                        "generated": ap.generated_at,
                        "digest": ap.digest,
                        "configDigest": ap.config.digest,
                        "violations": []
                    }))
                    .unwrap()
                );
            } else {
                println!(
                    "verified   statement={} org={} decision={} mode={} generated={} digest={}",
                    AUTO_ROUTE_STATEMENT, ap.org_id, ap.decision_id, ap.mode, ap.generated_at, ap.digest
                );
            }
        }
        VerifiedPolicy::Lane(lp) => {
            if args.json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&json!({
                        "ok": true,
                        "exitCode": 0,
                        "statement": LANE_STATEMENT,
                        "org": lp.org_id,
                        "lanes": lp.lanes.len(),
                        "generated": lp.generated_at,
                        "digest": lp.digest,
                        "violations": []
                    }))
                    .unwrap()
                );
            } else {
                println!(
                    "verified   statement={} org={} lanes={} generated={} digest={}",
                    LANE_STATEMENT,
                    lp.org_id,
                    lp.lanes.len(),
                    lp.generated_at,
                    lp.digest
                );
            }
        }
    }

    ExitCode::SUCCESS
}

fn emit_verify_err(as_json: bool, code: &str, reason: &str) {
    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "ok": false,
                "reason": reason,
                "violations": [{ "code": code, "message": reason }]
            }))
            .unwrap()
        );
    } else {
        eprintln!("FAILED [{code}]: {reason}");
    }
}

fn run_explain(args: ExplainArgs, env: &HashMap<String, String>) -> ExitCode {
    if args.policy.is_some() && args.config.is_some() {
        eprintln!("vitna-runtime-rs: Pass either --policy <signed.json> or --config <raw.json>, not both.");
        return ExitCode::from(2);
    }
    let policy_src = match resolve_policy_source(args.policy.as_ref(), env) {
        Ok(s) => s,
        Err(reason) => {
            eprintln!("vitna-runtime-rs: {reason}");
            return ExitCode::from(2);
        }
    };

    let req_text = match &args.file {
        Some(path) => match fs::read_to_string(path) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("vitna-runtime-rs: cannot read {}: {e}", path.display());
                return ExitCode::from(1);
            }
        },
        None => {
            let mut buf = String::new();
            if let Err(e) = std::io::stdin().read_to_string(&mut buf) {
                eprintln!("vitna-runtime-rs: cannot read stdin: {e}");
                return ExitCode::from(1);
            }
            buf
        }
    };

    let body: Value = match serde_json::from_str(&req_text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("vitna-runtime-rs: cannot read a JSON request: {e}");
            return ExitCode::from(1);
        }
    };

    let allow = parse_allowed_providers(env.get("VITNA_ALLOW_PROVIDERS").map(String::as_str));

    if let Some(src) = policy_src {
        let pinned_key = args
            .public_key
            .or_else(|| env.get("VITNA_PUBLIC_KEY").cloned())
            .unwrap_or_default();
        if pinned_key.trim().is_empty() {
            eprintln!("vitna-runtime-rs: VITNA_PUBLIC_KEY (or --public-key) is required to verify a signed policy.");
            return ExitCode::from(2);
        }
        let (label, text) = match read_policy_source_text(&src) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("vitna-runtime-rs: {e}");
                return ExitCode::from(3);
            }
        };
        let verified = match verify_any_policy(&text, &pinned_key, &label) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("vitna-runtime-rs: {e}");
                return ExitCode::from(3);
            }
        };

        match verified {
            VerifiedPolicy::Lane(lp) => {
                let lane_cfg = match LaneRuntimeConfig::from_env(env, allow) {
                    Ok(c) => c,
                    Err(errs) => {
                        eprintln!("vitna-runtime-rs: {}", errs.join("; "));
                        return ExitCode::from(2);
                    }
                };
                let attrs = request_attributes(&body, None);
                match read_model_field(body.get("model").and_then(Value::as_str)) {
                    ModelField::Lane(alias) => match resolve_lane(&lp, &alias, &lane_cfg, Some(&attrs)) {
                        Ok(res) => {
                            if args.json {
                                println!(
                                    "{}",
                                    serde_json::to_string_pretty(&json!({
                                        "mode": "policy",
                                        "policy": lp.digest,
                                        "org": lp.org_id,
                                        "lane": alias,
                                        "attempts": res.attempts,
                                        "unreachable": res.unreachable,
                                        "shadow": res.shadow,
                                        "attributes": attrs
                                    }))
                                    .unwrap()
                                );
                            } else {
                                let first = &res.attempts[0];
                                println!(
                                    "lane {} -> {} via {} ({}) under decision {}",
                                    alias, first.model, first.via, first.serve, first.decision
                                );
                            }
                            return ExitCode::SUCCESS;
                        }
                        Err(e) => {
                            eprintln!("vitna-runtime-rs: {}", e.reason);
                            return ExitCode::from(1);
                        }
                    },
                    ModelField::Passthrough(m) => {
                        let route = passthrough_route(&lane_cfg);
                        if args.json {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&json!({
                                    "mode": "policy",
                                    "policy": lp.digest,
                                    "kind": "passthrough",
                                    "model": m,
                                    "route": route.ok().map(|(v, p)| json!({"via": v, "provider": p})),
                                    "attributes": attrs
                                }))
                                .unwrap()
                            );
                        } else {
                            println!("passthrough {m}");
                        }
                        return ExitCode::SUCCESS;
                    }
                    ModelField::Refusal(r) => {
                        eprintln!("vitna-runtime-rs: {r}");
                        return ExitCode::from(1);
                    }
                }
            }
            VerifiedPolicy::AutoRoute(ap) => {
                let mut cfg = ap.config.clone();
                if args.shadow {
                    cfg.mode = "shadow".to_string();
                }
                return print_auto_explain(
                    &cfg,
                    &body,
                    allow.as_deref(),
                    Some(ap.digest.as_str()),
                    Some(ap.decision_id.as_str()),
                    args.json,
                );
            }
        }
    }

    let raw_cfg = match args
        .config
        .as_ref()
        .cloned()
        .or_else(|| {
            env.get("VITNA_ROUTE_CONFIG")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        }) {
        Some(path) => match fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|s| serde_json::from_str::<Value>(&s).map_err(|e| e.to_string()))
        {
            Ok(v) => v,
            Err(e) => {
                eprintln!("vitna-runtime-rs: cannot read config {}: {e}", path.display());
                return ExitCode::from(2);
            }
        },
        None => default_route_config_value(),
    };
    let mode_override = if args.shadow { Some("shadow") } else { None };
    let cfg = match parse_route_config(&raw_cfg, mode_override) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("vitna-runtime-rs: {e}");
            return ExitCode::from(2);
        }
    };

    print_auto_explain(&cfg, &body, allow.as_deref(), None, None, args.json)
}

fn print_auto_explain(
    cfg: &vitna_runtime_rs::default_config::RouteConfig,
    body: &Value,
    allow: Option<&[String]>,
    policy_digest: Option<&str>,
    policy_decision: Option<&str>,
    as_json: bool,
) -> ExitCode {
    let constraints = match parse_constraints(body.get("router"), cfg) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("vitna-runtime-rs: {e}");
            return ExitCode::from(1);
        }
    };
    let features = extract_features(body);
    let now_ms = Utc::now().timestamp_millis();
    let decision = decide(&features, cfg, &constraints, None, now_ms, allow);

    if as_json {
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "mode": cfg.mode,
                "policy": policy_digest,
                "policyDecision": policy_decision,
                "decision": {
                    "ok": decision.ok,
                    "scores": decision.scores,
                    "difficulty": decision.difficulty,
                    "needs": decision.needs,
                    "fresh": decision.fresh,
                    "final": decision.final_pick,
                    "stickiness": decision.stickiness,
                    "estimate": decision.estimate,
                    "reasons": decision.reasons,
                    "error": decision.error,
                },
                "features": features,
            }))
            .unwrap()
        );
        return ExitCode::SUCCESS;
    }

    let s = &decision.scores;
    let adj = if decision.difficulty != s.difficulty {
        format!(" (adjusted {})", decision.difficulty)
    } else {
        String::new()
    };
    println!(
        "class {}   difficulty {}{}   precision {}   basis {}",
        s.task_class, s.difficulty, adj, s.precision, s.basis
    );
    let score_reasons: Vec<String> = s
        .reasons
        .iter()
        .map(|r| format!("{} {}{}", r.id, if r.points > 0.0 { "+" } else { "" }, r.points))
        .collect();
    println!("  {}", score_reasons.join(", "));
    if !s.precision_reasons.is_empty() {
        let pr: Vec<String> = s
            .precision_reasons
            .iter()
            .map(|r| format!("{} +{}", r.id, r.points))
            .collect();
        println!("  precision: {}", pr.join(", "));
    }
    if let Some(fp) = &decision.final_pick {
        println!(
            "decision {} effort {} (tier {})",
            fp.model,
            fp.effort.as_deref().unwrap_or("none"),
            fp.tier
        );
        for r in &decision.reasons {
            println!("  {r}");
        }
        let atts = attempts_for(
            cfg,
            &AttemptPlan {
                model: fp.model.clone(),
                effort: fp.effort.clone(),
            },
            &features,
            &decision.needs,
            &constraints,
            allow,
        );
        let chain: Vec<String> = atts
            .iter()
            .map(|a| format!("{}/{}", a.model, a.effort.as_deref().unwrap_or("none")))
            .collect();
        println!("attempts {}", chain.join(" -> "));
        if let Some(est) = &decision.estimate {
            println!(
                "estimate ~{} output tokens, ~${:.5} this turn (cold)",
                est.output_tokens, est.turn_usd
            );
        }
    } else {
        println!(
            "no decision: {}",
            decision.error.as_deref().unwrap_or("unknown")
        );
    }

    ExitCode::SUCCESS
}

async fn run_serve(args: ServeArgs, env: HashMap<String, String>) -> ExitCode {
    let policy_source = match resolve_policy_source(args.policy.as_ref(), &env) {
        Ok(s) => s,
        Err(reason) => {
            eprintln!("vitna-runtime-rs: {reason}");
            return ExitCode::from(1);
        }
    };
    let config_path = args.config.or_else(|| {
        if policy_source.is_none() {
            env.get("VITNA_ROUTE_CONFIG")
                .map(|s| s.trim())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from)
        } else {
            None
        }
    });
    let data_dir = args.data.or_else(|| {
        env.get("VITNA_ROUTE_DATA_DIR")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });

    let opts = ServeOptions {
        policy_source,
        public_key: args.public_key,
        config_path,
        force_shadow: args.shadow,
        host: args.host,
        port: args.port,
        data_dir,
        ledger_path: args.ledger,
        env,
    };

    let state = match GatewayState::build(opts) {
        Ok(s) => s,
        Err(reason) => {
            eprintln!("vitna-runtime-rs: {reason}");
            return ExitCode::from(1);
        }
    };

    let addr_str = if state.host.contains(':') && !state.host.starts_with('[') {
        format!("[{}]:{}", state.host, state.port)
    } else {
        format!("{}:{}", state.host, state.port)
    };
    let listener = match tokio::net::TcpListener::bind(&addr_str).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("vitna-runtime-rs: failed to bind {addr_str}: {e}");
            return ExitCode::from(1);
        }
    };
    let local_addr: SocketAddr = match listener.local_addr() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("vitna-runtime-rs: failed to inspect bound address: {e}");
            return ExitCode::from(1);
        }
    };

    // On Unix, wire SIGHUP for fail-static policy reload.
    #[cfg(unix)]
    if let Some(store) = state.policy_store() {
        tokio::spawn(async move {
            use tokio::signal::unix::{signal, SignalKind};
            if let Ok(mut hup) = signal(SignalKind::hangup()) {
                while hup.recv().await.is_some() {
                    match store.load() {
                        Ok(p) => {
                            println!(
                                "vitna-runtime-rs: reloaded {} policy digest={}",
                                p.statement_kind(),
                                p.digest()
                            );
                        }
                        Err(reason) => {
                            eprintln!(
                                "vitna-runtime-rs: policy reload refused and active policy stands: {reason}"
                            );
                        }
                    }
                }
            }
        });
    }

    println!(
        "vitna-runtime-rs {} listening on http://{}",
        VERSION, local_addr
    );

    let router = build_router(state);
    let server = axum::serve(listener, router).with_graceful_shutdown(async {
        let _ = tokio::signal::ctrl_c().await;
    });

    if let Err(e) = server.await {
        eprintln!("vitna-runtime-rs: server error: {e}");
        return ExitCode::from(1);
    }

    ExitCode::SUCCESS
}

#[tokio::main]
async fn main() -> ExitCode {
    let cli = Cli::parse();
    let env = collect_env();
    match cli.command {
        Commands::Verify(args) => run_verify(args, &env),
        Commands::Explain(args) => run_explain(args, &env),
        Commands::Serve(args) => run_serve(args, env).await,
    }
}
