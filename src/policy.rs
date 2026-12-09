use std::collections::HashSet;
use std::fs;
use std::sync::RwLock;

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::crypto::{canonical_json, sha256_hex, trusted_keys, verify_statement};
use crate::default_config::{parse_route_config, validate_config, RouteConfig};

pub const LANE_STATEMENT: &str = "vitna-routing-policy-v1";
pub const LANE_CANONICAL: &str = "policy-json-v4";

pub const AUTO_ROUTE_STATEMENT: &str = "vitna-auto-route-policy-v1";
pub const AUTO_ROUTE_CANONICAL: &str = "auto-route-json-v1";

pub const FALLBACK_MARKER: &str = ">";
pub const RULE_MARKER: &str = "?";
pub const SELLER_MARKER: &str = "@";
pub const BUDGET_MARKER: &str = "~";

pub const MAX_BUDGET_MS: u64 = 2_147_483_647;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LaneFallback {
    pub position: String,
    pub model: String,
    pub provider: String,
    pub openrouter: String,
    pub sku: String,
    pub under: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum LaneRuleValues {
    ContextCharsOver { threshold: i64 },
    TrafficShare { share: i64 },
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LaneRule {
    pub position: String,
    pub mode: String,
    pub kind: String,
    pub params: String,
    pub values: LaneRuleValues,
    pub model: String,
    pub provider: String,
    pub openrouter: String,
    pub sku: String,
    pub under: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct LaneSeller {
    pub position: String,
    pub tag: String,
    pub quantization: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Lane {
    pub alias: String,
    pub model: String,
    pub provider: String,
    pub openrouter: String,
    pub sku: String,
    pub workload: String,
    pub decision: String,
    pub decided: String,
    pub outcome: String,
    pub fallbacks: Vec<LaneFallback>,
    pub rules: Vec<LaneRule>,
    pub sellers: Vec<LaneSeller>,
    pub upstream_timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LanePolicy {
    pub org_id: String,
    pub generated_at: String,
    pub signature: String,
    pub public_key: String,
    pub digest: String,
    pub lanes: Vec<Lane>,
    pub statement: String,
}

#[derive(Debug, Clone)]
pub struct AutoRoutePolicy {
    pub org_id: String,
    pub generated_at: String,
    pub decision_id: String,
    pub mode: String,
    pub raw_config: Value,
    pub config: RouteConfig,
    pub digest: String,
    pub signature: String,
    pub public_key: String,
    pub statement: String,
}

#[derive(Debug, Clone)]
pub enum VerifiedPolicy {
    Lane(LanePolicy),
    AutoRoute(Box<AutoRoutePolicy>),
}

impl VerifiedPolicy {
    pub fn statement_kind(&self) -> &'static str {
        match self {
            VerifiedPolicy::Lane(_) => LANE_STATEMENT,
            VerifiedPolicy::AutoRoute(_) => AUTO_ROUTE_STATEMENT,
        }
    }

    pub fn org_id(&self) -> &str {
        match self {
            VerifiedPolicy::Lane(p) => &p.org_id,
            VerifiedPolicy::AutoRoute(p) => &p.org_id,
        }
    }

    pub fn generated_at(&self) -> &str {
        match self {
            VerifiedPolicy::Lane(p) => &p.generated_at,
            VerifiedPolicy::AutoRoute(p) => &p.generated_at,
        }
    }

    pub fn digest(&self) -> &str {
        match self {
            VerifiedPolicy::Lane(p) => &p.digest,
            VerifiedPolicy::AutoRoute(p) => &p.digest,
        }
    }
}

fn is_valid_alias(alias: &str) -> bool {
    let mut chars = alias.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    first.is_ascii_lowercase()
        && chars.all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

fn is_utc_instant(ts: &str) -> bool {
    let bytes = ts.as_bytes();
    if bytes.len() < 12 || bytes[bytes.len() - 1] != b'Z' {
        return false;
    }
    if bytes[4] != b'-' || bytes[7] != b'-' || bytes[10] != b'T' {
        return false;
    }
    let date_digits = [0, 1, 2, 3, 5, 6, 8, 9];
    if !date_digits.iter().all(|&i| bytes[i].is_ascii_digit()) {
        return false;
    }
    bytes[11..bytes.len() - 1]
        .iter()
        .all(|b| b.is_ascii_digit() || *b == b':' || *b == b'.')
}

fn req_str<'a>(obj: &'a serde_json::Map<String, Value>, key: &str, ctx: &str) -> Result<&'a str, String> {
    match obj.get(key).and_then(Value::as_str) {
        Some(s) if !s.is_empty() => Ok(s),
        _ => Err(format!("{ctx} carries no {key}")),
    }
}

fn opt_str<'a>(obj: &'a serde_json::Map<String, Value>, key: &str, ctx: &str) -> Result<&'a str, String> {
    match obj.get(key).and_then(Value::as_str) {
        Some(s) => Ok(s),
        None => Err(format!("{ctx} names no {key}")),
    }
}

pub fn parse_rule_params(kind: &str, canonical: &str) -> Result<(String, LaneRuleValues), String> {
    let mut parts_map: Vec<(&str, i64)> = Vec::new();
    for part in canonical.split(';') {
        let Some(at) = part.find('=') else {
            return Err(format!("unreadable rule params {canonical:?}"));
        };
        if at == 0 {
            return Err(format!("unreadable rule params {canonical:?}"));
        }
        let k = &part[..at];
        let v_str = &part[at + 1..];
        let v = v_str
            .parse::<i64>()
            .map_err(|_| format!("unreadable rule params {canonical:?}"))?;
        parts_map.push((k, v));
    }

    match kind {
        "context_chars_over" => {
            let mut threshold: Option<i64> = None;
            let mut extras = Vec::new();
            for (k, v) in parts_map {
                if k == "threshold" {
                    threshold = Some(v);
                } else {
                    extras.push(k);
                }
            }
            let Some(t) = threshold else {
                return Err("a context_chars_over rule takes a positive whole threshold in characters".to_string());
            };
            if t <= 0 {
                return Err(format!(
                    "a context_chars_over rule takes a positive whole threshold in characters, not {t}"
                ));
            }
            if !extras.is_empty() {
                extras.sort_unstable();
                return Err(format!(
                    "a context_chars_over rule spends only a threshold; {} means nothing to it",
                    extras.join(", ")
                ));
            }
            Ok((
                format!("threshold={t}"),
                LaneRuleValues::ContextCharsOver { threshold: t },
            ))
        }
        "traffic_share" => {
            let mut share: Option<i64> = None;
            let mut extras = Vec::new();
            for (k, v) in parts_map {
                if k == "share" {
                    share = Some(v);
                } else {
                    extras.push(k);
                }
            }
            let Some(s) = share else {
                return Err("a traffic_share rule takes a whole percentage between 1 and 99".to_string());
            };
            if !(1..=99).contains(&s) {
                return Err(format!(
                    "a traffic_share rule takes a whole percentage between 1 and 99, not {s}"
                ));
            }
            if !extras.is_empty() {
                extras.sort_unstable();
                return Err(format!(
                    "a traffic_share rule spends only a share; {} means nothing to it",
                    extras.join(", ")
                ));
            }
            Ok((format!("share={s}"), LaneRuleValues::TrafficShare { share: s }))
        }
        _ => Err(format!(
            "no rule kind {kind:?}; this policy format carries context_chars_over, traffic_share"
        )),
    }
}

/// Canonical tab/newline body matching `canonicalPolicyBody` in `platform/engine/policy.mjs`.
pub fn canonical_lane_policy_body(lanes: &[Lane]) -> String {
    let mut lines: Vec<String> = Vec::new();
    for lane in lanes {
        lines.push(
            [
                lane.alias.as_str(),
                lane.model.as_str(),
                lane.provider.as_str(),
                lane.openrouter.as_str(),
                lane.sku.as_str(),
                lane.workload.as_str(),
                lane.decision.as_str(),
                lane.decided.as_str(),
                lane.outcome.as_str(),
            ]
            .join("\t"),
        );
        for fb in &lane.fallbacks {
            lines.push(
                [
                    lane.alias.as_str(),
                    FALLBACK_MARKER,
                    fb.position.as_str(),
                    fb.model.as_str(),
                    fb.provider.as_str(),
                    fb.openrouter.as_str(),
                    fb.sku.as_str(),
                    fb.under.as_str(),
                ]
                .join("\t"),
            );
        }
        for rule in &lane.rules {
            lines.push(
                [
                    lane.alias.as_str(),
                    RULE_MARKER,
                    rule.position.as_str(),
                    rule.mode.as_str(),
                    rule.kind.as_str(),
                    rule.params.as_str(),
                    rule.model.as_str(),
                    rule.provider.as_str(),
                    rule.openrouter.as_str(),
                    rule.sku.as_str(),
                    rule.under.as_str(),
                ]
                .join("\t"),
            );
        }
        for seller in &lane.sellers {
            lines.push(
                [
                    lane.alias.as_str(),
                    SELLER_MARKER,
                    seller.position.as_str(),
                    seller.tag.as_str(),
                    seller.quantization.as_str(),
                ]
                .join("\t"),
            );
        }
        if let Some(budget) = lane.upstream_timeout_ms {
            lines.push(format!("{}\t{}\t{}", lane.alias, BUDGET_MARKER, budget));
        }
    }
    lines.join("\n")
}

/// Parse and hash-verify a `vitna-routing-policy-v1` document identically to `parsePolicy`.
pub fn parse_lane_policy(text: &str) -> Result<LanePolicy, String> {
    let doc: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
    let Some(obj) = doc.as_object() else {
        return Err("the file is not a policy document".to_string());
    };
    let statement = obj.get("statement").and_then(Value::as_str);
    if statement != Some(LANE_STATEMENT) {
        return Err(format!(
            "the file states {:?} and this reader reads {LANE_STATEMENT}",
            statement
        ));
    }
    let canonical = obj.get("canonical").and_then(Value::as_str);
    if canonical != Some(LANE_CANONICAL) {
        return Err(format!(
            "the file is {:?} and this reader writes {LANE_CANONICAL}",
            canonical
        ));
    }
    let org = req_str(obj, "org", "the file")?;
    let generated = req_str(obj, "generated", "the file")?;
    let expected_digest = req_str(obj, "digest", "the file")?;
    let signature = req_str(obj, "signature", "the file")?;
    let public_key = req_str(obj, "publicKey", "the file")?;

    if !is_utc_instant(generated) {
        return Err(format!("policyStatement: {generated} is not a UTC instant"));
    }

    let Some(raw_lanes) = obj.get("lanes").and_then(Value::as_array) else {
        return Err("the file carries no lanes, and a policy that routes nothing is not one".to_string());
    };
    if raw_lanes.is_empty() {
        return Err("the file carries no lanes, and a policy that routes nothing is not one".to_string());
    }

    let mut lanes = Vec::with_capacity(raw_lanes.len());
    let mut seen_aliases = HashSet::new();

    for raw_lane in raw_lanes {
        let Some(l) = raw_lane.as_object() else {
            return Err("a lane that is not an object".to_string());
        };
        let alias = req_str(l, "alias", "a lane")?;
        if !is_valid_alias(alias) {
            return Err(format!("{alias:?} is not a lane name"));
        }
        if !seen_aliases.insert(alias.to_string()) {
            return Err(format!(
                "the lane {alias} is carried twice, so a request has two answers"
            ));
        }
        let ctx = format!("lane {alias}");
        let model = req_str(l, "model", &ctx)?;
        let provider = req_str(l, "provider", &ctx)?;
        let openrouter = opt_str(l, "openrouter", &ctx)?;
        let sku = req_str(l, "sku", &ctx)?;
        let workload = req_str(l, "workload", &ctx)?;
        let decision = req_str(l, "decision", &ctx)?;
        let decided = req_str(l, "decided", &ctx)?;
        let outcome = req_str(l, "outcome", &ctx)?;

        let mut fallbacks = Vec::new();
        if let Some(raw_fbs) = l.get("fallbacks") {
            let Some(arr) = raw_fbs.as_array() else {
                return Err(format!(
                    "the lane {alias} carries a fallback chain that is not a list"
                ));
            };
            let mut fb_positions = HashSet::new();
            for raw_fb in arr {
                let Some(fb) = raw_fb.as_object() else {
                    return Err(format!(
                        "the lane {alias} carries a fallback that is not an object"
                    ));
                };
                let fb_ctx = format!("a fallback of {alias}");
                let pos = req_str(fb, "position", &fb_ctx)?;
                if !fb_positions.insert(pos.to_string()) {
                    return Err(format!(
                        "the lane {alias} carries two fallbacks at one position"
                    ));
                }
                fallbacks.push(LaneFallback {
                    position: pos.to_string(),
                    model: req_str(fb, "model", &fb_ctx)?.to_string(),
                    provider: req_str(fb, "provider", &fb_ctx)?.to_string(),
                    openrouter: opt_str(fb, "openrouter", &fb_ctx)?.to_string(),
                    sku: req_str(fb, "sku", &fb_ctx)?.to_string(),
                    under: req_str(fb, "under", &fb_ctx)?.to_string(),
                });
            }
        }

        let mut sellers = Vec::new();
        if let Some(raw_sellers) = l.get("sellers") {
            let Some(arr) = raw_sellers.as_array() else {
                return Err(format!(
                    "the lane {alias} carries a seller set that is not a list"
                ));
            };
            let mut seller_tags = HashSet::new();
            let mut seller_positions = HashSet::new();
            for raw_s in arr {
                let Some(s) = raw_s.as_object() else {
                    return Err(format!(
                        "the lane {alias} carries a seller that is not an object"
                    ));
                };
                let s_ctx = format!("a seller of {alias}");
                let pos = req_str(s, "position", &s_ctx)?;
                let tag = req_str(s, "tag", &s_ctx)?;
                let quant = req_str(s, "quantization", &s_ctx)?;
                if !seller_tags.insert(tag.to_string()) {
                    return Err(format!(
                        "the lane {alias} names one seller twice, so its order is not an order"
                    ));
                }
                if !seller_positions.insert(pos.to_string()) {
                    return Err(format!(
                        "the lane {alias} carries two sellers at one position"
                    ));
                }
                sellers.push(LaneSeller {
                    position: pos.to_string(),
                    tag: tag.to_string(),
                    quantization: quant.to_string(),
                });
            }
            if sellers.len() == 1 {
                return Err(format!(
                    "the lane {alias} carries one seller, which is a pin rather than a rotation"
                ));
            }
        }

        let mut rules = Vec::new();
        if let Some(raw_rules) = l.get("rules") {
            let Some(arr) = raw_rules.as_array() else {
                return Err(format!(
                    "the lane {alias} carries rules that are not a list"
                ));
            };
            let mut rule_positions = HashSet::new();
            for raw_r in arr {
                let Some(r) = raw_r.as_object() else {
                    return Err(format!(
                        "the lane {alias} carries a rule that is not an object"
                    ));
                };
                let r_ctx = format!("a rule of {alias}");
                let pos = req_str(r, "position", &r_ctx)?;
                if !rule_positions.insert(pos.to_string()) {
                    return Err(format!(
                        "the lane {alias} carries two rules at one position"
                    ));
                }
                let mode = req_str(r, "mode", &r_ctx)?;
                if mode != "shadow" && mode != "route" {
                    return Err(format!(
                        "a rule of {alias} carries the mode {mode:?}, which is neither shadow nor route"
                    ));
                }
                let kind = req_str(r, "kind", &r_ctx)?;
                let raw_params = req_str(r, "params", &r_ctx)?;
                let (canonical_params, values) = parse_rule_params(kind, raw_params)
                    .map_err(|e| format!("a rule of {alias} cannot be read: {e}"))?;
                rules.push(LaneRule {
                    position: pos.to_string(),
                    mode: mode.to_string(),
                    kind: kind.to_string(),
                    params: canonical_params,
                    values,
                    model: req_str(r, "model", &r_ctx)?.to_string(),
                    provider: req_str(r, "provider", &r_ctx)?.to_string(),
                    openrouter: opt_str(r, "openrouter", &r_ctx)?.to_string(),
                    sku: req_str(r, "sku", &r_ctx)?.to_string(),
                    under: req_str(r, "under", &r_ctx)?.to_string(),
                });
            }
        }

        let upstream_timeout_ms = match l.get("upstreamTimeoutMs") {
            None => None,
            Some(v) => {
                let Some(n) = v.as_u64() else {
                    return Err(format!(
                        "the lane {alias} carries an upstreamTimeoutMs of {v}, which is not a positive whole number of milliseconds"
                    ));
                };
                if n == 0 {
                    return Err(format!(
                        "the lane {alias} carries an upstreamTimeoutMs of {n}, which is not a positive whole number of milliseconds"
                    ));
                }
                if n > MAX_BUDGET_MS {
                    return Err(format!(
                        "the lane {alias} carries an upstreamTimeoutMs of {n}, which is longer than {MAX_BUDGET_MS}ms, the longest a timer can hold"
                    ));
                }
                Some(n)
            }
        };

        lanes.push(Lane {
            alias: alias.to_string(),
            model: model.to_string(),
            provider: provider.to_string(),
            openrouter: openrouter.to_string(),
            sku: sku.to_string(),
            workload: workload.to_string(),
            decision: decision.to_string(),
            decided: decided.to_string(),
            outcome: outcome.to_string(),
            fallbacks,
            rules,
            sellers,
            upstream_timeout_ms,
        });
    }

    let body = canonical_lane_policy_body(&lanes);
    let digest = sha256_hex(body.as_bytes());
    if digest != expected_digest {
        return Err(format!(
            "the digest field is {expected_digest} and the lanes hash to {digest}"
        ));
    }

    let signed_statement = [
        LANE_STATEMENT,
        org,
        LANE_CANONICAL,
        generated,
        &lanes.len().to_string(),
        &digest,
    ]
    .join("\n");

    Ok(LanePolicy {
        org_id: org.to_string(),
        generated_at: generated.to_string(),
        signature: signature.to_string(),
        public_key: public_key.to_string(),
        digest,
        lanes,
        statement: signed_statement,
    })
}

/// Canonical JSON body for `vitna-auto-route-policy-v1`, stripping transient `digest` and `path`.
pub fn canonical_auto_route_body(config: &Value) -> Result<String, String> {
    if !config.is_object() {
        return Err("canonicalAutoRouteBody: config must be a JSON object".to_string());
    }
    let mut clean = config.clone();
    if let Some(map) = clean.as_object_mut() {
        map.remove("digest");
        map.remove("path");
    }
    Ok(canonical_json(&clean))
}

/// Parse and hash-verify a `vitna-auto-route-policy-v1` document identically to `parseAutoRoutePolicy`.
pub fn parse_auto_route_policy(text: &str) -> Result<AutoRoutePolicy, String> {
    let doc: Value = serde_json::from_str(text).map_err(|e| format!("not JSON: {e}"))?;
    let Some(obj) = doc.as_object() else {
        return Err("the file is not an auto-route policy document".to_string());
    };
    let statement = obj.get("statement").and_then(Value::as_str);
    if statement != Some(AUTO_ROUTE_STATEMENT) {
        return Err(format!(
            "the file states {:?} and this reader reads {AUTO_ROUTE_STATEMENT}",
            statement
        ));
    }
    let canonical = obj.get("canonical").and_then(Value::as_str);
    if canonical != Some(AUTO_ROUTE_CANONICAL) {
        return Err(format!(
            "the file is {:?} and this reader reads {AUTO_ROUTE_CANONICAL}",
            canonical
        ));
    }
    let org = req_str(obj, "org", "the file")?;
    let generated = req_str(obj, "generated", "the file")?;
    let decision = req_str(obj, "decision", "the file")?;
    let mode = req_str(obj, "mode", "the file")?;
    let expected_digest = req_str(obj, "digest", "the file")?;
    let signature = req_str(obj, "signature", "the file")?;
    let public_key = req_str(obj, "publicKey", "the file")?;

    if !is_utc_instant(generated) {
        return Err(format!("autoRouteStatement: {generated} is not a UTC instant"));
    }
    if mode != "shadow" && mode != "route" {
        return Err(format!(
            "the file declares mode {mode:?}, which is neither shadow nor route"
        ));
    }
    let Some(raw_config) = obj.get("config") else {
        return Err("the file carries no config object".to_string());
    };
    let Some(cfg_obj) = raw_config.as_object() else {
        return Err("the file carries no config object".to_string());
    };
    if cfg_obj.get("mode").and_then(Value::as_str) != Some(mode) {
        return Err(format!(
            "the policy header declares mode {:?} while config.mode is {:?}",
            mode,
            cfg_obj.get("mode")
        ));
    }

    let mut clean_config = raw_config.clone();
    if let Some(map) = clean_config.as_object_mut() {
        map.remove("digest");
        map.remove("path");
    }

    let body = canonical_auto_route_body(&clean_config)?;
    let digest = sha256_hex(body.as_bytes());
    if digest != expected_digest {
        return Err(format!(
            "the digest field is {expected_digest} and the config hashes to {digest}"
        ));
    }

    let problems = validate_config(&clean_config);
    if !problems.is_empty() {
        return Err(format!(
            "has invalid route config:\n  - {}",
            problems.join("\n  - ")
        ));
    }
    let config = parse_route_config(&clean_config, None)?;

    let signed_statement = [
        AUTO_ROUTE_STATEMENT,
        org,
        AUTO_ROUTE_CANONICAL,
        generated,
        decision,
        mode,
        &digest,
    ]
    .join("\n");

    Ok(AutoRoutePolicy {
        org_id: org.to_string(),
        generated_at: generated.to_string(),
        decision_id: decision.to_string(),
        mode: mode.to_string(),
        raw_config: clean_config,
        config,
        digest,
        signature: signature.to_string(),
        public_key: public_key.to_string(),
        statement: signed_statement,
    })
}

fn verify_pinned_key_and_sig(
    label: &str,
    pinned_keys_raw: &str,
    policy_pub_key: &str,
    statement: &str,
    signature: &str,
) -> Result<(), String> {
    let trusted = trusted_keys(Some(pinned_keys_raw));
    if trusted.is_empty() {
        return Err(
            "no public key is pinned, so any well-formed file would verify against its own key"
                .to_string(),
        );
    }
    if !trusted.iter().any(|k| k == policy_pub_key) {
        let pins = if trusted.len() == 1 {
            format!("VITNA_PUBLIC_KEY pins {}", trusted[0])
        } else {
            format!(
                "VITNA_PUBLIC_KEY pins {} keys and none of them is it",
                trusted.len()
            )
        };
        return Err(format!(
            "{label} is signed by a key this runtime does not trust. It carries {policy_pub_key} and {pins}"
        ));
    }
    if !verify_statement(statement, signature, policy_pub_key) {
        return Err(format!("{label} has been edited since it was signed"));
    }
    Ok(())
}

/// Verify a `vitna-routing-policy-v1` document offline against `VITNA_PUBLIC_KEY`.
pub fn verify_lane_policy(
    text: &str,
    pinned_keys_raw: &str,
    label: &str,
) -> Result<LanePolicy, String> {
    let policy = parse_lane_policy(text)
        .map_err(|e| format!("{label} is not a policy this runtime can read: {e}"))?;
    verify_pinned_key_and_sig(
        label,
        pinned_keys_raw,
        &policy.public_key,
        &policy.statement,
        &policy.signature,
    )?;
    Ok(policy)
}

/// Verify a `vitna-auto-route-policy-v1` document offline against `VITNA_PUBLIC_KEY`.
pub fn verify_auto_route_policy(
    text: &str,
    pinned_keys_raw: &str,
    label: &str,
) -> Result<AutoRoutePolicy, String> {
    let policy = parse_auto_route_policy(text)
        .map_err(|e| format!("{label} is not an auto-route policy this runtime can read: {e}"))?;
    verify_pinned_key_and_sig(
        label,
        pinned_keys_raw,
        &policy.public_key,
        &policy.statement,
        &policy.signature,
    )?;
    Ok(policy)
}

/// Auto-detect statement type and cryptographically verify either
/// `vitna-routing-policy-v1` or `vitna-auto-route-policy-v1` offline.
pub fn verify_any_policy(
    text: &str,
    pinned_keys_raw: &str,
    label: &str,
) -> Result<VerifiedPolicy, String> {
    let doc: Value = serde_json::from_str(text)
        .map_err(|e| format!("{label} is not a policy this runtime can read: not JSON: {e}"))?;
    let stmt = doc.get("statement").and_then(Value::as_str);
    match stmt {
        Some(LANE_STATEMENT) => Ok(VerifiedPolicy::Lane(verify_lane_policy(
            text,
            pinned_keys_raw,
            label,
        )?)),
        Some(AUTO_ROUTE_STATEMENT) => Ok(VerifiedPolicy::AutoRoute(Box::new(
            verify_auto_route_policy(text, pinned_keys_raw, label)?,
        ))),
        other => Err(format!(
            "{label} carries unsupported statement {:?}; expected {LANE_STATEMENT} or {AUTO_ROUTE_STATEMENT}",
            other
        )),
    }
}

/// Compute policy age in seconds from its `generated` timestamp.
pub fn policy_age_seconds(generated_at: &str, now_ms: i64) -> Option<i64> {
    let parsed = DateTime::parse_from_rfc3339(generated_at).ok()?;
    let gen_ms = parsed.timestamp_millis();
    Some(((now_ms - gen_ms).max(0) + 500) / 1000)
}

#[derive(Debug, Clone)]
pub enum PolicySource {
    File(String),
    Inline { label: String, text: String },
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReloadRejection {
    pub at: String,
    pub reason: String,
}

struct StoreInner {
    held: Option<VerifiedPolicy>,
    loaded_at: Option<String>,
    rejected_reloads: u64,
    last_rejection: Option<ReloadRejection>,
}

/// Fail-static held policy store supporting SIGHUP reload without dropping
/// active verified policy when a reload fails verification.
pub struct PolicyStore {
    source: PolicySource,
    pinned_keys: String,
    inner: RwLock<StoreInner>,
}

impl PolicyStore {
    pub fn new(source: PolicySource, pinned_keys: String) -> Self {
        Self {
            source,
            pinned_keys,
            inner: RwLock::new(StoreInner {
                held: None,
                loaded_at: None,
                rejected_reloads: 0,
                last_rejection: None,
            }),
        }
    }

    pub fn load(&self) -> Result<VerifiedPolicy, String> {
        let (label, text) = match &self.source {
            PolicySource::File(path) => {
                let contents = fs::read_to_string(path)
                    .map_err(|e| format!("cannot read {path}: {e}"))?;
                (path.clone(), contents)
            }
            PolicySource::Inline { label, text } => (label.clone(), text.clone()),
        };

        let verified = verify_any_policy(&text, &self.pinned_keys, &label);
        let mut guard = self.inner.write().expect("policy store lock");
        match verified {
            Ok(policy) => {
                guard.held = Some(policy.clone());
                guard.loaded_at = Some(Utc::now().to_rfc3339());
                Ok(policy)
            }
            Err(reason) => {
                guard.rejected_reloads += 1;
                guard.last_rejection = Some(ReloadRejection {
                    at: Utc::now().to_rfc3339(),
                    reason: reason.clone(),
                });
                Err(reason)
            }
        }
    }

    pub fn policy(&self) -> Option<VerifiedPolicy> {
        self.inner.read().expect("policy store lock").held.clone()
    }

    pub fn rejected_reloads(&self) -> u64 {
        self.inner.read().expect("policy store lock").rejected_reloads
    }

    pub fn last_rejection(&self) -> Option<ReloadRejection> {
        self.inner
            .read()
            .expect("policy store lock")
            .last_rejection
            .clone()
    }

    pub fn loaded_at(&self) -> Option<String> {
        self.inner
            .read()
            .expect("policy store lock")
            .loaded_at
            .clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::encode_spki_public_key;
    use crate::default_config::default_route_config_value;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use base64::Engine;
    use ed25519_dalek::{Signer, SigningKey};
    use serde_json::json;

    #[test]
    fn lane_policy_sign_verify_and_tamper_rejection() {
        let sk = SigningKey::from_bytes(&[11u8; 32]);
        let pk_b64 = encode_spki_public_key(&sk.verifying_key());
        let lane = Lane {
            alias: "chat".to_string(),
            model: "claude-sonnet-5".to_string(),
            provider: "anthropic".to_string(),
            openrouter: "anthropic/claude-sonnet-5".to_string(),
            sku: "anthropic/claude-sonnet-5".to_string(),
            workload: "acme/chat".to_string(),
            decision: "41".to_string(),
            decided: "2026-11-21T11:00:00.000Z".to_string(),
            outcome: "switch".to_string(),
            fallbacks: vec![LaneFallback {
                position: "1".to_string(),
                model: "gpt-6-sol".to_string(),
                provider: "openai".to_string(),
                openrouter: "openai/gpt-6-sol".to_string(),
                sku: "openai/gpt-6-sol".to_string(),
                under: "41".to_string(),
            }],
            rules: vec![LaneRule {
                position: "1".to_string(),
                mode: "route".to_string(),
                kind: "context_chars_over".to_string(),
                params: "threshold=8000".to_string(),
                values: LaneRuleValues::ContextCharsOver { threshold: 8000 },
                model: "gpt-6-luna".to_string(),
                provider: "openai".to_string(),
                openrouter: "openai/gpt-6-luna".to_string(),
                sku: "openai/gpt-6-luna".to_string(),
                under: "41".to_string(),
            }],
            sellers: vec![],
            upstream_timeout_ms: Some(30000),
        };
        let body = canonical_lane_policy_body(&[lane]);
        let digest = sha256_hex(body.as_bytes());
        let generated = "2026-11-21T12:00:00.000Z";
        let stmt = [LANE_STATEMENT, "acme", LANE_CANONICAL, generated, "1", &digest].join("\n");
        let sig_b64 = BASE64.encode(sk.sign(stmt.as_bytes()).to_bytes());

        let doc = json!({
            "statement": LANE_STATEMENT,
            "canonical": LANE_CANONICAL,
            "org": "acme",
            "generated": generated,
            "lanes": [{
                "alias": "chat",
                "model": "claude-sonnet-5",
                "provider": "anthropic",
                "openrouter": "anthropic/claude-sonnet-5",
                "sku": "anthropic/claude-sonnet-5",
                "workload": "acme/chat",
                "decision": "41",
                "decided": "2026-11-21T11:00:00.000Z",
                "outcome": "switch",
                "fallbacks": [{
                    "position": "1",
                    "model": "gpt-6-sol",
                    "provider": "openai",
                    "openrouter": "openai/gpt-6-sol",
                    "sku": "openai/gpt-6-sol",
                    "under": "41"
                }],
                "rules": [{
                    "position": "1",
                    "mode": "route",
                    "kind": "context_chars_over",
                    "params": "threshold=8000",
                    "model": "gpt-6-luna",
                    "provider": "openai",
                    "openrouter": "openai/gpt-6-luna",
                    "sku": "openai/gpt-6-luna",
                    "under": "41"
                }],
                "upstreamTimeoutMs": 30000
            }],
            "digest": digest,
            "signature": sig_b64,
            "publicKey": pk_b64,
        });
        let text = serde_json::to_string_pretty(&doc).unwrap();
        let verified = verify_lane_policy(&text, &pk_b64, "lane.json").expect("valid lane policy");
        assert_eq!(verified.lanes.len(), 1);
        assert_eq!(verified.lanes[0].upstream_timeout_ms, Some(30000));

        // Tamper upstreamTimeoutMs -> rejected
        let mut bad = doc.clone();
        bad["lanes"][0]["upstreamTimeoutMs"] = json!(60000);
        assert!(verify_lane_policy(&bad.to_string(), &pk_b64, "lane.json").is_err());

        // Wrong pinned key -> rejected
        let other = SigningKey::from_bytes(&[99u8; 32]);
        let other_pk = encode_spki_public_key(&other.verifying_key());
        let err = verify_lane_policy(&text, &other_pk, "lane.json").unwrap_err();
        assert!(err.contains("does not trust"));
    }

    #[test]
    fn auto_route_policy_sign_verify_and_cross_statement_rejection() {
        let sk = SigningKey::from_bytes(&[22u8; 32]);
        let pk_b64 = encode_spki_public_key(&sk.verifying_key());
        let mut cfg = default_route_config_value();
        cfg["mode"] = json!("route");
        let body = canonical_auto_route_body(&cfg).unwrap();
        let digest = sha256_hex(body.as_bytes());
        let generated = "2026-11-21T12:00:00.000Z";
        let stmt = [
            AUTO_ROUTE_STATEMENT,
            "acme",
            AUTO_ROUTE_CANONICAL,
            generated,
            "dec-7",
            "route",
            &digest,
        ]
        .join("\n");
        let sig_b64 = BASE64.encode(sk.sign(stmt.as_bytes()).to_bytes());
        let doc = json!({
            "statement": AUTO_ROUTE_STATEMENT,
            "canonical": AUTO_ROUTE_CANONICAL,
            "org": "acme",
            "generated": generated,
            "decision": "dec-7",
            "mode": "route",
            "config": cfg,
            "digest": digest,
            "signature": sig_b64,
            "publicKey": pk_b64,
        });
        let text = doc.to_string();
        let verified = verify_auto_route_policy(&text, &pk_b64, "auto.json").expect("valid auto policy");
        assert_eq!(verified.decision_id, "dec-7");
        assert_eq!(verified.mode, "route");
        // Cross-statement check: lane verifier must reject auto-route doc.
        assert!(verify_lane_policy(&text, &pk_b64, "auto.json").is_err());
    }
}
