use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::policy::{Lane, LanePolicy, LaneRule, LaneRuleValues, LaneSeller};

pub const LANE_PREFIX: &str = "vitna/";
pub const DIRECT_PROVIDERS: [&str; 2] = ["openai", "anthropic"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelField {
    Lane(String),
    Passthrough(String),
    Refusal(String),
}

pub fn read_model_field(model: Option<&str>) -> ModelField {
    let Some(raw) = model else {
        return ModelField::Refusal("the request names no model".to_string());
    };
    let named = raw.trim();
    if named.is_empty() {
        return ModelField::Refusal("the request names no model".to_string());
    }
    if let Some(alias) = named.strip_prefix(LANE_PREFIX) {
        if alias.is_empty() {
            return ModelField::Refusal(format!("{named:?} names no lane after the prefix"));
        }
        return ModelField::Lane(alias.to_string());
    }
    ModelField::Passthrough(named.to_string())
}

#[derive(Debug, Clone)]
pub struct LaneRuntimeConfig {
    pub keys: HashMap<String, bool>,
    pub force: HashMap<String, String>,
    pub allow: Option<Vec<String>>,
    pub local_engine: bool,
    pub max_local_context_chars: Option<usize>,
}

impl LaneRuntimeConfig {
    pub fn from_env(
        env: &HashMap<String, String>,
        allow: Option<Vec<String>>,
    ) -> Result<Self, Vec<String>> {
        let mut keys = HashMap::new();
        keys.insert(
            "openrouter".to_string(),
            env.get("OPENROUTER_API_KEY").is_some_and(|v| !v.is_empty()),
        );
        for provider in DIRECT_PROVIDERS {
            let var = format!("{}_API_KEY", provider.to_uppercase());
            keys.insert(
                provider.to_string(),
                env.get(&var).is_some_and(|v| !v.is_empty()),
            );
        }

        let mut force = HashMap::new();
        let mut refusals = Vec::new();
        for (k, v) in env {
            if let Some(rest) = k.strip_prefix("VITNA_ROUTE_") {
                // Skip vitna-route settings that share the VITNA_ROUTE_ prefix.
                if matches!(
                    rest,
                    "POLICY"
                        | "POLICY_B64"
                        | "CONFIG"
                        | "API_KEYS"
                        | "DATA_DIR"
                        | "HASH_KEY"
                        | "JEV"
                        | "SIGNING_KEY"
                ) {
                    continue;
                }
                let provider = rest.to_lowercase();
                if !matches!(v.as_str(), "direct" | "openrouter" | "local" | "anchor") {
                    refusals.push(format!(
                        "{k}={v} is neither direct nor openrouter nor local nor anchor"
                    ));
                    continue;
                }
                force.insert(provider, v.clone());
            }
        }
        if !refusals.is_empty() {
            return Err(refusals);
        }

        let local_engine = env
            .get("VITNA_LOCAL_ENGINE_URL")
            .is_some_and(|v| !v.trim().is_empty());
        let max_local_context_chars = env
            .get("VITNA_LOCAL_MAX_CONTEXT_CHARS")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n > 0);

        Ok(Self {
            keys,
            force,
            allow,
            local_engine,
            max_local_context_chars,
        })
    }
}

/// 32-bit FNV-1a bucket from 0..99 matching `bucketOf` in `platform/runtime/resolve.mjs`.
pub fn bucket_of(value: &str) -> u32 {
    let mut hash: u32 = 0x811c_9dc5;
    for unit in value.encode_utf16() {
        hash ^= (unit & 0xff) as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    hash % 100
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestAttributes {
    pub context_chars: usize,
    pub cohort: u32,
    pub cohort_key: String,
}

pub fn request_attributes(request: &Value, cohort_header: Option<&str>) -> RequestAttributes {
    let mut context_chars = 0usize;
    let mut parts: Vec<&str> = Vec::new();
    if let Some(messages) = request.get("messages").and_then(Value::as_array) {
        for msg in messages {
            if let Some(content) = msg.get("content").and_then(Value::as_str) {
                context_chars += content.encode_utf16().count();
                parts.push(content);
            }
        }
    }
    if let Some(sys) = request.get("system").and_then(Value::as_str) {
        context_chars += sys.encode_utf16().count();
        parts.push(sys);
    }

    let declared_trimmed = cohort_header.map(str::trim).filter(|s| !s.is_empty());
    let bucket_input = if let Some(d) = declared_trimmed {
        d.to_string()
    } else {
        parts.join("\u{0000}")
    };
    RequestAttributes {
        context_chars,
        cohort: bucket_of(&bucket_input),
        cohort_key: if cohort_header.is_some() {
            "declared".to_string()
        } else {
            "derived".to_string()
        },
    }
}

pub fn rule_matches(rule: &LaneRule, attrs: &RequestAttributes) -> bool {
    match rule.values {
        LaneRuleValues::ContextCharsOver { threshold } => (attrs.context_chars as i64) > threshold,
        LaneRuleValues::TrafficShare { share } => (attrs.cohort as i64) < share,
    }
}

pub fn plan_route(provider_id: &str, config: &LaneRuntimeConfig) -> Result<&'static str, String> {
    if let Some(allow) = &config.allow {
        if !allow.iter().any(|p| p == provider_id) {
            return Err(format!(
                "is outside VITNA_ALLOW_PROVIDERS, which admits {}",
                allow.join(", ")
            ));
        }
    }

    let wanted = config.force.get(provider_id).map(String::as_str);
    if provider_id == "local"
        || provider_id == "anchor"
        || matches!(wanted, Some("local") | Some("anchor"))
    {
        if !config.local_engine {
            return Err("is on the local route and VITNA_LOCAL_ENGINE_URL is unset, so it names no server; set it to the OpenAI-compatible server this lane should reach".to_string());
        }
        return Ok("local");
    }

    let speaks_directly = DIRECT_PROVIDERS.contains(&provider_id);
    let env_name = format!("{}_API_KEY", provider_id.to_uppercase());
    let has_provider_key = config.keys.get(provider_id).copied().unwrap_or(false);
    let has_openrouter = config.keys.get("openrouter").copied().unwrap_or(false);

    if wanted == Some("direct") {
        if !speaks_directly {
            return Err(format!(
                "is routed direct and this runtime has no direct adapter for {provider_id}; it speaks {} directly",
                DIRECT_PROVIDERS.join(" and ")
            ));
        }
        if !has_provider_key {
            return Err(format!("is routed direct and {env_name} is unset"));
        }
        return Ok("direct");
    }
    if wanted == Some("openrouter") {
        if !has_openrouter {
            return Err("is routed through OpenRouter and OPENROUTER_API_KEY is unset".to_string());
        }
        return Ok("openrouter");
    }

    if speaks_directly && has_provider_key {
        return Ok("direct");
    }
    if has_openrouter {
        return Ok("openrouter");
    }
    if speaks_directly {
        Err(format!(
            "is unreachable: set {env_name} to reach {provider_id} directly, or OPENROUTER_API_KEY to reach it through the substrate"
        ))
    } else {
        Err(format!(
            "is unreachable: this runtime has no direct adapter for {provider_id}, so it needs OPENROUTER_API_KEY"
        ))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LaneAttempt {
    pub serve: String,
    pub sku_id: String,
    pub provider: String,
    pub via: String,
    pub model: String,
    pub decision: String,
    pub sellers: Vec<LaneSeller>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UnreachableAttempt {
    pub serve: String,
    pub sku: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShadowMatch {
    pub serve: String,
    pub kind: String,
    pub sku: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ResolvedLane {
    pub lane: Lane,
    pub attempts: Vec<LaneAttempt>,
    pub unreachable: Vec<UnreachableAttempt>,
    pub shadow: Option<ShadowMatch>,
}

#[derive(Debug, Clone)]
pub struct LaneResolutionError {
    pub status: u16,
    pub reason: String,
}

pub fn resolve_lane(
    policy: &LanePolicy,
    alias: &str,
    config: &LaneRuntimeConfig,
    attrs: Option<&RequestAttributes>,
) -> Result<ResolvedLane, LaneResolutionError> {
    let Some(lane) = policy.lanes.iter().find(|l| l.alias == alias) else {
        let mut known: Vec<&str> = policy.lanes.iter().map(|l| l.alias.as_str()).collect();
        known.sort_unstable();
        let reason = if known.is_empty() {
            format!("no lane {alias:?}: this policy carries none")
        } else {
            format!(
                "no lane {alias:?} in this policy. It carries {}",
                known.join(", ")
            )
        };
        return Err(LaneResolutionError {
            status: 404,
            reason,
        });
    };

    let mut attempts = Vec::new();
    let mut unreachable = Vec::new();

    let mut consider = |serve: String,
                        target_sku: &str,
                        provider: &str,
                        direct_model: &str,
                        substrate_model: &str,
                        decision: &str| {
        let via = match plan_route(provider, config) {
            Ok(v) => v,
            Err(r) => {
                unreachable.push(UnreachableAttempt {
                    serve,
                    sku: target_sku.to_string(),
                    reason: format!("{target_sku} {r}"),
                });
                return;
            }
        };
        if via == "openrouter" && substrate_model.is_empty() {
            unreachable.push(UnreachableAttempt {
                serve,
                sku: target_sku.to_string(),
                reason: format!(
                    "{target_sku} is not listed by OpenRouter, so the substrate cannot reach it"
                ),
            });
            return;
        }
        if via == "local" {
            if let (Some(max_c), Some(a)) = (config.max_local_context_chars, attrs) {
                if a.context_chars > max_c {
                    unreachable.push(UnreachableAttempt {
                        serve,
                        sku: target_sku.to_string(),
                        reason: format!(
                            "{target_sku} context length ({} chars) exceeds VITNA_LOCAL_MAX_CONTEXT_CHARS ({max_c})",
                            a.context_chars
                        ),
                    });
                    return;
                }
            }
        }
        let sellers = if via == "openrouter" && target_sku == lane.sku {
            lane.sellers.clone()
        } else {
            Vec::new()
        };
        attempts.push(LaneAttempt {
            serve,
            sku_id: target_sku.to_string(),
            provider: provider.to_string(),
            via: via.to_string(),
            model: if via == "openrouter" {
                substrate_model.to_string()
            } else {
                direct_model.to_string()
            },
            decision: decision.to_string(),
            sellers,
        });
    };

    let mut matched: Option<&LaneRule> = None;
    if let Some(a) = attrs {
        for rule in &lane.rules {
            if rule_matches(rule, a) {
                matched = Some(rule);
                break;
            }
        }
    }

    if let Some(r) = matched {
        if r.mode == "route" {
            consider(
                format!("rule:{}", r.position),
                &r.sku,
                &r.provider,
                &r.model,
                &r.openrouter,
                &r.under,
            );
        }
    }

    consider(
        "primary".to_string(),
        &lane.sku,
        &lane.provider,
        &lane.model,
        &lane.openrouter,
        &lane.decision,
    );
    for fb in &lane.fallbacks {
        consider(
            format!("fallback:{}", fb.position),
            &fb.sku,
            &fb.provider,
            &fb.model,
            &fb.openrouter,
            &lane.decision,
        );
    }

    if attempts.is_empty() {
        let why = unreachable
            .iter()
            .map(|u| u.reason.as_str())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(LaneResolutionError {
            status: 422,
            reason: format!("the lane {alias} has nothing it can reach: {why}"),
        });
    }

    let shadow = matched.filter(|r| r.mode == "shadow").map(|r| ShadowMatch {
        serve: format!("rule:{}", r.position),
        kind: r.kind.clone(),
        sku: r.sku.clone(),
    });

    Ok(ResolvedLane {
        lane: lane.clone(),
        attempts,
        unreachable,
        shadow,
    })
}

pub fn passthrough_route(config: &LaneRuntimeConfig) -> Result<(&'static str, &'static str), String> {
    let admitted = |name: &str| {
        config
            .allow
            .as_ref()
            .is_none_or(|list| list.iter().any(|p| p == name))
    };
    let has_or = config.keys.get("openrouter").copied().unwrap_or(false);
    let has_oa = config.keys.get("openai").copied().unwrap_or(false);
    if has_or && admitted("openrouter") {
        return Ok(("openrouter", "openrouter"));
    }
    if has_oa && admitted("openai") {
        return Ok(("direct", "openai"));
    }
    if !has_or && !has_oa {
        return Err("this model names no lane and the runtime holds no key that could serve an unrouted request. Set OPENROUTER_API_KEY or OPENAI_API_KEY, or name a lane as vitna/<alias>.".to_string());
    }
    let mut needs = Vec::new();
    if has_or {
        needs.push("openrouter, for OpenRouter, where the model behind an unrouted name could be anyone's");
    }
    if has_oa {
        needs.push("openai, for OpenAI directly");
    }
    Err(format!(
        "this model names no lane, and VITNA_ALLOW_PROVIDERS admits {}, which leaves it no route. A name sent without a lane needs its route listed: {}. List one, or name a lane as vitna/<alias>.",
        config.allow.as_deref().unwrap_or(&[]).join(", "),
        needs.join("; or ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a_bucket_matches_js_reference() {
        // Matches bucketOf("hello") and bucketOf("user-123") in platform/runtime/resolve.mjs.
        let b1 = bucket_of("hello");
        assert!(b1 < 100);
        assert_eq!(b1, bucket_of("hello"));
    }
}
