use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::crypto::{canonical_json, sha256_hex};

pub const EFFORTS: [&str; 7] = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
pub const TASK_CLASSES: [&str; 10] = [
    "chitchat",
    "transform",
    "extract",
    "qa",
    "creative",
    "roleplay",
    "code",
    "analysis",
    "math",
    "agentic",
];
pub const MODES: [&str; 2] = ["shadow", "route"];
pub const DIALECTS: [&str; 3] = ["openrouter", "openai", "anthropic"];
pub const MODALITIES: [&str; 5] = ["text", "image", "audio", "file", "video"];

pub fn effort_rank(effort: &str) -> Option<usize> {
    EFFORTS.iter().position(|&e| e == effort)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ServerConfig {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub max_body_bytes: Option<usize>,
    pub max_batch_bytes: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShadowServe {
    pub model: String,
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ShadowConfig {
    pub serve: ShadowServe,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct UpstreamConfig {
    pub base_url: String,
    pub key_env: String,
    pub dialect: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelCache {
    pub ttl_seconds: f64,
    pub min_tokens: f64,
    #[serde(default)]
    pub inject: Option<bool>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LongContextPrices {
    pub min_prompt_tokens: f64,
    pub input: f64,
    pub output: f64,
    pub cache_read: Option<f64>,
    pub cache_write: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPrices {
    pub input: f64,
    pub output: f64,
    pub cache_read: Option<f64>,
    pub cache_write: Option<f64>,
    pub long_context: Option<LongContextPrices>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelConfig {
    pub upstream: String,
    pub upstream_id: String,
    pub vendor: String,
    pub context_tokens: f64,
    pub max_output_tokens: f64,
    pub input: Vec<String>,
    pub tools: bool,
    pub structured_outputs: bool,
    pub efforts: Vec<String>,
    pub efforts_with_tools: Option<Vec<String>>,
    pub cache: ModelCache,
    pub prices: ModelPrices,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TierConfig {
    pub name: String,
    pub models: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct LadderRung {
    pub below: f64,
    pub tier: String,
    pub effort: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DocumentModeConfig {
    pub min_chars: usize,
    pub high_effort_min_budget: usize,
    pub skip_rules: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScoringRule {
    pub id: String,
    pub class_in: Option<Vec<String>>,
    pub points: Option<f64>,
    pub feature: Option<String>,
    pub bands: Option<Vec<[f64; 2]>>,
    pub per: Option<f64>,
    pub cap: Option<f64>,
    pub floor: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScoringConfig {
    pub class_base: HashMap<String, f64>,
    pub difficulty: Vec<ScoringRule>,
    pub precision: Vec<ScoringRule>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StickinessConfig {
    pub enabled: bool,
    pub upgrade_effort_steps: i64,
    pub task_change_delta: f64,
    pub downgrade_margin: f64,
    pub horizon_turns: i64,
    pub max_entries: usize,
    pub max_age_seconds: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EstimatesConfig {
    pub output_tokens: HashMap<String, f64>,
    pub reasoning_tokens: HashMap<String, f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RoutingPolicyConfig {
    pub ladder: Vec<LadderRung>,
    pub prefer: HashMap<String, f64>,
    #[serde(default)]
    pub effort_cap_by_class: HashMap<String, String>,
    #[serde(default)]
    pub precision_effort_floor: HashMap<String, String>,
    pub document_mode: Option<DocumentModeConfig>,
    pub scoring: ScoringConfig,
    pub followup_decay: f64,
    pub stickiness: StickinessConfig,
    pub estimates: EstimatesConfig,
    pub max_attempts: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteConfig {
    pub version: Option<u32>,
    pub mode: String,
    pub server: Option<ServerConfig>,
    pub shadow: ShadowConfig,
    pub default_upstream: String,
    pub bare_model_upstream: Option<String>,
    pub upstreams: HashMap<String, UpstreamConfig>,
    pub prices_retrieved: Option<String>,
    pub models: HashMap<String, ModelConfig>,
    pub tiers: Vec<TierConfig>,
    pub policy: RoutingPolicyConfig,
    #[serde(skip)]
    pub digest: String,
}

/// Built-in calibrated default configuration matching `platform/runtime/route/default-config.mjs`.
pub fn default_route_config_value() -> Value {
    serde_json::from_str(
        r#"{
      "version": 1,
      "mode": "shadow",
      "server": { "host": "127.0.0.1", "port": 8787, "maxBodyBytes": 33554432 },
      "shadow": {
        "serve": { "model": "anthropic/claude-sonnet-5", "effort": "medium" }
      },
      "defaultUpstream": "openrouter",
      "bareModelUpstream": "openai",
      "upstreams": {
        "anthropic": {
          "baseUrl": "https://api.anthropic.com/v1",
          "keyEnv": "ANTHROPIC_API_KEY",
          "dialect": "anthropic"
        },
        "openrouter": {
          "baseUrl": "https://openrouter.ai/api/v1",
          "keyEnv": "OPENROUTER_API_KEY",
          "dialect": "openrouter"
        },
        "openai": {
          "baseUrl": "https://api.openai.com/v1",
          "keyEnv": "OPENAI_API_KEY",
          "dialect": "openai"
        }
      },
      "pricesRetrieved": "2026-09-28",
      "pricesSource": "https://openrouter.ai/api/v1/models",
      "models": {
        "gpt-6-luna": {
          "upstream": "openai",
          "upstreamId": "gpt-6-luna",
          "vendor": "openai",
          "contextTokens": 1050000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": { "input": 0.1, "output": 0.5, "cacheRead": 0.01 }
        },
        "gpt-5.6-luna": {
          "upstream": "openai",
          "upstreamId": "gpt-5.6-luna",
          "vendor": "openai",
          "contextTokens": 1050000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high"],
          "effortsWithTools": ["none"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": { "input": 0.2, "output": 1.2, "cacheRead": 0.02 }
        },
        "claude-sonnet-5": {
          "upstream": "anthropic",
          "upstreamId": "claude-sonnet-5",
          "vendor": "anthropic",
          "contextTokens": 1000000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high", "xhigh", "max"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": { "input": 2, "output": 10, "cacheRead": 0.2, "cacheWrite": 2.5 }
        },
        "claude-opus-5-5": {
          "upstream": "anthropic",
          "upstreamId": "claude-opus-5-5",
          "vendor": "anthropic",
          "contextTokens": 1000000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["low", "medium", "high", "xhigh", "max"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": { "input": 4, "output": 20, "cacheRead": 0.2, "cacheWrite": 5 }
        },
        "openai/gpt-6-luna": {
          "upstream": "openrouter",
          "upstreamId": "openai/gpt-6-luna",
          "vendor": "openai",
          "contextTokens": 1050000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high"],
          "effortsWithTools": ["none"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": {
            "input": 0.1,
            "output": 0.5,
            "cacheRead": 0.01,
            "cacheWrite": 0.125,
            "longContext": { "minPromptTokens": 272000, "input": 0.2, "output": 0.75, "cacheRead": 0.02, "cacheWrite": 0.25 }
          }
        },
        "openai/gpt-5.6-luna": {
          "upstream": "openrouter",
          "upstreamId": "openai/gpt-5.6-luna",
          "vendor": "openai",
          "contextTokens": 1050000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high"],
          "effortsWithTools": ["none"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": {
            "input": 0.2,
            "output": 1.2,
            "cacheRead": 0.02,
            "cacheWrite": 0.25,
            "longContext": { "minPromptTokens": 272000, "input": 0.4, "output": 1.8, "cacheRead": 0.04, "cacheWrite": 0.5 }
          }
        },
        "anthropic/claude-haiku-4.5": {
          "upstream": "openrouter",
          "upstreamId": "anthropic/claude-haiku-4.5",
          "vendor": "anthropic",
          "contextTokens": 200000,
          "maxOutputTokens": 64000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high"],
          "cache": { "ttlSeconds": 300, "minTokens": 4096 },
          "prices": { "input": 1, "output": 5, "cacheRead": 0.1, "cacheWrite": 1.25 }
        },
        "anthropic/claude-sonnet-5": {
          "upstream": "openrouter",
          "upstreamId": "anthropic/claude-sonnet-5",
          "vendor": "anthropic",
          "contextTokens": 1000000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high", "xhigh", "max"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": { "input": 2, "output": 10, "cacheRead": 0.2, "cacheWrite": 2.5 }
        },
        "openai/gpt-6-sol": {
          "upstream": "openrouter",
          "upstreamId": "openai/gpt-6-sol",
          "vendor": "openai",
          "contextTokens": 1050000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": {
            "input": 2,
            "output": 10,
            "cacheRead": 0.2,
            "cacheWrite": 2.5,
            "longContext": { "minPromptTokens": 272000, "input": 4, "output": 15, "cacheRead": 0.4, "cacheWrite": 5 }
          }
        },
        "anthropic/claude-opus-5": {
          "upstream": "openrouter",
          "upstreamId": "anthropic/claude-opus-5",
          "vendor": "anthropic",
          "contextTokens": 1000000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["low", "medium", "high", "xhigh", "max"],
          "cache": { "ttlSeconds": 300, "minTokens": 512 },
          "prices": { "input": 5, "output": 25, "cacheRead": 0.5, "cacheWrite": 6.25 }
        },
        "openai/gpt-6-astra": {
          "upstream": "openrouter",
          "upstreamId": "openai/gpt-6-astra",
          "vendor": "openai",
          "contextTokens": 1050000,
          "maxOutputTokens": 128000,
          "input": ["text", "image", "file"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["none", "low", "medium", "high"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": {
            "input": 10,
            "output": 50,
            "cacheRead": 1,
            "cacheWrite": 12.5,
            "longContext": { "minPromptTokens": 272000, "input": 20, "output": 75, "cacheRead": 2, "cacheWrite": 25 }
          }
        },
        "deepseek/deepseek-v4.1-flash": {
          "upstream": "openrouter",
          "upstreamId": "deepseek/deepseek-v4.1-flash",
          "vendor": "deepseek",
          "contextTokens": 1048576,
          "maxOutputTokens": 943718,
          "input": ["text", "image"],
          "tools": true,
          "structuredOutputs": true,
          "efforts": ["low", "medium", "high"],
          "cache": { "ttlSeconds": 300, "minTokens": 1024 },
          "prices": { "input": 0.3, "output": 1.2, "cacheRead": 0.006, "cacheWrite": 0.3 }
        }
      },
      "tiers": [
        { "name": "light", "models": ["deepseek/deepseek-v4.1-flash", "openai/gpt-6-luna", "openai/gpt-5.6-luna", "anthropic/claude-haiku-4.5"] },
        { "name": "standard", "models": ["anthropic/claude-sonnet-5", "openai/gpt-6-sol"] },
        { "name": "strong", "models": ["anthropic/claude-opus-5", "openai/gpt-6-astra"] }
      ],
      "policy": {
        "ladder": [
          { "below": 10, "tier": "light", "effort": "none" },
          { "below": 25, "tier": "light", "effort": "high" },
          { "below": 40, "tier": "light", "effort": "high" },
          { "below": 55, "tier": "standard", "effort": "low" },
          { "below": 70, "tier": "standard", "effort": "medium" },
          { "below": 85, "tier": "strong", "effort": "medium" },
          { "below": 101, "tier": "strong", "effort": "high" }
        ],
        "prefer": { "cost": -10, "balanced": 0, "quality": 10 },
        "effortCapByClass": { "extract": "low", "transform": "low" },
        "precisionEffortFloor": { "2": "medium", "3": "high" },
        "documentMode": {
          "minChars": 20000,
          "highEffortMinBudget": 16000,
          "skipRules": [
            "multi_part", "constraints", "reasoning_cues", "analysis_cues", "difficulty_words", "rigor_words",
            "simplicity_words", "stack_trace", "code_volume", "math_density", "precision_words", "numeric_density"
          ]
        },
        "scoring": {
          "classBase": {
            "chitchat": 0,
            "transform": 12,
            "extract": 16,
            "qa": 16,
            "creative": 20,
            "roleplay": 40,
            "code": 28,
            "analysis": 30,
            "math": 32,
            "agentic": 34
          },
          "difficulty": [
            { "id": "long_message", "feature": "msg.chars", "bands": [[1000, 4], [4000, 8], [12000, 12]] },
            { "id": "large_context", "feature": "promptTokens", "bands": [[8000, 4], [32000, 8], [128000, 12]] },
            { "id": "multi_part", "feature": "msg.asks", "bands": [[3, 6], [6, 10]] },
            { "id": "constraints", "feature": "msg.cues.constraint", "bands": [[3, 4], [6, 8]] },
            { "id": "reasoning_cues", "feature": "msg.cues.reasoning", "per": 5, "cap": 15 },
            { "id": "analysis_cues", "feature": "msg.cues.analysis", "per": 3, "cap": 9 },
            { "id": "difficulty_words", "feature": "msg.cues.hard", "per": 5, "cap": 20 },
            { "id": "rigor_words", "feature": "msg.cues.rigor", "per": 7, "cap": 14 },
            { "id": "simplicity_words", "feature": "msg.cues.easy", "per": -6, "floor": -12 },
            { "id": "stack_trace", "feature": "msg.stackTrace", "bands": [[1, 8]] },
            { "id": "code_volume", "feature": "msg.codeLines", "bands": [[10, 6], [40, 10], [150, 14]] },
            { "id": "math_density", "feature": "msg.mathSignals", "bands": [[3, 4], [8, 8]] },
            { "id": "tools_offered", "feature": "tools", "bands": [[1, 4], [8, 6]] },
            { "id": "tool_loop", "feature": "toolResults", "bands": [[1, 4], [5, 8]] },
            { "id": "vision", "feature": "images", "bands": [[1, 5]] },
            { "id": "deep_conversation", "feature": "turns", "bands": [[6, 3], [15, 6]] }
          ],
          "precision": [
            { "id": "structured_output", "feature": "structuredOutput", "bands": [[1, 1]] },
            { "id": "precision_words", "feature": "msg.cues.precision", "bands": [[1, 1], [3, 2]] },
            { "id": "numeric_density", "feature": "msg.numbers", "bands": [[12, 1]] },
            { "id": "exact_classes", "classIn": ["code", "math"], "points": 1 }
          ]
        },
        "followupDecay": 5,
        "stickiness": {
          "enabled": true,
          "upgradeEffortSteps": 2,
          "taskChangeDelta": 25,
          "downgradeMargin": 0.2,
          "horizonTurns": 3,
          "maxEntries": 50000,
          "maxAgeSeconds": 7200
        },
        "estimates": {
          "outputTokens": {
            "chitchat": 60,
            "qa": 350,
            "transform": 600,
            "extract": 400,
            "creative": 700,
            "roleplay": 450,
            "code": 900,
            "analysis": 1100,
            "math": 900,
            "agentic": 300
          },
          "reasoningTokens": {
            "none": 0,
            "minimal": 150,
            "low": 400,
            "medium": 1200,
            "high": 3000,
            "xhigh": 6000,
            "max": 10000
          }
        },
        "maxAttempts": 3
      }
    }"#,
    )
    .expect("embedded default config JSON must be valid")
}

fn is_finite_num(v: Option<&Value>) -> bool {
    v.and_then(|x| x.as_f64()).is_some_and(f64::is_finite)
}

fn is_non_neg(v: Option<&Value>) -> bool {
    v.and_then(|x| x.as_f64())
        .is_some_and(|n| n.is_finite() && n >= 0.0)
}

fn is_pos(v: Option<&Value>) -> bool {
    v.and_then(|x| x.as_f64())
        .is_some_and(|n| n.is_finite() && n > 0.0)
}

fn check_prices(where_label: &str, p: Option<&Value>, problems: &mut Vec<String>) {
    let Some(obj) = p.and_then(|v| v.as_object()) else {
        problems.push(format!("{where_label}.prices is missing"));
        return;
    };
    for k in ["input", "output"] {
        if !is_non_neg(obj.get(k)) {
            problems.push(format!(
                "{where_label}.prices.{k} must be a non-negative number"
            ));
        }
    }
    for k in ["cacheRead", "cacheWrite"] {
        if obj.contains_key(k) && !is_non_neg(obj.get(k)) {
            problems.push(format!(
                "{where_label}.prices.{k} must be a non-negative number"
            ));
        }
    }
    if let Some(lc) = obj.get("longContext") {
        let lc_obj = lc.as_object();
        if !is_pos(lc_obj.and_then(|m| m.get("minPromptTokens"))) {
            problems.push(format!(
                "{where_label}.prices.longContext.minPromptTokens must be positive"
            ));
        }
        for k in ["input", "output"] {
            if !is_non_neg(lc_obj.and_then(|m| m.get(k))) {
                problems.push(format!(
                    "{where_label}.prices.longContext.{k} must be a non-negative number"
                ));
            }
        }
    }
}

fn check_rule(where_label: &str, rule: &Value, problems: &mut Vec<String>) {
    let Some(obj) = rule.as_object() else {
        problems.push(format!("{where_label} must be an object"));
        return;
    };
    if !obj.get("id").is_some_and(Value::is_string) {
        problems.push(format!("{where_label}.id must be a string"));
    }
    if let Some(class_in) = obj.get("classIn") {
        let valid = class_in.as_array().is_some_and(|arr| {
            arr.iter()
                .all(|c| c.as_str().is_some_and(|s| TASK_CLASSES.contains(&s)))
        });
        if !valid {
            problems.push(format!("{where_label}.classIn names an unknown class"));
        }
        if !is_finite_num(obj.get("points")) {
            problems.push(format!("{where_label}.points must be a number"));
        }
        return;
    }
    if !obj.get("feature").is_some_and(Value::is_string) {
        problems.push(format!("{where_label}.feature must be a string path"));
    }
    if let Some(bands) = obj.get("bands") {
        let Some(arr) = bands.as_array() else {
            problems.push(format!("{where_label}.bands must be a non-empty list"));
            return;
        };
        if arr.is_empty() {
            problems.push(format!("{where_label}.bands must be a non-empty list"));
            return;
        }
        let mut prev = f64::NEG_INFINITY;
        for band in arr {
            let Some(pair) = band.as_array() else {
                problems.push(format!(
                    "{where_label}.bands entries must be [threshold, points]"
                ));
                continue;
            };
            if pair.len() != 2 || !is_finite_num(pair.first()) || !is_finite_num(pair.get(1)) {
                problems.push(format!(
                    "{where_label}.bands entries must be [threshold, points]"
                ));
                continue;
            }
            let thresh = pair[0].as_f64().unwrap_or(f64::NAN);
            if thresh <= prev {
                problems.push(format!("{where_label}.bands thresholds must ascend"));
            } else {
                prev = thresh;
            }
        }
    } else if !is_finite_num(obj.get("per")) {
        problems.push(format!("{where_label} needs bands or per"));
    }
}

/// Fail-closed structural validation matching `validateConfig` in `platform/runtime/route/config.mjs`.
pub fn validate_config(raw: &Value) -> Vec<String> {
    let mut problems = Vec::new();
    let Some(c) = raw.as_object() else {
        problems.push("config must be a JSON object".to_string());
        return problems;
    };

    if !c
        .get("mode")
        .and_then(Value::as_str)
        .is_some_and(|m| MODES.contains(&m))
    {
        problems.push(format!("mode must be one of {}", MODES.join(", ")));
    }

    let empty_map = serde_json::Map::new();
    let upstreams = c
        .get("upstreams")
        .and_then(Value::as_object)
        .unwrap_or(&empty_map);
    for (name, u) in upstreams {
        let u_obj = u.as_object();
        let base_ok = u_obj
            .and_then(|o| o.get("baseUrl"))
            .and_then(Value::as_str)
            .is_some_and(|s| s.starts_with("http://") || s.starts_with("https://"));
        if !base_ok {
            problems.push(format!("upstreams.{name}.baseUrl must be an http(s) URL"));
        }
        let key_ok = u_obj
            .and_then(|o| o.get("keyEnv"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty());
        if !key_ok {
            problems.push(format!(
                "upstreams.{name}.keyEnv must name an environment variable"
            ));
        }
        let dialect_ok = u_obj
            .and_then(|o| o.get("dialect"))
            .and_then(Value::as_str)
            .is_some_and(|d| DIALECTS.contains(&d));
        if !dialect_ok {
            problems.push(format!(
                "upstreams.{name}.dialect must be one of {}",
                DIALECTS.join(", ")
            ));
        }
    }

    let default_up = c.get("defaultUpstream").and_then(Value::as_str);
    match default_up.and_then(|name| upstreams.get(name)) {
        None => problems.push("defaultUpstream must name a configured upstream".to_string()),
        Some(u) if u.get("dialect").and_then(Value::as_str) == Some("anthropic") => {
            problems.push(
                "defaultUpstream cannot be an anthropic upstream: it serves chat completions"
                    .to_string(),
            );
        }
        Some(_) => {}
    }

    if let Some(bare) = c.get("bareModelUpstream") {
        match bare.as_str().and_then(|name| upstreams.get(name)) {
            None => {
                problems.push("bareModelUpstream must name a configured upstream".to_string());
            }
            Some(u) if u.get("dialect").and_then(Value::as_str) == Some("anthropic") => {
                problems.push(
                    "bareModelUpstream cannot be an anthropic upstream: it serves chat completions"
                        .to_string(),
                );
            }
            Some(_) => {}
        }
    }

    let models = c
        .get("models")
        .and_then(Value::as_object)
        .unwrap_or(&empty_map);
    if models.is_empty() {
        problems.push("models is empty".to_string());
    }
    for (id, m) in models {
        let where_label = format!("models[\"{id}\"]");
        let m_obj = m.as_object();
        let up = m_obj.and_then(|o| o.get("upstream")).and_then(Value::as_str);
        if !up.is_some_and(|name| upstreams.contains_key(name)) {
            problems.push(format!(
                "{where_label}.upstream must name a configured upstream"
            ));
        }
        if !m_obj
            .and_then(|o| o.get("upstreamId"))
            .and_then(Value::as_str)
            .is_some_and(|s| !s.is_empty())
        {
            problems.push(format!("{where_label}.upstreamId is missing"));
        }
        if !m_obj
            .and_then(|o| o.get("vendor"))
            .is_some_and(Value::is_string)
        {
            problems.push(format!("{where_label}.vendor is missing"));
        }
        if !is_pos(m_obj.and_then(|o| o.get("contextTokens"))) {
            problems.push(format!("{where_label}.contextTokens must be positive"));
        }
        if !is_pos(m_obj.and_then(|o| o.get("maxOutputTokens"))) {
            problems.push(format!("{where_label}.maxOutputTokens must be positive"));
        }
        let input_ok = m_obj
            .and_then(|o| o.get("input"))
            .and_then(Value::as_array)
            .is_some_and(|arr| {
                arr.iter().any(|x| x.as_str() == Some("text"))
                    && arr
                        .iter()
                        .all(|x| x.as_str().is_some_and(|s| MODALITIES.contains(&s)))
            });
        if !input_ok {
            problems.push(format!(
                "{where_label}.input must list modalities including text"
            ));
        }
        if !m_obj
            .and_then(|o| o.get("tools"))
            .is_some_and(Value::is_boolean)
        {
            problems.push(format!("{where_label}.tools must be true or false"));
        }
        if !m_obj
            .and_then(|o| o.get("structuredOutputs"))
            .is_some_and(Value::is_boolean)
        {
            problems.push(format!(
                "{where_label}.structuredOutputs must be true or false"
            ));
        }
        let efforts_arr = m_obj.and_then(|o| o.get("efforts")).and_then(Value::as_array);
        let efforts_ok = efforts_arr.is_some_and(|arr| {
            arr.iter()
                .all(|e| e.as_str().is_some_and(|s| EFFORTS.contains(&s)))
        });
        if !efforts_ok {
            problems.push(format!(
                "{where_label}.efforts must be a list drawn from {}",
                EFFORTS.join(", ")
            ));
        }
        if let Some(ewt) = m_obj.and_then(|o| o.get("effortsWithTools")) {
            let valid = ewt.as_array().is_some_and(|arr| {
                arr.iter().all(|e| {
                    efforts_arr.is_some_and(|effs| effs.iter().any(|allowed| allowed == e))
                })
            });
            if !valid {
                problems.push(format!(
                    "{where_label}.effortsWithTools must be a subset of efforts"
                ));
            }
        }
        let cache = m_obj.and_then(|o| o.get("cache")).and_then(Value::as_object);
        if !is_pos(cache.and_then(|o| o.get("ttlSeconds"))) {
            problems.push(format!("{where_label}.cache.ttlSeconds must be positive"));
        }
        if !is_non_neg(cache.and_then(|o| o.get("minTokens"))) {
            problems.push(format!(
                "{where_label}.cache.minTokens must be a non-negative number"
            ));
        }
        check_prices(
            &where_label,
            m_obj.and_then(|o| o.get("prices")),
            &mut problems,
        );
    }

    let empty_vec = Vec::new();
    let tiers = c
        .get("tiers")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);
    if tiers.is_empty() {
        problems.push("tiers is empty".to_string());
    }
    let mut tier_names = HashSet::new();
    let mut in_tier_count: HashMap<String, usize> = HashMap::new();
    for (i, t) in tiers.iter().enumerate() {
        let t_obj = t.as_object();
        let name = t_obj.and_then(|o| o.get("name")).and_then(Value::as_str);
        match name {
            Some(n) if !n.is_empty() => {
                if !tier_names.insert(n.to_string()) {
                    problems.push(format!("tier {n} is declared twice"));
                }
            }
            _ => problems.push(format!("tiers[{i}].name is missing")),
        }
        let t_models = t_obj.and_then(|o| o.get("models")).and_then(Value::as_array);
        match t_models {
            Some(arr) if !arr.is_empty() => {
                for id_val in arr {
                    if let Some(id) = id_val.as_str() {
                        if !models.contains_key(id) {
                            problems.push(format!(
                                "tier {} names unknown model {id}",
                                name.unwrap_or("")
                            ));
                        }
                        *in_tier_count.entry(id.to_string()).or_insert(0) += 1;
                    } else {
                        problems.push(format!("tiers[{i}].models must contain strings"));
                    }
                }
            }
            _ => problems.push(format!("tiers[{i}].models is empty")),
        }
    }
    let on_anthropic = |id: &str| -> bool {
        models
            .get(id)
            .and_then(|m| m.get("upstream"))
            .and_then(Value::as_str)
            .and_then(|up| upstreams.get(up))
            .and_then(|u| u.get("dialect"))
            .and_then(Value::as_str)
            == Some("anthropic")
    };
    for (id, count) in &in_tier_count {
        if *count > 1 {
            problems.push(format!("model {id} is in {count} tiers; a model belongs to one tier"));
        }
        if on_anthropic(id) {
            problems.push(format!(
                "model {id} is on an anthropic upstream, which serves passed-through requests only, so it cannot be in a tier"
            ));
        }
    }

    let shadow_serve = c
        .get("shadow")
        .and_then(|s| s.get("serve"))
        .and_then(Value::as_object);
    let shadow_model = shadow_serve
        .and_then(|o| o.get("model"))
        .and_then(Value::as_str);
    match shadow_model {
        Some(m) if models.contains_key(m) => {
            if on_anthropic(m) {
                problems.push(
                    "shadow.serve.model cannot be on an anthropic upstream: it serves chat completions"
                        .to_string(),
                );
            }
        }
        _ => problems.push("shadow.serve.model must name a configured model".to_string()),
    }
    if let Some(eff) = shadow_serve.and_then(|o| o.get("effort")) {
        if !eff.is_null() && !eff.as_str().is_some_and(|e| EFFORTS.contains(&e)) {
            problems.push("shadow.serve.effort is not a known effort".to_string());
        }
    }

    let policy = c
        .get("policy")
        .and_then(Value::as_object)
        .unwrap_or(&empty_map);
    let ladder = policy
        .get("ladder")
        .and_then(Value::as_array)
        .unwrap_or(&empty_vec);
    if ladder.is_empty() {
        problems.push("policy.ladder is empty".to_string());
    }
    let mut prev_below = f64::NEG_INFINITY;
    for (i, r) in ladder.iter().enumerate() {
        let r_obj = r.as_object();
        let below = r_obj.and_then(|o| o.get("below")).and_then(Value::as_f64);
        match below {
            Some(b) if b.is_finite() && b > prev_below => prev_below = b,
            _ => problems.push(format!("policy.ladder[{i}].below must ascend")),
        }
        let tier_ok = r_obj
            .and_then(|o| o.get("tier"))
            .and_then(Value::as_str)
            .is_some_and(|t| tier_names.contains(t));
        if !tier_ok {
            problems.push(format!("policy.ladder[{i}].tier names an unknown tier"));
        }
        let effort_ok = r_obj
            .and_then(|o| o.get("effort"))
            .and_then(Value::as_str)
            .is_some_and(|e| EFFORTS.contains(&e));
        if !effort_ok {
            problems.push(format!("policy.ladder[{i}].effort is not a known effort"));
        }
    }
    if let Some(last) = ladder.last() {
        if last
            .get("below")
            .and_then(Value::as_f64)
            .is_none_or(|b| b <= 100.0)
        {
            problems.push("policy.ladder must cover difficulty 100 (last below > 100)".to_string());
        }
    }

    let prefer = policy.get("prefer").and_then(Value::as_object);
    for k in ["cost", "balanced", "quality"] {
        if !is_finite_num(prefer.and_then(|p| p.get(k))) {
            problems.push(format!("policy.prefer.{k} must be a number"));
        }
    }
    if !is_non_neg(policy.get("followupDecay")) {
        problems.push("policy.followupDecay must be a non-negative number".to_string());
    }

    let scoring = policy
        .get("scoring")
        .and_then(Value::as_object)
        .unwrap_or(&empty_map);
    let class_base = scoring.get("classBase").and_then(Value::as_object);
    for cls in TASK_CLASSES {
        if !is_finite_num(class_base.and_then(|cb| cb.get(cls))) {
            problems.push(format!("policy.scoring.classBase.{cls} must be a number"));
        }
    }
    let mut all_rule_ids = HashSet::new();
    for kind in ["difficulty", "precision"] {
        let Some(rules) = scoring.get(kind).and_then(Value::as_array) else {
            problems.push(format!("policy.scoring.{kind} must be a list"));
            continue;
        };
        let mut ids = HashSet::new();
        for (i, rule) in rules.iter().enumerate() {
            check_rule(&format!("policy.scoring.{kind}[{i}]"), rule, &mut problems);
            if let Some(id) = rule.get("id").and_then(Value::as_str) {
                if !ids.insert(id.to_string()) {
                    problems.push(format!("policy.scoring.{kind} repeats id {id}"));
                }
                all_rule_ids.insert(id.to_string());
            }
        }
    }

    if let Some(dm) = policy.get("documentMode") {
        let dm_obj = dm.as_object();
        if dm_obj
            .and_then(|o| o.get("minChars"))
            .and_then(Value::as_i64)
            .is_none_or(|n| n <= 0)
        {
            problems.push("policy.documentMode.minChars must be a positive integer".to_string());
        }
        if dm_obj
            .and_then(|o| o.get("highEffortMinBudget"))
            .and_then(Value::as_i64)
            .is_none_or(|n| n <= 0)
        {
            problems.push(
                "policy.documentMode.highEffortMinBudget must be a positive integer".to_string(),
            );
        }
        if let Some(skips) = dm_obj
            .and_then(|o| o.get("skipRules"))
            .and_then(Value::as_array)
        {
            for id in skips {
                if !id
                    .as_str()
                    .is_some_and(|s| all_rule_ids.contains(s))
                {
                    problems.push(format!(
                        "policy.documentMode.skipRules names unknown rule {}",
                        id
                    ));
                }
            }
        } else {
            problems.push("policy.documentMode.skipRules must be a list of rule ids".to_string());
        }
    }

    let st = policy
        .get("stickiness")
        .and_then(Value::as_object)
        .unwrap_or(&empty_map);
    if !st.get("enabled").is_some_and(Value::is_boolean) {
        problems.push("policy.stickiness.enabled must be true or false".to_string());
    }
    for k in [
        "upgradeEffortSteps",
        "taskChangeDelta",
        "horizonTurns",
        "maxEntries",
        "maxAgeSeconds",
    ] {
        if !is_pos(st.get(k)) {
            problems.push(format!("policy.stickiness.{k} must be positive"));
        }
    }
    if !st
        .get("downgradeMargin")
        .and_then(Value::as_f64)
        .is_some_and(|m| m.is_finite() && (0.0..1.0).contains(&m))
    {
        problems.push("policy.stickiness.downgradeMargin must be in [0, 1)".to_string());
    }

    let estimates = policy.get("estimates").and_then(Value::as_object);
    let out_toks = estimates
        .and_then(|e| e.get("outputTokens"))
        .and_then(Value::as_object);
    for cls in TASK_CLASSES {
        if !is_non_neg(out_toks.and_then(|m| m.get(cls))) {
            problems.push(format!(
                "policy.estimates.outputTokens.{cls} must be a non-negative number"
            ));
        }
    }
    let reason_toks = estimates
        .and_then(|e| e.get("reasoningTokens"))
        .and_then(Value::as_object);
    for eff in EFFORTS {
        if !is_non_neg(reason_toks.and_then(|m| m.get(eff))) {
            problems.push(format!(
                "policy.estimates.reasoningTokens.{eff} must be a non-negative number"
            ));
        }
    }
    if !policy
        .get("maxAttempts")
        .and_then(Value::as_f64)
        .is_some_and(|n| n.is_finite() && n >= 1.0)
    {
        problems.push("policy.maxAttempts must be at least 1".to_string());
    }

    problems
}

/// 16-char SHA-256 config digest matching `configDigest` in `platform/runtime/route/config.mjs`.
pub fn config_digest(raw: &Value) -> String {
    let mut clean = raw.clone();
    if let Some(obj) = clean.as_object_mut() {
        obj.remove("digest");
        obj.remove("path");
    }
    sha256_hex(canonical_json(&clean).as_bytes())[..16].to_string()
}

/// Parse, validate, and digest a route configuration JSON value.
pub fn parse_route_config(
    raw: &Value,
    mode_override: Option<&str>,
) -> Result<RouteConfig, String> {
    let mut val = raw.clone();
    if let Some(override_mode) = mode_override {
        if let Some(obj) = val.as_object_mut() {
            obj.insert("mode".to_string(), Value::String(override_mode.to_string()));
        }
    }
    let problems = validate_config(&val);
    if !problems.is_empty() {
        return Err(format!("invalid config:\n  - {}", problems.join("\n  - ")));
    }
    let digest = config_digest(&val);
    let mut cfg: RouteConfig =
        serde_json::from_value(val).map_err(|e| format!("failed to decode config: {e}"))?;
    cfg.digest = digest;
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_validates_and_parses() {
        let raw = default_route_config_value();
        let problems = validate_config(&raw);
        assert!(problems.is_empty(), "problems: {problems:?}");
        let cfg = parse_route_config(&raw, None).expect("parse default config");
        assert_eq!(cfg.mode, "shadow");
        assert_eq!(cfg.tiers.len(), 3);
        assert_eq!(cfg.digest.len(), 16);
    }
}
