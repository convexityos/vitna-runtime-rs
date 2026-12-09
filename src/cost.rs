use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::default_config::{ModelConfig, RoutingPolicyConfig};

#[derive(Debug, Clone, Copy)]
pub struct EffectivePrices {
    pub input: f64,
    pub output: f64,
    pub cache_read: f64,
    pub cache_write: f64,
}

pub fn prices_at(model_cfg: &ModelConfig, prompt_tokens: f64) -> EffectivePrices {
    let p = &model_cfg.prices;
    if let Some(lc) = &p.long_context {
        if prompt_tokens >= lc.min_prompt_tokens {
            return EffectivePrices {
                input: lc.input,
                output: lc.output,
                cache_read: lc.cache_read.unwrap_or(lc.input),
                cache_write: lc.cache_write.unwrap_or(lc.input),
            };
        }
    }
    EffectivePrices {
        input: p.input,
        output: p.output,
        cache_read: p.cache_read.unwrap_or(p.input),
        cache_write: p.cache_write.unwrap_or(p.input),
    }
}

pub fn cacheable(model_cfg: &ModelConfig, prompt_tokens: f64) -> bool {
    prompt_tokens >= model_cfg.cache.min_tokens
}

pub fn turn_cost(
    model_cfg: &ModelConfig,
    prompt_tokens: f64,
    cached_tokens: f64,
    write_tokens: f64,
    output_tokens: f64,
) -> f64 {
    let pr = prices_at(model_cfg, prompt_tokens);
    let uncached = (prompt_tokens - cached_tokens - write_tokens).max(0.0);
    (uncached * pr.input
        + cached_tokens * pr.cache_read
        + write_tokens * pr.cache_write
        + output_tokens * pr.output)
        / 1e6
}

pub fn warm_turn_cost(
    model_cfg: &ModelConfig,
    prompt_tokens: f64,
    cached_tokens: f64,
    output_tokens: f64,
) -> f64 {
    let cached = cached_tokens.min(prompt_tokens);
    let fresh = prompt_tokens - cached;
    let write = if cacheable(model_cfg, prompt_tokens) {
        fresh
    } else {
        0.0
    };
    turn_cost(model_cfg, prompt_tokens, cached, write, output_tokens)
}

pub fn cold_turn_cost(model_cfg: &ModelConfig, prompt_tokens: f64, output_tokens: f64) -> f64 {
    let write = if cacheable(model_cfg, prompt_tokens) {
        prompt_tokens
    } else {
        0.0
    };
    turn_cost(model_cfg, prompt_tokens, 0.0, write, output_tokens)
}

pub fn estimate_output_tokens(
    policy: &RoutingPolicyConfig,
    task_class: &str,
    effort: Option<&str>,
    max_tokens: Option<f64>,
) -> f64 {
    let visible = policy
        .estimates
        .output_tokens
        .get(task_class)
        .copied()
        .unwrap_or(500.0);
    let reasoning = effort
        .and_then(|e| policy.estimates.reasoning_tokens.get(e).copied())
        .unwrap_or(0.0);
    let total = visible + reasoning;
    match max_tokens {
        Some(m) if m.is_finite() => total.min(m),
        _ => total,
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct NormalisedUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub cache_write_tokens: u64,
    pub reasoning_tokens: u64,
    pub upstream_cost_usd: Option<f64>,
    pub cost_usd: Option<f64>,
    pub cost_source: Option<String>,
}

fn opt_u64(v: Option<&Value>) -> u64 {
    v.and_then(|x| x.as_u64().or_else(|| x.as_f64().map(|f| f.max(0.0) as u64)))
        .unwrap_or(0)
}

pub fn normalise_openai_usage(usage: Option<&Value>) -> Option<NormalisedUsage> {
    let obj = usage?.as_object()?;
    let details = obj
        .get("prompt_tokens_details")
        .or_else(|| obj.get("input_tokens_details"))
        .and_then(Value::as_object);
    let completion = obj
        .get("completion_tokens_details")
        .or_else(|| obj.get("output_tokens_details"))
        .and_then(Value::as_object);
    Some(NormalisedUsage {
        prompt_tokens: opt_u64(obj.get("prompt_tokens").or_else(|| obj.get("input_tokens"))),
        completion_tokens: opt_u64(
            obj.get("completion_tokens")
                .or_else(|| obj.get("output_tokens")),
        ),
        cached_tokens: opt_u64(details.and_then(|d| d.get("cached_tokens"))),
        cache_write_tokens: opt_u64(details.and_then(|d| d.get("cache_write_tokens"))),
        reasoning_tokens: opt_u64(completion.and_then(|c| c.get("reasoning_tokens"))),
        upstream_cost_usd: obj.get("cost").and_then(Value::as_f64),
        cost_usd: None,
        cost_source: None,
    })
}

pub fn normalise_anthropic_usage(usage: Option<&Value>) -> Option<NormalisedUsage> {
    let obj = usage?.as_object()?;
    let read = opt_u64(obj.get("cache_read_input_tokens"));
    let write = opt_u64(obj.get("cache_creation_input_tokens"));
    let fresh = opt_u64(obj.get("input_tokens"));
    Some(NormalisedUsage {
        prompt_tokens: fresh + read + write,
        completion_tokens: opt_u64(obj.get("output_tokens")),
        cached_tokens: read,
        cache_write_tokens: write,
        reasoning_tokens: 0,
        upstream_cost_usd: None,
        cost_usd: None,
        cost_source: None,
    })
}

pub fn attach_served_cost(
    model_cfg: Option<&ModelConfig>,
    mut usage: NormalisedUsage,
) -> NormalisedUsage {
    if let Some(upstream) = usage.upstream_cost_usd {
        usage.cost_usd = Some(upstream);
        usage.cost_source = Some("upstream".to_string());
        return usage;
    }
    if let Some(cfg) = model_cfg {
        usage.cost_usd = Some(turn_cost(
            cfg,
            usage.prompt_tokens as f64,
            usage.cached_tokens as f64,
            usage.cache_write_tokens as f64,
            usage.completion_tokens as f64,
        ));
        usage.cost_source = Some("price_table".to_string());
    }
    usage
}
