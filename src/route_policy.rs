use std::collections::HashSet;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cost::{cold_turn_cost, estimate_output_tokens, warm_turn_cost};
use crate::default_config::{effort_rank, ModelConfig, RouteConfig, EFFORTS};
use crate::features::RequestFeatures;
use crate::score::{score, ScoreResult};

pub const AUTO_MODELS: [&str; 3] = ["auto", "vitna/auto", "switchyard/auto"];

pub fn is_auto_model(model: &str) -> bool {
    AUTO_MODELS.contains(&model)
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteConstraints {
    pub prefer: Option<String>,
    pub min_tier: Option<String>,
    pub max_tier: Option<String>,
    pub effort: Option<String>,
    pub allow: Option<Vec<String>>,
    pub deny: Option<Vec<String>>,
}

impl RouteConstraints {
    pub fn is_empty(&self) -> bool {
        self.prefer.is_none()
            && self.min_tier.is_none()
            && self.max_tier.is_none()
            && self.effort.is_none()
            && self.allow.is_none()
            && self.deny.is_none()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestNeeds {
    pub image: bool,
    pub audio: bool,
    pub file: bool,
    pub video: bool,
    pub tools: bool,
    pub structured: bool,
    pub context_tokens: f64,
    pub max_tokens: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelPick {
    pub model: String,
    pub tier: String,
    pub tier_index: usize,
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PrevTurn {
    pub model: String,
    pub effort: Option<String>,
    pub task_class: String,
    pub difficulty: i64,
    pub served_at_ms: i64,
    pub prompt_tokens: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RouteEstimate {
    pub output_tokens: f64,
    pub turn_usd: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub horizon_turns: Option<i64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub stay_usd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub move_usd: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct AttemptPlan {
    pub model: String,
    pub effort: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DecisionOutcome {
    pub ok: bool,
    pub scores: ScoreResult,
    pub difficulty: i64,
    pub needs: RequestNeeds,
    pub fresh: Option<ModelPick>,
    pub final_pick: Option<ModelPick>,
    pub stickiness: Option<String>,
    pub estimate: Option<RouteEstimate>,
    pub reasons: Vec<String>,
    pub error: Option<String>,
}

pub fn tier_index(config: &RouteConfig, name: &str) -> Option<usize> {
    config.tiers.iter().position(|t| t.name == name)
}

pub fn tier_of_model(config: &RouteConfig, model_id: &str) -> Option<usize> {
    config
        .tiers
        .iter()
        .position(|t| t.models.iter().any(|m| m == model_id))
}

/// Check `VITNA_ALLOW_PROVIDERS` against a configured model's vendor and upstream dialect.
pub fn provider_allowed(
    config: &RouteConfig,
    model_id: &str,
    allow_providers: Option<&[String]>,
) -> bool {
    let Some(allow) = allow_providers else {
        return true;
    };
    if allow.is_empty() {
        return true;
    }
    let Some(model_cfg) = config.models.get(model_id) else {
        return false;
    };
    let Some(upstream_cfg) = config.upstreams.get(&model_cfg.upstream) else {
        return false;
    };
    let vendor = model_cfg.vendor.to_lowercase();
    if !allow.iter().any(|p| p == &vendor) {
        return false;
    }
    if upstream_cfg.dialect == "openrouter" && !allow.iter().any(|p| p == "openrouter") {
        return false;
    }
    true
}

pub fn parse_constraints(
    router: Option<&Value>,
    config: &RouteConfig,
) -> Result<RouteConstraints, String> {
    let Some(val) = router else {
        return Ok(RouteConstraints::default());
    };
    if val.is_null() {
        return Ok(RouteConstraints::default());
    }
    let Some(obj) = val.as_object() else {
        return Err("`router` must be an object".to_string());
    };
    let tier_names: Vec<&str> = config.tiers.iter().map(|t| t.name.as_str()).collect();
    let mut out = RouteConstraints::default();

    if let Some(p) = obj.get("prefer") {
        let Some(s) = p.as_str() else {
            return Err("`router.prefer` must be cost, balanced or quality".to_string());
        };
        if !matches!(s, "cost" | "balanced" | "quality") {
            return Err("`router.prefer` must be cost, balanced or quality".to_string());
        }
        out.prefer = Some(s.to_string());
    }

    if let Some(v) = obj.get("min_tier") {
        let Some(s) = v.as_str() else {
            return Err(format!(
                "`router.min_tier` must be one of {}",
                tier_names.join(", ")
            ));
        };
        if !tier_names.contains(&s) {
            return Err(format!(
                "`router.min_tier` must be one of {}",
                tier_names.join(", ")
            ));
        }
        out.min_tier = Some(s.to_string());
    }

    if let Some(v) = obj.get("max_tier") {
        let Some(s) = v.as_str() else {
            return Err(format!(
                "`router.max_tier` must be one of {}",
                tier_names.join(", ")
            ));
        };
        if !tier_names.contains(&s) {
            return Err(format!(
                "`router.max_tier` must be one of {}",
                tier_names.join(", ")
            ));
        }
        out.max_tier = Some(s.to_string());
    }

    if let (Some(lo), Some(hi)) = (&out.min_tier, &out.max_tier) {
        if tier_index(config, lo) > tier_index(config, hi) {
            return Err("`router.min_tier` is above `router.max_tier`".to_string());
        }
    }

    if let Some(v) = obj.get("effort") {
        let Some(s) = v.as_str() else {
            return Err(format!(
                "`router.effort` must be one of {}",
                EFFORTS.join(", ")
            ));
        };
        if !EFFORTS.contains(&s) {
            return Err(format!(
                "`router.effort` must be one of {}",
                EFFORTS.join(", ")
            ));
        }
        out.effort = Some(s.to_string());
    }

    for key in ["allow", "deny"] {
        if let Some(v) = obj.get(key) {
            let Some(arr) = v.as_array() else {
                return Err(format!(
                    "`router.{key}` must list configured model ids or tier names"
                ));
            };
            let mut list = Vec::with_capacity(arr.len());
            for item in arr {
                let Some(s) = item.as_str() else {
                    return Err(format!(
                        "`router.{key}` must list configured model ids or tier names"
                    ));
                };
                if !config.models.contains_key(s) && !tier_names.contains(&s) {
                    return Err(format!(
                        "`router.{key}` must list configured model ids or tier names"
                    ));
                }
                list.push(s.to_string());
            }
            if key == "allow" {
                out.allow = Some(list);
            } else {
                out.deny = Some(list);
            }
        }
    }

    Ok(out)
}

pub fn clamp_effort(
    model_cfg: &ModelConfig,
    effort: Option<&str>,
    features: &RequestFeatures,
) -> Option<String> {
    let allowed: &[String] = if features.tools > 0 {
        model_cfg
            .efforts_with_tools
            .as_deref()
            .unwrap_or(&model_cfg.efforts)
    } else {
        &model_cfg.efforts
    };
    let eff = effort?;
    if allowed.is_empty() {
        return None;
    }
    if allowed.iter().any(|e| e == eff) {
        return Some(eff.to_string());
    }
    let target = effort_rank(eff)? as isize;
    let mut best: Option<&str> = None;
    let mut best_dist = isize::MAX;
    let mut best_rank = -1isize;
    for candidate in allowed {
        let Some(r) = effort_rank(candidate).map(|x| x as isize) else {
            continue;
        };
        let d = (r - target).abs();
        if d < best_dist || (d == best_dist && r > best_rank) {
            best = Some(candidate.as_str());
            best_dist = d;
            best_rank = r;
        }
    }
    best.map(str::to_string)
}

pub fn needs_of(features: &RequestFeatures, output_tokens: f64) -> RequestNeeds {
    RequestNeeds {
        image: features.images > 0,
        audio: features.audio > 0,
        file: features.files > 0,
        video: features.video > 0,
        tools: features.tools > 0,
        structured: features.structured_output == 2,
        context_tokens: (features.prompt_tokens as f64)
            + features.max_tokens.unwrap_or(output_tokens),
        max_tokens: features.max_tokens,
    }
}

pub fn missing_for(model_cfg: &ModelConfig, needs: &RequestNeeds) -> Vec<&'static str> {
    let mut missing = Vec::new();
    if needs.image && !model_cfg.input.iter().any(|m| m == "image") {
        missing.push("image_input");
    }
    if needs.audio && !model_cfg.input.iter().any(|m| m == "audio") {
        missing.push("audio_input");
    }
    if needs.file && !model_cfg.input.iter().any(|m| m == "file") {
        missing.push("file_input");
    }
    if needs.video && !model_cfg.input.iter().any(|m| m == "video") {
        missing.push("video_input");
    }
    if needs.tools && !model_cfg.tools {
        missing.push("tools");
    }
    if needs.structured && !model_cfg.structured_outputs {
        missing.push("structured_outputs");
    }
    if needs.context_tokens > model_cfg.context_tokens {
        missing.push("context_window");
    }
    if let Some(mt) = needs.max_tokens {
        if mt.is_finite() && mt > model_cfg.max_output_tokens {
            missing.push("max_output");
        }
    }
    missing
}

fn permitted(
    config: &RouteConfig,
    constraints: &RouteConstraints,
    model_id: &str,
    tier_idx: usize,
    allow_providers: Option<&[String]>,
) -> bool {
    if !provider_allowed(config, model_id, allow_providers) {
        return false;
    }
    if let Some(deny) = &constraints.deny {
        if deny.iter().any(|d| d == model_id) {
            return false;
        }
    }
    if let Some(allow) = &constraints.allow {
        let tier_name = config.tiers.get(tier_idx).map(|t| t.name.as_str()).unwrap_or("");
        if !allow.iter().any(|a| a == model_id || a == tier_name) {
            return false;
        }
    }
    true
}

fn tier_bounds(config: &RouteConfig, constraints: &RouteConstraints) -> (usize, usize) {
    let lo = constraints
        .min_tier
        .as_deref()
        .and_then(|t| tier_index(config, t))
        .unwrap_or(0);
    let hi = constraints
        .max_tier
        .as_deref()
        .and_then(|t| tier_index(config, t))
        .unwrap_or_else(|| config.tiers.len().saturating_sub(1));
    (lo, hi)
}

struct PickResult {
    tier_index: Option<usize>,
    model: Option<String>,
    skipped: Vec<(String, Vec<&'static str>)>,
}

fn pick_model(
    config: &RouteConfig,
    wanted: usize,
    needs: &RequestNeeds,
    constraints: &RouteConstraints,
    allow_providers: Option<&[String]>,
) -> PickResult {
    let (lo, hi) = tier_bounds(config, constraints);
    let start = wanted.clamp(lo, hi);
    let mut order = Vec::with_capacity(hi - lo + 1);
    for i in start..=hi {
        order.push(i);
    }
    for i in (lo..start).rev() {
        order.push(i);
    }
    let mut skipped = Vec::new();
    for i in order {
        for id in &config.tiers[i].models {
            if !permitted(config, constraints, id, i, allow_providers) {
                continue;
            }
            if let Some(cfg) = config.models.get(id) {
                let missing = missing_for(cfg, needs);
                if missing.is_empty() {
                    return PickResult {
                        tier_index: Some(i),
                        model: Some(id.clone()),
                        skipped,
                    };
                }
                skipped.push((id.clone(), missing));
            }
        }
    }
    PickResult {
        tier_index: None,
        model: None,
        skipped,
    }
}

pub fn decide(
    features: &RequestFeatures,
    config: &RouteConfig,
    constraints: &RouteConstraints,
    prev: Option<&PrevTurn>,
    now_ms: i64,
    allow_providers: Option<&[String]>,
) -> DecisionOutcome {
    let policy = &config.policy;
    let scores = score(features, policy);
    let prefer_key = constraints.prefer.as_deref().unwrap_or("balanced");
    let shift = policy.prefer.get(prefer_key).copied().unwrap_or(0.0);
    let difficulty = ((scores.difficulty as f64) + shift).round().clamp(0.0, 100.0) as i64;
    let rung = policy
        .ladder
        .iter()
        .find(|r| (difficulty as f64) < r.below)
        .or_else(|| policy.ladder.last())
        .expect("validated ladder is non-empty");

    let doc = scores.basis == "document";
    let mut effort = rung.effort.clone();
    let cap = if doc {
        None
    } else {
        policy.effort_cap_by_class.get(&scores.task_class)
    };
    if let Some(c) = cap {
        if effort_rank(&effort) > effort_rank(c) {
            effort = c.clone();
        }
    }
    let capped = effort.clone();
    let floor = policy
        .precision_effort_floor
        .get(&scores.precision.to_string());
    if let Some(fl) = floor {
        if effort_rank(fl) > effort_rank(&effort) {
            effort = fl.clone();
        }
    }

    let roomless = doc
        && policy.document_mode.as_ref().is_some_and(|dm| {
            features
                .max_tokens
                .is_some_and(|b| b.is_finite() && b < dm.high_effort_min_budget as f64)
                && effort_rank(&effort) > effort_rank("medium")
        });
    if roomless {
        effort = "medium".to_string();
    }
    if let Some(pin) = &constraints.effort {
        effort = pin.clone();
    }

    let est_out = estimate_output_tokens(policy, &scores.task_class, Some(&effort), features.max_tokens);
    let needs = needs_of(features, est_out);
    let wanted = tier_index(config, &rung.tier).unwrap_or(0);
    let pick = pick_model(config, wanted, &needs, constraints, allow_providers);

    let shift_label = if shift != 0.0 {
        format!(
            " {}{} ({prefer_key})",
            if shift > 0.0 { "+" } else { "" },
            shift
        )
    } else {
        String::new()
    };
    let mut reasons = vec![format!(
        "difficulty {}{} -> {}/{}",
        scores.difficulty, shift_label, rung.tier, rung.effort
    )];
    if let Some(c) = cap {
        if effort_rank(&rung.effort) > effort_rank(c) {
            reasons.push(format!("{} caps effort at {c}", scores.task_class));
        }
    }
    if doc {
        reasons.push(format!(
            "document mode: {} read from the system text",
            scores.task_class
        ));
    }
    if let Some(fl) = floor {
        if effort_rank(fl) > effort_rank(&capped) {
            reasons.push(format!("precision {} raises effort to {fl}", scores.precision));
        }
    }
    if roomless {
        if let (Some(b), Some(dm)) = (features.max_tokens, &policy.document_mode) {
            reasons.push(format!(
                "output budget {b} < {} holds effort at medium",
                dm.high_effort_min_budget
            ));
        }
    }
    if let Some(pin) = &constraints.effort {
        reasons.push(format!("effort pinned to {pin} by caller"));
    }
    if let (Some(_), Some(ti)) = (&pick.model, pick.tier_index) {
        if ti != wanted {
            let skip_msg = if pick.skipped.is_empty() {
                "tier bounds".to_string()
            } else {
                pick.skipped
                    .iter()
                    .map(|(m, miss)| format!("{m} lacks {}", miss.join("+")))
                    .collect::<Vec<_>>()
                    .join("; ")
            };
            reasons.push(format!("moved to {}: {skip_msg}", config.tiers[ti].name));
        }
    }

    let (Some(picked_model), Some(picked_ti)) = (pick.model, pick.tier_index) else {
        let mut missing_set: Vec<&str> = Vec::new();
        for (_, miss) in &pick.skipped {
            for &item in miss {
                if !missing_set.contains(&item) {
                    missing_set.push(item);
                }
            }
        }
        let detail = if !missing_set.is_empty() {
            missing_set.join(", ")
        } else if allow_providers.is_some_and(|a| !a.is_empty()) {
            "allowlist or constraints exclude every model".to_string()
        } else {
            "constraints exclude every model".to_string()
        };
        return DecisionOutcome {
            ok: false,
            scores,
            difficulty,
            needs,
            fresh: None,
            final_pick: None,
            stickiness: None,
            estimate: None,
            reasons,
            error: Some(format!("no configured model can serve this request ({detail})")),
        };
    };

    let model_cfg = &config.models[&picked_model];
    let clamped = clamp_effort(model_cfg, Some(&effort), features);
    if clamped.as_deref() != Some(effort.as_str()) {
        reasons.push(format!(
            "{picked_model} takes {}, not {effort}",
            clamped.as_deref().unwrap_or("no effort")
        ));
    }

    let fresh = ModelPick {
        model: picked_model,
        tier: config.tiers[picked_ti].name.clone(),
        tier_index: picked_ti,
        effort: clamped,
    };

    // Apply prompt-cache stickiness.
    let sticky = apply_stickiness(
        &fresh,
        &scores,
        &needs,
        prev,
        features,
        config,
        constraints,
        now_ms,
        allow_providers,
    );
    let stickiness_kind = sticky.kind;
    let final_pick = sticky.final_pick;
    let horizon_est = sticky.horizon_est;
    reasons.extend(sticky.reasons);

    let out_tokens = estimate_output_tokens(
        policy,
        &scores.task_class,
        final_pick.effort.as_deref(),
        features.max_tokens,
    );
    let final_cfg = &config.models[&final_pick.model];
    let turn_usd = if let Some(p) = prev {
        if final_pick.model == p.model && final_pick.effort == p.effort {
            warm_turn_cost(
                final_cfg,
                features.prompt_tokens as f64,
                p.prompt_tokens as f64,
                out_tokens,
            )
        } else {
            cold_turn_cost(final_cfg, features.prompt_tokens as f64, out_tokens)
        }
    } else {
        cold_turn_cost(final_cfg, features.prompt_tokens as f64, out_tokens)
    };

    let estimate = RouteEstimate {
        output_tokens: out_tokens,
        turn_usd,
        horizon_turns: horizon_est.map(|h| h.0),
        stay_usd: horizon_est.map(|h| h.1),
        move_usd: horizon_est.map(|h| h.2),
    };

    DecisionOutcome {
        ok: true,
        scores,
        difficulty,
        needs,
        fresh: Some(fresh),
        final_pick: Some(final_pick),
        stickiness: Some(stickiness_kind.to_string()),
        estimate: Some(estimate),
        reasons,
        error: None,
    }
}

struct StickyOutcome {
    kind: &'static str,
    final_pick: ModelPick,
    reasons: Vec<String>,
    horizon_est: Option<(i64, f64, f64)>,
}

#[allow(clippy::too_many_arguments)]
fn apply_stickiness(
    fresh: &ModelPick,
    scores: &ScoreResult,
    needs: &RequestNeeds,
    prev: Option<&PrevTurn>,
    features: &RequestFeatures,
    config: &RouteConfig,
    constraints: &RouteConstraints,
    now_ms: i64,
    allow_providers: Option<&[String]>,
) -> StickyOutcome {
    let st = &config.policy.stickiness;
    let Some(prev) = prev else {
        return StickyOutcome {
            kind: "new",
            final_pick: fresh.clone(),
            reasons: vec!["no warm conversation".to_string()],
            horizon_est: None,
        };
    };
    if !st.enabled {
        return StickyOutcome {
            kind: "disabled",
            final_pick: fresh.clone(),
            reasons: vec!["stickiness disabled".to_string()],
            horizon_est: None,
        };
    }
    let (Some(prev_cfg), Some(prev_tier)) =
        (config.models.get(&prev.model), tier_of_model(config, &prev.model))
    else {
        return StickyOutcome {
            kind: "unknown_prev",
            final_pick: fresh.clone(),
            reasons: vec![format!(
                "previous model {} is not in the current config",
                prev.model
            )],
            horizon_est: None,
        };
    };

    let elapsed_ms = now_ms - prev.served_at_ms;
    let ttl_ms = (prev_cfg.cache.ttl_seconds * 1000.0) as i64;
    if elapsed_ms > ttl_ms {
        return StickyOutcome {
            kind: "cold",
            final_pick: fresh.clone(),
            reasons: vec![format!(
                "cache on {} cold: {}s since last turn > {}s ttl",
                prev.model,
                ((elapsed_ms as f64) / 1000.0).round() as i64,
                prev_cfg.cache.ttl_seconds
            )],
            horizon_est: None,
        };
    }

    let missing = missing_for(prev_cfg, needs);
    if !missing.is_empty() {
        return StickyOutcome {
            kind: "ineligible",
            final_pick: fresh.clone(),
            reasons: vec![format!(
                "{} cannot serve this turn: lacks {}",
                prev.model,
                missing.join("+")
            )],
            horizon_est: None,
        };
    }

    let (lo, hi) = tier_bounds(config, constraints);
    if prev_tier < lo
        || prev_tier > hi
        || !permitted(config, constraints, &prev.model, prev_tier, allow_providers)
    {
        return StickyOutcome {
            kind: "constrained",
            final_pick: fresh.clone(),
            reasons: vec![format!("constraints exclude {}", prev.model)],
            horizon_est: None,
        };
    }

    let stay_effort = if let Some(pin) = &constraints.effort {
        clamp_effort(prev_cfg, Some(pin), features)
    } else {
        clamp_effort(prev_cfg, prev.effort.as_deref(), features)
    };
    let stay = ModelPick {
        model: prev.model.clone(),
        tier: config.tiers[prev_tier].name.clone(),
        tier_index: prev_tier,
        effort: stay_effort,
    };

    if fresh.tier_index > prev_tier {
        return StickyOutcome {
            kind: "upgrade",
            final_pick: fresh.clone(),
            reasons: vec![format!(
                "task needs {}; cache on {} forfeited",
                fresh.tier, prev.model
            )],
            horizon_est: None,
        };
    }

    if fresh.tier_index == prev_tier {
        let prev_rank = prev
            .effort
            .as_deref()
            .and_then(effort_rank)
            .unwrap_or(0) as i64;
        let want_rank = fresh
            .effort
            .as_deref()
            .and_then(effort_rank)
            .unwrap_or(0) as i64;
        if want_rank - prev_rank >= st.upgrade_effort_steps {
            let eff = clamp_effort(prev_cfg, fresh.effort.as_deref(), features);
            return StickyOutcome {
                kind: "upgrade_effort",
                final_pick: ModelPick {
                    effort: eff.clone(),
                    ..stay
                },
                reasons: vec![format!(
                    "effort {} -> {} on {}: {} steps up; cache forfeited",
                    prev.effort.as_deref().unwrap_or("none"),
                    eff.as_deref().unwrap_or("none"),
                    prev.model,
                    want_rank - prev_rank
                )],
                horizon_est: None,
            };
        }
        return StickyOutcome {
            kind: "sticky",
            final_pick: stay,
            reasons: vec![format!(
                "same tier; keeping warm cache on {}/{}",
                prev.model,
                prev.effort.as_deref().unwrap_or("none")
            )],
            horizon_est: None,
        };
    }

    let task_changed = features.followup == 0
        && (scores.task_class != prev.task_class
            || ((prev.difficulty - scores.difficulty) as f64) >= st.task_change_delta);
    if !task_changed {
        return StickyOutcome {
            kind: "sticky",
            final_pick: stay,
            reasons: vec![format!(
                "{} would do, but the task continues ({}); keeping {}",
                fresh.tier,
                if features.followup > 0 {
                    "follow-up"
                } else {
                    prev.task_class.as_str()
                },
                prev.model
            )],
            horizon_est: None,
        };
    }

    let policy = &config.policy;
    let pick_cfg = &config.models[&fresh.model];
    let prompt_tokens = features.prompt_tokens as f64;
    let growth = (prompt_tokens - (prev.prompt_tokens as f64)).max(0.0);
    let out_stay = estimate_output_tokens(
        policy,
        &scores.task_class,
        stay.effort.as_deref(),
        features.max_tokens,
    );
    let out_move = estimate_output_tokens(
        policy,
        &scores.task_class,
        fresh.effort.as_deref(),
        features.max_tokens,
    );
    let h = st.horizon_turns.max(1);
    let later = |cfg: &ModelConfig, out: f64| -> f64 {
        ((h - 1) as f64) * warm_turn_cost(cfg, prompt_tokens + growth, prompt_tokens, out)
    };
    let stay_usd = warm_turn_cost(prev_cfg, prompt_tokens, prev.prompt_tokens as f64, out_stay)
        + later(prev_cfg, out_stay);
    let move_usd = cold_turn_cost(pick_cfg, prompt_tokens, out_move) + later(pick_cfg, out_move);

    if move_usd <= stay_usd * (1.0 - st.downgrade_margin) {
        return StickyOutcome {
            kind: "downgrade",
            final_pick: fresh.clone(),
            reasons: vec![format!(
                "task changed ({} -> {}); {} over {} turns ~${:.5} vs staying ~${:.5}",
                prev.task_class, scores.task_class, fresh.model, h, move_usd, stay_usd
            )],
            horizon_est: Some((h, stay_usd, move_usd)),
        };
    }
    StickyOutcome {
        kind: "sticky_cost",
        final_pick: stay,
        reasons: vec![format!(
            "task changed, but the warm cache on {} makes staying cheaper enough (~${:.5} vs ~${:.5} over {} turns)",
            prev.model, stay_usd, move_usd, h
        )],
        horizon_est: Some((h, stay_usd, move_usd)),
    }
}

pub fn attempts_for(
    config: &RouteConfig,
    chosen: &AttemptPlan,
    features: &RequestFeatures,
    needs: &RequestNeeds,
    constraints: &RouteConstraints,
    allow_providers: Option<&[String]>,
) -> Vec<AttemptPlan> {
    let max = config.policy.max_attempts.max(1);
    let mut out = vec![chosen.clone()];
    let mut seen = HashSet::new();
    seen.insert(chosen.model.clone());
    let Some(tier) = tier_of_model(config, &chosen.model) else {
        return out;
    };
    let (_, hi) = tier_bounds(config, constraints);

    let mut add_tier = |tier_idx: usize| {
        for id in &config.tiers[tier_idx].models {
            if out.len() >= max {
                return;
            }
            if seen.contains(id) || !permitted(config, constraints, id, tier_idx, allow_providers) {
                continue;
            }
            if let Some(cfg) = config.models.get(id) {
                if !missing_for(cfg, needs).is_empty() {
                    continue;
                }
                seen.insert(id.clone());
                out.push(AttemptPlan {
                    model: id.clone(),
                    effort: clamp_effort(cfg, chosen.effort.as_deref(), features),
                });
            }
        }
    };

    add_tier(tier);
    if tier < hi {
        add_tier(tier + 1);
    }
    out.truncate(max);
    out
}

pub fn upstream_for(config: &RouteConfig, model_id: &str) -> String {
    if let Some(m) = config.models.get(model_id) {
        return m.upstream.clone();
    }
    if !model_id.contains('/') {
        if let Some(bare) = &config.bare_model_upstream {
            return bare.clone();
        }
    }
    config.default_upstream.clone()
}
