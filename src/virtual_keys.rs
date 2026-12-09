//! Virtual keys, per-key lane allowlists, sliding-window RPM rate limits, and
//! fail-closed Witness-rate USD spend caps for `vitna-runtime-rs`.
//!
//! Configured via `VITNA_VIRTUAL_KEYS` (JSON object mapping 64-character
//! SHA-256 hex key hashes to `{ id, allowedLanes, maxDailyUsd, maxMonthlyUsd, rpm }`)
//! and optional `VITNA_COST_RATES` overrides, matching `platform/runtime/virtual-keys.mjs`.

use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;

use chrono::{DateTime, Utc};
use http::{HeaderMap, StatusCode};
use serde_json::Value;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::ledger::LedgerRow;

/// Per-1M-token USD pricing entry.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CostRate {
    pub input: f64,
    pub output: f64,
    pub cache_read: Option<f64>,
    pub cache_write: Option<f64>,
}

type RateRow = (&'static str, f64, f64, Option<f64>, Option<f64>);

/// Offline Witness list pricing table (USD per 1M tokens), aligned with
/// `platform/runtime/virtual-keys.mjs`. Operators may override or extend
/// entries via `VITNA_COST_RATES`.
pub fn witness_model_rates() -> HashMap<String, CostRate> {
    let entries: &[RateRow] = &[
        // OpenAI
        ("gpt-5.6-luna", 2.5, 10.0, Some(0.25), None),
        ("gpt-5.6-sol", 5.0, 20.0, Some(0.5), None),
        ("gpt-5.4", 2.5, 15.0, Some(0.25), None),
        ("gpt-5.4-mini", 0.75, 4.5, Some(0.075), None),
        ("gpt-5.4-nano", 0.2, 1.25, Some(0.02), None),
        ("gpt-5", 1.25, 10.0, Some(0.125), None),
        ("gpt-5-mini", 0.25, 2.0, Some(0.025), None),
        ("gpt-5-nano", 0.05, 0.4, Some(0.005), None),
        ("gpt-4.1", 2.0, 8.0, Some(0.5), None),
        ("gpt-4.1-mini", 0.4, 1.6, Some(0.1), None),
        ("gpt-4.1-nano", 0.1, 0.4, Some(0.025), None),
        ("gpt-4o", 2.5, 10.0, Some(1.25), None),
        ("gpt-4o-mini", 0.15, 0.6, Some(0.075), None),
        ("o3", 2.0, 8.0, Some(0.5), None),
        ("o4-mini", 1.1, 4.4, Some(0.275), None),
        ("text-embedding-3-small", 0.02, 0.0, None, None),
        ("text-embedding-3-large", 0.13, 0.0, None, None),
        // Anthropic
        ("claude-opus-4-6", 15.0, 75.0, Some(1.5), Some(18.75)),
        ("claude-opus-4.6", 15.0, 75.0, Some(1.5), Some(18.75)),
        ("claude-sonnet-4-6", 3.0, 15.0, Some(0.3), Some(3.75)),
        ("claude-sonnet-4.6", 3.0, 15.0, Some(0.3), Some(3.75)),
        ("claude-haiku-4-5", 1.0, 5.0, Some(0.1), Some(1.25)),
        ("claude-haiku-4.5", 1.0, 5.0, Some(0.1), Some(1.25)),
        ("claude-opus-4-5", 15.0, 75.0, Some(1.5), Some(18.75)),
        ("claude-sonnet-4-5", 3.0, 15.0, Some(0.3), Some(3.75)),
        ("claude-3-7-sonnet", 3.0, 15.0, Some(0.3), Some(3.75)),
        ("claude-3-5-sonnet", 3.0, 15.0, Some(0.3), Some(3.75)),
        ("claude-3-5-haiku", 0.8, 4.0, Some(0.08), Some(1.0)),
        // Google
        ("gemini-3-pro", 2.0, 12.0, Some(0.2), None),
        ("gemini-3-flash", 0.5, 3.0, Some(0.05), None),
        ("gemini-2.5-pro", 1.25, 10.0, Some(0.31), None),
        ("gemini-2.5-flash", 0.3, 2.5, Some(0.075), None),
        ("gemini-2.5-flash-lite", 0.1, 0.4, Some(0.025), None),
        // DeepSeek
        ("deepseek-chat", 0.27, 1.1, Some(0.07), None),
        ("deepseek-reasoner", 0.55, 2.19, Some(0.14), None),
        ("deepseek-v3", 0.27, 1.1, Some(0.07), None),
        ("deepseek-r1", 0.55, 2.19, Some(0.14), None),
        // Mistral / xAI / Meta
        ("mistral-large", 2.0, 6.0, None, None),
        ("mistral-small", 0.1, 0.3, None, None),
        ("grok-3", 3.0, 15.0, Some(0.75), None),
        ("grok-3-mini", 0.3, 0.5, Some(0.075), None),
        ("llama-4-maverick", 0.2, 0.6, None, None),
        ("llama-4-scout", 0.1, 0.3, None, None),
        ("llama-3.3-70b", 0.2, 0.6, None, None),
    ];
    entries
        .iter()
        .map(|&(name, input, output, cache_read, cache_write)| {
            (
                name.to_string(),
                CostRate {
                    input,
                    output,
                    cache_read,
                    cache_write,
                },
            )
        })
        .collect()
}

/// Compute lowercase SHA-256 hex digest of a raw virtual key secret.
pub fn hash_virtual_key(raw: &str) -> String {
    let mut h = Sha256::new();
    h.update(raw.as_bytes());
    hex::encode(h.finalize())
}

fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(input);
    let out = h.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

/// Parse optional `VITNA_COST_RATES` JSON map of model cost overrides.
pub fn parse_cost_rates(raw: Option<&str>) -> Result<HashMap<String, CostRate>, String> {
    let Some(text) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(HashMap::new());
    };
    let parsed: Value = serde_json::from_str(text)
        .map_err(|e| format!("VITNA_COST_RATES is not valid JSON: {e}"))?;
    let Some(obj) = parsed.as_object() else {
        return Err("VITNA_COST_RATES must be a JSON object mapping model names to rates.".to_string());
    };
    let mut rates = HashMap::new();
    for (name, val) in obj {
        let Some(entry) = val.as_object() else {
            return Err(format!(
                "VITNA_COST_RATES[{name:?}] must be an object with numeric input and output rates."
            ));
        };
        let input = entry
            .get("input")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| {
                format!(
                    "VITNA_COST_RATES[{name:?}].input must be a non-negative finite number."
                )
            })?;
        let output = entry
            .get("output")
            .and_then(Value::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0)
            .ok_or_else(|| {
                format!(
                    "VITNA_COST_RATES[{name:?}].output must be a non-negative finite number."
                )
            })?;
        let cache_read = match entry.get("cacheRead") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .ok_or_else(|| {
                        format!(
                            "VITNA_COST_RATES[{name:?}].cacheRead must be a non-negative finite number."
                        )
                    })?,
            ),
        };
        let cache_write = match entry.get("cacheWrite") {
            None | Some(Value::Null) => None,
            Some(v) => Some(
                v.as_f64()
                    .filter(|n| n.is_finite() && *n >= 0.0)
                    .ok_or_else(|| {
                        format!(
                            "VITNA_COST_RATES[{name:?}].cacheWrite must be a non-negative finite number."
                        )
                    })?,
            ),
        };
        rates.insert(
            name.trim().to_ascii_lowercase(),
            CostRate {
                input,
                output,
                cache_read,
                cache_write,
            },
        );
    }
    Ok(rates)
}

/// Normalize a model slug (`openai/gpt-5.4` -> `gpt-5.4`) and look up overrides
/// first, then built-in Witness list pricing.
pub fn lookup_cost_rate(
    model: &str,
    overrides: &HashMap<String, CostRate>,
    builtin: &HashMap<String, CostRate>,
) -> Option<CostRate> {
    let lower = model.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return None;
    }
    let stripped = lower.rsplit('/').next().unwrap_or(&lower);
    let mut candidates = vec![lower.as_str(), stripped];

    // Also try stripping trailing `-YYYYMMDD` or `-YYYY-MM-DD` date snapshots.
    let without_date = strip_date_suffix(stripped);
    if without_date != stripped {
        candidates.push(without_date);
    }

    for candidate in &candidates {
        if let Some(rate) = overrides.get(*candidate) {
            return Some(*rate);
        }
    }
    for candidate in &candidates {
        if let Some(rate) = builtin.get(*candidate) {
            return Some(*rate);
        }
    }
    None
}

fn strip_date_suffix(slug: &str) -> &str {
    // Match trailing `-YYYYMMDD` (9 bytes) or `-YYYY-MM-DD` (11 bytes).
    if slug.len() > 11 {
        let tail = &slug[slug.len() - 11..];
        let b = tail.as_bytes();
        if b[0] == b'-'
            && b[5] == b'-'
            && b[8] == b'-'
            && b[1..5].iter().all(u8::is_ascii_digit)
            && b[6..8].iter().all(u8::is_ascii_digit)
            && b[9..11].iter().all(u8::is_ascii_digit)
        {
            return &slug[..slug.len() - 11];
        }
    }
    if slug.len() > 9 {
        let tail = &slug[slug.len() - 9..];
        let b = tail.as_bytes();
        if b[0] == b'-' && b[1..9].iter().all(u8::is_ascii_digit) {
            return &slug[..slug.len() - 9];
        }
    }
    slug
}

/// Calculate USD cost from normalized token counts where `input_tokens`
/// already includes `cache_read_tokens` and `cache_write_tokens`.
pub fn calculate_usage_cost_usd(
    input_tokens: u64,
    output_tokens: u64,
    cache_read_tokens: u64,
    cache_write_tokens: u64,
    rate: CostRate,
) -> f64 {
    let uncached = input_tokens.saturating_sub(cache_read_tokens.saturating_add(cache_write_tokens));
    let cache_read_rate = rate.cache_read.unwrap_or(rate.input);
    let cache_write_rate = rate.cache_write.unwrap_or(rate.input);
    (uncached as f64 * rate.input
        + cache_read_tokens as f64 * cache_read_rate
        + cache_write_tokens as f64 * cache_write_rate
        + output_tokens as f64 * rate.output)
        / 1_000_000.0
}

#[derive(Debug, Clone)]
pub struct VirtualKeyPolicy {
    pub id: String,
    digest: [u8; 32],
    pub allowed_lanes: Option<Vec<String>>,
    pub max_daily_usd: Option<f64>,
    pub max_monthly_usd: Option<f64>,
    pub rpm: Option<u32>,
}

impl VirtualKeyPolicy {
    pub fn has_spend_cap(&self) -> bool {
        self.max_daily_usd.is_some() || self.max_monthly_usd.is_some()
    }
}

#[derive(Debug, Clone)]
pub enum VirtualKeyAuthVerdict {
    Admitted(VirtualKeyPolicy),
    Absent,
    Refused,
}

#[derive(Debug, Clone)]
pub struct VirtualKeyRefusal {
    pub status: StatusCode,
    pub code: &'static str,
    pub message: String,
    pub retry_after_secs: Option<u64>,
}

#[derive(Default)]
struct KeyUsageState {
    rpm_stamps: VecDeque<i64>,
    day_key: String,
    day_usd: f64,
    month_key: String,
    month_usd: f64,
}

pub struct VirtualKeyStore {
    keys: Vec<VirtualKeyPolicy>,
    by_id: HashMap<String, usize>,
    overrides: HashMap<String, CostRate>,
    builtin: HashMap<String, CostRate>,
    usage: Mutex<HashMap<String, KeyUsageState>>,
}

fn is_safe_key_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.' | b':' | b'/' | b'@'))
}

fn utc_day_month(now_ms: i64) -> (String, String) {
    let dt = DateTime::<Utc>::from_timestamp_millis(now_ms).unwrap_or_else(Utc::now);
    let iso = dt.format("%Y-%m-%d").to_string();
    let month = iso[..7].to_string();
    (iso, month)
}

fn parse_bearer(header: &str) -> Option<&str> {
    let trimmed = header.trim();
    if trimmed.len() < 7 {
        return None;
    }
    if !trimmed[..6].eq_ignore_ascii_case("bearer") {
        return None;
    }
    let rest = &trimmed[6..];
    if !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let token = rest.trim();
    if token.is_empty() {
        None
    } else {
        Some(token)
    }
}

impl VirtualKeyStore {
    pub fn from_env(
        virtual_keys_raw: Option<&str>,
        cost_rates_raw: Option<&str>,
    ) -> Result<Option<Self>, String> {
        let overrides = parse_cost_rates(cost_rates_raw)?;
        let Some(raw) = virtual_keys_raw.map(str::trim).filter(|s| !s.is_empty()) else {
            return Ok(None);
        };
        let parsed: Value = serde_json::from_str(raw)
            .map_err(|e| format!("VITNA_VIRTUAL_KEYS is not valid JSON: {e}"))?;
        let Some(obj) = parsed.as_object() else {
            return Err(
                "VITNA_VIRTUAL_KEYS must be a JSON object mapping 64-hex SHA-256 hashes to policies."
                    .to_string(),
            );
        };
        if obj.is_empty() {
            return Err("VITNA_VIRTUAL_KEYS must define at least one virtual key.".to_string());
        }

        let mut keys = Vec::with_capacity(obj.len());
        let mut by_id = HashMap::with_capacity(obj.len());

        for (hash_hex, entry) in obj {
            let trimmed_hash = hash_hex.trim();
            if trimmed_hash.len() != 64 || !trimmed_hash.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(format!(
                    "VITNA_VIRTUAL_KEYS key {hash_hex:?} must be a 64-character SHA-256 hex digest."
                ));
            }
            let decoded = hex::decode(trimmed_hash)
                .map_err(|_| format!("VITNA_VIRTUAL_KEYS key {hash_hex:?} is invalid hex."))?;
            let mut digest = [0u8; 32];
            digest.copy_from_slice(&decoded);

            let Some(policy) = entry.as_object() else {
                return Err(format!("VITNA_VIRTUAL_KEYS[{hash_hex:?}] must be a JSON object."));
            };
            let id = policy
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| is_safe_key_id(s))
                .ok_or_else(|| {
                    format!(
                        "VITNA_VIRTUAL_KEYS[{hash_hex:?}].id must be 1..64 safe identifier characters."
                    )
                })?
                .to_string();
            if by_id.contains_key(&id) {
                return Err(format!(
                    "VITNA_VIRTUAL_KEYS defines duplicate key id {id:?}."
                ));
            }

            let allowed_lanes = match policy.get("allowedLanes") {
                None | Some(Value::Null) => None,
                Some(Value::Array(arr)) => {
                    let mut lanes = Vec::with_capacity(arr.len());
                    for item in arr {
                        let s = item
                            .as_str()
                            .map(str::trim)
                            .filter(|v| !v.is_empty())
                            .ok_or_else(|| {
                                format!(
                                    "VITNA_VIRTUAL_KEYS[{id:?}].allowedLanes entries must be non-empty strings."
                                )
                            })?;
                        lanes.push(s.to_string());
                    }
                    Some(lanes)
                }
                Some(_) => {
                    return Err(format!(
                        "VITNA_VIRTUAL_KEYS[{id:?}].allowedLanes must be an array of lane strings."
                    ));
                }
            };

            let max_daily_usd = match policy.get("maxDailyUsd") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_f64()
                        .filter(|n| n.is_finite() && *n > 0.0)
                        .ok_or_else(|| {
                            format!(
                                "VITNA_VIRTUAL_KEYS[{id:?}].maxDailyUsd must be a positive finite number."
                            )
                        })?,
                ),
            };
            let max_monthly_usd = match policy.get("maxMonthlyUsd") {
                None | Some(Value::Null) => None,
                Some(v) => Some(
                    v.as_f64()
                        .filter(|n| n.is_finite() && *n > 0.0)
                        .ok_or_else(|| {
                            format!(
                                "VITNA_VIRTUAL_KEYS[{id:?}].maxMonthlyUsd must be a positive finite number."
                            )
                        })?,
                ),
            };
            let rpm = match policy.get("rpm") {
                None | Some(Value::Null) => None,
                Some(v) => {
                    let n = v.as_u64().filter(|&x| x >= 1 && x <= u32::MAX as u64).ok_or_else(
                        || {
                            format!(
                                "VITNA_VIRTUAL_KEYS[{id:?}].rpm must be a positive integer."
                            )
                        },
                    )?;
                    Some(n as u32)
                }
            };

            by_id.insert(id.clone(), keys.len());
            keys.push(VirtualKeyPolicy {
                id,
                digest,
                allowed_lanes,
                max_daily_usd,
                max_monthly_usd,
                rpm,
            });
        }

        Ok(Some(Self {
            keys,
            by_id,
            overrides,
            builtin: witness_model_rates(),
            usage: Mutex::new(HashMap::new()),
        }))
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    fn match_token(&self, token: &str) -> Option<VirtualKeyPolicy> {
        let digest = sha256_bytes(token.as_bytes());
        let mut matched: Option<usize> = None;
        for (idx, key) in self.keys.iter().enumerate() {
            if bool::from(key.digest.ct_eq(&digest)) {
                matched = Some(idx);
            }
        }
        matched.map(|idx| self.keys[idx].clone())
    }

    pub fn verify_headers(&self, headers: &HeaderMap) -> VirtualKeyAuthVerdict {
        let auth_header = headers
            .get(http::header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());
        let x_api_key = headers
            .get("x-api-key")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty());

        if auth_header.is_none() && x_api_key.is_none() {
            return VirtualKeyAuthVerdict::Absent;
        }
        if let Some(auth) = auth_header {
            if let Some(token) = parse_bearer(auth) {
                if let Some(policy) = self.match_token(token) {
                    return VirtualKeyAuthVerdict::Admitted(policy);
                }
            }
        }
        if let Some(api_key) = x_api_key {
            if let Some(policy) = self.match_token(api_key) {
                return VirtualKeyAuthVerdict::Admitted(policy);
            }
        }
        VirtualKeyAuthVerdict::Refused
    }

    /// Check lane allowlist, per-key sliding-window RPM, fail-closed unknown
    /// model rate for capped keys, and daily/monthly USD spend caps.
    pub fn check_admission(
        &self,
        policy: &VirtualKeyPolicy,
        lane: Option<&str>,
        model_hint: Option<&str>,
        policy_priced: bool,
        now_ms: i64,
    ) -> Result<(), VirtualKeyRefusal> {
        if let Some(allowed) = &policy.allowed_lanes {
            let permitted = match lane {
                Some(l) => allowed.iter().any(|entry| entry == l || entry == "*"),
                None => allowed.iter().any(|entry| entry == "*"),
            };
            if !permitted {
                return Err(VirtualKeyRefusal {
                    status: StatusCode::FORBIDDEN,
                    code: "lane_not_allowed",
                    message: format!(
                        "Virtual key {:?} is not authorized for lane {:?}.",
                        policy.id,
                        lane.unwrap_or("passthrough")
                    ),
                    retry_after_secs: None,
                });
            }
        }

        if policy.has_spend_cap() && !policy_priced {
            if let Some(model) = model_hint {
                if lookup_cost_rate(model, &self.overrides, &self.builtin).is_none() {
                    return Err(VirtualKeyRefusal {
                        status: StatusCode::PAYMENT_REQUIRED,
                        code: "unknown_model_rate",
                        message: format!(
                            "Virtual key {:?} enforces a USD spend cap, but no Witness or VITNA_COST_RATES pricing exists for model {:?}; refusing fail-closed.",
                            policy.id, model
                        ),
                        retry_after_secs: None,
                    });
                }
            }
        }

        let (day_key, month_key) = utc_day_month(now_ms);
        let mut guard = self.usage.lock().expect("virtual keys usage mutex");
        let entry = guard.entry(policy.id.clone()).or_default();

        if entry.day_key != day_key {
            entry.day_key = day_key;
            entry.day_usd = 0.0;
        }
        if entry.month_key != month_key {
            entry.month_key = month_key;
            entry.month_usd = 0.0;
        }

        if let Some(max_daily) = policy.max_daily_usd {
            if entry.day_usd >= max_daily {
                return Err(VirtualKeyRefusal {
                    status: StatusCode::PAYMENT_REQUIRED,
                    code: "spend_cap_exceeded",
                    message: format!(
                        "Virtual key {:?} reached its daily USD spend cap (${:.4} / ${:.2}).",
                        policy.id, entry.day_usd, max_daily
                    ),
                    retry_after_secs: None,
                });
            }
        }
        if let Some(max_monthly) = policy.max_monthly_usd {
            if entry.month_usd >= max_monthly {
                return Err(VirtualKeyRefusal {
                    status: StatusCode::PAYMENT_REQUIRED,
                    code: "spend_cap_exceeded",
                    message: format!(
                        "Virtual key {:?} reached its monthly USD spend cap (${:.4} / ${:.2}).",
                        policy.id, entry.month_usd, max_monthly
                    ),
                    retry_after_secs: None,
                });
            }
        }

        if let Some(rpm) = policy.rpm {
            let window_start = now_ms - 60_000;
            while let Some(&front) = entry.rpm_stamps.front() {
                if front <= window_start {
                    entry.rpm_stamps.pop_front();
                } else {
                    break;
                }
            }
            if entry.rpm_stamps.len() >= rpm as usize {
                let oldest = entry.rpm_stamps.front().copied().unwrap_or(now_ms);
                let wait_ms = (oldest + 60_000 - now_ms).max(1_000);
                let retry_after = ((wait_ms + 999) / 1000) as u64;
                return Err(VirtualKeyRefusal {
                    status: StatusCode::TOO_MANY_REQUESTS,
                    code: "rate_limit_exceeded",
                    message: format!(
                        "Virtual key {:?} exceeded its rate limit of {} requests per minute.",
                        policy.id, rpm
                    ),
                    retry_after_secs: Some(retry_after),
                });
            }
            entry.rpm_stamps.push_back(now_ms);
        }

        Ok(())
    }

    /// Record USD spend for a served request (if `key_id` is a configured virtual key).
    #[allow(clippy::too_many_arguments)]
    pub fn record_spend(
        &self,
        key_id: &str,
        model: &str,
        input_tokens: u64,
        output_tokens: u64,
        cache_read_tokens: u64,
        cache_write_tokens: u64,
        upstream_cost_usd: Option<f64>,
        now_ms: i64,
    ) -> Option<f64> {
        if !self.by_id.contains_key(key_id) {
            return None;
        }
        let cost = match upstream_cost_usd.filter(|c| c.is_finite() && *c >= 0.0) {
            Some(c) => c,
            None => {
                let rate = lookup_cost_rate(model, &self.overrides, &self.builtin)?;
                calculate_usage_cost_usd(
                    input_tokens,
                    output_tokens,
                    cache_read_tokens,
                    cache_write_tokens,
                    rate,
                )
            }
        };

        let (day_key, month_key) = utc_day_month(now_ms);
        let mut guard = self.usage.lock().expect("virtual keys usage mutex");
        let entry = guard.entry(key_id.to_string()).or_default();
        if entry.day_key != day_key {
            entry.day_key = day_key;
            entry.day_usd = 0.0;
        }
        if entry.month_key != month_key {
            entry.month_key = month_key;
            entry.month_usd = 0.0;
        }
        entry.day_usd += cost;
        entry.month_usd += cost;
        Some(cost)
    }

    /// Hook invoked by `LedgerWriter::write` on every completed request.
    pub fn record_ledger_row(&self, row: &LedgerRow) {
        if row.outcome != "served" {
            return;
        }
        let Some(client) = row.client.as_deref() else {
            return;
        };
        if !self.by_id.contains_key(client) {
            return;
        }
        let now_ms = DateTime::parse_from_rfc3339(&row.at)
            .map(|dt| dt.timestamp_millis())
            .unwrap_or_else(|_| Utc::now().timestamp_millis());
        let _ = self.record_spend(
            client,
            &row.model,
            row.input_tokens.unwrap_or(0),
            row.output_tokens.unwrap_or(0),
            row.cache_read_tokens.unwrap_or(0),
            row.cache_write_tokens.unwrap_or(0),
            row.cost_usd,
            now_ms,
        );
    }

    pub fn spend_snapshot(&self, key_id: &str, now_ms: i64) -> (f64, f64) {
        let (day_key, month_key) = utc_day_month(now_ms);
        let guard = self.usage.lock().expect("virtual keys usage mutex");
        let Some(entry) = guard.get(key_id) else {
            return (0.0, 0.0);
        };
        let day = if entry.day_key == day_key {
            entry.day_usd
        } else {
            0.0
        };
        let month = if entry.month_key == month_key {
            entry.month_usd
        } else {
            0.0
        };
        (day, month)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderValue;

    #[test]
    fn cached_token_cost_does_not_double_count_cached_input() {
        let rate = CostRate {
            input: 3.0,
            output: 15.0,
            cache_read: Some(0.3),
            cache_write: Some(3.75),
        };
        let cost = calculate_usage_cost_usd(1_000_000, 0, 800_000, 100_000, rate);
        assert!((cost - 0.915).abs() < 1e-9, "got {cost}");
    }

    #[test]
    fn virtual_key_enforces_lanes_rpm_unknown_model_and_spend_caps() {
        let raw_key = "vk_live_test_secret_12345";
        let hash = hash_virtual_key(raw_key);
        let cfg = serde_json::json!({
            hash: {
                "id": "team-ml",
                "allowedLanes": ["vitna/support"],
                "maxDailyUsd": 1.0,
                "maxMonthlyUsd": 10.0,
                "rpm": 2
            }
        })
        .to_string();

        let store = VirtualKeyStore::from_env(Some(&cfg), None)
            .expect("valid config")
            .expect("store created");

        let mut headers = HeaderMap::new();
        headers.insert(
            http::header::AUTHORIZATION,
            HeaderValue::from_str(&format!("Bearer {raw_key}")).unwrap(),
        );
        let policy = match store.verify_headers(&headers) {
            VirtualKeyAuthVerdict::Admitted(p) => p,
            other => panic!("expected admitted, got {other:?}"),
        };
        assert_eq!(policy.id, "team-ml");

        let t0 = 1_760_000_000_000i64;
        // Disallowed lane -> 403
        let err = store
            .check_admission(&policy, Some("vitna/other"), Some("claude-sonnet-4-6"), false, t0)
            .unwrap_err();
        assert_eq!(err.status, StatusCode::FORBIDDEN);
        assert_eq!(err.code, "lane_not_allowed");

        // Unknown model rate on spend-capped key -> 402 fail-closed
        let err = store
            .check_admission(&policy, Some("vitna/support"), Some("mystery-model-99"), false, t0)
            .unwrap_err();
        assert_eq!(err.status, StatusCode::PAYMENT_REQUIRED);
        assert_eq!(err.code, "unknown_model_rate");

        // Two requests within 1 minute pass; third hits 429 RPM limit.
        assert!(store
            .check_admission(&policy, Some("vitna/support"), Some("claude-sonnet-4-6"), false, t0)
            .is_ok());
        assert!(store
            .check_admission(
                &policy,
                Some("vitna/support"),
                Some("claude-sonnet-4-6"),
                false,
                t0 + 1_000
            )
            .is_ok());
        let rpm_err = store
            .check_admission(
                &policy,
                Some("vitna/support"),
                Some("claude-sonnet-4-6"),
                false,
                t0 + 2_000,
            )
            .unwrap_err();
        assert_eq!(rpm_err.status, StatusCode::TOO_MANY_REQUESTS);
        assert!(rpm_err.retry_after_secs.unwrap_or(0) >= 1);

        // Record $1.20 spend -> next minute's call hits 402 daily spend cap.
        let spent = store
            .record_spend(
                "team-ml",
                "claude-sonnet-4-6",
                400_000,
                0,
                0,
                0,
                None,
                t0 + 2_000,
            )
            .unwrap();
        assert!((spent - 1.2).abs() < 1e-9);
        let cap_err = store
            .check_admission(
                &policy,
                Some("vitna/support"),
                Some("claude-sonnet-4-6"),
                false,
                t0 + 65_000,
            )
            .unwrap_err();
        assert_eq!(cap_err.status, StatusCode::PAYMENT_REQUIRED);
        assert_eq!(cap_err.code, "spend_cap_exceeded");
    }
}
