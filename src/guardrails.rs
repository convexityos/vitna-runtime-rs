use std::collections::{BTreeSet, HashMap};
use std::sync::OnceLock;

use regex::Regex;
use serde_json::Value;

pub const ALL_GUARDRAIL_RULES: &[&str] = &[
    "private_key",
    "aws_access_key",
    "anthropic_api_key",
    "openai_api_key",
    "github_token",
    "stripe_secret_key",
    "vitna_key",
    "jwt",
    "ssn",
    "credit_card",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardrailMode {
    Off,
    Audit,
    Redact,
    Block,
}

impl GuardrailMode {
    pub fn as_str(self) -> &'static str {
        match self {
            GuardrailMode::Off => "off",
            GuardrailMode::Audit => "audit",
            GuardrailMode::Redact => "redact",
            GuardrailMode::Block => "block",
        }
    }
}

#[derive(Debug, Clone)]
pub struct GuardrailEngine {
    mode: GuardrailMode,
    enabled_rules: BTreeSet<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardrailReport {
    pub mode: GuardrailMode,
    pub matched_rules: Vec<String>,
    pub match_count: usize,
    pub redacted: bool,
    pub blocked: bool,
}

impl GuardrailReport {
    pub fn header_value(&self) -> Option<String> {
        if self.matched_rules.is_empty() {
            return None;
        }
        Some(format!(
            "{}:{}",
            self.mode.as_str(),
            self.matched_rules.join(",")
        ))
    }
}

struct CompiledRule {
    name: &'static str,
    regex: Regex,
    validator: Option<fn(&str) -> bool>,
}

fn valid_ssn(candidate: &str) -> bool {
    let bytes = candidate.as_bytes();
    if bytes.len() != 11 || bytes[3] != b'-' || bytes[6] != b'-' {
        return false;
    }
    let area: u32 = candidate[0..3].parse().unwrap_or(0);
    let group: u32 = candidate[4..6].parse().unwrap_or(0);
    let serial: u32 = candidate[7..11].parse().unwrap_or(0);
    if area == 0 || area == 666 || area >= 900 || group == 0 || serial == 0 {
        return false;
    }
    true
}

fn valid_luhn_card(candidate: &str) -> bool {
    let mut digits = Vec::with_capacity(19);
    for b in candidate.bytes() {
        if b.is_ascii_digit() {
            digits.push(b - b'0');
        } else if b != b' ' && b != b'-' {
            return false;
        }
    }
    if !(13..=19).contains(&digits.len()) {
        return false;
    }
    // Reject all-identical digit runs like 0000000000000000.
    if digits.iter().all(|&d| d == digits[0]) {
        return false;
    }
    let mut sum: u32 = 0;
    let mut double = false;
    for &d in digits.iter().rev() {
        let mut val = u32::from(d);
        if double {
            val *= 2;
            if val > 9 {
                val -= 9;
            }
        }
        sum += val;
        double = !double;
    }
    sum.is_multiple_of(10)
}

fn compiled_rules() -> &'static [CompiledRule] {
    static RULES: OnceLock<Vec<CompiledRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            CompiledRule {
                name: "private_key",
                regex: Regex::new(
                    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----[\s\S]*?-----END (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----|-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----",
                )
                .expect("private_key regex"),
                validator: None,
            },
            CompiledRule {
                name: "aws_access_key",
                regex: Regex::new(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b").expect("aws regex"),
                validator: None,
            },
            CompiledRule {
                name: "anthropic_api_key",
                regex: Regex::new(r"\bsk-ant-(?:api\d{2}-)?[A-Za-z0-9_-]{20,}\b")
                    .expect("anthropic regex"),
                validator: None,
            },
            CompiledRule {
                name: "openai_api_key",
                regex: Regex::new(r"\bsk-(?:proj-|svcacct-|live-|test-)?[A-Za-z0-9_-]{20,}\b")
                    .expect("openai regex"),
                validator: Some(|s| !s.starts_with("sk-ant-")),
            },
            CompiledRule {
                name: "github_token",
                regex: Regex::new(
                    r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b",
                )
                .expect("github regex"),
                validator: None,
            },
            CompiledRule {
                name: "stripe_secret_key",
                regex: Regex::new(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b")
                    .expect("stripe regex"),
                validator: None,
            },
            CompiledRule {
                name: "vitna_key",
                regex: Regex::new(
                    r"\bvitna_(?:key|push|web|web_owner|search|unblock)_[A-Za-z0-9_-]{20,}\b",
                )
                .expect("vitna_key regex"),
                validator: None,
            },
            CompiledRule {
                name: "jwt",
                regex: Regex::new(
                    r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b",
                )
                .expect("jwt regex"),
                validator: None,
            },
            CompiledRule {
                name: "ssn",
                regex: Regex::new(r"\b\d{3}-\d{2}-\d{4}\b").expect("ssn regex"),
                validator: Some(valid_ssn),
            },
            CompiledRule {
                name: "credit_card",
                regex: Regex::new(r"\b(?:\d[ -]?){13,19}\b").expect("credit_card regex"),
                validator: Some(valid_luhn_card),
            },
        ]
    })
}

impl GuardrailEngine {
    /// Build from `VITNA_GUARDRAILS_MODE` (`off | audit | redact | block`) and
    /// optional `VITNA_GUARDRAILS_RULES` (comma-separated rule IDs).
    pub fn from_env(env: &HashMap<String, String>) -> Result<Self, String> {
        let mode_raw = env
            .get("VITNA_GUARDRAILS_MODE")
            .map(|s| s.trim().to_ascii_lowercase())
            .unwrap_or_default();

        let mode = match mode_raw.as_str() {
            "" | "off" | "none" | "false" | "0" => GuardrailMode::Off,
            "audit" | "log" => GuardrailMode::Audit,
            "redact" | "mask" => GuardrailMode::Redact,
            "block" | "deny" => GuardrailMode::Block,
            other => {
                return Err(format!(
                    "VITNA_GUARDRAILS_MODE must be one of off, audit, redact, block; got {other:?}"
                ));
            }
        };

        let mut enabled_rules = BTreeSet::new();
        if let Some(raw_rules) = env
            .get("VITNA_GUARDRAILS_RULES")
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
        {
            for item in raw_rules.split(',') {
                let name = item.trim().to_ascii_lowercase();
                if name.is_empty() {
                    continue;
                }
                if !ALL_GUARDRAIL_RULES.contains(&name.as_str()) {
                    return Err(format!(
                        "Unknown rule {name:?} in VITNA_GUARDRAILS_RULES; supported rules: {}",
                        ALL_GUARDRAIL_RULES.join(", ")
                    ));
                }
                enabled_rules.insert(name);
            }
        } else {
            for &name in ALL_GUARDRAIL_RULES {
                enabled_rules.insert(name.to_string());
            }
        }

        Ok(Self {
            mode,
            enabled_rules,
        })
    }

    pub fn mode(&self) -> GuardrailMode {
        self.mode
    }

    /// Scan (and optionally redact in-place) prompt-bearing fields of an OpenAI
    /// `/v1/chat/completions` or Anthropic `/v1/messages` JSON body before
    /// upstream dispatch. Strictly zero-retention: returns only triggered rule
    /// IDs and match counts, never the matched values.
    pub fn apply(&self, body: &mut Value) -> GuardrailReport {
        if self.mode == GuardrailMode::Off || self.enabled_rules.is_empty() {
            return GuardrailReport {
                mode: self.mode,
                matched_rules: Vec::new(),
                match_count: 0,
                redacted: false,
                blocked: false,
            };
        }

        let mut matched = BTreeSet::new();
        let mut match_count = 0usize;
        let redact = self.mode == GuardrailMode::Redact;

        if let Some(obj) = body.as_object_mut() {
            if let Some(sys) = obj.get_mut("system") {
                self.scan_content_value(sys, redact, &mut matched, &mut match_count);
            }
            if let Some(messages) = obj.get_mut("messages").and_then(Value::as_array_mut) {
                for msg in messages.iter_mut() {
                    if let Some(msg_obj) = msg.as_object_mut() {
                        if let Some(content) = msg_obj.get_mut("content") {
                            self.scan_content_value(
                                content,
                                redact,
                                &mut matched,
                                &mut match_count,
                            );
                        }
                        if let Some(tool_calls) =
                            msg_obj.get_mut("tool_calls").and_then(Value::as_array_mut)
                        {
                            for tc in tool_calls.iter_mut() {
                                if let Some(args) = tc
                                    .as_object_mut()
                                    .and_then(|o| o.get_mut("function"))
                                    .and_then(Value::as_object_mut)
                                    .and_then(|f| f.get_mut("arguments"))
                                {
                                    self.scan_content_value(
                                        args,
                                        redact,
                                        &mut matched,
                                        &mut match_count,
                                    );
                                }
                            }
                        }
                    }
                }
            }
            if let Some(prompt) = obj.get_mut("prompt") {
                self.scan_content_value(prompt, redact, &mut matched, &mut match_count);
            }
            if let Some(input) = obj.get_mut("input") {
                self.scan_content_value(input, redact, &mut matched, &mut match_count);
            }
        }

        let matched_rules: Vec<String> = matched.into_iter().collect();
        let triggered = !matched_rules.is_empty();
        GuardrailReport {
            mode: self.mode,
            matched_rules,
            match_count,
            redacted: triggered && self.mode == GuardrailMode::Redact,
            blocked: triggered && self.mode == GuardrailMode::Block,
        }
    }

    fn scan_content_value(
        &self,
        value: &mut Value,
        redact: bool,
        matched: &mut BTreeSet<String>,
        match_count: &mut usize,
    ) {
        match value {
            Value::String(text) => {
                if let Some(replaced) = self.scan_string(text, redact, matched, match_count) {
                    *text = replaced;
                }
            }
            Value::Array(items) => {
                for item in items.iter_mut() {
                    self.scan_content_value(item, redact, matched, match_count);
                }
            }
            Value::Object(map) => {
                for key in ["text", "content", "input", "arguments"] {
                    if let Some(child) = map.get_mut(key) {
                        self.scan_content_value(child, redact, matched, match_count);
                    }
                }
            }
            _ => {}
        }
    }

    fn scan_string(
        &self,
        text: &str,
        redact: bool,
        matched: &mut BTreeSet<String>,
        match_count: &mut usize,
    ) -> Option<String> {
        let mut current = text.to_string();
        let mut modified = false;

        for rule in compiled_rules() {
            if !self.enabled_rules.contains(rule.name) {
                continue;
            }
            let placeholder = format!("[REDACTED:{}]", rule.name.to_ascii_uppercase());
            let mut local_hits = 0usize;
            let mut next = String::with_capacity(current.len());
            let mut last_end = 0usize;

            for m in rule.regex.find_iter(&current) {
                let candidate = m.as_str();
                if let Some(validate) = rule.validator {
                    if !validate(candidate) {
                        continue;
                    }
                }
                local_hits += 1;
                if redact {
                    next.push_str(&current[last_end..m.start()]);
                    next.push_str(&placeholder);
                    last_end = m.end();
                }
            }

            if local_hits > 0 {
                matched.insert(rule.name.to_string());
                *match_count += local_hits;
                if redact {
                    next.push_str(&current[last_end..]);
                    current = next;
                    modified = true;
                }
            }
        }

        if modified {
            Some(current)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn guardrails_from_env_validates_modes_and_rules() {
        let empty = HashMap::new();
        assert_eq!(GuardrailEngine::from_env(&empty).unwrap().mode(), GuardrailMode::Off);

        let mut env = HashMap::new();
        env.insert("VITNA_GUARDRAILS_MODE".to_string(), "redact".to_string());
        env.insert(
            "VITNA_GUARDRAILS_RULES".to_string(),
            "aws_access_key, ssn".to_string(),
        );
        let eng = GuardrailEngine::from_env(&env).unwrap();
        assert_eq!(eng.mode(), GuardrailMode::Redact);

        env.insert("VITNA_GUARDRAILS_RULES".to_string(), "bogus_rule".to_string());
        assert!(GuardrailEngine::from_env(&env).is_err());

        let mut bad_mode = HashMap::new();
        bad_mode.insert("VITNA_GUARDRAILS_MODE".to_string(), "explode".to_string());
        assert!(GuardrailEngine::from_env(&bad_mode).is_err());
    }

    #[test]
    fn guardrails_redact_secrets_and_pii_while_ignoring_benign_numbers() {
        let mut env = HashMap::new();
        env.insert("VITNA_GUARDRAILS_MODE".to_string(), "redact".to_string());
        let eng = GuardrailEngine::from_env(&env).unwrap();

        let mut body = json!({
            "model": "auto",
            "messages": [
                {
                    "role": "user",
                    "content": "AWS AKIAIOSFODNN7EXAMPLE and SSN 123-45-6789 and test card 4111-1111-1111-1111 and safe order 12345678901234"
                }
            ]
        });

        let report = eng.apply(&mut body);
        assert!(report.redacted);
        assert!(!report.blocked);
        assert_eq!(
            report.matched_rules,
            vec!["aws_access_key", "credit_card", "ssn"]
        );
        let content = body["messages"][0]["content"].as_str().unwrap();
        assert!(!content.contains("AKIAIOSFODNN7EXAMPLE"));
        assert!(!content.contains("123-45-6789"));
        assert!(!content.contains("4111-1111-1111-1111"));
        assert!(content.contains("[REDACTED:AWS_ACCESS_KEY]"));
        assert!(content.contains("[REDACTED:SSN]"));
        assert!(content.contains("[REDACTED:CREDIT_CARD]"));
        // Non-Luhn 14-digit order number stays untouched.
        assert!(content.contains("12345678901234"));
        assert_eq!(
            report.header_value().as_deref(),
            Some("redact:aws_access_key,credit_card,ssn")
        );
    }

    #[test]
    fn guardrails_block_mode_refuses_without_mutating_and_catches_anthropic_blocks() {
        let mut env = HashMap::new();
        env.insert("VITNA_GUARDRAILS_MODE".to_string(), "block".to_string());
        let eng = GuardrailEngine::from_env(&env).unwrap();

        let mut body = json!({
            "model": "claude-sonnet-4-6",
            "system": "Do not leak sk-ant-api03-abcdefghijklmnopqrstuvwxyz12345",
            "messages": [
                {
                    "role": "user",
                    "content": [{ "type": "text", "text": "hello" }]
                }
            ]
        });

        let report = eng.apply(&mut body);
        assert!(report.blocked);
        assert!(!report.redacted);
        assert_eq!(report.matched_rules, vec!["anthropic_api_key"]);
    }
}
