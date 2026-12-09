use http::HeaderMap;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

const MAX_CALLER_ID_LEN: usize = 128;

/// Whether a bind host string refers strictly to loopback (matching `isLoopbackHost` in `door.mjs`).
pub fn is_loopback_host(host: &str) -> bool {
    let trimmed = host.trim().to_ascii_lowercase();
    let bare = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&trimmed);
    if bare == "localhost" || bare == "::1" {
        return true;
    }
    let v4 = bare.strip_prefix("::ffff:").unwrap_or(bare);
    is_ipv4_loopback(v4)
}

fn is_ipv4_loopback(s: &str) -> bool {
    let mut parts = s.split('.');
    let Some(first) = parts.next() else {
        return false;
    };
    if first != "127" {
        return false;
    }
    let mut count = 1usize;
    for part in parts {
        if part.is_empty() || part.len() > 3 || !part.bytes().all(|b| b.is_ascii_digit()) {
            return false;
        }
        count += 1;
    }
    count == 4
}

/// Whether a request `Host` header (with optional port) names a loopback host.
pub fn is_loopback_host_header(header: Option<&str>) -> bool {
    let Some(raw) = header else {
        return false;
    };
    let value = raw.trim();
    if value.is_empty() {
        return false;
    }
    let name = if value.starts_with('[') {
        let Some(close) = value.find(']') else {
            return false;
        };
        let rest = &value[close + 1..];
        if !rest.is_empty() {
            let Some(port) = rest.strip_prefix(':') else {
                return false;
            };
            if port.is_empty() || port.len() > 5 || !port.bytes().all(|b| b.is_ascii_digit()) {
                return false;
            }
        }
        &value[..=close]
    } else {
        let mut parts = value.split(':');
        let host_part = parts.next().unwrap_or("");
        if let Some(port) = parts.next() {
            if parts.next().is_some()
                || port.is_empty()
                || port.len() > 5
                || !port.bytes().all(|b| b.is_ascii_digit())
            {
                return false;
            }
        }
        host_part
    };
    is_loopback_host(name)
}

/// Reject browser-forged DNS rebinding (`Host`), cross-origin (`Origin`), and
/// CORS simple-request non-JSON `POST /v1/*` requests when no inbound key is configured.
pub fn request_from_browser(
    host: Option<&str>,
    has_origin: bool,
    content_type: Option<&str>,
    is_v1_post: bool,
) -> Option<String> {
    if !is_loopback_host_header(host) {
        return Some(format!(
            "this runtime has no VITNA_INBOUND_KEY, so it answers only requests addressed to a loopback host, and this one named {:?}",
            host.unwrap_or("")
        ));
    }
    if !is_v1_post {
        return None;
    }
    if has_origin {
        return Some(
            "this runtime has no VITNA_INBOUND_KEY, so it refuses a request from a web page (one carrying an Origin header). Set VITNA_INBOUND_KEY to call it from a browser."
                .to_string(),
        );
    }
    let media = content_type
        .unwrap_or("")
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if media != "application/json" {
        return Some(
            "this runtime has no VITNA_INBOUND_KEY, so a request body must be sent as content-type: application/json"
                .to_string(),
        );
    }
    None
}

/// Parse `VITNA_ALLOW_PROVIDERS` (comma-separated lowercase provider names).
pub fn parse_allowed_providers(raw: Option<&str>) -> Option<Vec<String>> {
    let value = raw?.trim();
    if value.is_empty() {
        return None;
    }
    let list: Vec<String> = value
        .split(',')
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if list.is_empty() {
        None
    } else {
        Some(list)
    }
}

#[derive(Clone)]
struct NamedKey {
    name: String,
    digest: [u8; 32],
}

/// Constant-time inbound key verifier supporting `VITNA_INBOUND_KEY` and `VITNA_ROUTE_API_KEYS`.
#[derive(Clone)]
pub struct InboundAuth {
    inbound_digest: Option<[u8; 32]>,
    named_keys: Vec<NamedKey>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AuthVerdict {
    Admitted(String),
    Absent,
    Refused,
}

fn sha256_bytes(input: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(input);
    let out = h.finalize();
    let mut arr = [0u8; 32];
    arr.copy_from_slice(&out);
    arr
}

impl InboundAuth {
    pub fn from_env(
        inbound_key_raw: Option<&str>,
        route_api_keys_raw: Option<&str>,
    ) -> Result<Self, String> {
        let inbound_digest = match inbound_key_raw {
            None | Some("") => None,
            Some(raw) => {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    return Err(
                        "VITNA_INBOUND_KEY is set but holds only whitespace, so no caller could present it."
                            .to_string(),
                    );
                }
                Some(sha256_bytes(trimmed.as_bytes()))
            }
        };

        let mut named_keys = Vec::new();
        if let Some(raw) = route_api_keys_raw {
            for (idx, part) in raw.split(',').enumerate() {
                let entry = part.trim();
                if entry.is_empty() {
                    continue;
                }
                let (name, key) = match entry.find(':') {
                    Some(pos) if pos > 0 => (entry[..pos].to_string(), &entry[pos + 1..]),
                    _ => (format!("key{}", idx + 1), entry),
                };
                named_keys.push(NamedKey {
                    name,
                    digest: sha256_bytes(key.as_bytes()),
                });
            }
        }

        Ok(Self {
            inbound_digest,
            named_keys,
        })
    }

    pub fn is_locked(&self) -> bool {
        self.inbound_digest.is_some() || !self.named_keys.is_empty()
    }

    fn match_token(&self, token: &str) -> Option<String> {
        let digest = sha256_bytes(token.as_bytes());
        let mut matched_named: Option<String> = None;
        for nk in &self.named_keys {
            if bool::from(nk.digest.ct_eq(&digest)) {
                matched_named = Some(nk.name.clone());
            }
        }
        if matched_named.is_some() {
            return matched_named;
        }
        if let Some(expected) = &self.inbound_digest {
            if bool::from(expected.ct_eq(&digest)) {
                return Some("inbound".to_string());
            }
        }
        None
    }

    pub fn check_headers(&self, headers: &HeaderMap) -> AuthVerdict {
        if !self.is_locked() {
            return AuthVerdict::Admitted("anonymous".to_string());
        }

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
            return AuthVerdict::Absent;
        }

        if let Some(auth) = auth_header {
            if let Some(token) = parse_bearer(auth) {
                if let Some(client) = self.match_token(token) {
                    return AuthVerdict::Admitted(client);
                }
            }
        }
        if let Some(api_key) = x_api_key {
            if let Some(client) = self.match_token(api_key) {
                return AuthVerdict::Admitted(client);
            }
        }
        AuthVerdict::Refused
    }
}

fn parse_bearer(header: &str) -> Option<&str> {
    let trimmed = header.trim();
    if trimmed.len() < 7 {
        return None;
    }
    let prefix = &trimmed[..6];
    if !prefix.eq_ignore_ascii_case("bearer") {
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

#[derive(Debug, Clone, Default)]
pub struct CallerIds {
    pub request_id: Option<String>,
    pub agent_id: Option<String>,
    pub run_id: Option<String>,
}

fn is_printable_ascii_no_space(s: &str) -> bool {
    s.bytes().all(|b| b > 32 && b < 127)
}

fn read_caller_id(headers: &HeaderMap, name: &str) -> Result<Option<String>, String> {
    let Some(val) = headers.get(name) else {
        return Ok(None);
    };
    let s = val.to_str().map_err(|_| {
        format!("{name} must be 1 to {MAX_CALLER_ID_LEN} printable ASCII characters with no spaces, so every ledger row of this request can carry it as sent")
    })?;
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.len() > MAX_CALLER_ID_LEN || !is_printable_ascii_no_space(trimmed) {
        return Err(format!(
            "{name} must be 1 to {MAX_CALLER_ID_LEN} printable ASCII characters with no spaces, so every ledger row of this request can carry it as sent"
        ));
    }
    Ok(Some(trimmed.to_string()))
}

pub fn caller_ids_from(headers: &HeaderMap) -> Result<CallerIds, String> {
    let request_id = read_caller_id(headers, "x-vitna-request-id")?;
    let agent_id = read_caller_id(headers, "x-vitna-agent")?;
    let run_id = read_caller_id(headers, "x-vitna-run")?;
    if run_id.is_some() && agent_id.is_none() {
        return Err(
            "x-vitna-run names a run of the agent x-vitna-agent names, so it is refused without that header"
                .to_string(),
        );
    }
    Ok(CallerIds {
        request_id,
        agent_id,
        run_id,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderValue;

    #[test]
    fn loopback_checks_match_door_rules() {
        assert!(is_loopback_host("127.0.0.1"));
        assert!(is_loopback_host("localhost"));
        assert!(is_loopback_host("::1"));
        assert!(is_loopback_host("[::1]"));
        assert!(is_loopback_host("::ffff:127.0.0.1"));
        assert!(!is_loopback_host("0.0.0.0"));
        assert!(!is_loopback_host("192.168.1.5"));

        assert!(is_loopback_host_header(Some("127.0.0.1:8787")));
        assert!(is_loopback_host_header(Some("localhost:3000")));
        assert!(is_loopback_host_header(Some("[::1]:8787")));
        assert!(!is_loopback_host_header(Some("evil.example:8787")));
        assert!(!is_loopback_host_header(None));
    }

    #[test]
    fn browser_guard_rejects_origin_host_and_non_json() {
        assert!(request_from_browser(Some("evil.example"), false, None, false).is_some());
        assert!(request_from_browser(Some("127.0.0.1:8787"), true, Some("application/json"), true).is_some());
        assert!(request_from_browser(Some("127.0.0.1:8787"), false, Some("text/plain"), true).is_some());
        assert!(request_from_browser(Some("127.0.0.1:8787"), false, Some("application/json; charset=utf-8"), true).is_none());
    }

    #[test]
    fn constant_time_auth_checks_bearer_and_x_api_key() {
        let auth = InboundAuth::from_env(Some("inbound-secret"), Some("ci:client-key-1")).unwrap();
        assert!(auth.is_locked());

        let mut h = HeaderMap::new();
        assert_eq!(auth.check_headers(&h), AuthVerdict::Absent);

        h.insert(http::header::AUTHORIZATION, HeaderValue::from_static("Bearer client-key-1"));
        assert_eq!(auth.check_headers(&h), AuthVerdict::Admitted("ci".to_string()));

        h.insert(http::header::AUTHORIZATION, HeaderValue::from_static("Bearer wrong"));
        assert_eq!(auth.check_headers(&h), AuthVerdict::Refused);

        h.clear();
        h.insert("x-api-key", HeaderValue::from_static("inbound-secret"));
        assert_eq!(auth.check_headers(&h), AuthVerdict::Admitted("inbound".to_string()));
    }
}
