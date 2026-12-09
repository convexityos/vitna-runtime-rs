use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine;
use ed25519_dalek::{Signature, VerifyingKey};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Fixed 12-byte ASN.1 SubjectPublicKeyInfo header for Ed25519 (OID 1.3.101.112).
pub const ED25519_SPKI_PREFIX: [u8; 12] = [
    0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00,
];

/// Parse comma-separated base64 SPKI DER public keys, trimming whitespace,
/// dropping empties, and deduplicating while preserving declared order.
pub fn trusted_keys(raw: Option<&str>) -> Vec<String> {
    let Some(value) = raw else {
        return Vec::new();
    };
    let mut seen = Vec::new();
    for part in value.split(',') {
        let key = part.trim();
        if !key.is_empty() && !seen.iter().any(|existing: &String| existing == key) {
            seen.push(key.to_string());
        }
    }
    seen
}

/// Decode a base64-encoded Ed25519 SPKI DER public key into a VerifyingKey.
pub fn parse_spki_verifying_key(public_key_b64: &str) -> Result<VerifyingKey, String> {
    let compact: String = public_key_b64
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let der = BASE64
        .decode(&compact)
        .map_err(|e| format!("invalid base64 public key: {e}"))?;
    if der.len() != 44 || der[..12] != ED25519_SPKI_PREFIX {
        return Err("public key is not a valid 44-byte Ed25519 SPKI DER key".to_string());
    }
    let mut raw = [0u8; 32];
    raw.copy_from_slice(&der[12..44]);
    VerifyingKey::from_bytes(&raw).map_err(|e| format!("invalid Ed25519 public key bytes: {e}"))
}

/// Encode a VerifyingKey as base64 SPKI DER identically to Node `publicKeyBase64`.
pub fn encode_spki_public_key(key: &VerifyingKey) -> String {
    let mut der = Vec::with_capacity(44);
    der.extend_from_slice(&ED25519_SPKI_PREFIX);
    der.extend_from_slice(key.as_bytes());
    BASE64.encode(der)
}

/// Verify an Ed25519 signature over a UTF-8 statement string against a base64 SPKI DER public key.
pub fn verify_statement(statement: &str, signature_b64: &str, public_key_b64_der: &str) -> bool {
    let Ok(key) = parse_spki_verifying_key(public_key_b64_der) else {
        return false;
    };
    let compact_sig: String = signature_b64
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    let Ok(sig_bytes) = BASE64.decode(&compact_sig) else {
        return false;
    };
    let Ok(sig_arr): Result<[u8; 64], _> = sig_bytes.try_into() else {
        return false;
    };
    let signature = Signature::from_bytes(&sig_arr);
    key.verify_strict(statement.as_bytes(), &signature).is_ok()
}

/// Lowercase hex SHA-256 digest of bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Strict base64 decoder matching Node `policySource` / `routePolicySource`:
/// rejects non-base64 characters or unpadded lengths not divisible by 4.
pub fn decode_strict_base64(raw: &str, var_name: &str) -> Result<String, String> {
    let compact: String = raw.chars().filter(|c| !c.is_whitespace()).collect();
    if compact.is_empty() || !compact.len().is_multiple_of(4) {
        return Err(format!(
            "{var_name} is not base64, so nothing could be decoded from it."
        ));
    }
    let bytes = compact.as_bytes();
    let mut padding_seen = 0usize;
    for (idx, &b) in bytes.iter().enumerate() {
        let is_b64 = b.is_ascii_alphanumeric() || b == b'+' || b == b'/';
        if b == b'=' {
            if idx < bytes.len() - 2 {
                return Err(format!(
                    "{var_name} is not base64, so nothing could be decoded from it."
                ));
            }
            padding_seen += 1;
        } else if !is_b64 || padding_seen > 0 {
            return Err(format!(
                "{var_name} is not base64, so nothing could be decoded from it."
            ));
        }
    }
    let decoded = BASE64.decode(&compact).map_err(|_| {
        format!("{var_name} is not base64, so nothing could be decoded from it.")
    })?;
    String::from_utf8(decoded)
        .map_err(|e| format!("{var_name} decoded bytes are not valid UTF-8: {e}"))
}

/// Deterministic sorted-key JSON serialization matching `canonicalJson` in
/// `platform/engine/policy.mjs` byte for byte:
/// - Arrays preserve declared element order.
/// - Objects sort keys by UTF-16 code unit order (exact JS Array.prototype.sort).
/// - Whole-valued floating point numbers serialize without `.0` (matching ECMAScript).
pub fn canonical_json(value: &Value) -> String {
    let mut out = String::new();
    write_canonical_json(value, &mut out);
    out
}

fn write_canonical_json(value: &Value, out: &mut String) {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(true) => out.push_str("true"),
        Value::Bool(false) => out.push_str("false"),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                write_js_number(f, out);
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => {
            let encoded = serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string());
            out.push_str(&encoded);
        }
        Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json(item, out);
            }
            out.push(']');
        }
        Value::Object(map) => {
            let mut entries: Vec<(&String, &Value)> = map.iter().collect();
            entries.sort_by(|(a, _), (b, _)| a.encode_utf16().cmp(b.encode_utf16()));
            out.push('{');
            for (idx, (k, v)) in entries.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let encoded_key = serde_json::to_string(k).unwrap_or_else(|_| "\"\"".to_string());
                out.push_str(&encoded_key);
                out.push(':');
                write_canonical_json(v, out);
            }
            out.push('}');
        }
    }
}

fn write_js_number(f: f64, out: &mut String) {
    if !f.is_finite() {
        out.push_str("null");
        return;
    }
    if f == 0.0 {
        out.push('0');
        return;
    }
    if f.fract() == 0.0 && f.abs() < 9_007_199_254_740_992.0 {
        out.push_str(&(f as i64).to_string());
        return;
    }
    let formatted = serde_json::to_string(&f).unwrap_or_else(|_| f.to_string());
    if let Some(stripped) = formatted.strip_suffix(".0") {
        out.push_str(stripped);
    } else {
        out.push_str(&formatted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ed25519_dalek::{Signer, SigningKey};
    use serde_json::json;

    #[test]
    fn trusted_keys_trims_dedups_and_preserves_order() {
        assert_eq!(
            trusted_keys(Some("  k1 , , k2\n, k1 , k3  ")),
            vec!["k1", "k2", "k3"]
        );
        assert!(trusted_keys(None).is_empty());
        assert!(trusted_keys(Some("  ,  ")).is_empty());
    }

    #[test]
    fn canonical_json_sorts_keys_and_matches_js_numbers() {
        let val = json!({
            "b": 1.0,
            "a": [2.0, 0.1, -0.0, {"z": true, "m": null}],
            "c": 0.006
        });
        assert_eq!(
            canonical_json(&val),
            r#"{"a":[2,0.1,0,{"m":null,"z":true}],"b":1,"c":0.006}"#
        );
    }

    #[test]
    fn ed25519_spki_sign_and_verify_roundtrip() {
        let signing_key = SigningKey::from_bytes(&[7u8; 32]);
        let verifying_key = signing_key.verifying_key();
        let pub_b64 = encode_spki_public_key(&verifying_key);
        let statement = "vitna-auto-route-policy-v1\nacme\nauto-route-json-v1\n2026-11-21T12:00:00.000Z\n42\nroute\n".to_string() + &"a".repeat(64);
        let sig = signing_key.sign(statement.as_bytes());
        let sig_b64 = BASE64.encode(sig.to_bytes());
        assert!(verify_statement(&statement, &sig_b64, &pub_b64));
        assert!(!verify_statement(&(statement + "x"), &sig_b64, &pub_b64));
    }
}
