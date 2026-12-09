use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::sync::Mutex;

use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::Sha256;
use uuid::Uuid;

type HmacSha256 = Hmac<Sha256>;

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrackedModel {
    pub model: String,
    pub effort: Option<String>,
    pub task_class: String,
    pub difficulty: i64,
}

#[derive(Debug, Clone)]
pub struct ConversationState {
    pub served_at_ms: i64,
    pub prompt_tokens: usize,
    pub turn: u64,
    pub decided: Option<TrackedModel>,
    pub served: TrackedModel,
}

#[derive(Debug, Clone)]
pub struct LookupMatch {
    pub state: ConversationState,
    pub depth: usize,
    pub head: String,
}

/// Stream a message's canonical representation directly into an HMAC hasher
/// without copying large prompt strings into intermediate buffers.
fn update_canonical_message(mac: &mut HmacSha256, msg: &Value) {
    let role = msg.get("role").and_then(Value::as_str).unwrap_or("");
    mac.update(b"[");
    mac.update(serde_json::to_string(role).unwrap_or_else(|_| "\"\"".to_string()).as_bytes());
    mac.update(b",[");

    match msg.get("content") {
        Some(Value::String(s)) => {
            mac.update(b"[\"t\",");
            // Hash the string length + raw bytes in chunks without extra allocation when huge.
            if s.len() <= 8192 {
                mac.update(serde_json::to_string(s).unwrap_or_else(|_| "\"\"".to_string()).as_bytes());
            } else {
                mac.update(b"\"");
                mac.update(s.as_bytes());
                mac.update(b"\"");
            }
            mac.update(b"]");
        }
        Some(Value::Array(parts)) => {
            let mut first = true;
            for part in parts {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                if !first {
                    mac.update(b",");
                }
                first = false;
                let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "text" => {
                        let t = obj.get("text").and_then(Value::as_str).unwrap_or("");
                        mac.update(b"[\"t\",");
                        if t.len() <= 8192 {
                            mac.update(serde_json::to_string(t).unwrap_or_else(|_| "\"\"".to_string()).as_bytes());
                        } else {
                            mac.update(b"\"");
                            mac.update(t.as_bytes());
                            mac.update(b"\"");
                        }
                        mac.update(b"]");
                    }
                    "image_url" => {
                        let url = match obj.get("image_url") {
                            Some(Value::String(u)) => u.as_str(),
                            Some(Value::Object(io)) => {
                                io.get("url").and_then(Value::as_str).unwrap_or("")
                            }
                            _ => "",
                        };
                        mac.update(b"[\"i\",");
                        mac.update(serde_json::to_string(url).unwrap_or_else(|_| "\"\"".to_string()).as_bytes());
                        mac.update(b"]");
                    }
                    _ => {
                        let mut rest = obj.clone();
                        rest.remove("cache_control");
                        let encoded = serde_json::to_string(&Value::Object(rest))
                            .unwrap_or_else(|_| "{}".to_string());
                        let pair = json!([kind, encoded]);
                        mac.update(pair.to_string().as_bytes());
                    }
                }
            }
        }
        _ => {}
    }

    mac.update(b"],[");
    if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
        for (idx, tc) in tcs.iter().enumerate() {
            if idx > 0 {
                mac.update(b",");
            }
            let id = tc.get("id").and_then(Value::as_str).unwrap_or("");
            let func = tc.get("function").and_then(Value::as_object);
            let name = func.and_then(|f| f.get("name")).and_then(Value::as_str).unwrap_or("");
            let args = func
                .and_then(|f| f.get("arguments"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let tuple = json!([id, name, args]);
            mac.update(tuple.to_string().as_bytes());
        }
    }
    mac.update(b"],");
    let tcid = msg.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
    mac.update(serde_json::to_string(tcid).unwrap_or_else(|_| "\"\"".to_string()).as_bytes());
    mac.update(b",");
    let name = msg.get("name").and_then(Value::as_str).unwrap_or("");
    mac.update(serde_json::to_string(name).unwrap_or_else(|_| "\"\"".to_string()).as_bytes());
    mac.update(b"]");
}

pub fn chain_seed(client: &str, body: &Value) -> String {
    let tools = body
        .get("tools")
        .filter(|v| v.is_array())
        .cloned()
        .unwrap_or_else(|| Value::Array(Vec::new()));
    let rf = body.get("response_format").cloned().unwrap_or(Value::Null);
    json!(["vitna:route:chain:v1", client, tools, rf]).to_string()
}

pub fn chain_hashes(messages: &[Value], seed: &str, key: &[u8]) -> Vec<String> {
    let mut mac = HmacSha256::new_from_slice(key).expect("HMAC accepts any key size");
    mac.update(seed.as_bytes());
    let mut h = hex::encode(mac.finalize().into_bytes());
    let mut out = Vec::with_capacity(messages.len());
    for msg in messages {
        let mut step = HmacSha256::new_from_slice(key).expect("HMAC accepts any key size");
        step.update(h.as_bytes());
        step.update(b"\n");
        update_canonical_message(&mut step, msg);
        h = hex::encode(step.finalize().into_bytes());
        out.push(h[..32].to_string());
    }
    out
}

pub fn conversation_key(messages: &[Value], hashes: &[String]) -> Option<String> {
    if hashes.is_empty() {
        return None;
    }
    let first_user = messages
        .iter()
        .position(|m| m.get("role").and_then(Value::as_str) == Some("user"));
    let idx = first_user.unwrap_or(0);
    hashes.get(idx).cloned()
}

struct StoreInner {
    map: HashMap<String, ConversationState>,
    order: VecDeque<String>,
}

/// Thread-safe, bounded conversation state tracker storing only keyed prefix
/// hashes, model/effort choices, and timestamps (never prompt or completion text).
pub struct ConversationStore {
    max_entries: usize,
    max_age_ms: i64,
    inner: Mutex<StoreInner>,
}

impl ConversationStore {
    pub fn new(max_entries: usize, max_age_seconds: f64) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_age_ms: (max_age_seconds * 1000.0) as i64,
            inner: Mutex::new(StoreInner {
                map: HashMap::new(),
                order: VecDeque::new(),
            }),
        }
    }

    pub fn lookup(&self, hashes: &[String], now_ms: i64) -> Option<LookupMatch> {
        let mut guard = self.inner.lock().expect("conversation store lock");
        for k in (0..hashes.len()).rev() {
            let key = &hashes[k];
            if let Some(entry) = guard.map.get(key) {
                if now_ms - entry.served_at_ms > self.max_age_ms {
                    guard.map.remove(key);
                    continue;
                }
                return Some(LookupMatch {
                    state: entry.clone(),
                    depth: k + 1,
                    head: key.clone(),
                });
            }
        }
        None
    }

    pub fn set(&self, hash: String, state: ConversationState) {
        let mut guard = self.inner.lock().expect("conversation store lock");
        if guard.map.contains_key(&hash) {
            guard.order.retain(|k| k != &hash);
        }
        guard.map.insert(hash.clone(), state);
        guard.order.push_back(hash);
        while guard.map.len() > self.max_entries {
            if let Some(oldest) = guard.order.pop_front() {
                guard.map.remove(&oldest);
            } else {
                break;
            }
        }
    }

    pub fn len(&self) -> usize {
        self.inner.lock().expect("conversation store lock").map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Load or create an HMAC hash key for conversation prefix chains.
pub fn load_hash_key(env_key: Option<&str>, data_dir: Option<&Path>) -> Result<Vec<u8>, String> {
    if let Some(raw) = env_key {
        if !raw.is_empty() {
            if raw.len() < 32 {
                return Err("VITNA_ROUTE_HASH_KEY must be at least 32 characters".to_string());
            }
            return Ok(raw.as_bytes().to_vec());
        }
    }
    if let Some(dir) = data_dir {
        let file = dir.join("hash.key");
        if file.exists() {
            let content = fs::read_to_string(&file)
                .map_err(|e| format!("cannot read {}: {e}", file.display()))?;
            let trimmed = content.trim();
            if !trimmed.is_empty() {
                return Ok(trimmed.as_bytes().to_vec());
            }
        }
        fs::create_dir_all(dir)
            .map_err(|e| format!("cannot create data dir {}: {e}", dir.display()))?;
        let key = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
        fs::write(&file, format!("{key}\n"))
            .map_err(|e| format!("cannot write {}: {e}", file.display()))?;
        return Ok(key.into_bytes());
    }
    let ephemeral = format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple());
    Ok(ephemeral.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_chain_matches_multi_turn_conversations() {
        let key = b"0123456789abcdef0123456789abcdef";
        let turn1 = json!({ "messages": [{"role": "user", "content": "Hello"}] });
        let turn2 = json!({
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "Follow up"}
            ]
        });
        let h1 = chain_hashes(turn1["messages"].as_array().unwrap(), &chain_seed("c", &turn1), key);
        let h2 = chain_hashes(turn2["messages"].as_array().unwrap(), &chain_seed("c", &turn2), key);
        assert_eq!(h1[0], h2[0]);

        let store = ConversationStore::new(100, 300.0);
        store.set(
            h1[0].clone(),
            ConversationState {
                served_at_ms: 1000,
                prompt_tokens: 10,
                turn: 1,
                decided: None,
                served: TrackedModel {
                    model: "anthropic/claude-sonnet-5".to_string(),
                    effort: Some("medium".to_string()),
                    task_class: "analysis".to_string(),
                    difficulty: 55,
                },
            },
        );
        let hit = store.lookup(&h2, 5000).expect("should match prefix");
        assert_eq!(hit.depth, 1);
        assert_eq!(hit.state.served.model, "anthropic/claude-sonnet-5");
    }
}
