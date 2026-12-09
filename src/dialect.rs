use std::collections::HashMap;

use serde_json::{json, Map, Value};

use crate::default_config::ModelConfig;

pub const ANTHROPIC_VERSION: &str = "2023-06-01";
pub const DEFAULT_MAX_TOKENS: u64 = 4096;

const ANTHROPIC_CARRIES: [&str; 14] = [
    "model",
    "messages",
    "max_tokens",
    "temperature",
    "top_p",
    "stop",
    "stream",
    "system",
    "user",
    "metadata",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "reasoning_effort",
];

const EFFORT_LEVELS: [&str; 3] = ["low", "medium", "high"];

/// Shape an OpenAI chat-completions request body in place for an upstream route
/// (zero-copy over the `messages` array for fast 200 KB proxying).
/// Returns `injected_usage` = true when `stream_options.include_usage` was added.
pub fn shape_route_request_in_place(
    body: &mut Value,
    model_cfg: Option<&ModelConfig>,
    target_id: &str,
    dialect: &str,
    effort: Option<&str>,
    apply_effort: bool,
    conversation_key: Option<&str>,
) -> bool {
    let Some(obj) = body.as_object_mut() else {
        return false;
    };
    obj.remove("router");
    let upstream_model = model_cfg
        .map(|m| m.upstream_id.as_str())
        .unwrap_or(target_id);
    obj.insert(
        "model".to_string(),
        Value::String(upstream_model.to_string()),
    );

    if apply_effort {
        obj.remove("reasoning_effort");
        let exclude = obj
            .get("reasoning")
            .and_then(Value::as_object)
            .and_then(|r| r.get("exclude"))
            .cloned();
        obj.remove("reasoning");
        if let Some(eff) = effort {
            if dialect == "openrouter" {
                let mut r = Map::new();
                r.insert("effort".to_string(), Value::String(eff.to_string()));
                if let Some(ex) = exclude {
                    r.insert("exclude".to_string(), ex);
                }
                obj.insert("reasoning".to_string(), Value::Object(r));
            } else {
                obj.insert(
                    "reasoning_effort".to_string(),
                    Value::String(eff.to_string()),
                );
            }
        }
    }

    let mut injected_usage = false;
    if dialect == "openrouter" && apply_effort {
        let should_inject_cache = model_cfg.is_some_and(|mc| {
            mc.vendor == "anthropic" && mc.cache.inject != Some(false)
        });
        if should_inject_cache
            && !obj.contains_key("cache_control")
            && !has_part_cache_control(obj.get("messages"))
        {
            obj.insert("cache_control".to_string(), json!({ "type": "ephemeral" }));
        }
        if !obj.contains_key("session_id") {
            if let Some(ck) = conversation_key {
                obj.insert("session_id".to_string(), Value::String(ck.to_string()));
            }
        }
    } else if dialect == "openai" {
        if apply_effort && !obj.contains_key("prompt_cache_key") {
            if let Some(ck) = conversation_key {
                obj.insert(
                    "prompt_cache_key".to_string(),
                    Value::String(ck.to_string()),
                );
            }
        }
        let is_stream = obj.get("stream").and_then(Value::as_bool) == Some(true);
        let already_includes = obj
            .get("stream_options")
            .and_then(Value::as_object)
            .and_then(|so| so.get("include_usage"))
            .and_then(Value::as_bool)
            == Some(true);
        if is_stream && !already_includes {
            let mut so = obj
                .get("stream_options")
                .and_then(Value::as_object)
                .cloned()
                .unwrap_or_default();
            so.insert("include_usage".to_string(), Value::Bool(true));
            obj.insert("stream_options".to_string(), Value::Object(so));
            injected_usage = true;
        }
    }

    injected_usage
}

fn has_part_cache_control(messages: Option<&Value>) -> bool {
    let Some(arr) = messages.and_then(Value::as_array) else {
        return false;
    };
    arr.iter().any(|m| {
        m.get("content")
            .and_then(Value::as_array)
            .is_some_and(|parts| {
                parts
                    .iter()
                    .any(|p| p.as_object().is_some_and(|o| o.contains_key("cache_control")))
            })
    })
}

/// Project an Anthropic `/v1/messages` request onto OpenAI chat-completions shape
/// for feature extraction and conversation chain hashing (matching `toChatShape`).
pub fn anthropic_to_chat_shape(body: &Value) -> Value {
    let mut messages: Vec<Value> = Vec::new();
    let sys_text = match body.get("system") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(blocks)) => text_of_blocks(blocks),
        _ => String::new(),
    };
    if !sys_text.is_empty() {
        messages.push(json!({ "role": "system", "content": sys_text }));
    }

    if let Some(raw_msgs) = body.get("messages").and_then(Value::as_array) {
        for m in raw_msgs {
            let Some(m_obj) = m.as_object() else {
                continue;
            };
            let role = m_obj.get("role").and_then(Value::as_str).unwrap_or("user");
            let single_block;
            let blocks: &[Value] = match m_obj.get("content") {
                Some(Value::String(s)) => {
                    single_block = vec![json!({ "type": "text", "text": s })];
                    &single_block
                }
                Some(Value::Array(arr)) => arr.as_slice(),
                _ => &[],
            };

            let mut parts = Vec::new();
            let mut tool_calls = Vec::new();
            let mut tool_results = Vec::new();

            for b in blocks {
                let Some(bo) = b.as_object() else {
                    continue;
                };
                match bo.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = bo.get("text").and_then(Value::as_str) {
                            parts.push(json!({ "type": "text", "text": t }));
                        }
                    }
                    Some("image") => {
                        parts.push(json!({ "type": "image_url", "image_url": { "url": media_ref(bo) } }));
                    }
                    Some("document") => {
                        parts.push(json!({ "type": "file", "file": { "ref": media_ref(bo) } }));
                    }
                    Some("tool_use") => {
                        let args = bo
                            .get("input")
                            .map(|v| v.to_string())
                            .unwrap_or_else(|| "{}".to_string());
                        tool_calls.push(json!({
                            "id": bo.get("id").cloned().unwrap_or(Value::Null),
                            "type": "function",
                            "function": {
                                "name": bo.get("name").cloned().unwrap_or(Value::Null),
                                "arguments": args
                            }
                        }));
                    }
                    Some("tool_result") => tool_results.push(bo),
                    _ => {}
                }
            }

            if role == "assistant" {
                let mut msg = Map::new();
                msg.insert("role".to_string(), Value::String("assistant".to_string()));
                msg.insert("content".to_string(), Value::Array(parts));
                if !tool_calls.is_empty() {
                    msg.insert("tool_calls".to_string(), Value::Array(tool_calls));
                }
                messages.push(Value::Object(msg));
            } else {
                for r in tool_results {
                    let content = match r.get("content") {
                        Some(Value::String(s)) => s.clone(),
                        Some(Value::Array(arr)) => text_of_blocks(arr),
                        _ => String::new(),
                    };
                    messages.push(json!({
                        "role": "tool",
                        "tool_call_id": r.get("tool_use_id").cloned().unwrap_or(Value::Null),
                        "content": content
                    }));
                }
                if !parts.is_empty() {
                    messages.push(json!({ "role": "user", "content": parts }));
                }
            }
        }
    }

    let mut out = Map::new();
    if let Some(m) = body.get("model") {
        out.insert("model".to_string(), m.clone());
    }
    out.insert("messages".to_string(), Value::Array(messages));
    if let Some(tools) = body.get("tools").and_then(Value::as_array) {
        if !tools.is_empty() {
            out.insert("tools".to_string(), Value::Array(tools.clone()));
        }
    }
    if let Some(tc) = body.get("tool_choice").and_then(Value::as_object) {
        let mapped = match tc.get("type").and_then(Value::as_str) {
            Some("auto") => Some(Value::String("auto".to_string())),
            Some("any") => Some(Value::String("required".to_string())),
            Some("none") => Some(Value::String("none".to_string())),
            Some("tool") => tc
                .get("name")
                .and_then(Value::as_str)
                .map(|n| json!({ "type": "function", "function": { "name": n } })),
            _ => None,
        };
        if let Some(c) = mapped {
            out.insert("tool_choice".to_string(), c);
        }
    }
    if let Some(mt) = body.get("max_tokens").and_then(Value::as_f64) {
        if mt.is_finite() {
            out.insert("max_tokens".to_string(), json!(mt));
        }
    }
    Value::Object(out)
}

fn text_of_blocks(blocks: &[Value]) -> String {
    blocks
        .iter()
        .filter_map(|b| {
            let o = b.as_object()?;
            if o.get("type").and_then(Value::as_str) == Some("text") {
                o.get("text").and_then(Value::as_str)
            } else {
                None
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn media_ref(block: &Map<String, Value>) -> String {
    let Some(s) = block.get("source").and_then(Value::as_object) else {
        return "data:;len=0".to_string();
    };
    if let Some(url) = s.get("url").and_then(Value::as_str) {
        return url.to_string();
    }
    if let Some(fid) = s.get("file_id").and_then(Value::as_str) {
        return format!("file:{fid}");
    }
    let mt = s.get("media_type").and_then(Value::as_str).unwrap_or("");
    let len = s.get("data").and_then(Value::as_str).map_or(0, str::len);
    format!("data:{mt};len={len}")
}

/// Translate an OpenAI chat completion request into Anthropic's `/v1/messages` body
/// for direct Anthropic lane routes (matching `toAnthropicRequest` in `dialect.mjs`).
pub fn to_anthropic_request(request: &Value, model: &str) -> Result<Value, String> {
    let Some(obj) = request.as_object() else {
        return Err("the request body is not an object".to_string());
    };
    let mut unsupported: Vec<&str> = obj
        .keys()
        .map(String::as_str)
        .filter(|k| !ANTHROPIC_CARRIES.contains(k))
        .collect();
    if !unsupported.is_empty() {
        unsupported.sort_unstable();
        return Err(format!(
            "this lane is served by Anthropic directly and the request carries {}, which this runtime does not translate. Route the lane through OpenRouter, which speaks this dialect natively, or send a request without it.",
            unsupported.join(", ")
        ));
    }

    let Some(messages) = obj.get("messages").and_then(Value::as_array) else {
        return Err("the request carries no messages".to_string());
    };
    if messages.is_empty() {
        return Err("the request carries no messages".to_string());
    }

    let mut system_parts: Vec<String> = Vec::new();
    let mut turns: Vec<(String, Vec<Value>)> = Vec::new();

    for msg in messages {
        let Some(mo) = msg.as_object() else {
            return Err("a message that is not an object".to_string());
        };
        let role = mo.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            if let Some(s) = mo.get("content").and_then(Value::as_str) {
                system_parts.push(s.to_string());
                continue;
            }
            if let Some(arr) = mo.get("content").and_then(Value::as_array) {
                for p in arr {
                    if p.get("type").and_then(Value::as_str) == Some("text") {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            system_parts.push(t.to_string());
                        }
                    } else {
                        return Err(format!(
                            "a {role} message carrying a non-text block, which has no place in a system prompt"
                        ));
                    }
                }
                continue;
            }
            return Err(format!(
                "a {role} message whose content is neither a string nor a list of parts"
            ));
        }
        if role == "tool" || role == "function" {
            let Some(tcid) = mo
                .get("tool_call_id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            else {
                return Err(
                    "a tool message with no tool_call_id, so there is no call for it to answer"
                        .to_string(),
                );
            };
            let text = match mo.get("content") {
                Some(Value::String(s)) => s.clone(),
                Some(Value::Array(arr)) => text_of_blocks(arr),
                _ => String::new(),
            };
            push_turn(
                &mut turns,
                "user",
                vec![json!({ "type": "tool_result", "tool_use_id": tcid, "content": text })],
            );
            continue;
        }
        if role != "user" && role != "assistant" {
            return Err(format!("a message with the role {role:?}"));
        }

        let mut blocks = Vec::new();
        if let Some(content) = mo.get("content") {
            match content {
                Value::Null => {}
                Value::String(s) => {
                    if !s.is_empty() {
                        blocks.push(json!({ "type": "text", "text": s }));
                    }
                }
                Value::Array(arr) => {
                    for part in arr {
                        let Some(po) = part.as_object() else {
                            return Err(format!(
                                "a content part in a {role} message that is not an object"
                            ));
                        };
                        match po.get("type").and_then(Value::as_str) {
                            Some("text") => {
                                let Some(t) = po.get("text").and_then(Value::as_str) else {
                                    return Err(format!(
                                        "a text part in a {role} message carrying no text"
                                    ));
                                };
                                blocks.push(json!({ "type": "text", "text": t }));
                            }
                            Some("image_url") => {
                                let url = po
                                    .get("image_url")
                                    .and_then(|iu| iu.get("url"))
                                    .and_then(Value::as_str)
                                    .unwrap_or("");
                                if let Some(rest) = url.strip_prefix("data:") {
                                    if let Some((meta, data)) = rest.split_once(";base64,") {
                                        blocks.push(json!({
                                            "type": "image",
                                            "source": { "type": "base64", "media_type": meta, "data": data }
                                        }));
                                    } else {
                                        return Err("an image url that is not a valid base64 data url".to_string());
                                    }
                                } else if url.starts_with("http://") || url.starts_with("https://")
                                {
                                    blocks.push(json!({
                                        "type": "image",
                                        "source": { "type": "url", "url": url }
                                    }));
                                } else {
                                    return Err("an image url that is neither a base64 data url nor http".to_string());
                                }
                            }
                            other => {
                                return Err(format!(
                                    "a content part of type {other:?} in a {role} message, which this runtime does not translate"
                                ));
                            }
                        }
                    }
                }
                _ => {
                    return Err(format!(
                        "a {role} message whose content is neither a string nor a list of parts"
                    ));
                }
            }
        }

        if role == "assistant" {
            if let Some(tcs) = mo.get("tool_calls").and_then(Value::as_array) {
                for (index, call) in tcs.iter().enumerate() {
                    let name = call
                        .get("function")
                        .and_then(|f| f.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    if name.is_empty() {
                        return Err("a tool call naming no tool".to_string());
                    }
                    let id = call
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("toolu_vitna_{index}"));
                    let input_val = match call.get("function").and_then(|f| f.get("arguments")) {
                        None | Some(Value::Null) => json!({}),
                        Some(Value::String(s)) if s.is_empty() => json!({}),
                        Some(Value::String(s)) => {
                            let parsed: Value = serde_json::from_str(s).map_err(|e| {
                                format!("a call to the tool {name} whose arguments are not JSON: {e}")
                            })?;
                            if !parsed.is_object() {
                                return Err(format!(
                                    "a call to the tool {name} whose arguments do not parse to an object"
                                ));
                            }
                            parsed
                        }
                        Some(Value::Object(map)) => Value::Object(map.clone()),
                        _ => return Err(format!("invalid arguments for tool {name}")),
                    };
                    blocks.push(json!({
                        "type": "tool_use",
                        "id": id,
                        "name": name,
                        "input": input_val
                    }));
                }
            }
        }

        if blocks.is_empty() {
            return Err(format!("a {role} message carrying nothing to send"));
        }
        push_turn(&mut turns, role, blocks);
    }

    if turns.is_empty() {
        return Err(
            "the request carries only system messages, so there is nothing to answer".to_string(),
        );
    }
    if turns[0].0 != "user" {
        return Err(
            "a conversation that opens on an assistant turn, which this dialect cannot send"
                .to_string(),
        );
    }

    let formatted_turns: Vec<Value> = turns
        .into_iter()
        .map(|(role, blocks)| {
            let content = if blocks.len() == 1
                && blocks[0].get("type").and_then(Value::as_str) == Some("text")
            {
                blocks[0].get("text").cloned().unwrap_or(Value::String(String::new()))
            } else {
                Value::Array(blocks)
            };
            json!({ "role": role, "content": content })
        })
        .collect();

    let mut body = Map::new();
    body.insert("model".to_string(), Value::String(model.to_string()));
    body.insert("messages".to_string(), Value::Array(formatted_turns));
    let max_tokens = obj
        .get("max_tokens")
        .cloned()
        .unwrap_or_else(|| json!(DEFAULT_MAX_TOKENS));
    body.insert("max_tokens".to_string(), max_tokens);

    let mut sys = system_parts.join("\n\n");
    if let Some(top_sys) = obj.get("system").and_then(Value::as_str) {
        if !top_sys.is_empty() {
            sys = if sys.is_empty() {
                top_sys.to_string()
            } else {
                format!("{top_sys}\n\n{sys}")
            };
        }
    }
    if !sys.is_empty() {
        body.insert("system".to_string(), Value::String(sys));
    }
    if let Some(t) = obj.get("temperature") {
        body.insert("temperature".to_string(), t.clone());
    }
    if let Some(tp) = obj.get("top_p") {
        body.insert("top_p".to_string(), tp.clone());
    }
    if let Some(stop) = obj.get("stop") {
        let seq = if stop.is_array() {
            stop.clone()
        } else {
            Value::Array(vec![stop.clone()])
        };
        body.insert("stop_sequences".to_string(), seq);
    }
    if obj.get("stream").and_then(Value::as_bool) == Some(true) {
        body.insert("stream".to_string(), Value::Bool(true));
    }
    if let Some(meta) = obj.get("metadata") {
        body.insert("metadata".to_string(), meta.clone());
    }
    if let Some(tools_val) = obj.get("tools") {
        let translated = translate_tools(tools_val)?;
        if !translated.is_empty() {
            body.insert("tools".to_string(), Value::Array(translated));
        }
    }
    if let Some(tc) = translate_tool_choice(obj.get("tool_choice"), obj.get("parallel_tool_calls"))?
    {
        body.insert("tool_choice".to_string(), tc);
    }
    if let Some(eff) = obj.get("reasoning_effort") {
        let Some(s) = eff.as_str() else {
            return Err("invalid reasoning_effort".to_string());
        };
        if !EFFORT_LEVELS.contains(&s) {
            return Err(format!(
                "the request names the reasoning effort {s:?}, and this dialect has {}",
                EFFORT_LEVELS.join(", ")
            ));
        }
        body.insert("output_config".to_string(), json!({ "effort": s }));
    }

    Ok(Value::Object(body))
}

fn translate_tools(tools: &Value) -> Result<Vec<Value>, String> {
    let Some(list) = tools.as_array() else {
        return Err("a tools field that is not a list".to_string());
    };
    let mut out = Vec::with_capacity(list.len());
    for tool in list {
        let Some(tool_obj) = tool.as_object() else {
            return Err("a tool that is not an object".to_string());
        };
        if let Some(kind) = tool_obj.get("type") {
            if kind.as_str() != Some("function") {
                return Err(format!(
                    "a tool of type {kind}, which this runtime does not translate. Route the lane through OpenRouter, which speaks this dialect natively."
                ));
            }
        }
        let func = tool_obj.get("function").and_then(Value::as_object);
        let name = func
            .and_then(|f| f.get("name"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if name.is_empty() {
            return Err("a tool with no name".to_string());
        }
        let parameters = match func.and_then(|f| f.get("parameters")) {
            None | Some(Value::Null) => json!({ "type": "object", "properties": {} }),
            Some(Value::Object(schema)) => Value::Object(schema.clone()),
            Some(_) => {
                return Err(format!(
                    "the tool {name} carries parameters that are not a schema"
                ));
            }
        };
        let mut shaped = Map::new();
        shaped.insert("name".to_string(), Value::String(name.to_string()));
        shaped.insert("input_schema".to_string(), parameters);
        if let Some(desc) = func
            .and_then(|f| f.get("description"))
            .and_then(Value::as_str)
        {
            if !desc.is_empty() {
                shaped.insert("description".to_string(), Value::String(desc.to_string()));
            }
        }
        out.push(Value::Object(shaped));
    }
    Ok(out)
}

fn translate_tool_choice(
    choice: Option<&Value>,
    parallel: Option<&Value>,
) -> Result<Option<Value>, String> {
    let disable_parallel = match parallel {
        None => false,
        Some(Value::Bool(b)) => !b,
        Some(_) => return Err("a parallel_tool_calls that is not a boolean".to_string()),
    };
    let attach = |mut map: Map<String, Value>| -> Value {
        if disable_parallel {
            map.insert("disable_parallel_tool_use".to_string(), Value::Bool(true));
        }
        Value::Object(map)
    };

    match choice {
        None | Some(Value::Null) => {
            if disable_parallel {
                let mut m = Map::new();
                m.insert("type".to_string(), Value::String("auto".to_string()));
                Ok(Some(attach(m)))
            } else {
                Ok(None)
            }
        }
        Some(Value::String(s)) if s == "auto" => {
            let mut m = Map::new();
            m.insert("type".to_string(), Value::String("auto".to_string()));
            Ok(Some(attach(m)))
        }
        Some(Value::String(s)) if s == "required" => {
            let mut m = Map::new();
            m.insert("type".to_string(), Value::String("any".to_string()));
            Ok(Some(attach(m)))
        }
        Some(Value::String(s)) if s == "none" => {
            let mut m = Map::new();
            m.insert("type".to_string(), Value::String("none".to_string()));
            Ok(Some(attach(m)))
        }
        Some(Value::Object(obj)) if obj.get("type").and_then(Value::as_str) == Some("function") => {
            let name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if name.is_empty() {
                return Err("a tool_choice naming a function with no name".to_string());
            }
            let mut m = Map::new();
            m.insert("type".to_string(), Value::String("tool".to_string()));
            m.insert("name".to_string(), Value::String(name.to_string()));
            Ok(Some(attach(m)))
        }
        Some(other) => Err(format!(
            "a tool_choice of {other}; this runtime translates auto, required, none and a named function"
        )),
    }
}

/// Returns true when Anthropic direct answers HTTP 400 because the account has
/// no credit left ("credit balance" or "billing"), matching Node `creditExhausted`.
pub fn is_anthropic_credit_exhausted(status: u16, body_text: &str) -> bool {
    if status != 400 {
        return false;
    }
    let msg = serde_json::from_str::<Value>(body_text)
        .ok()
        .and_then(|v| {
            v.get("error")
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .or_else(|| v.get("message").and_then(Value::as_str))
                .map(str::to_string)
        });
    let Some(message) = msg else {
        return false;
    };
    let lowered = message.to_ascii_lowercase();
    lowered.contains("credit balance") || lowered.contains("billing")
}

fn push_turn(turns: &mut Vec<(String, Vec<Value>)>, role: &str, blocks: Vec<Value>) {
    if blocks.is_empty() {
        return;
    }
    if let Some(last) = turns.last_mut() {
        if last.0 == role {
            last.1.extend(blocks);
            return;
        }
    }
    turns.push((role.to_string(), blocks));
}

fn finish_reason(stop_reason: Option<&str>) -> &'static str {
    match stop_reason {
        Some("end_turn") | Some("stop_sequence") => "stop",
        Some("max_tokens") => "length",
        Some("tool_use") => "tool_calls",
        _ => "stop",
    }
}

/// Translate an Anthropic `/v1/messages` JSON response into an OpenAI chat completion JSON object.
pub fn from_anthropic_response(answer: &Value, id: &str, model: &str, created: i64) -> Value {
    let empty = Vec::new();
    let blocks = answer
        .get("content")
        .and_then(Value::as_array)
        .unwrap_or(&empty);
    let mut text = String::new();
    let mut calls = Vec::new();
    for (idx, block) in blocks.iter().enumerate() {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(t) = block.get("text").and_then(Value::as_str) {
                    text.push_str(t);
                }
            }
            Some("tool_use") => {
                let cid = block
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("toolu_vitna_{idx}"));
                let name = block.get("name").and_then(Value::as_str).unwrap_or("");
                let args = block
                    .get("input")
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "{}".to_string());
                calls.push(json!({
                    "id": cid,
                    "type": "function",
                    "function": { "name": name, "arguments": args }
                }));
            }
            _ => {}
        }
    }

    let mut message = Map::new();
    message.insert("role".to_string(), Value::String("assistant".to_string()));
    if !calls.is_empty() && text.is_empty() {
        message.insert("content".to_string(), Value::Null);
    } else {
        message.insert("content".to_string(), Value::String(text));
    }
    if !calls.is_empty() {
        message.insert("tool_calls".to_string(), Value::Array(calls));
    }

    let usage = answer.get("usage");
    let in_tok = usage.and_then(|u| u.get("input_tokens")).and_then(Value::as_u64);
    let out_tok = usage.and_then(|u| u.get("output_tokens")).and_then(Value::as_u64);
    let total_tok = match (in_tok, out_tok) {
        (Some(i), Some(o)) => Some(i + o),
        _ => None,
    };

    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": Value::Object(message),
            "finish_reason": finish_reason(answer.get("stop_reason").and_then(Value::as_str))
        }],
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": total_tok
        }
    })
}

/// Incremental SSE event splitter normalizing CRLF -> LF and yielding complete events.
#[derive(Default)]
pub struct SseSplitter {
    buffer: String,
}

impl SseSplitter {
    pub fn push(&mut self, chunk: &str) -> Vec<String> {
        if chunk.contains('\r') {
            self.buffer.push_str(&chunk.replace("\r\n", "\n").replace('\r', "\n"));
        } else {
            self.buffer.push_str(chunk);
        }
        let mut events = Vec::new();
        while let Some(pos) = self.buffer.find("\n\n") {
            let ev = self.buffer[..pos].to_string();
            self.buffer.drain(..pos + 2);
            if !ev.is_empty() {
                events.push(ev);
            }
        }
        events
    }

    pub fn flush(&mut self) -> Vec<String> {
        let rest = std::mem::take(&mut self.buffer);
        if rest.trim().is_empty() {
            Vec::new()
        } else {
            vec![rest]
        }
    }
}

pub fn event_data(event: &str) -> Option<String> {
    let mut lines = Vec::new();
    for line in event.split('\n') {
        if let Some(rest) = line.strip_prefix("data:") {
            lines.push(rest.strip_prefix(' ').unwrap_or(rest));
        }
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

pub struct OpenAiEventInfo {
    pub forward: bool,
    pub usage: Option<Value>,
    pub model: Option<String>,
    pub error: Option<String>,
}

pub fn inspect_openai_event(event: &str, drop_usage_only_chunk: bool) -> OpenAiEventInfo {
    let Some(data) = event_data(event) else {
        return OpenAiEventInfo {
            forward: true,
            usage: None,
            model: None,
            error: None,
        };
    };
    if data == "[DONE]" {
        return OpenAiEventInfo {
            forward: true,
            usage: None,
            model: None,
            error: None,
        };
    }
    let Ok(chunk) = serde_json::from_str::<Value>(&data) else {
        return OpenAiEventInfo {
            forward: true,
            usage: None,
            model: None,
            error: None,
        };
    };
    let usage = chunk.get("usage").filter(|u| !u.is_null()).cloned();
    let model = chunk
        .get("model")
        .and_then(Value::as_str)
        .map(str::to_string);
    let finish_err = chunk
        .get("choices")
        .and_then(Value::as_array)
        .is_some_and(|arr| {
            arr.iter()
                .any(|c| c.get("finish_reason").and_then(Value::as_str) == Some("error"))
        });
    let error = if let Some(err) = chunk.get("error") {
        let code = err
            .get("code")
            .and_then(|c| c.as_str().map(str::to_string).or_else(|| c.as_i64().map(|n| n.to_string())))
            .unwrap_or_else(|| "error".to_string());
        Some(code)
    } else if finish_err {
        Some("stream_error".to_string())
    } else {
        None
    };

    let usage_only = drop_usage_only_chunk
        && usage.is_some()
        && chunk
            .get("choices")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty);

    OpenAiEventInfo {
        forward: !usage_only,
        usage,
        model,
        error,
    }
}

#[derive(Default)]
pub struct AnthropicStreamAcc {
    pub usage: Option<Map<String, Value>>,
    pub model: Option<String>,
    pub error: Option<String>,
}

pub fn inspect_anthropic_event(event: &str, acc: &mut AnthropicStreamAcc) {
    let Some(data) = event_data(event) else {
        return;
    };
    let Ok(obj) = serde_json::from_str::<Value>(&data) else {
        return;
    };
    match obj.get("type").and_then(Value::as_str) {
        Some("message_start") => {
            if let Some(msg) = obj.get("message").and_then(Value::as_object) {
                if let Some(m) = msg.get("model").and_then(Value::as_str) {
                    acc.model = Some(m.to_string());
                }
                if let Some(u) = msg.get("usage").and_then(Value::as_object) {
                    acc.usage = Some(u.clone());
                }
            }
        }
        Some("message_delta") => {
            if let Some(u) = obj.get("usage").and_then(Value::as_object) {
                let target = acc.usage.get_or_insert_with(Map::new);
                for (k, v) in u {
                    target.insert(k.clone(), v.clone());
                }
            }
        }
        Some("error") => {
            acc.error = Some(
                obj.get("error")
                    .and_then(|e| e.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or("error")
                    .to_string(),
            );
        }
        _ => {}
    }
}

/// Stateful translator converting an Anthropic SSE stream into OpenAI chat.completion.chunk SSE.
pub struct AnthropicToOpenAiStream {
    id: String,
    model: String,
    created: i64,
    finish: &'static str,
    tool_at: HashMap<u64, usize>,
    pub acc: AnthropicStreamAcc,
}

impl AnthropicToOpenAiStream {
    pub fn new(id: String, model: String, created: i64) -> Self {
        Self {
            id,
            model,
            created,
            finish: "stop",
            tool_at: HashMap::new(),
            acc: AnthropicStreamAcc::default(),
        }
    }

    fn chunk(&self, delta: Value, finish: Option<&str>) -> String {
        format!(
            "data: {}\n\n",
            json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{ "index": 0, "delta": delta, "finish_reason": finish }]
            })
        )
    }

    pub fn translate_event(&mut self, event: &str) -> String {
        inspect_anthropic_event(event, &mut self.acc);
        let Some(data) = event_data(event) else {
            return String::new();
        };
        if data.is_empty() || data == "[DONE]" {
            return String::new();
        }
        let Ok(parsed) = serde_json::from_str::<Value>(&data) else {
            return String::new();
        };
        match parsed.get("type").and_then(Value::as_str) {
            Some("message_start") => self.chunk(json!({ "role": "assistant", "content": "" }), None),
            Some("content_block_start") => {
                if parsed
                    .get("content_block")
                    .and_then(|cb| cb.get("type"))
                    .and_then(Value::as_str)
                    == Some("tool_use")
                {
                    let idx = parsed.get("index").and_then(Value::as_u64).unwrap_or(0);
                    let at = self.tool_at.len();
                    self.tool_at.insert(idx, at);
                    let cb = &parsed["content_block"];
                    let tid = cb
                        .get("id")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("toolu_vitna_{at}"));
                    let name = cb.get("name").and_then(Value::as_str).unwrap_or("");
                    self.chunk(
                        json!({
                            "tool_calls": [{
                                "index": at,
                                "id": tid,
                                "type": "function",
                                "function": { "name": name, "arguments": "" }
                            }]
                        }),
                        None,
                    )
                } else {
                    String::new()
                }
            }
            Some("content_block_delta") => {
                let delta_type = parsed
                    .get("delta")
                    .and_then(|d| d.get("type"))
                    .and_then(Value::as_str);
                match delta_type {
                    Some("text_delta") => {
                        let text = parsed["delta"].get("text").and_then(Value::as_str).unwrap_or("");
                        self.chunk(json!({ "content": text }), None)
                    }
                    Some("input_json_delta") => {
                        let idx = parsed.get("index").and_then(Value::as_u64).unwrap_or(0);
                        if let Some(&at) = self.tool_at.get(&idx) {
                            let pj = parsed["delta"]
                                .get("partial_json")
                                .and_then(Value::as_str)
                                .unwrap_or("");
                            self.chunk(
                                json!({ "tool_calls": [{ "index": at, "function": { "arguments": pj } }] }),
                                None,
                            )
                        } else {
                            String::new()
                        }
                    }
                    _ => String::new(),
                }
            }
            Some("message_delta") => {
                if let Some(sr) = parsed
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    self.finish = finish_reason(Some(sr));
                }
                String::new()
            }
            Some("message_stop") => {
                let mut out = self.chunk(json!({}), Some(self.finish));
                out.push_str("data: [DONE]\n\n");
                out
            }
            _ => String::new(),
        }
    }
}

pub fn error_label(status: u16, body_text: &str) -> String {
    if let Ok(obj) = serde_json::from_str::<Value>(body_text) {
        let e = obj.get("error");
        let candidate = e
            .and_then(|o| o.get("metadata"))
            .and_then(|m| m.get("error_type"))
            .and_then(Value::as_str)
            .or_else(|| e.and_then(|o| o.get("type")).and_then(Value::as_str))
            .or_else(|| e.and_then(|o| o.get("code")).and_then(Value::as_str));
        if let Some(t) = candidate {
            if !t.is_empty()
                && t.len() <= 64
                && t.bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'.' || b == b'-')
            {
                return t.to_string();
            }
        }
    }
    format!("http_{status}")
}

pub fn may_fall_through(status: u16, next_same_upstream: bool) -> bool {
    if status == 0 || status == 408 || status == 429 || status >= 500 {
        return true;
    }
    if status == 401 || status == 402 {
        return !next_same_upstream;
    }
    false
}
