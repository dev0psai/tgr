//! Native Google Gemini API (generativelanguage v1beta) <-> OpenAI chat-completions
//! translation, so tgr can serve `gemini/*` groups without LiteLLM.
//!
//! Verified against the live API (2026-12-30):
//!  * generateContent / streamGenerateContent?alt=sse, key in `x-goog-api-key`
//!  * function responses go in a content with role "user" (role "function" is rejected)
//!  * Gemini 3 requires the exact `thoughtSignature` of every functionCall part back on the
//!    next turn. Like LiteLLM, the signature is carried to the client inside the tool call id:
//!    `<id>__thought__<signature>` (and provider_specific_fields.thought_signature).
//!  * Tool calls Gemini did not make (history from Claude/GLM/MiniMax on the same ladder) have
//!    no signature; Gemini 3 rejects them with 400 "Function call is missing a
//!    thought_signature". Those parts get Google's documented placeholder
//!    [`SKIP_SIGNATURE`] (ai.google.dev/gemini-api/docs/thought-signatures, 2026-12-31).

use crate::sse::content_text;
use futures_util::StreamExt;
use serde_json::{json, Map, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

pub const THOUGHT_MARK: &str = "__thought__";
/// Google's placeholder signature for function calls that were not produced by Gemini
/// (injected or from another model). Accepted by Gemini 3; older models ignore the field.
pub const SKIP_SIGNATURE: &str = "skip_thought_signature_validator";

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

static CALL_SEQ: AtomicU64 = AtomicU64::new(1);

fn new_id() -> String {
    format!("chatcmpl-tgr-{}", CALL_SEQ.fetch_add(1, Ordering::Relaxed))
}

// ---------------------------------------------------------------- request: OpenAI -> Gemini

/// Gemini takes a subset of JSON Schema: uppercase types, no $schema/additionalProperties etc.
fn clean_schema(v: &Value) -> Value {
    match v {
        Value::Object(m) => {
            let mut out = Map::new();
            for (k, val) in m {
                match k.as_str() {
                    "type" => match val {
                        Value::String(t) => {
                            out.insert("type".into(), Value::String(t.to_ascii_uppercase()));
                        }
                        Value::Array(ts) => {
                            // ["string","null"] -> STRING + nullable
                            let names: Vec<String> = ts
                                .iter()
                                .filter_map(|t| t.as_str())
                                .map(|t| t.to_ascii_uppercase())
                                .collect();
                            if let Some(first) = names.iter().find(|n| *n != "NULL") {
                                out.insert("type".into(), Value::String(first.clone()));
                            }
                            if names.iter().any(|n| n == "NULL") {
                                out.insert("nullable".into(), Value::Bool(true));
                            }
                        }
                        _ => {}
                    },
                    "properties" => {
                        if let Value::Object(props) = val {
                            let mut p = Map::new();
                            for (pk, pv) in props {
                                p.insert(pk.clone(), clean_schema(pv));
                            }
                            out.insert("properties".into(), Value::Object(p));
                        }
                    }
                    "items" => {
                        out.insert("items".into(), clean_schema(val));
                    }
                    "anyOf" => {
                        if let Value::Array(a) = val {
                            out.insert(
                                "anyOf".into(),
                                Value::Array(a.iter().map(clean_schema).collect()),
                            );
                        }
                    }
                    "required" | "enum" | "description" | "format" | "nullable" | "pattern"
                    | "minimum" | "maximum" | "minItems" | "maxItems" | "minLength"
                    | "maxLength" | "minProperties" | "maxProperties" => {
                        out.insert(k.clone(), val.clone());
                    }
                    _ => {}
                };
            }
            Value::Object(out)
        }
        other => other.clone(),
    }
}

fn image_part(url: &str) -> Option<Value> {
    let rest = url.strip_prefix("data:")?;
    let (meta, data) = rest.split_once(',')?;
    let mime = meta.split(';').next().unwrap_or("image/png");
    let data = if meta.contains(";base64") {
        data.to_string()
    } else {
        return None;
    };
    Some(json!({"inlineData": {"mimeType": mime, "data": data}}))
}

/// Convert one OpenAI message content to Gemini parts.
fn content_parts(content: Option<&Value>) -> Vec<Value> {
    let mut out = Vec::new();
    match content {
        Some(Value::String(s)) => {
            if !s.is_empty() {
                out.push(json!({"text": s}));
            }
        }
        Some(Value::Array(items)) => {
            for it in items {
                match it.get("type").and_then(Value::as_str) {
                    Some("text") | Some("input_text") => {
                        if let Some(t) = it.get("text").and_then(Value::as_str) {
                            if !t.is_empty() {
                                out.push(json!({"text": t}));
                            }
                        }
                    }
                    Some("image_url") | Some("input_image") => {
                        let url = it
                            .pointer("/image_url/url")
                            .or_else(|| it.get("image_url"))
                            .or_else(|| it.get("url"))
                            .and_then(Value::as_str);
                        match url.and_then(image_part) {
                            Some(p) => out.push(p),
                            None => {
                                if let Some(u) = url {
                                    // Data URLs are what Pi/ta send. Remote URLs are not
                                    // fetched here; the text part (if any) still goes through.
                                    let short: String = u.chars().take(60).collect();
                                    crate::log(&format!(
                                        "gemini: image url not inlined (not a data: url): {short}"
                                    ));
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        _ => {}
    }
    out
}

/// Translate an OpenAI chat-completions request body into a Gemini generateContent body.
/// `model` is the Gemini model id (e.g. "gemini-3.6-flash"); the URL is built by the caller.
pub fn translate_request(req: &Value) -> Result<Value, String> {
    let msgs = req
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut sys: Vec<Value> = Vec::new();
    // role -> parts, consecutive same-role turns merged (Gemini wants alternating contents)
    let mut contents: Vec<(String, Vec<Value>)> = Vec::new();
    let mut tool_names: HashMap<String, String> = HashMap::new();

    for m in &msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("user");
        match role {
            "system" | "developer" => {
                let t = content_text(m.get("content"));
                if !t.is_empty() {
                    sys.push(json!({"text": t}));
                }
            }
            "assistant" => {
                let mut parts: Vec<Value> = Vec::new();
                let text = content_text(m.get("content"));
                if !text.is_empty() {
                    parts.push(json!({"text": text}));
                }
                if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
                    for c in calls {
                        let id = c.get("id").and_then(Value::as_str).unwrap_or("");
                        let name = c
                            .pointer("/function/name")
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        if name.is_empty() {
                            continue;
                        }
                        let args_raw = c
                            .pointer("/function/arguments")
                            .and_then(Value::as_str)
                            .unwrap_or("{}");
                        let args: Value =
                            serde_json::from_str(args_raw).unwrap_or_else(|_| json!({}));
                        let mut part = json!({"functionCall": {"name": name, "args": args}});
                        let mut sig = c
                            .pointer("/provider_specific_fields/thought_signature")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        let mut base_id = id.to_string();
                        if sig.is_none() {
                            if let Some((base, s)) = id.split_once(THOUGHT_MARK) {
                                base_id = base.to_string();
                                sig = Some(s.to_string());
                            }
                        }
                        // A call without its own signature was made by another model: Gemini 3
                        // validates every functionCall part, so it gets the documented placeholder.
                        let sig = sig
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(|| SKIP_SIGNATURE.to_string());
                        part["thoughtSignature"] = Value::String(sig);
                        tool_names.insert(id.to_string(), name.to_string());
                        tool_names.insert(base_id, name.to_string());
                        parts.push(part);
                    }
                }
                if !parts.is_empty() {
                    push_merged(&mut contents, "model", parts);
                }
            }
            "tool" | "function" => {
                let call_id = m.get("tool_call_id").and_then(Value::as_str).unwrap_or("");
                let name = tool_names
                    .get(call_id)
                    .cloned()
                    .or_else(|| m.get("name").and_then(Value::as_str).map(str::to_string))
                    .unwrap_or_else(|| "tool".to_string());
                let text = content_text(m.get("content"));
                let response = serde_json::from_str::<Value>(&text)
                    .ok()
                    .filter(|v| v.is_object())
                    .unwrap_or_else(|| json!({"result": text}));
                push_merged(
                    &mut contents,
                    "user",
                    vec![json!({"functionResponse": {"name": name, "response": response}})],
                );
            }
            _ => {
                let parts = content_parts(m.get("content"));
                if !parts.is_empty() {
                    push_merged(&mut contents, "user", parts);
                }
            }
        }
    }

    let mut body = Map::new();
    body.insert(
        "contents".into(),
        Value::Array(
            contents
                .into_iter()
                .map(|(role, parts)| json!({"role": role, "parts": parts}))
                .collect(),
        ),
    );
    if !sys.is_empty() {
        body.insert("systemInstruction".into(), json!({"parts": sys}));
    }
    let mut gen = Map::new();
    if let Some(t) = req.get("temperature").and_then(Value::as_f64) {
        gen.insert("temperature".into(), json!(t));
    }
    if let Some(t) = req.get("top_p").and_then(Value::as_f64) {
        gen.insert("topP".into(), json!(t));
    }
    if let Some(t) = req.get("top_k").and_then(Value::as_i64) {
        gen.insert("topK".into(), json!(t));
    }
    if let Some(t) = req
        .get("max_tokens")
        .or_else(|| req.get("max_completion_tokens"))
        .and_then(Value::as_i64)
    {
        gen.insert("maxOutputTokens".into(), json!(t));
    }
    if let Some(stop) = req.get("stop") {
        let seqs: Vec<Value> = match stop {
            Value::String(s) => vec![json!(s)],
            Value::Array(a) => a.clone(),
            _ => vec![],
        };
        if !seqs.is_empty() {
            gen.insert("stopSequences".into(), Value::Array(seqs));
        }
    }
    if let Some(t) = req.get("presence_penalty").and_then(Value::as_f64) {
        gen.insert("presencePenalty".into(), json!(t));
    }
    if let Some(t) = req.get("frequency_penalty").and_then(Value::as_f64) {
        gen.insert("frequencyPenalty".into(), json!(t));
    }
    if let Some(t) = req.get("seed").and_then(Value::as_i64) {
        gen.insert("seed".into(), json!(t));
    }
    // reasoning_effort: "none" -> no thinking (gemini-2.5+ accepts thinkingBudget 0); others left to the model
    if req.get("reasoning_effort").and_then(Value::as_str) == Some("none") {
        gen.insert("thinkingConfig".into(), json!({"thinkingBudget": 0}));
    }
    if !gen.is_empty() {
        body.insert("generationConfig".into(), Value::Object(gen));
    }
    if let Some(tools) = req.get("tools").and_then(Value::as_array) {
        let mut decls = Vec::new();
        for t in tools {
            let Some(f) = t.get("function") else { continue };
            let Some(name) = f.get("name").and_then(Value::as_str) else {
                continue;
            };
            let mut d = Map::new();
            d.insert("name".into(), json!(name));
            if let Some(desc) = f.get("description").and_then(Value::as_str) {
                d.insert("description".into(), json!(desc));
            }
            if let Some(params) = f.get("parameters") {
                d.insert("parameters".into(), clean_schema(params));
            }
            decls.push(Value::Object(d));
        }
        if !decls.is_empty() {
            body.insert("tools".into(), json!([{"functionDeclarations": decls}]));
        }
    }
    if let Some(tc) = req.get("tool_choice") {
        let cfg = match tc {
            Value::String(s) => Some(
                json!({"mode": match s.as_str() { "none" => "NONE", "required" => "ANY", _ => "AUTO" }}),
            ),
            Value::Object(_) => {
                let name = tc.pointer("/function/name").and_then(Value::as_str);
                Some(json!({"mode": "ANY", "allowedFunctionNames": [name.unwrap_or("")]}))
            }
            _ => None,
        };
        if let Some(c) = cfg {
            body.insert("toolConfig".into(), json!({"functionCallingConfig": c}));
        }
    }
    Ok(Value::Object(body))
}

fn push_merged(contents: &mut Vec<(String, Vec<Value>)>, role: &str, parts: Vec<Value>) {
    if let Some(last) = contents.last_mut() {
        if last.0 == role {
            last.1.extend(parts);
            return;
        }
    }
    contents.push((role.to_string(), parts));
}

// ---------------------------------------------------------------- response: Gemini -> OpenAI

fn map_finish(reason: Option<&str>, has_tools: bool) -> &'static str {
    match reason.unwrap_or("") {
        "STOP" => {
            if has_tools {
                "tool_calls"
            } else {
                "stop"
            }
        }
        "MAX_TOKENS" => "length",
        "SAFETY"
        | "RECITATION"
        | "PROHIBITED_CONTENT"
        | "BLOCKLIST"
        | "SPII"
        | "IMAGE_SAFETY"
        | "MALFORMED_FUNCTION_CALL" => "content_filter",
        "" | "OTHER" | "FINISH_REASON_UNSPECIFIED" => "stop",
        _ => "stop",
    }
}

fn tool_call_id(fc: &Value, sig: Option<&str>) -> String {
    let base = fc
        .get("id")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| format!("call_{}", CALL_SEQ.fetch_add(1, Ordering::Relaxed)));
    match sig {
        Some(s) if !s.is_empty() => format!("{base}{THOUGHT_MARK}{s}"),
        _ => base,
    }
}

fn args_string(fc: &Value) -> String {
    match fc.get("args") {
        Some(Value::String(s)) => s.clone(),
        Some(v) => v.to_string(),
        None => "{}".to_string(),
    }
}

fn usage(gem: &Value) -> Option<Value> {
    let u = gem.get("usageMetadata")?;
    let prompt = u
        .get("promptTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let cand = u
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let thoughts = u
        .get("thoughtsTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let total = u
        .get("totalTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(prompt + cand + thoughts);
    Some(json!({
        "prompt_tokens": prompt,
        "completion_tokens": cand + thoughts,
        "total_tokens": total,
        "completion_tokens_details": {"reasoning_tokens": thoughts},
    }))
}

struct PartOut {
    text: String,
    reasoning: String,
    tools: Vec<Value>,
}

fn parts_out(gem: &Value) -> PartOut {
    let mut out = PartOut {
        text: String::new(),
        reasoning: String::new(),
        tools: Vec::new(),
    };
    let Some(parts) = gem
        .pointer("/candidates/0/content/parts")
        .and_then(Value::as_array)
    else {
        return out;
    };
    for p in parts {
        let is_thought = p.get("thought").and_then(Value::as_bool).unwrap_or(false);
        if let Some(t) = p.get("text").and_then(Value::as_str) {
            if !t.is_empty() {
                if is_thought {
                    out.reasoning.push_str(t);
                } else {
                    out.text.push_str(t);
                }
            }
        }
        if let Some(fc) = p.get("functionCall") {
            let sig = p.get("thoughtSignature").and_then(Value::as_str);
            let name = fc.get("name").and_then(Value::as_str).unwrap_or("");
            let mut call = json!({
                "id": tool_call_id(fc, sig),
                "type": "function",
                "function": {"name": name, "arguments": args_string(fc)},
            });
            if let Some(s) = sig {
                call["provider_specific_fields"] = json!({"thought_signature": s});
            }
            out.tools.push(call);
        }
    }
    out
}

/// Whole non-streamed Gemini response -> OpenAI chat.completion.
pub fn translate_response(gem: &Value, group: &str) -> Value {
    let cand = gem.pointer("/candidates/0");
    let out = parts_out(gem);
    let finish = if cand.is_none() {
        // promptFeedback blockReason with no candidate is a content block
        "content_filter"
    } else {
        map_finish(
            cand.and_then(|c| c.get("finishReason"))
                .and_then(Value::as_str),
            !out.tools.is_empty(),
        )
    };
    // a prompt blocked before any candidate
    let blocked = cand.is_none() || finish == "content_filter";
    let content = if out.text.is_empty() && !out.tools.is_empty() {
        Value::Null
    } else {
        Value::String(out.text)
    };
    let mut msg = Map::new();
    msg.insert("role".into(), json!("assistant"));
    msg.insert("content".into(), content);
    if !out.reasoning.is_empty() {
        msg.insert("reasoning_content".into(), Value::String(out.reasoning));
    }
    if !out.tools.is_empty() {
        msg.insert("tool_calls".into(), Value::Array(out.tools));
    }
    if blocked && msg.get("tool_calls").is_none() {
        // Safety block: finish_reason content_filter, empty content
        msg.insert(
            "refusal".into(),
            Value::String(
                gem.pointer("/promptFeedback/blockReason")
                    .and_then(Value::as_str)
                    .unwrap_or("blocked")
                    .to_string(),
            ),
        );
    }
    let mut resp = Map::new();
    resp.insert(
        "id".into(),
        Value::String(
            gem.get("responseId")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string(),
        ),
    );
    if resp["id"] == Value::String(String::new()) {
        resp.insert("id".into(), Value::String(new_id()));
    }
    resp.insert("object".into(), json!("chat.completion"));
    resp.insert("created".into(), json!(now()));
    resp.insert("model".into(), Value::String(group.to_string()));
    resp.insert(
        "choices".into(),
        json!([{"index": 0, "message": Value::Object(msg), "finish_reason": finish}]),
    );
    if let Some(u) = usage(gem) {
        resp.insert("usage".into(), u);
    }
    Value::Object(resp)
}

/// One Gemini streaming chunk -> one OpenAI chunk (or None when it carries nothing).
fn translate_chunk(gem: &Value, group: &str, id: &str, tool_index: &mut usize) -> Option<Value> {
    let out = parts_out(gem);
    let finish_reason = gem
        .pointer("/candidates/0/finishReason")
        .and_then(Value::as_str)
        .map(|r| map_finish(Some(r), !out.tools.is_empty()));
    if out.text.is_empty()
        && out.reasoning.is_empty()
        && out.tools.is_empty()
        && finish_reason.is_none()
        && usage(gem).is_none()
    {
        return None;
    }
    let mut delta = Map::new();
    if !out.reasoning.is_empty() {
        delta.insert("reasoning_content".into(), Value::String(out.reasoning));
    }
    if !out.text.is_empty() {
        delta.insert("content".into(), Value::String(out.text));
    }
    if !out.tools.is_empty() {
        let calls: Vec<Value> = out
            .tools
            .into_iter()
            .map(|mut c| {
                c["index"] = json!(*tool_index);
                *tool_index += 1;
                c
            })
            .collect();
        delta.insert("tool_calls".into(), Value::Array(calls));
    }
    let mut chunk = json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": now(),
        "model": group,
        "choices": [{"index": 0, "delta": Value::Object(delta), "finish_reason": finish_reason}],
    });
    if let Some(u) = usage(gem) {
        chunk["usage"] = u;
    }
    Some(chunk)
}

/// Translate a Gemini SSE byte stream into an OpenAI SSE byte stream (ends with [DONE]).
pub fn translate_stream(inner: crate::ByteStream, group: String) -> crate::ByteStream {
    let st = futures_util::stream::unfold(
        (inner, Vec::<u8>::new(), group, String::new(), 0usize, false),
        |(mut inner, mut buf, group, mut id, mut tool_index, done)| async move {
            if done {
                return None;
            }
            loop {
                match inner.next().await {
                    Some(Ok(chunk)) => {
                        buf.extend_from_slice(&chunk);
                        let mut out = String::new();
                        while let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                            let line: Vec<u8> = buf.drain(..=pos).collect();
                            let line = String::from_utf8_lossy(&line);
                            let t = line.trim();
                            let Some(data) = t.strip_prefix("data:") else {
                                continue;
                            };
                            let data = data.trim();
                            if data.is_empty() || data == "[DONE]" {
                                continue;
                            }
                            let Ok(gem) = serde_json::from_str::<Value>(data) else {
                                continue;
                            };
                            if id.is_empty() {
                                id = gem
                                    .get("responseId")
                                    .and_then(Value::as_str)
                                    .unwrap_or("")
                                    .to_string();
                                if id.is_empty() {
                                    id = new_id();
                                }
                            }
                            if let Some(c) = translate_chunk(&gem, &group, &id, &mut tool_index) {
                                out.push_str("data: ");
                                out.push_str(&c.to_string());
                                out.push_str("\n\n");
                            }
                        }
                        if !out.is_empty() {
                            return Some((
                                Ok::<bytes::Bytes, reqwest::Error>(bytes::Bytes::from(out)),
                                (inner, buf, group, id, tool_index, false),
                            ));
                        }
                    }
                    Some(Err(e)) => {
                        return Some((Err(e), (inner, buf, group, id, tool_index, true)))
                    }
                    None => {
                        let mut out = String::from("data: [DONE]\n\n");
                        if out.is_empty() {
                            out = String::new();
                        }
                        return Some((
                            Ok(bytes::Bytes::from(out)),
                            (inner, buf, group, id, tool_index, true),
                        ));
                    }
                }
            }
        },
    );
    Box::pin(st)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_basic() {
        let req = json!({
            "model": "gemini-3.6-flash", "temperature": 0.2, "max_tokens": 100,
            "messages": [
                {"role": "system", "content": "be nice"},
                {"role": "user", "content": "hi"},
            ]
        });
        let g = translate_request(&req).unwrap();
        assert_eq!(g["systemInstruction"]["parts"][0]["text"], "be nice");
        assert_eq!(g["contents"][0]["role"], "user");
        assert_eq!(g["contents"][0]["parts"][0]["text"], "hi");
        assert_eq!(g["generationConfig"]["maxOutputTokens"], 100);
        assert_eq!(g["generationConfig"]["temperature"], 0.2);
    }

    #[test]
    fn request_tools_and_roundtrip() {
        let sig = "SIG123";
        let req = json!({
            "messages": [
                {"role": "user", "content": "weather?"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": format!("call_1__thought__{sig}"), "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}
                ]},
                {"role": "tool", "tool_call_id": format!("call_1__thought__{sig}"), "content": "sunny"},
            ],
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"], "additionalProperties": false}}}],
            "tool_choice": "auto",
        });
        let g = translate_request(&req).unwrap();
        let contents = g["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(
            contents[1]["parts"][0]["functionCall"]["name"],
            "get_weather"
        );
        assert_eq!(contents[1]["parts"][0]["thoughtSignature"], sig);
        assert_eq!(contents[2]["role"], "user");
        assert_eq!(
            contents[2]["parts"][0]["functionResponse"]["name"],
            "get_weather"
        );
        assert_eq!(
            contents[2]["parts"][0]["functionResponse"]["response"]["result"],
            "sunny"
        );
        let decl = &g["tools"][0]["functionDeclarations"][0];
        assert_eq!(decl["name"], "get_weather");
        assert!(decl["parameters"].get("additionalProperties").is_none());
        assert_eq!(g["toolConfig"]["functionCallingConfig"]["mode"], "AUTO");
    }

    #[test]
    fn foreign_tool_calls_get_the_skip_signature_own_ones_keep_theirs() {
        let req = json!({
            "messages": [
                {"role": "user", "content": "count"},
                // made by Claude: no signature
                {"role": "assistant", "content": "checking", "tool_calls": [
                    {"id": "toolu_01", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "toolu_01", "content": "1"},
                // made by Gemini: its own signature, plus a parallel call without one
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1__thought__REAL", "type": "function", "function": {"name": "bash", "arguments": "{}"}},
                    {"id": "c2", "type": "function", "function": {"name": "bash", "arguments": "{}"},
                     "provider_specific_fields": {"thought_signature": ""}}]},
                {"role": "tool", "tool_call_id": "c1__thought__REAL", "content": "2"},
                {"role": "tool", "tool_call_id": "c2", "content": "3"},
            ]
        });
        let g = translate_request(&req).unwrap();
        let c = g["contents"].as_array().unwrap();
        // model turn 1: text part has no signature, the foreign call gets the placeholder
        assert!(c[1]["parts"][0].get("thoughtSignature").is_none());
        assert_eq!(c[1]["parts"][1]["thoughtSignature"], SKIP_SIGNATURE);
        // model turn 2: real signature kept, unsigned sibling gets the placeholder
        assert_eq!(c[3]["parts"][0]["thoughtSignature"], "REAL");
        assert_eq!(c[3]["parts"][1]["thoughtSignature"], SKIP_SIGNATURE);
        // functionResponses carry no signature
        assert!(c[4]["parts"][0].get("thoughtSignature").is_none());
    }

    #[test]
    fn request_image_data_url() {
        let req = json!({"messages": [{"role": "user", "content": [
            {"type": "text", "text": "look"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ]}]});
        let g = translate_request(&req).unwrap();
        let parts = g["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts[0]["text"], "look");
        assert_eq!(parts[1]["inlineData"]["mimeType"], "image/png");
        assert_eq!(parts[1]["inlineData"]["data"], "AAAA");
    }

    #[test]
    fn response_text_and_usage() {
        let gem = json!({
            "candidates": [{"content": {"parts": [{"text": "banana"}], "role": "model"}, "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 2, "totalTokenCount": 7},
            "responseId": "r1"
        });
        let r = translate_response(&gem, "gemini-3.6-flash");
        assert_eq!(r["model"], "gemini-3.6-flash");
        assert_eq!(r["choices"][0]["message"]["content"], "banana");
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
        assert_eq!(r["usage"]["completion_tokens"], 2);
    }

    #[test]
    fn response_tool_call_carries_signature_in_id() {
        let gem = json!({
            "candidates": [{"content": {"parts": [{"functionCall": {"name": "get_weather", "args": {"city": "Paris"}, "id": "call_9"}, "thoughtSignature": "SIGX"}], "role": "model"}, "finishReason": "STOP"}],
        });
        let r = translate_response(&gem, "gemini-3.6-flash");
        let tc = &r["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(tc["id"], "call_9__thought__SIGX");
        assert_eq!(tc["function"]["name"], "get_weather");
        assert_eq!(tc["function"]["arguments"], "{\"city\":\"Paris\"}");
        assert_eq!(tc["provider_specific_fields"]["thought_signature"], "SIGX");
        assert!(r["choices"][0]["message"]["content"].is_null());
        assert_eq!(r["choices"][0]["finish_reason"], "tool_calls");
    }

    #[test]
    fn response_safety_block() {
        let gem = json!({"promptFeedback": {"blockReason": "SAFETY"}});
        let r = translate_response(&gem, "g");
        assert_eq!(r["choices"][0]["finish_reason"], "content_filter");
    }

    #[test]
    fn thinking_parts_go_to_reasoning() {
        let gem = json!({"candidates": [{"content": {"parts": [{"text": "thinking hard", "thought": true}, {"text": "answer"}], "role": "model"}, "finishReason": "STOP"}]});
        let r = translate_response(&gem, "g");
        assert_eq!(r["choices"][0]["message"]["content"], "answer");
        assert_eq!(
            r["choices"][0]["message"]["reasoning_content"],
            "thinking hard"
        );
    }

    #[test]
    fn chunk_translation() {
        let gem = json!({
            "candidates": [{"content": {"parts": [{"text": "1, 2"}], "role": "model"}}],
            "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 11, "totalTokenCount": 151, "thoughtsTokenCount": 133},
            "responseId": "R1"
        });
        let mut ti = 0;
        let c = translate_chunk(&gem, "g", "R1", &mut ti).unwrap();
        assert_eq!(c["choices"][0]["delta"]["content"], "1, 2");
        assert_eq!(c["model"], "g");
        assert_eq!(c["usage"]["completion_tokens"], 144);
        // a thoughtSignature-only part produces nothing
        let gem2 = json!({"candidates": [{"content": {"parts": [{"text": "", "thoughtSignature": "x"}], "role": "model"}}]});
        assert!(translate_chunk(&gem2, "g", "R1", &mut ti).is_none());
    }

    #[test]
    fn schema_types_uppercased() {
        let s = clean_schema(
            &json!({"type": "object", "properties": {"a": {"type": ["string", "null"]}}, "required": ["a"], "$schema": "x"}),
        );
        assert_eq!(s["type"], "OBJECT");
        assert_eq!(s["properties"]["a"]["type"], "STRING");
        assert_eq!(s["properties"]["a"]["nullable"], true);
        assert!(s.get("$schema").is_none());
        assert_eq!(s["required"][0], "a");
    }
}
