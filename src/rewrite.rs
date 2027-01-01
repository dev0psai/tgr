//! Request rewrites LiteLLM's custom_callbacks.py did before routing, ported for native mode:
//!
//!  * image trim - keep the newest N images / M bytes, replace older ones with a text
//!    placeholder (screenshot-heavy sessions otherwise exceed provider limits);
//!  * summarization reroute - pi's compaction requests are pinned to the local lane
//!    (`local`), which has a huge context and no moderation layer; cloud lanes moderate them
//!    (content_filter) or truncate the summary;
//!  * output-budget floor - a tiny max_tokens on a reasoning model yields an empty reply.
//!
//! Applied only in native mode (in gateway mode LiteLLM does it).

use crate::config::Rewrite;
use serde_json::{json, Value};

/// Text of a message content: a string, or the text parts of an array.
fn msg_text(m: &Value) -> String {
    match m.get("content") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => parts
            .iter()
            .filter(|p| {
                p.get("type")
                    .and_then(Value::as_str)
                    .is_none_or(|t| t == "text")
            })
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn is_image_part(p: &Value) -> bool {
    matches!(
        p.get("type").and_then(Value::as_str),
        Some("image_url") | Some("image") | Some("input_image")
    )
}

/// Rough decoded size of an image part (base64 payload * 3/4).
fn image_part_bytes(p: &Value) -> usize {
    let url = p
        .pointer("/image_url/url")
        .or_else(|| p.get("image_url"))
        .or_else(|| p.get("url"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let data = url.split_once(',').map(|(_, d)| d).unwrap_or(url);
    data.len() * 3 / 4
}

/// Newest-first budget: keep images until either limit, replace the rest with a placeholder.
/// Returns (kept, dropped, dropped_bytes). Mutates the request.
pub fn trim_images(
    req: &mut Value,
    keep_max: usize,
    keep_bytes: usize,
    placeholder: &str,
) -> (usize, usize, usize) {
    let (mut kept, mut dropped, mut dropped_bytes) = (0usize, 0usize, 0usize);
    let mut used = 0usize;
    let Some(msgs) = req.get_mut("messages").and_then(Value::as_array_mut) else {
        return (0, 0, 0);
    };
    for m in msgs.iter_mut().rev() {
        let Some(parts) = m.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        let mut changed = false;
        // walk parts newest-first (last part is newest in a user turn)
        for p in parts.iter_mut().rev() {
            if !is_image_part(p) {
                continue;
            }
            let b = image_part_bytes(p);
            if kept < keep_max && used + b <= keep_bytes {
                kept += 1;
                used += b;
            } else {
                dropped += 1;
                dropped_bytes += b;
                changed = true;
                *p = json!({"type": "text", "text": placeholder});
            }
        }
        if changed {
            // the replacement is inline, order is preserved
        }
    }
    (kept, dropped, dropped_bytes)
}

/// True when this is a pi summarization/compaction request (ported from custom_callbacks.py).
pub fn is_summary_request(messages: &[Value]) -> bool {
    const MARKERS: [&str; 4] = [
        "a conversation to summarize",
        "NEW conversation messages to incorporate into the existing summary",
        "earlier context from an ongoing conversation",
        "structured summary of this conversation branch",
    ];
    const SHAPE: [&str; 3] = ["[User]:", "[Assistant]:", "[Tool result]:"];
    const ENVELOPE: [&str; 2] = ["</conversation>", "# Instructions"];
    const SYSTEM: &str = "context summarization assistant";
    const TAIL: usize = 2400;

    if messages.is_empty() {
        return false;
    }
    let blob = messages.iter().map(msg_text).collect::<Vec<_>>().join("\n");
    let marker_hit = MARKERS.iter().any(|m| blob.contains(m))
        || SHAPE.iter().any(|s| blob.contains(s))
        || ENVELOPE.iter().any(|e| blob.contains(e));
    if !marker_hit {
        return false;
    }
    for m in messages {
        if m.get("role").and_then(Value::as_str) == Some("system") && msg_text(m).contains(SYSTEM) {
            return true;
        }
    }
    let Some(last_msg) = messages.last() else {
        return false;
    };
    if last_msg.get("role").and_then(Value::as_str) != Some("user") {
        return false;
    }
    let last = msg_text(last_msg);
    let tail: String = {
        let chars: Vec<char> = last.chars().collect();
        let start = chars.len().saturating_sub(TAIL);
        chars[start..].iter().collect()
    };
    if MARKERS.iter().any(|m| tail.contains(m)) {
        return true;
    }
    if ENVELOPE.iter().any(|e| last.contains(e)) && SHAPE.iter().all(|s| last.contains(s)) {
        return true;
    }
    SHAPE.iter().all(|s| last.contains(s)) && tail.to_lowercase().contains("summary")
}

/// Drop the client's thinking controls (a summarization is a transcription job).
fn strip_thinking(req: &mut Value) {
    if let Some(o) = req.as_object_mut() {
        o.remove("reasoning_effort");
        if let Some(Value::Object(ct)) = o.get_mut("chat_template_kwargs") {
            ct.remove("enable_thinking");
            ct.remove("reasoning_effort");
            if ct.is_empty() {
                o.remove("chat_template_kwargs");
            }
        }
    }
}

/// Total characters of text in the conversation (the token estimate basis).
pub fn text_chars(req: &Value) -> usize {
    req.get("messages")
        .and_then(Value::as_array)
        .map(|msgs| msgs.iter().map(|m| msg_text(m).chars().count()).sum())
        .unwrap_or(0)
}

pub struct Applied {
    pub model: String,
    pub images_trimmed: usize,
    pub summary_from: Option<String>,
    pub budget_raised: bool,
}

/// Apply every rewrite to a chat request. `model` is the requested model name.
pub fn apply(cfg: &Rewrite, req: &mut Value) -> Applied {
    let mut out = Applied {
        model: req
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_string(),
        images_trimmed: 0,
        summary_from: None,
        budget_raised: false,
    };
    if !cfg.enabled {
        return out;
    }
    // 1. image trim
    if cfg.img_keep_max > 0 {
        let (_, dropped, dropped_bytes) = trim_images(
            req,
            cfg.img_keep_max,
            cfg.img_keep_bytes,
            &cfg.img_placeholder,
        );
        if dropped > 0 {
            out.images_trimmed = dropped;
            crate::log(&format!(
                "[image-trim] model={} dropped {} older image(s) ({:.1} MB)",
                out.model,
                dropped,
                dropped_bytes as f64 / 1e6
            ));
        }
    }
    // 2. summarization reroute
    let is_summary_lane = cfg.summary_lanes.iter().any(|l| l == &out.model)
        || cfg.local_summary_lanes.iter().any(|l| l == &out.model);
    if is_summary_lane {
        let msgs = req
            .get("messages")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        if is_summary_request(&msgs) {
            strip_thinking(req);
            let est = text_chars(req) as f64 / 3.5;
            if est > cfg.summary_max_est {
                crate::log(&format!(
                    "[summary-reroute] SKIP {} (~{:.0} tok > {:.0})",
                    out.model, est, cfg.summary_max_est
                ));
            } else if out.model != cfg.summary_target {
                let from = out.model.clone();
                out.model = cfg.summary_target.clone();
                out.summary_from = Some(from.clone());
                if let Some(o) = req.as_object_mut() {
                    o.insert("model".into(), Value::String(out.model.clone()));
                }
                crate::log(&format!(
                    "[summary-reroute] {} -> {} (~{:.0} tok)",
                    from, out.model, est
                ));
            }
        }
    }
    // 3. output-budget floor
    out.budget_raised = apply_floor(cfg, &out.model, req);
    out
}

/// Step 3 of [`apply`] on its own: a tiny `max_tokens` on a reasoning model yields an empty
/// reply, so lanes in `floor_lanes` get it raised to `thinking_floor`. Returns whether it changed.
pub fn apply_floor(cfg: &Rewrite, model: &str, req: &mut Value) -> bool {
    if !cfg.enabled || !cfg.floor_lanes.iter().any(|l| l == model) {
        return false;
    }
    if let Some(mt) = req.get("max_tokens").and_then(Value::as_u64) {
        if mt > 0 && mt < cfg.thinking_floor as u64 {
            req["max_tokens"] = json!(cfg.thinking_floor);
            crate::log(&format!(
                "[budget-floor] {model} max_tokens {mt} -> {}",
                cfg.thinking_floor
            ));
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg() -> Rewrite {
        Rewrite::default()
    }

    #[test]
    fn trims_old_images_newest_kept() {
        let mut req = json!({"messages": [
            {"role": "user", "content": [{"type": "text", "text": "old"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
            {"role": "user", "content": [{"type": "text", "text": "new"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBBB"}}]},
        ]});
        let mut c = cfg();
        c.img_keep_max = 1;
        let (kept, dropped, _) = trim_images(
            &mut req,
            c.img_keep_max,
            c.img_keep_bytes,
            &c.img_placeholder,
        );
        assert_eq!((kept, dropped), (1, 1));
        let parts = req["messages"][0]["content"].as_array().unwrap();
        assert_eq!(parts[1]["type"], "text");
        assert!(parts[1]["text"].as_str().unwrap().contains("omitted"));
        let parts2 = req["messages"][1]["content"].as_array().unwrap();
        assert_eq!(parts2[1]["type"], "image_url");
    }

    #[test]
    fn detects_summary_by_system_prompt() {
        let msgs = vec![
            json!({"role": "system", "content": "You are a context summarization assistant for pi."}),
            json!({"role": "user", "content": "Here is a conversation to summarize"}),
        ];
        assert!(is_summary_request(&msgs));
        assert!(!is_summary_request(&[
            json!({"role": "user", "content": "hello"})
        ]));
    }

    #[test]
    fn reroutes_summary_to_local() {
        let mut req = json!({
            "model": "main", "reasoning_effort": "high",
            "messages": [
                {"role": "system", "content": "You are a context summarization assistant."},
                {"role": "user", "content": "Here is a conversation to summarize: hi"},
            ]
        });
        let a = apply(&cfg(), &mut req);
        assert_eq!(a.model, "local");
        assert_eq!(req["model"], "local");
        assert!(req.get("reasoning_effort").is_none());
    }

    #[test]
    fn budget_floor_only_on_floor_lanes() {
        let mut req = json!({"model": "main", "max_tokens": 16, "messages": [{"role": "user", "content": "x"}]});
        apply(&cfg(), &mut req);
        assert_eq!(req["max_tokens"], 2048);
        let mut req2 = json!({"model": "local", "max_tokens": 16, "messages": [{"role": "user", "content": "x"}]});
        apply(&cfg(), &mut req2);
        assert_eq!(req2["max_tokens"], 16);
    }
}
