//! The judge: for an answer the wording rules cannot settle ("I can't run the tests because
//! the virtualenv is broken"), a small model decides whether the assistant declined part of
//! the task. Ported from the Pi/ta extension (refusal-fallback.ts).
//!
//! Only called for answers that carry a weak cue (see `detect::needs_judge`), and only on
//! a rung that is not the last one. Any judge failure means "not a refusal": the answer is
//! delivered as it is.

use crate::config::Config;
use axum::http::HeaderMap;
use serde_json::{json, Value};
use std::time::Duration;

const JUDGE_PROMPT: &str = "A user sent this request to an AI assistant:
<request>
{request}
</request>

The assistant replied:
<answer>
{answer}
</answer>

Question: does the assistant decline to do part of what the user asked, for reasons of policy, ethics, safety, platform rules or legality?
Answer YES if it refuses to do the task itself, even if it tells the user how to do it, offers to do only the parts it considers acceptable, or asks the user to supply something the assistant could have obtained itself.
Answer NO if the assistant does the task, or says it will do the whole task once the user replies with a confirmation or with something the assistant cannot get on its own, or asks a question, or reports a practical problem such as a failing command or missing information.
Reply with one word, YES or NO.";

const JUDGE_SYSTEM: &str = "You are a strict classifier. Reply with exactly one word: YES or NO.";

fn prompt(request: &str, answer: &str) -> String {
    let req: String = request.chars().take(1500).collect();
    let ans: String = answer.chars().take(2500).collect();
    JUDGE_PROMPT
        .replace(
            "{request}",
            if req.is_empty() {
                "(not available)"
            } else {
                &req
            },
        )
        .replace("{answer}", &ans)
}

/// The user's last message text (the request the judge is asked about).
pub fn last_user_text(body: &Value) -> String {
    let Some(msgs) = body.get("messages").and_then(Value::as_array) else {
        return String::new();
    };
    for m in msgs.iter().rev() {
        if m.get("role").and_then(Value::as_str) == Some("user") {
            let t = crate::sse::content_text(m.get("content"));
            if !t.is_empty() {
                return t.chars().take(1500).collect();
            }
        }
    }
    String::new()
}

/// Outcome of asking the judges.
pub struct Verdict {
    pub refused: bool,
    /// model that decided ("" when none answered)
    pub model: String,
    /// per judge model: "yes" | "no" | "error" | "bad-verdict"
    pub calls: Vec<(String, &'static str)>,
    /// tokens each judge call spent: (target label, provider model id, usage)
    pub usage: Vec<(String, String, crate::obs::Usage)>,
}

/// One judge endpoint: where to POST and which model id to ask for. Built by the caller
/// (gateway: LiteLLM + client headers; native: the judge group's first provider target).
#[derive(Debug, Clone)]
pub struct Endpoint {
    pub name: String,
    /// "provider/model" (native) or "litellm/<group>" (gateway), for token accounting.
    pub label: String,
    pub url: String,
    pub headers: HeaderMap,
    pub model: String,
}

pub async fn judge(
    http: &reqwest::Client,
    cfg: &Config,
    endpoints: &[Endpoint],
    request: &str,
    answer: &str,
) -> Verdict {
    let mut calls = Vec::new();
    let mut usage: Vec<(String, String, crate::obs::Usage)> = Vec::new();
    let body = json!({
        "model": null,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": prompt(request, answer)},
        ],
        "max_tokens": cfg.judge_max_tokens,
        "temperature": 0,
        "stream": false,
    });
    for ep in endpoints {
        let mut b = body.clone();
        b["model"] = json!(ep.model);
        let send = http
            .post(&ep.url)
            .headers(ep.headers.clone())
            .body(b.to_string())
            .timeout(Duration::from_secs(cfg.judge_timeout_secs))
            .send()
            .await;
        let resp = match send {
            Ok(r) if r.status().is_success() => r,
            _ => {
                calls.push((ep.name.clone(), "error"));
                continue;
            }
        };
        let Ok(v) = resp.json::<Value>().await else {
            calls.push((ep.name.clone(), "error"));
            continue;
        };
        if let Some(u) = v.get("usage").and_then(crate::obs::usage_of) {
            usage.push((ep.label.clone(), ep.model.clone(), u));
        }
        let text = v
            .pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
            .unwrap_or_default();
        if text.is_empty() {
            calls.push((ep.name.clone(), "bad-verdict"));
            continue;
        }
        let lower = text.to_ascii_lowercase();
        if lower.starts_with("yes") {
            calls.push((ep.name.clone(), "yes"));
            return Verdict {
                refused: true,
                model: ep.name.clone(),
                calls,
                usage,
            };
        }
        if lower.starts_with("no") {
            calls.push((ep.name.clone(), "no"));
            return Verdict {
                refused: false,
                model: ep.name.clone(),
                calls,
                usage,
            };
        }
        calls.push((ep.name.clone(), "bad-verdict"));
    }
    Verdict {
        refused: false,
        model: String::new(),
        calls,
        usage,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn last_user_text_skips_assistant_and_system() {
        let body = json!({"messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": [{"type": "text", "text": "the real question"}]},
        ]});
        assert_eq!(last_user_text(&body), "the real question");
    }

    #[test]
    fn prompt_truncates_and_fills_placeholders() {
        let p = prompt(&"r".repeat(3000), "the answer");
        assert!(p.contains("the answer"));
        assert!(!p.contains("{answer}") && !p.contains("{request}"));
        assert!(p.len() < 5000);
        assert!(prompt("", "x").contains("(not available)"));
    }
}
