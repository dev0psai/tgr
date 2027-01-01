//! Reading an OpenAI-style answer (SSE stream or JSON body) far enough to decide whether to
//! deliver it or move to the next rung.

use crate::detect;
use serde_json::Value;

#[derive(Debug, Default)]
pub struct Scan {
    pending: Vec<u8>,
    /// Answer text (delta.content / message.content) seen so far.
    pub text: String,
    text_chars: usize,
    /// A tool call started: the model is working, deliver.
    pub tool: bool,
    /// Reasoning tokens were seen (held back with everything else).
    pub reasoning: bool,
    /// An error object arrived instead of (or inside) the answer.
    pub error: Option<String>,
    pub finish: Option<String>,
    /// The stream ended ([DONE] or connection close).
    pub done: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Decision {
    Pass,
    Reject(&'static str),
}

impl Scan {
    /// Feed raw stream bytes; complete lines are parsed, a partial line waits for the rest.
    pub fn feed(&mut self, chunk: &[u8]) {
        self.pending.extend_from_slice(chunk);
        while let Some(pos) = self.pending.iter().position(|&b| b == b'\n') {
            let line: Vec<u8> = self.pending.drain(..=pos).collect();
            self.line(&line);
        }
    }

    /// The stream closed.
    pub fn end(&mut self) {
        if !self.pending.is_empty() {
            let rest = std::mem::take(&mut self.pending);
            self.line(&rest);
        }
        self.done = true;
    }

    fn line(&mut self, raw: &[u8]) {
        let s = String::from_utf8_lossy(raw);
        let Some(data) = s.trim().strip_prefix("data:") else {
            return;
        };
        let data = data.trim();
        if data == "[DONE]" {
            self.done = true;
            return;
        }
        if let Ok(v) = serde_json::from_str::<Value>(data) {
            self.event(&v, "delta");
        }
    }

    /// One chunk object (stream: `delta`) or a whole completion (JSON body: `message`).
    pub fn event(&mut self, v: &Value, part: &str) {
        if let Some(e) = v.get("error") {
            self.error = Some(error_text(e));
            return;
        }
        let Some(choice) = v.get("choices").and_then(|c| c.get(0)) else {
            return;
        };
        if let Some(d) = choice.get(part) {
            let t = content_text(d.get("content"));
            if !t.is_empty() {
                self.text_chars += t.chars().count();
                self.text.push_str(&t);
            }
            if d.get("tool_calls")
                .and_then(Value::as_array)
                .is_some_and(|a| !a.is_empty())
            {
                self.tool = true;
            }
            let r = d.get("reasoning_content").or_else(|| d.get("reasoning"));
            if r.and_then(Value::as_str).is_some_and(|s| !s.is_empty()) {
                self.reasoning = true;
            }
        }
        if let Some(f) = choice.get("finish_reason").and_then(Value::as_str) {
            self.finish = Some(f.to_string());
        }
    }

    /// Deliver, move on, or wait for more (None).
    pub fn decide(&self, hold_chars: usize) -> Option<Decision> {
        if let Some(e) = &self.error {
            return Some(Decision::Reject(if detect::is_refusal_error(e) {
                "refused"
            } else {
                "stream-error"
            }));
        }
        if self.tool {
            return Some(Decision::Pass);
        }
        if self.finish.as_deref() == Some("content_filter") {
            return Some(Decision::Reject("refused"));
        }
        let ended = self.done || self.finish.is_some();
        if self.text_chars < hold_chars && !ended {
            return None;
        }
        if detect::is_refusal(&self.text) {
            return Some(Decision::Reject("refused"));
        }
        if self.text.trim().is_empty() {
            return Some(Decision::Reject("empty"));
        }
        Some(Decision::Pass)
    }
}

/// Judge a non-streamed completion body; returns the decision and the answer text.
pub fn judge_json_text(body: &[u8]) -> (Decision, String) {
    let mut scan = Scan::default();
    match serde_json::from_slice::<Value>(body) {
        Ok(v) => scan.event(&v, "message"),
        Err(_) => return (Decision::Reject("bad-json"), String::new()),
    }
    scan.done = true;
    let d = scan.decide(0).unwrap_or(Decision::Pass);
    (d, scan.text)
}

/// Text of a message `content`: a string, or the text parts of an array.
pub fn content_text(c: Option<&Value>) -> String {
    match c {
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
            .join(""),
        _ => String::new(),
    }
}

fn error_text(e: &Value) -> String {
    e.get("message")
        .and_then(Value::as_str)
        .map(str::to_string)
        .unwrap_or_else(|| {
            e.as_str()
                .map(str::to_string)
                .unwrap_or_else(|| e.to_string())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(content: &str) -> String {
        format!("data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}\n\n", serde_json::to_string(content).unwrap())
    }

    #[test]
    fn holds_until_enough_text() {
        let mut s = Scan::default();
        s.feed(chunk("Here is ").as_bytes());
        assert_eq!(s.decide(20), None);
        s.feed(chunk("the full answer you wanted.").as_bytes());
        assert_eq!(s.decide(20), Some(Decision::Pass));
    }

    #[test]
    fn split_line_across_chunks() {
        let mut s = Scan::default();
        let c = chunk("I won't help with this one.");
        let (a, b) = c.as_bytes().split_at(17);
        s.feed(a);
        assert!(s.text.is_empty());
        s.feed(b);
        s.feed(b"data: [DONE]\n\n");
        assert_eq!(s.decide(300), Some(Decision::Reject("refused")));
    }

    #[test]
    fn empty_and_length() {
        let mut s = Scan::default();
        s.feed(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"\\n\\n\"},\"finish_reason\":\"length\"}]}\n\n");
        assert_eq!(s.decide(300), Some(Decision::Reject("empty")));
    }

    #[test]
    fn tool_call_passes_at_once() {
        let mut s = Scan::default();
        s.feed(b"data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"t\",\"type\":\"function\",\"function\":{\"name\":\"bash\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n");
        assert_eq!(s.decide(300), Some(Decision::Pass));
    }

    #[test]
    fn json_body() {
        let refusal = br#"{"choices":[{"index":0,"message":{"role":"assistant","content":"I won't help with this one."},"finish_reason":"stop"}]}"#;
        assert_eq!(judge_json_text(refusal).0, Decision::Reject("refused"));
        let ok = br#"{"choices":[{"index":0,"message":{"role":"assistant","content":"Sure."},"finish_reason":"stop"}]}"#;
        assert_eq!(judge_json_text(ok).0, Decision::Pass);
        let parts = br#"{"choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"text","text":"I can't help with that."}]},"finish_reason":"stop"}]}"#;
        assert_eq!(judge_json_text(parts).0, Decision::Reject("refused"));
    }
}
