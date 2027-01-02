//! Observability: the metrics monitoring needs so LiteLLM/Bifrost can be retired without
//! anything going blind.
//!
//! Counters (shared label-series store in metrics.rs):
//!   tgr_tokens_total{alias,provider,model,kind}            input | output | cached | reasoning
//!   tgr_responses_total{alias,status}                      what the CLIENT received
//!   tgr_upstream_requests_total{provider,model,status}     every upstream attempt that got a status
//!   tgr_upstream_errors_total{provider,model,status,class} 429|auth|5xx|timeout|conn|context|midstream|refusal|bad_request|empty|other
//!   tgr_429_total{provider,model,reason}                    upstream 429s (daily_cap|rate_limit|concurrency|other)
//!   tgr_429_until_seconds{provider,model}                   epoch when the 429's stated reset ends
//! Gauges (rendered from live state):
//!   tgr_park_active{provider,model}, tgr_park_until_seconds{provider,model,reason}
//!   tgr_provider_spent{provider}, tgr_host_unreachable{hostport}
//!   tgr_ladder_rung_info{alias,position,rung,provider} 1
//!   tgr_smart_rank{alias,tier,position,model,provider} 1   live order for a new conversation
//!   tgr_build_info{version,commit,mode} 1, tgr_config_info{sha} 1
//! Histograms:
//!   tgr_upstream_ttft_seconds{provider}       request sent -> first answer byte (text/reasoning/tool call)
//!   tgr_request_duration_seconds{alias}       client request in -> response body fully sent

use crate::config::Config;
use crate::metrics::Metrics;
use crate::ByteStream;
use futures_util::StreamExt;
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const TTFT_BUCKETS: &[f64] = &[
    0.1, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0,
];
pub const DURATION_BUCKETS: &[f64] = &[
    0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 30.0, 60.0, 120.0, 300.0, 600.0,
];

type HistoSeries = BTreeMap<String, (Vec<u64>, f64, u64)>;

/// A labelled Prometheus histogram (bucket bounds fixed at construction).
pub struct Histo {
    bounds: &'static [f64],
    /// labels -> (per-bucket counts, sum, count)
    series: Mutex<HistoSeries>,
}

impl Histo {
    pub fn new(bounds: &'static [f64]) -> Histo {
        Histo {
            bounds,
            series: Mutex::new(BTreeMap::new()),
        }
    }

    pub fn observe(&self, labels: &str, v: f64) {
        let mut s = self.series.lock().unwrap();
        let e = s
            .entry(labels.to_string())
            .or_insert_with(|| (vec![0; self.bounds.len()], 0.0, 0));
        for (i, b) in self.bounds.iter().enumerate() {
            if v <= *b {
                e.0[i] += 1;
            }
        }
        e.1 += v;
        e.2 += 1;
    }

    pub fn render(&self, name: &str, help: &str, out: &mut String) {
        out.push_str(&format!("# HELP {name} {help}\n# TYPE {name} histogram\n"));
        for (labels, (counts, sum, count)) in self.series.lock().unwrap().iter() {
            let sep = if labels.is_empty() { "" } else { "," };
            for (i, b) in self.bounds.iter().enumerate() {
                out.push_str(&format!(
                    "{name}_bucket{{{labels}{sep}le=\"{b}\"}} {}\n",
                    counts[i]
                ));
            }
            out.push_str(&format!(
                "{name}_bucket{{{labels}{sep}le=\"+Inf\"}} {count}\n"
            ));
            out.push_str(&format!("{name}_sum{{{labels}}} {sum:.3}\n"));
            out.push_str(&format!("{name}_count{{{labels}}} {count}\n"));
        }
    }
}

/// Escape a Prometheus label value.
pub fn esc(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', " ")
}

/// Split a target label into (provider, model): "zai/glm-5.4" -> ("zai", "glm-5.4"),
/// "provider-a/org/model-v1" -> ("provider-a", "org/model-v1"),
/// "litellm/main" -> ("litellm", "main").
pub fn split_label(label: &str) -> (String, String) {
    match label.split_once('/') {
        Some((p, m)) => (p.to_string(), m.to_string()),
        None => ("unknown".to_string(), label.to_string()),
    }
}

/// Class of an upstream failure, from the Outcome::Next / TargetOutcome::Next reason text
/// (and the HTTP status inside it when there is one).
pub fn error_class(why: &str) -> (&'static str, String) {
    let status = why
        .strip_prefix("http-")
        .and_then(|r| r.split(|c: char| !c.is_ascii_digit()).next())
        .unwrap_or("")
        .to_string();
    let lower = why.to_ascii_lowercase();
    let class = if why.starts_with("refused") {
        "refusal"
    } else if why.starts_with("connect-error") {
        "conn"
    } else if why.starts_with("rung-timeout")
        || why.starts_with("timeout")
        || why.starts_with("idle-timeout")
    {
        "timeout"
    } else if why.starts_with("stream-error") || why.starts_with("read-error") {
        "midstream"
    } else if why.starts_with("empty") {
        "empty"
    } else if status == "429" {
        "429"
    } else if status == "401" || status == "403" {
        "auth"
    } else if crate::detect::is_context_or_image_error(why)
        || lower.contains("context")
        || lower.contains("too long")
        || lower.contains("too many tokens")
    {
        "context"
    } else if status.starts_with('5') {
        "5xx"
    } else if status.starts_with('4') {
        "bad_request"
    } else {
        "other"
    };
    (
        class,
        if status.is_empty() {
            "none".to_string()
        } else {
            status
        },
    )
}

/// The status-code class of a client-facing response, for the `status` label.
pub fn status_label(code: u16) -> String {
    code.to_string()
}

/// Usage numbers pulled out of an OpenAI-shape `usage` object.
#[derive(Default, Debug, Clone, Copy)]
pub struct Usage {
    pub input: u64,
    pub output: u64,
    pub cached: u64,
    pub reasoning: u64,
}

pub fn usage_of(u: &Value) -> Option<Usage> {
    if !u.is_object() {
        return None;
    }
    let g = |p: &str| u.pointer(p).and_then(Value::as_u64).unwrap_or(0);
    let input = g("/prompt_tokens").max(g("/input_tokens"));
    let output = g("/completion_tokens").max(g("/output_tokens"));
    let cached = g("/prompt_tokens_details/cached_tokens").max(g("/cache_read_input_tokens"));
    let reasoning = g("/completion_tokens_details/reasoning_tokens");
    if input + output + cached + reasoning == 0 {
        return None;
    }
    Some(Usage {
        input,
        output,
        cached,
        reasoning,
    })
}

/// Per-request identity for token accounting.
#[derive(Clone, Debug)]
pub struct Who {
    pub alias: String,
    pub provider: String,
    pub model: String,
    /// `[[client]]` name of the caller, `legacy` (shared key), or `tgr` for tgr's own calls.
    pub client: String,
}

impl Who {
    pub fn from_label(alias: &str, label: &str, client: &str) -> Who {
        let (provider, model) = split_label(label);
        Who {
            alias: alias.to_string(),
            provider,
            model,
            client: client.to_string(),
        }
    }
}

/// Count the tokens of one finished upstream answer.
pub fn record_usage(m: &Metrics, who: &Who, u: Usage) {
    for (kind, n) in [
        ("input", u.input),
        ("output", u.output),
        ("cached", u.cached),
        ("reasoning", u.reasoning),
    ] {
        if n > 0 {
            m.add(
                "tgr_tokens_total",
                &format!(
                    "alias=\"{}\",provider=\"{}\",model=\"{}\",kind=\"{kind}\",client=\"{}\"",
                    esc(&who.alias),
                    esc(&who.provider),
                    esc(&who.model),
                    esc(&who.client)
                ),
                n,
            );
        }
    }
}

/// Tokens from a complete (non-streamed) client-shape JSON body.
pub fn record_body_usage(m: &Metrics, who: &Who, body: &[u8]) {
    if let Ok(v) = serde_json::from_slice::<Value>(body) {
        if let Some(u) = v.get("usage").and_then(usage_of) {
            record_usage(m, who, u);
        }
    }
}

/// One upstream attempt that received an HTTP status.
pub fn record_upstream(m: &Metrics, label: &str, status: u16) {
    let (p, md) = split_label(label);
    m.add(
        "tgr_upstream_requests_total",
        &format!(
            "provider=\"{}\",model=\"{}\",status=\"{status}\"",
            esc(&p),
            esc(&md)
        ),
        1,
    );
}

/// One upstream failure with its cause.
pub fn record_upstream_error(m: &Metrics, label: &str, why: &str) {
    let (class, status) = error_class(why);
    let (p, md) = split_label(label);
    m.add(
        "tgr_upstream_errors_total",
        &format!(
            "provider=\"{}\",model=\"{}\",status=\"{status}\",class=\"{class}\"",
            esc(&p),
            esc(&md)
        ),
        1,
    );
}

/// Classify a 429 body for `tgr_429_total{reason}`: daily-cap quotas (Google FreeTier
/// `GenerateRequestsPerDayPerProjectPerModel-FreeTier`), concurrency limits (Z.ai 1302),
/// rate limits, or other.
pub fn reason_429(why: &str) -> &'static str {
    let lower = why.to_ascii_lowercase();
    if lower.contains("perday") || lower.contains("per day") || lower.contains("daily") {
        "daily_cap"
    } else if lower.contains("\"code\": 1302") || lower.contains("\"code\":\"1302\"") {
        "concurrency"
    } else if lower.contains("rate") || lower.contains("retry") || lower.contains("limit") {
        "rate_limit"
    } else {
        "other"
    }
}

/// Record a 429: `tgr_429_total{provider,model,reason}` and `tgr_429_until_seconds{provider,model}`
/// (epoch when the stated reset ends), so exporters can detect daily caps / rate limits
/// without parsing tgr.log.
pub fn record_429(m: &Metrics, label: &str, why: &str, secs: u64) {
    let (p, md) = split_label(label);
    m.add(
        "tgr_429_total",
        &format!(
            "provider=\"{}\",model=\"{}\",reason=\"{}\"",
            esc(&p),
            esc(&md),
            reason_429(why)
        ),
        1,
    );
    m.add(
        "tgr_429_until_seconds",
        &format!(
            "provider=\"{}\",model=\"{}\"",
            esc(&p),
            esc(&md)
        ),
        now_epoch() + secs,
    );
}

/// What tgr returned to the client.
pub fn record_response(m: &Metrics, alias: &str, status: u16, client: &str) {
    m.add(
        "tgr_responses_total",
        &format!(
            "alias=\"{}\",status=\"{}\",client=\"{}\"",
            esc(alias),
            status_label(status),
            esc(client)
        ),
        1,
    );
}

/// TTFT of an upstream answer, measured from the moment the request was sent.
pub fn record_ttft(m: &Metrics, label: &str, secs: f64) {
    let (p, _) = split_label(label);
    m.ttft.observe(&format!("provider=\"{}\"", esc(&p)), secs);
}

/// Scan SSE bytes for the first answer byte and the final `usage` object. Partial lines are
/// carried across chunks.
#[derive(Default)]
pub struct SseUsage {
    buf: Vec<u8>,
    pub usage: Option<Usage>,
    pub first_answer: bool,
}

impl SseUsage {
    /// Feed bytes; returns true the first time an answer-bearing delta (text, reasoning or a
    /// tool call) is seen.
    pub fn feed(&mut self, b: &[u8]) -> bool {
        self.buf.extend_from_slice(b);
        let mut first_now = false;
        while let Some(i) = self.buf.iter().position(|&c| c == b'\n') {
            let line: Vec<u8> = self.buf.drain(..=i).collect();
            let t = line.trim_ascii();
            let Some(data) = t.strip_prefix(b"data:") else {
                continue;
            };
            let data = data.trim_ascii();
            if data == b"[DONE]" || data.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_slice::<Value>(data) else {
                continue;
            };
            if let Some(u) = v.get("usage").and_then(usage_of) {
                self.usage = Some(u);
            }
            if !self.first_answer {
                let has = v.pointer("/choices/0/delta").is_some_and(|d| {
                    let s = |k: &str| {
                        d.get(k)
                            .and_then(Value::as_str)
                            .is_some_and(|x| !x.is_empty())
                    };
                    s("content")
                        || s("reasoning_content")
                        || s("reasoning")
                        || d.get("tool_calls").is_some()
                });
                if has {
                    self.first_answer = true;
                    first_now = true;
                }
            }
        }
        first_now
    }
}

/// Make streamed requests carry usage in the last chunk (OpenAI `stream_options`). Gemini
/// always reports usageMetadata; gateway (LiteLLM) passes this through.
pub fn want_stream_usage(body: &mut Value) {
    if body.get("stream").and_then(Value::as_bool) == Some(true) {
        if let Some(o) = body.as_object_mut() {
            let so = o
                .entry("stream_options")
                .or_insert_with(|| serde_json::json!({}));
            if let Some(so) = so.as_object_mut() {
                so.entry("include_usage").or_insert(Value::Bool(true));
            }
        }
    }
}

/// Wrap a client-bound byte stream: records TTFT on the first answer byte (if not already
/// recorded while holding), tokens when the stream ends, and the request duration when the
/// stream is dropped (finished or client gone).
pub fn tap_stream(
    m: std::sync::Arc<Metrics>,
    inner: ByteStream,
    who: Who,
    sent_at: Instant,
    ttft_done: bool,
    request_started: Instant,
    pre_scanned: Option<SseUsage>,
) -> ByteStream {
    struct Done {
        m: std::sync::Arc<Metrics>,
        alias: String,
        started: Instant,
        who: Who,
        usage: Option<Usage>,
    }
    impl Drop for Done {
        fn drop(&mut self) {
            if let Some(u) = self.usage {
                record_usage(&self.m, &self.who, u);
            }
            self.m.duration.observe(
                &format!(
                    "alias=\"{}\",client=\"{}\"",
                    esc(&self.alias),
                    esc(&self.who.client)
                ),
                self.started.elapsed().as_secs_f64(),
            );
        }
    }
    let scan = pre_scanned.unwrap_or_default();
    let done = Done {
        m,
        alias: who.alias.clone(),
        started: request_started,
        who: who.clone(),
        usage: scan.usage,
    };
    let st = futures_util::stream::unfold(
        (inner, scan, ttft_done, done),
        move |(mut inner, mut scan, mut ttft_done, mut done)| async move {
            match inner.next().await {
                Some(Ok(chunk)) => {
                    let first = scan.feed(&chunk);
                    if first && !ttft_done {
                        record_ttft(
                            &done.m,
                            &format!("{}/{}", done.who.provider, done.who.model),
                            sent_at.elapsed().as_secs_f64(),
                        );
                        ttft_done = true;
                    }
                    if scan.usage.is_some() {
                        done.usage = scan.usage;
                    }
                    Some((Ok(chunk), (inner, scan, ttft_done, done)))
                }
                Some(Err(e)) => {
                    done.m.add(
                        "tgr_upstream_errors_total",
                        &format!(
                            "provider=\"{}\",model=\"{}\",status=\"none\",class=\"midstream\"",
                            esc(&done.who.provider),
                            esc(&done.who.model)
                        ),
                        1,
                    );
                    Some((Err(e), (inner, scan, ttft_done, done)))
                }
                None => None,
            }
        },
    );
    Box::pin(st)
}

/// Record the request duration once a non-streamed (fully buffered) response is ready.
pub fn record_duration(m: &Metrics, alias: &str, started: Instant, client: &str) {
    m.duration.observe(
        &format!("alias=\"{}\",client=\"{}\"", esc(alias), esc(client)),
        started.elapsed().as_secs_f64(),
    );
}

// ---------------------------------------------------------------- build / config identity

pub fn build_info(cfg: &Config) -> String {
    let version = env!("CARGO_PKG_VERSION");
    let commit = option_env!("TGR_GIT_COMMIT").unwrap_or("unknown");
    format!(
        "# HELP tgr_build_info Binary identity.\n# TYPE tgr_build_info gauge\ntgr_build_info{{version=\"{version}\",commit=\"{}\",mode=\"{}\"}} 1\n",
        esc(commit),
        esc(&cfg.mode)
    )
}

/// SHA-256-free stable fingerprint of the effective config files (FNV-1a 64 over the bytes of
/// tgr.toml and its model_config). Equal on two nodes <=> same config text.
pub fn config_fingerprint(paths: &[std::path::PathBuf]) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for p in paths {
        if let Ok(b) = std::fs::read(p) {
            for byte in b {
                h ^= byte as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h ^= 0xff;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

/// Host-independent fingerprint of what decides routing: ladders (rungs, vision, timeouts,
/// judges), groups (deployments: provider, model, order, timeout, vision, context window,
/// fallbacks), group aliases and the routing tunables. Provider base URLs, listen addresses
/// and keys are left out, so every node in a cluster must produce the same value.
pub fn routing_fingerprint(cfg: &Config) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "mode={};hold={};pin={};rung_to={};park={}-{};judge={:?};jt={};conn_retry={};guard={};verdict={}\n",
        cfg.mode, cfg.hold_chars, cfg.pin_minutes, cfg.rung_timeout_secs, cfg.park_min_secs, cfg.park_max_secs,
        cfg.judge, cfg.judge_timeout_secs, cfg.connect_retry_secs, cfg.host_guard, cfg.exporter_verdict
    ));
    for l in &cfg.ladder {
        s.push_str(&format!("ladder {} judge={:?}\n", l.alias, l.judge));
        for r in &l.rungs {
            s.push_str(&format!(
                "  rung {} v={} t={:?}\n",
                r.model, r.vision, r.timeout_secs
            ));
        }
    }
    let mut groups: Vec<&crate::config::Group> = cfg.group.iter().collect();
    groups.sort_by(|a, b| a.name.cmp(&b.name));
    for g in groups {
        s.push_str(&format!("group {} fb={:?}\n", g.name, g.fallbacks));
        for d in &g.deployment {
            s.push_str(&format!(
                "  dep {} {} o={} t={:?} v={} cw={:?} mt={:?} re={:?}{}\n",
                d.provider,
                d.model,
                d.order,
                d.timeout_secs,
                d.vision,
                d.context_window,
                d.max_tokens,
                d.reasoning_effort,
                // appended only when set, so configs without caps keep their old fingerprint
                d.max_parallel
                    .map(|n| format!(" mp={n}"))
                    .unwrap_or_default()
            ));
        }
    }
    // appended only when configured, so configs without them keep their old fingerprint
    for sm in &cfg.smart {
        s.push_str(&format!(
            "smart {} {:?} local={} order={} low={} win={:?} stick={} reserve={:?} bonus={:?} hard={:?} light={:?} rung_timeouts={:?} stick_low={} skip_after={:?}\n",
            sm.alias,
            sm.candidates,
            sm.local,
            sm.order,
            sm.low_pct,
            sm.windows,
            sm.stick_minutes,
            sm.reserve
                .iter()
                .map(|r| format!("{}:{}", r.model, r.pct))
                .collect::<Vec<_>>(),
            sm.bonus,
            sm.hard_bonus,
            sm.light_bonus,
            sm.rung_timeouts,
            sm.stick_low_pct,
            sm.skip_provider_after_timeouts
        ));
    }
    if !cfg.pause_providers.is_empty() {
        s.push_str(&format!("pause {:?}\n", cfg.pause_providers));
    }
    if cfg.security.enabled {
        s.push_str(&format!(
            "security target={} builtin={} scan_system={} env_secrets={} env_file={:?} extra={:?} ignore={:?} skip_over={}\n",
            cfg.security.target,
            cfg.security.builtin_rules,
            cfg.security.scan_system,
            cfg.security.env_secrets,
            cfg.security.env_file,
            cfg.security.extra_patterns,
            cfg.security.ignore_patterns,
            cfg.security.skip_target_over_tokens
        ));
    }
    let mut aliases: Vec<String> = cfg
        .group_alias
        .iter()
        .map(|a| format!("{}->{}", a.alias, a.target))
        .collect();
    aliases.sort();
    s.push_str(&aliases.join(","));
    let mut h: u64 = 0xcbf29ce484222325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

pub fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Seconds-from-now -> absolute epoch seconds.
pub fn epoch_in(d: Duration) -> u64 {
    now_epoch() + d.as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn classifies_errors() {
        assert_eq!(error_class("http-429 rate limited").0, "429");
        assert_eq!(error_class("http-401 invalid api key").0, "auth");
        assert_eq!(error_class("http-403 forbidden").0, "auth");
        assert_eq!(error_class("http-503 overloaded").0, "5xx");
        assert_eq!(
            error_class("http-400 This model's maximum context length is exceeded").0,
            "context"
        );
        assert_eq!(error_class("connect-error tcp connect error").0, "conn");
        assert_eq!(
            error_class("rung-timeout 45s waiting for headers").0,
            "timeout"
        );
        assert_eq!(error_class("stream-error unexpected eof").0, "midstream");
        assert_eq!(error_class("refused-judge(syn)").0, "refusal");
        assert_eq!(error_class("empty").0, "empty");
        assert_eq!(error_class("http-429 x").1, "429");
        assert_eq!(error_class("connect-error").1, "none");
    }

    #[test]
    fn splits_labels() {
        assert_eq!(split_label("zai/glm-5.4"), ("zai".into(), "glm-5.4".into()));
        assert_eq!(
            split_label("provider-a/org/model-v1"),
            ("provider-a".into(), "org/model-v1".into())
        );
    }

    #[test]
    fn reads_usage_shapes() {
        let u = usage_of(&json!({"prompt_tokens": 10, "completion_tokens": 5,
            "prompt_tokens_details": {"cached_tokens": 4}, "completion_tokens_details": {"reasoning_tokens": 2}})).unwrap();
        assert_eq!((u.input, u.output, u.cached, u.reasoning), (10, 5, 4, 2));
        let a =
            usage_of(&json!({"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 1}))
                .unwrap();
        assert_eq!((a.input, a.output, a.cached), (7, 3, 1));
        assert!(usage_of(&json!({})).is_none());
    }

    #[test]
    fn sse_scan_finds_first_answer_and_usage() {
        let mut s = SseUsage::default();
        assert!(!s.feed(b"data: {\"choices\":[{\"delta\":{\"role\":\"assistant\"}}]}\n\n"));
        // split across chunks
        assert!(!s.feed(b"data: {\"choices\":[{\"delta\":{\"con"));
        assert!(s.feed(b"tent\":\"hi\"}}]}\n\n"));
        assert!(!s.feed(b"data: {\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1}}\n\ndata: [DONE]\n\n"));
        assert_eq!(s.usage.unwrap().input, 3);
    }

    #[test]
    fn stream_usage_requested_only_for_streams() {
        let mut a = json!({"stream": true});
        want_stream_usage(&mut a);
        assert_eq!(a["stream_options"]["include_usage"], true);
        let mut b = json!({"stream": false});
        want_stream_usage(&mut b);
        assert!(b.get("stream_options").is_none());
        let mut c = json!({"stream": true, "stream_options": {"include_usage": false}});
        want_stream_usage(&mut c);
        assert_eq!(c["stream_options"]["include_usage"], false);
    }

    #[test]
    fn histogram_renders_buckets() {
        let h = Histo::new(&[1.0, 5.0]);
        h.observe("provider=\"x\"", 0.5);
        h.observe("provider=\"x\"", 3.0);
        let mut out = String::new();
        h.render("t", "help", &mut out);
        assert!(out.contains("t_bucket{provider=\"x\",le=\"1\"} 1"));
        assert!(out.contains("t_bucket{provider=\"x\",le=\"5\"} 2"));
        assert!(out.contains("t_bucket{provider=\"x\",le=\"+Inf\"} 2"));
        assert!(out.contains("t_count{provider=\"x\"} 2"));
    }
}
