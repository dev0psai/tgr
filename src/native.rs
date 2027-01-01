//! Provider-native request targets: a model group expands to its deployments (in LiteLLM
//! order), each deployment to a concrete HTTP target (provider URL + key, or the upstream
//! gateway for `via = "litellm"`).

use crate::config::{Config, Deployment, Group};
use crate::metrics;
use crate::{err_response, forward_headers, log, parked, response_from, App, Outcome};
use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use axum::response::Response;
use futures_util::StreamExt;
use serde_json::Value;
use std::collections::{HashSet, VecDeque};
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct Target {
    /// "openai" | "gemini" (native provider APIs) | "gateway" (via LiteLLM)
    pub api: String,
    /// Full URL to POST the chat request to.
    pub url: String,
    pub headers: HeaderMap,
    /// Request body with the provider model id and deployment parameters applied.
    pub body: Value,
    /// "provider/model" for a native target, "litellm/<group>" for a gateway one.
    pub label: String,
    /// Key for the 429 park table.
    pub park_key: String,
    /// false = text-only deployment (skip when the request carries images).
    pub vision: bool,
    /// Context window in tokens; prompts estimated above it are skipped.
    pub context_window: Option<u64>,
    /// Per-deployment timeout in seconds (0 = none / gateway default).
    pub timeout_secs: u64,
    /// Max requests in flight to this target from this process (None = unlimited).
    pub max_parallel: Option<u32>,
}

pub fn provider_key(p: &crate::config::Provider) -> Option<String> {
    if !p.api_key.is_empty() {
        return Some(p.api_key.clone());
    }
    if !p.api_key_env.is_empty() {
        return std::env::var(&p.api_key_env).ok().filter(|v| !v.is_empty());
    }
    None
}

/// Headers for a request to the upstream gateway: forwarded client headers, with the
/// gateway key from the environment filled in when the client did not send one.
pub fn gateway_headers(app: &App, incoming: &HeaderMap) -> HeaderMap {
    let mut h = forward_headers(incoming);
    h.remove("content-type");
    let has_auth = h.contains_key("authorization");
    if !has_auth && !app.cfg.upstream_api_key_env.is_empty() {
        if let Ok(k) = std::env::var(&app.cfg.upstream_api_key_env) {
            if !k.is_empty() {
                if let Ok(v) = HeaderValue::from_str(&format!("Bearer {k}")) {
                    h.insert("authorization", v);
                }
            }
        }
    }
    h.insert("content-type", HeaderValue::from_static("application/json"));
    h
}

fn toml_to_json(v: &toml::Value) -> Value {
    serde_json::to_value(v).unwrap_or(Value::Null)
}

/// Apply a deployment's parameters to a copy of the client request.
pub fn apply_deployment(req: &Value, d: &Deployment) -> Value {
    let mut b = req.clone();
    b["model"] = Value::String(d.model.clone());
    if let Some(obj) = b.as_object_mut() {
        if let Some(mt) = d.max_tokens {
            if obj.get("max_tokens").is_none_or(Value::is_null) {
                obj.insert("max_tokens".into(), Value::from(mt));
            }
        }
        if let Some(re) = &d.reasoning_effort {
            if obj.get("reasoning_effort").is_none_or(Value::is_null) {
                obj.insert("reasoning_effort".into(), Value::String(re.clone()));
            }
        }
        if let Some(eb) = &d.extra_body {
            if let Some(eo) = toml_to_json(eb).as_object().cloned() {
                for (k, v) in eo {
                    obj.entry(k).or_insert(v);
                }
            }
        }
        if let Some(ctk) = &d.chat_template_kwargs {
            let v = toml_to_json(ctk);
            match obj.get_mut("chat_template_kwargs") {
                Some(Value::Object(existing)) => {
                    if let Some(add) = v.as_object() {
                        for (k, val) in add {
                            existing.entry(k.clone()).or_insert(val.clone());
                        }
                    }
                }
                _ => {
                    obj.insert("chat_template_kwargs".into(), v);
                }
            }
        }
    }
    // Leading whitespace in messages etc. is client business; nothing else to translate
    // for OpenAI-compatible providers.
    b
}

/// A target for one deployment, or None when it cannot be built (unknown provider, missing key).
pub fn target_for(
    app: &App,
    d: &Deployment,
    incoming: &HeaderMap,
    path_q: &str,
    req: &Value,
) -> Option<Target> {
    if d.provider.is_empty() {
        // Gateway deployment (e.g. gemini native still on LiteLLM).
        let url = format!("{}{}", app.cfg.upstream.trim_end_matches('/'), path_q);
        let mut body = req.clone();
        body["model"] = Value::String(d.model.clone());
        return Some(Target {
            api: "gateway".into(),
            url,
            headers: gateway_headers(app, incoming),
            body,
            label: format!("litellm/{}", d.model),
            park_key: format!("litellm/{}", d.model),
            timeout_secs: d.timeout_secs.unwrap_or(0),
            vision: true,
            context_window: None,
            max_parallel: d.max_parallel,
        });
    }
    let Some(p) = app.cfg.provider(&d.provider) else {
        log(&format!(
            "target: group {} names unknown provider {}",
            d.model, d.provider
        ));
        return None;
    };
    if p.api != "openai" && p.api != "gemini" {
        log(&format!(
            "target: provider {} api={} is not supported (deployment {})",
            p.name, p.api, d.model
        ));
        return None;
    }
    let Some(key) = provider_key(p) else {
        log(&format!(
            "target: provider {} has no key (env {} empty) - deployment {} skipped",
            p.name, p.api_key_env, d.model
        ));
        return None;
    };
    let mut headers = HeaderMap::new();
    let deployed = apply_deployment(req, d);
    let (api, url, body) = if p.api == "gemini" {
        let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
        let url = format!(
            "{}/models/{}:{}",
            p.base_url.trim_end_matches('/'),
            d.model,
            if stream {
                "streamGenerateContent?alt=sse"
            } else {
                "generateContent"
            }
        );
        if let Ok(v) = HeaderValue::from_str(&key) {
            headers.insert("x-goog-api-key", v);
        }
        let body = match crate::gemini::translate_request(&deployed) {
            Ok(b) => b,
            Err(e) => {
                log(&format!("target: gemini request for {}: {e}", d.model));
                return None;
            }
        };
        ("gemini".to_string(), url, body)
    } else {
        let url = format!("{}/chat/completions", p.base_url.trim_end_matches('/'));
        if let Ok(v) = HeaderValue::from_str(&format!("Bearer {key}")) {
            headers.insert("authorization", v);
        }
        ("openai".to_string(), url, deployed)
    };
    headers.insert("content-type", HeaderValue::from_static("application/json"));
    headers.insert(
        "accept",
        HeaderValue::from_static("text/event-stream, application/json"),
    );
    Some(Target {
        api,
        url,
        headers,
        body,
        label: format!("{}/{}", p.name, d.model),
        park_key: format!("{}/{}", p.name, d.model),
        timeout_secs: d.timeout_secs.unwrap_or(0),
        vision: d.vision,
        context_window: d.context_window,
        max_parallel: d.max_parallel,
    })
}

/// Convert a fully read body (non-streaming or a held stream chunk) to the client shape.
pub fn convert_body(api: &str, bytes: bytes::Bytes, group: &str) -> bytes::Bytes {
    match api {
        "gemini" => match serde_json::from_slice::<Value>(&bytes) {
            Ok(v) => bytes::Bytes::from(crate::gemini::translate_response(&v, group).to_string()),
            Err(_) => bytes,
        },
        "openai" => normalize_body(&bytes, group),
        _ => bytes,
    }
}

/// Every target of a group in try order: its deployments, then its fallback groups' (breadth
/// first, each group once).
pub fn targets_for_group(
    app: &App,
    start: &str,
    incoming: &HeaderMap,
    path_q: &str,
    req: &Value,
) -> Vec<Target> {
    let images = crate::has_images(req);
    let prompt_chars = prompt_chars(req);
    let out = targets_for_group_limited(
        app,
        start,
        incoming,
        path_q,
        req,
        images,
        prompt_chars,
        true,
        true,
    );
    if !out.is_empty() {
        return out;
    }
    // Everything was dropped by the exporter verdict or the host guard: fail open rather
    // than return an empty target list.
    targets_for_group_limited(
        app,
        start,
        incoming,
        path_q,
        req,
        images,
        prompt_chars,
        false,
        true,
    )
}

/// Direct deployments of `start` ONLY — never follows `fallbacks`, never fails open on a
/// paused or unreachable host. Used by `[security]` so sensitive requests can never leak to
/// a cloud fallback.
pub fn targets_for_group_direct(
    app: &App,
    start: &str,
    incoming: &HeaderMap,
    path_q: &str,
    req: &Value,
) -> Vec<Target> {
    let images = crate::has_images(req);
    let prompt_chars = prompt_chars(req);
    targets_for_group_limited(
        app,
        start,
        incoming,
        path_q,
        req,
        images,
        prompt_chars,
        true,
        false,
    )
}

/// Size of the prompt as the provider renders it: message text (plain strings, text
/// parts, tool-call arguments, tool results) plus the tool schemas. This used to count the
/// serialized JSON of `messages`, which inflated the token estimate by ~15-20% (keys,
/// quotes, escapes) and made 500k-token sessions look over a 512k window.
pub fn prompt_chars(req: &Value) -> usize {
    fn add_content(c: &Value, n: &mut usize) {
        match c {
            Value::String(s) => *n += s.chars().count(),
            Value::Array(parts) => {
                for p in parts {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        *n += t.chars().count();
                    }
                    if let Some(t) = p.get("content").and_then(Value::as_str) {
                        *n += t.chars().count();
                    }
                }
            }
            Value::Object(o) => {
                if let Some(t) = o.get("text").and_then(Value::as_str) {
                    *n += t.chars().count();
                }
            }
            _ => {}
        }
    }
    let mut n = 0usize;
    if let Some(msgs) = req.get("messages").and_then(Value::as_array) {
        for m in msgs {
            if let Some(c) = m.get("content") {
                add_content(c, &mut n);
            }
            if let Some(tc) = m.get("tool_calls").and_then(Value::as_array) {
                for c in tc {
                    if let Some(a) = c.pointer("/function/arguments").and_then(Value::as_str) {
                        n += a.chars().count();
                    }
                }
            }
        }
    }
    if let Some(t) = req.get("tools") {
        n += serde_json::to_string(t).map(|s| s.len()).unwrap_or(0);
    }
    n
}

/// host:port to guard for this base_url when it is a loopback / tailnet / private host
/// (node-local services). Cloud providers (public hostnames) are never guarded.
pub fn guard_host(base_url: &str) -> Option<String> {
    let rest = base_url
        .split_once("://")
        .map(|(_, r)| r)
        .unwrap_or(base_url);
    let hostport = rest.split('/').next().unwrap_or("");
    if hostport.is_empty() {
        return None;
    }
    let (host, port) = match hostport.rsplit_once(':') {
        Some((h, p)) => (h, p.to_string()),
        None => (hostport, "80".to_string()),
    };
    let octets: Vec<u8> = host
        .split('.')
        .filter_map(|o| o.parse::<u8>().ok())
        .collect();
    let local = host == "localhost"
        || (octets.len() == 4
            && (octets[0] == 127
                || octets[0] == 10
                || (octets[0] == 192 && octets[1] == 168)
                || (octets[0] == 172 && (16..=31).contains(&octets[1]))
                || (octets[0] == 100 && (64..=127).contains(&octets[1]))));
    if local {
        Some(format!("{host}:{port}"))
    } else {
        None
    }
}

/// Map a tgr provider name to its Prometheus `ai_quota_*` `provider` label via the explicit
/// `quota_provider` field on `[[provider]]`. None = no quota tracking for this provider.
pub fn exporter_provider_for(cfg: &Config, provider: &str) -> Option<String> {
    cfg.provider(provider)
        .filter(|p| !p.quota_provider.is_empty())
        .map(|p| p.quota_provider.clone())
}

#[allow(clippy::too_many_arguments)]
pub fn targets_for_group_limited(
    app: &App,
    start: &str,
    incoming: &HeaderMap,
    path_q: &str,
    req: &Value,
    images: bool,
    prompt_chars: usize,
    skip_spent: bool,
    allow_fallbacks: bool,
) -> Vec<Target> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    queue.push_back(start.to_string());
    while let Some(name) = queue.pop_front() {
        let key = app
            .cfg
            .resolve_group(&name)
            .map(|g| g.name.clone())
            .unwrap_or(name.clone());
        if !seen.insert(key) {
            continue;
        }
        let Some(g) = app.cfg.resolve_group(&name) else {
            continue;
        };
        for d in &g.deployment {
            // A deployment that cannot take this request is skipped, not fatal: the ladder
            // continues (this is what sent a 223k-char prompt to a 40k-token shim and a
            // screenshot request to a text-only deployment).
            if images && !d.vision {
                log(&format!(
                    "target: skip {} ({}) - text-only deployment, request has images",
                    g.name, d.model
                ));
                continue;
            }
            if images
                && app
                    .text_only
                    .lock()
                    .unwrap()
                    .contains(&format!("{}/{}", d.provider, d.model))
            {
                log(&format!(
                    "target: skip {} ({}) - answered 'images not supported' before",
                    g.name, d.model
                ));
                continue;
            }
            if let Some(cw) = d.context_window {
                // chars/4 undercounted real traffic by about half (measured 2026-12-31)
                let est_tokens = (prompt_chars as f64 / crate::smart::CHARS_PER_TOKEN) as usize;
                if est_tokens as u64 > cw {
                    log(&format!(
                        "target: skip {} ({}) - prompt ~{} tok > context {} tok",
                        g.name, d.model, est_tokens, cw
                    ));
                    continue;
                }
            }
            if skip_spent && app.cfg.host_guard {
                if let Some(p) = app.cfg.provider(&d.provider) {
                    if let Some(h) = guard_host(&p.base_url) {
                        if app.hosts_down.lock().unwrap().contains(&h) {
                            log(&format!(
                                "target: skip {} ({}) - host {} unreachable",
                                g.name, d.model, h
                            ));
                            continue;
                        }
                    }
                }
            }
            // Deliberate local-model pause (`pause_metric = 1`): skip at once instead of
            // waiting for timeouts. Not part of the fail-open retry.
            if app.paused_providers.lock().unwrap().contains(&d.provider) {
                log(&format!(
                    "target: skip {} ({}) - provider {} paused ({})",
                    g.name, d.model, d.provider, app.cfg.pause_metric
                ));
                continue;
            }
            if skip_spent && app.cfg.exporter_verdict {
                if let Some(ep) = exporter_provider_for(&app.cfg, &d.provider) {
                    if app.spent.lock().unwrap().contains(&ep) {
                        log(&format!(
                            "target: skip {} ({}) - exporter reports provider {} spent",
                            g.name, d.model, ep
                        ));
                        continue;
                    }
                }
            }
            if let Some(t) = target_for(app, d, incoming, path_q, req) {
                // never list the same provider+model twice (groups with duplicated entries)
                if !out.iter().any(|x: &Target| x.label == t.label) {
                    out.push(t);
                }
            }
        }
        if allow_fallbacks {
            for fb in &g.fallbacks {
                queue.push_back(fb.clone());
            }
        }
    }
    out
}

/// Send one non-refusal request to a target and return the client-ready response, or why it
/// failed. `Ok` covers any HTTP status we hand back; `Err` means "try the next target" (429,
/// 5xx, connect error, timeout) or `Err(Fatal)` for auth/bad-request errors.
pub enum TargetOutcome {
    Resp(Response),
    Next(String),
    Fatal(Response),
}

pub async fn send_target(
    app: &App,
    t: &Target,
    stream: bool,
    group: &str,
    started: std::time::Instant,
    slot: Option<crate::Slot>,
    client: &str,
) -> TargetOutcome {
    let header_wait = if t.timeout_secs > 0 {
        Duration::from_secs(t.timeout_secs)
    } else {
        Duration::from_secs(app.cfg.first_byte_timeout_secs)
    };
    let deadline = tokio::time::Instant::now() + header_wait;
    let mut body = t.body.clone();
    if t.api != "gemini" {
        crate::obs::want_stream_usage(&mut body);
    }
    let who = crate::obs::Who::from_label(group, &t.label, client);
    let sent_at = std::time::Instant::now();
    let send = app
        .http
        .post(&t.url)
        .headers(t.headers.clone())
        .body(body.to_string())
        .send();
    let resp = match tokio::time::timeout(header_wait, send).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return TargetOutcome::Next(format!("connect-error {e}")),
        Err(_) => {
            return TargetOutcome::Next(format!(
                "timeout {}s waiting for headers",
                header_wait.as_secs()
            ))
        }
    };
    let status = resp.status();
    let rh = resp.headers().clone();
    crate::obs::record_upstream(&app.metrics, &t.label, status.as_u16());
    if !status.is_success() {
        let bytes = match tokio::time::timeout_at(deadline, resp.bytes()).await {
            Ok(Ok(b)) => b,
            _ => return TargetOutcome::Next(format!("http-{} (body unreadable)", status.as_u16())),
        };
        let text = String::from_utf8_lossy(&bytes);
        if crate::detect::is_text_only_refusal(&text) {
            app.text_only.lock().unwrap().insert(t.label.clone());
            log(&format!(
                "target: {} marked text-only (answered: {})",
                t.label,
                text.chars().take(60).collect::<String>()
            ));
        }
        if crate::detect::is_rung_error(&text)
            || crate::detect::is_context_or_image_error(&text)
            || status.as_u16() == 429
            || status.is_server_error()
        {
            return TargetOutcome::Next(format!(
                "http-{} {}",
                status.as_u16(),
                text.chars().take(120).collect::<String>()
            ));
        }
        // 400 / 401 / 404 / 422: the request itself or our credentials - another target
        // would fail the same way.
        crate::obs::record_upstream_error(
            &app.metrics,
            &t.label,
            &format!(
                "http-{} {}",
                status.as_u16(),
                text.chars().take(200).collect::<String>()
            ),
        );
        return TargetOutcome::Fatal(response_from(status, &rh, Body::from(bytes)));
    }
    if stream {
        let mut s: crate::ByteStream = match t.api.as_str() {
            "gemini" => {
                crate::gemini::translate_stream(Box::pin(resp.bytes_stream()), group.to_string())
            }
            "openai" => normalize_stream(Box::pin(resp.bytes_stream()), group.to_string()),
            _ => Box::pin(resp.bytes_stream()),
        };
        // No "200" goes to the client before the upstream produced answer data: one that ends
        // empty is a failure of this target ("try the next one"), not an empty answer.
        let held = match crate::first_data(&mut s, deadline, header_wait).await {
            Ok(held) => held,
            Err(why) => return TargetOutcome::Next(why),
        };
        let s = crate::replay(held, s);
        let tapped =
            crate::obs::tap_stream(app.metrics.clone(), s, who, sent_at, false, started, None);
        let held = crate::hold_slot(tapped, slot);
        return TargetOutcome::Resp(response_from(status, &rh, Body::from_stream(held)));
    }
    let bytes = match tokio::time::timeout_at(deadline, resp.bytes()).await {
        Ok(Ok(b)) => b,
        Ok(Err(e)) => return TargetOutcome::Next(format!("read-error {e}")),
        Err(_) => {
            return TargetOutcome::Next(format!(
                "timeout {}s waiting for body",
                header_wait.as_secs()
            ))
        }
    };
    let out = convert_body(&t.api, bytes, group);
    crate::obs::record_body_usage(&app.metrics, &who, &out);
    crate::obs::record_duration(&app.metrics, group, started, client);
    TargetOutcome::Resp(response_from(status, &rh, Body::from(out)))
}

/// Why a group could not be served, kept apart from the error response so that a caller with
/// a fallback of its own (the summarization reroute) can use that instead.
pub struct GroupFailed {
    pub status: StatusCode,
    pub started: std::time::Instant,
    pub message: String,
    /// What was tried, as `target:reason` (empty when the group had no usable target at all).
    pub tried: Vec<String>,
}

/// Hand the client the failure of a group (counts as that group's response).
pub fn group_failed(app: &App, name: &str, failed: GroupFailed, client: &str) -> Response {
    crate::obs::record_response(&app.metrics, name, failed.status.as_u16(), client);
    crate::obs::record_duration(&app.metrics, name, failed.started, client);
    err_response(failed.status, &failed.message)
}

/// Serve a non-ladder group (or any group asked for by name) directly from the provider
/// table. No refusal hold here: LiteLLM never held those either. `Err` = nothing served; the
/// caller either falls back (summarization reroute) or answers with [`group_failed`].
pub async fn serve_group_inner(
    app: &App,
    name: &str,
    incoming: &HeaderMap,
    path_q: &str,
    req: &Value,
    client: &str,
) -> Result<Response, GroupFailed> {
    let targets = targets_for_group(app, name, incoming, path_q, req);
    serve_targets(app, name, targets, req, client).await
}

/// Fail-closed direct serve: ONLY tries the direct deployments of `name` (never follows
/// `fallbacks`). Used by `[security]` so a credential-bearing request can never leak to cloud.
pub async fn serve_group_direct(
    app: &App,
    name: &str,
    incoming: &HeaderMap,
    path_q: &str,
    req: &Value,
    client: &str,
) -> Result<Response, GroupFailed> {
    let targets = targets_for_group_direct(app, name, incoming, path_q, req);
    serve_targets(app, name, targets, req, client).await
}

async fn serve_targets(
    app: &App,
    name: &str,
    targets: Vec<Target>,
    req: &Value,
    client: &str,
) -> Result<Response, GroupFailed> {
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let t0 = std::time::Instant::now();
    if targets.is_empty() {
        return Err(GroupFailed {
            status: StatusCode::NOT_FOUND,
            started: t0,
            message: format!("tgr: model {name} not found"),
            tried: Vec::new(),
        });
    }
    let mut tried: Vec<String> = Vec::new();
    let mut last_http: Option<u16> = None;
    for t in &targets {
        if targets.len() > 1 && parked(app, &t.park_key).await {
            app.metrics.rung(name, &t.label, "skipped_parked");
            tried.push(format!("{}:parked", t.label));
            continue;
        }
        // Concurrency cap: a target at its in-flight limit is busy; move on (the last
        // target is still tried, like with parks: better one answer than none).
        let is_last = std::ptr::eq(t, targets.last().unwrap());
        let slot = match crate::slot_try(app, t) {
            crate::SlotAcquire::Unlimited => None,
            crate::SlotAcquire::Acquired(slot) => Some(slot),
            crate::SlotAcquire::Busy if !is_last => {
                app.metrics.rung(name, &t.label, "skipped_busy");
                log(&format!("model={name} target={} busy", t.label));
                tried.push(format!("{}:busy", t.label));
                continue;
            }
            // last target and busy: send anyway without a slot (one answer beats none)
            crate::SlotAcquire::Busy => None,
        };
        let rt = std::time::Instant::now();
        match send_target(app, t, stream, name, t0, slot, client).await {
            TargetOutcome::Resp(mut resp) => {
                app.metrics.rung(name, &t.label, "passed");
                app.metrics.served(
                    name,
                    &t.label,
                    if tried.is_empty() {
                        "first"
                    } else {
                        "after_skip"
                    },
                );
                let h = resp.headers_mut();
                h.insert(
                    "x-tgr-rung",
                    HeaderValue::from_str(name).unwrap_or(HeaderValue::from_static("?")),
                );
                h.insert(
                    "x-tgr-target",
                    HeaderValue::from_str(&t.label).unwrap_or(HeaderValue::from_static("?")),
                );
                if !tried.is_empty() {
                    h.insert(
                        "x-tgr-skipped",
                        HeaderValue::from_str(&tried.join(","))
                            .unwrap_or(HeaderValue::from_static("?")),
                    );
                }
                log(&format!(
                    "model={name} served={} skipped=[{}] stream={stream} status={} total_to_deliver_ms={} client={client}",
                    t.label, tried.join(","), resp.status().as_u16(), t0.elapsed().as_millis()
                ));
                crate::obs::record_response(&app.metrics, name, resp.status().as_u16(), client);
                return Ok(resp);
            }
            TargetOutcome::Fatal(resp) => {
                let code = resp.status().as_u16();
                app.metrics.rung(name, &t.label, "client_error");
                log(&format!(
                    "model={name} target={} passed back status {code}",
                    t.label
                ));
                crate::obs::record_response(&app.metrics, name, code, client);
                crate::obs::record_duration(&app.metrics, name, t0, client);
                return Ok(resp);
            }
            TargetOutcome::Next(why) => {
                if let Some(code) = why
                    .strip_prefix("http-")
                    .and_then(|r| r.split_whitespace().next())
                    .and_then(|c| c.parse::<u16>().ok())
                {
                    if code == 429 || code >= 500 {
                        last_http = Some(code);
                    }
                }
                if why.starts_with("http-429") {
                    crate::park_after_429(app, &t.park_key, &why);
                }
                app.metrics
                    .rung(name, &t.label, metrics::reason_label(&why));
                crate::obs::record_upstream_error(&app.metrics, &t.label, &why);
                log(&format!(
                    "model={name} target={} {} after {} ms",
                    t.label,
                    why,
                    rt.elapsed().as_millis()
                ));
                tried.push(format!(
                    "{}:{}",
                    t.label,
                    why.split_whitespace().next().unwrap_or("?")
                ));
            }
        }
    }
    if targets.len() == 1 || tried.iter().all(|x| x.ends_with(":parked")) {
        // everything parked: try them all once more rather than failing on stale parks
        app.metrics.exhausted(name);
    }
    app.metrics.exhausted(name);
    let status = last_http
        .and_then(|c| StatusCode::from_u16(c).ok())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    Err(GroupFailed {
        status,
        started: t0,
        message: format!(
            "tgr: every deployment of {name} failed: {}",
            tried.join(", ")
        ),
        tried,
    })
}

/// /v1/models for native mode: one entry per group and alias.
pub fn models_json(cfg: &Config) -> Value {
    let mut data = Vec::new();
    for g in &cfg.group {
        let (ctx, out, vision) = g
            .deployment
            .first()
            .map(|d| (d.context_window, d.max_output, d.vision))
            .unwrap_or((None, None, true));
        data.push(serde_json::json!({
            "id": g.name,
            "object": "model",
            "created": 0,
            "owned_by": "tgr",
            "context_window": ctx,
            "max_output_tokens": out,
            "supports_vision": vision,
        }));
    }
    for a in &cfg.group_alias {
        data.push(
            serde_json::json!({"id": a.alias, "object": "model", "created": 0, "owned_by": "tgr"}),
        );
    }
    // smart routing models ("auto") are model names clients ask for
    for sm in &cfg.smart {
        if !data.iter().any(|m| m["id"] == sm.alias) {
            data.push(serde_json::json!({"id": sm.alias, "object": "model", "created": 0, "owned_by": "tgr"}));
        }
    }
    // refusal ladders are model names clients ask for as well ("main")
    for l in &cfg.ladder {
        if !data.iter().any(|m| m["id"] == l.alias) {
            data.push(serde_json::json!({"id": l.alias, "object": "model", "created": 0, "owned_by": "tgr"}));
        }
    }
    serde_json::json!({"object": "list", "data": data})
}

/// Rewrite one JSON response chunk to the standard OpenAI shape clients expect:
///   * `model` becomes the group name (providers report their own id)
///   * `reasoning` becomes `reasoning_content` (some OpenAI-compatible providers emit `reasoning`)
fn normalize_chunk(v: &mut Value, group: &str) {
    if v.get("model").is_some() {
        v["model"] = Value::String(group.to_string());
    }
    // Strip internal proxy metadata envelopes if present.
    if let Some(o) = v.as_object_mut() {
        o.remove("_shim");
    }
    if let Some(choices) = v.get_mut("choices").and_then(|c| c.as_array_mut()) {
        for ch in choices {
            for part in ["delta", "message"] {
                if let Some(obj) = ch.get_mut(part).and_then(|d| d.as_object_mut()) {
                    if !obj.contains_key("reasoning_content") {
                        if let Some(r) = obj.remove("reasoning") {
                            obj.insert("reasoning_content".into(), r);
                        }
                    }
                }
            }
        }
    }
}

/// Normalise a complete (non-streamed) JSON response body.
pub fn normalize_body(bytes: &[u8], group: &str) -> bytes::Bytes {
    match serde_json::from_slice::<Value>(bytes) {
        Ok(mut v) => {
            normalize_chunk(&mut v, group);
            bytes::Bytes::from(v.to_string())
        }
        Err(_) => bytes::Bytes::copy_from_slice(bytes),
    }
}

/// Rewrite complete SSE lines in `buf`; a trailing partial line is left in `buf`.
fn rewrite_sse(buf: &mut Vec<u8>, group: &str, final_flush: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(buf.len());
    loop {
        let line_end = buf.iter().position(|&b| b == b'\n');
        let take = match line_end {
            Some(i) => i + 1,
            None if final_flush && !buf.is_empty() => buf.len(),
            None => break,
        };
        let line: Vec<u8> = buf.drain(..take).collect();
        let trimmed = line.trim_ascii();
        if let Some(data) = trimmed.strip_prefix(b"data:") {
            let data = data.trim_ascii();
            if data == b"[DONE]" {
                out.extend_from_slice(&line);
                continue;
            }
            if let Ok(mut v) = serde_json::from_slice::<Value>(data) {
                normalize_chunk(&mut v, group);
                out.extend_from_slice(b"data: ");
                out.extend_from_slice(v.to_string().as_bytes());
                out.extend_from_slice(if line.ends_with(b"\n") { b"\n" } else { b"" });
                continue;
            }
        }
        out.extend_from_slice(&line);
    }
    out
}

/// Wrap an upstream byte stream, normalising each SSE `data:` line as it passes.
pub fn normalize_stream(inner: crate::ByteStream, group: String) -> crate::ByteStream {
    let st = futures_util::stream::unfold(
        (inner, Vec::<u8>::new(), group, false),
        |(mut inner, mut buf, group, done)| async move {
            if done {
                return None;
            }
            loop {
                match inner.next().await {
                    Some(Ok(chunk)) => {
                        buf.extend_from_slice(&chunk);
                        let out = rewrite_sse(&mut buf, &group, false);
                        if !out.is_empty() {
                            return Some((
                                Ok::<bytes::Bytes, reqwest::Error>(bytes::Bytes::from(out)),
                                (inner, buf, group, false),
                            ));
                        }
                    }
                    Some(Err(e)) => return Some((Err(e), (inner, buf, group, true))),
                    None => {
                        let out = rewrite_sse(&mut buf, &group, true);
                        if !out.is_empty() {
                            return Some((Ok(bytes::Bytes::from(out)), (inner, buf, group, true)));
                        }
                        return None;
                    }
                }
            }
        },
    );
    Box::pin(st)
}

// silence unused-import warnings when features move around
#[allow(dead_code)]
fn _unused(_: HeaderName, _: &Outcome, _: &Group) {}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prompt_chars_counts_text_and_tools_not_json_keys() {
        let req = json!({
            "messages": [
                {"role": "system", "content": "12345"},
                {"role": "user", "content": [{"type": "text", "text": "67890"}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "x", "type": "function", "function": {"name": "f", "arguments": "{\"a\":1}"}}]}
            ],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]
        });
        let n = prompt_chars(&req);
        // 5 + 5 + 7 (arguments) + the tool schema, but not the JSON key/quote overhead
        assert!((17..120).contains(&n), "unexpected prompt_chars: {n}");
        assert!(prompt_chars(&json!({"messages": [{"role": "user", "content": "hello"}]})) == 5);
    }
    #[test]
    fn guard_host_covers_local_and_tailnet_only() {
        assert_eq!(
            guard_host("http://127.0.0.1:8085/v1").as_deref(),
            Some("127.0.0.1:8085")
        );
        assert_eq!(
            guard_host("http://100.64.0.1:4001/v1").as_deref(),
            Some("100.64.0.1:4001")
        );
        assert_eq!(
            guard_host("http://192.168.1.10:4000/v1").as_deref(),
            Some("192.168.1.10:4000")
        );
        assert_eq!(guard_host("https://api.example.com/openai/v1"), None);
        assert_eq!(
            guard_host("https://generativelanguage.googleapis.com/v1beta"),
            None
        );
    }
}
