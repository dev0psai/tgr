//! tgr — Rust LLM router with refusal replay, quota-aware routing, and native providers.
//!
//! Serves OpenAI-compatible and Google Gemini providers directly (`mode = "native"`) or fronts
//! an existing OpenAI-compatible gateway (`mode = "gateway"`). A chat request on a ladder or
//! smart-routing alias is walked candidate by candidate: each non-final answer is held back
//! until enough has arrived to tell a refusal from a real answer, then streamed to the client
//! or dropped while the same request moves to the next candidate. The client only ever sees
//! one clean answer.

#![deny(clippy::significant_drop_in_scrutinee, clippy::await_holding_lock)]

mod config;
mod detect;
mod gemini;
mod judge;
mod metrics;
mod native;
mod obs;
mod redis;
mod rewrite;
mod search;
mod security;
mod smart;
mod sse;

use axum::body::{Body, Bytes};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Router;
use futures_util::{stream, Stream, StreamExt};
use metrics::Metrics;
use serde_json::Value;
use sse::{Decision, Scan};
use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::pin::Pin;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

type ByteStream = Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>;

pub struct App {
    cfg: config::Config,
    pub http: reqwest::Client,
    /// Shorter per-request client for judge calls.
    judge_http: reqwest::Client,
    /// "alias:conversation key" -> (rung model that answered after a refusal, expiry). Used
    /// when no Redis is configured, and always as the local fast path. The alias must be part
    /// of the key: the same first message on two ladders is two different conversations.
    pins: Mutex<HashMap<String, (String, Instant)>>,
    /// rung model -> skip until (429 with a stated reset)
    parks: Mutex<HashMap<String, Instant>>,
    /// target labels that answered "images not supported" (self-healing text-only marks)
    text_only: Mutex<std::collections::HashSet<String>>,
    /// exporter provider names currently reported as spent (ai_quota_status{status="429"})
    spent: Mutex<std::collections::HashSet<String>>,
    /// exporter provider -> remaining quota per window (ai_quota_remaining_percent), for `auto`
    quotas: Mutex<HashMap<String, smart::Quota>>,
    /// tgr providers whose host reports `pause_metric = 1` (deliberately paused)
    paused_providers: Mutex<std::collections::HashSet<String>>,
    /// host:port of local/tailnet provider hosts currently unreachable (host guard)
    hosts_down: Mutex<std::collections::HashSet<String>>,
    /// park_key -> (reason, until epoch seconds) for the tgr_park_* gauges (local view;
    /// parks read back from Redis are recorded with reason "shared").
    park_info: Mutex<HashMap<String, (String, u64)>>,
    /// tgr_config_info fingerprint of tgr.toml + model_config, computed at start.
    config_sha: String,
    /// park_key -> requests in flight to that target (only tracked for capped targets).
    inflight: Arc<Mutex<HashMap<String, u32>>>,
    security_rules: security::Compiled,
    redis: Option<redis::Redis>,
    pub metrics: Arc<Metrics>,
}

#[tokio::main]
async fn main() {
    // `tgr score < requests.jsonl`: one chat request (OpenAI JSON) per line in, one line out
    // with the size estimate. Offline calibration with the live code.
    if std::env::args().nth(1).as_deref() == Some("score") {
        use std::io::BufRead;
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            match serde_json::from_str::<Value>(&line) {
                Ok(req) => println!("{}", smart::explain(&req)),
                Err(e) => println!("{{\"error\":\"{e}\"}}"),
            }
        }
        return;
    }
    // `tgr security-scan [--config tgr.toml] [--env-file /etc/tgr/env] < requests.jsonl`:
    // prints matched rule names only (never secret values) for offline calibration.
    if std::env::args().nth(1).as_deref() == Some("security-scan") {
        use std::io::BufRead;
        let args: Vec<String> = std::env::args().skip(2).collect();
        let mut scfg = config::Security {
            enabled: true,
            ..config::Security::default()
        };
        let mut i = 0;
        while i < args.len() {
            match args[i].as_str() {
                "--config" if i + 1 < args.len() => {
                    match config::Config::load(&args[i + 1]) {
                        Ok(c) => {
                            scfg = c.security;
                            scfg.enabled = true;
                        }
                        Err(e) => {
                            eprintln!("tgr security-scan: {e}");
                            std::process::exit(2);
                        }
                    }
                    i += 2;
                }
                "--env-file" if i + 1 < args.len() => {
                    scfg.env_file = args[i + 1].clone();
                    i += 2;
                }
                other => {
                    eprintln!("tgr security-scan: unknown arg {other:?} (expected --config or --env-file)");
                    std::process::exit(2);
                }
            }
        }
        let compiled = security::Compiled::from_config(&scfg);
        for line in std::io::stdin().lock().lines().map_while(Result::ok) {
            match serde_json::from_str::<Value>(&line) {
                Ok(req) => {
                    let rules = security::scan_request(&scfg, &compiled, &req);
                    println!("{}", serde_json::json!({"rules": rules}));
                }
                Err(e) => println!("{{\"error\":\"{e}\"}}"),
            }
        }
        return;
    }
    let path = std::env::args().nth(1).unwrap_or_else(|| "tgr.toml".into());
    let cfg = match config::Config::load(&path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("tgr: {e}");
            std::process::exit(2);
        }
    };
    // Native mode holds fleet provider keys; refuse to run an unauthenticated open proxy.
    if cfg.mode == "native" && !cfg.has_any_client_key() {
        eprintln!("tgr: mode=native requires a client key: configure [[client]], client_auth_env, or client_auth_keys");
        std::process::exit(2);
    }
    let http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(3))
        .pool_idle_timeout(Duration::from_secs(90))
        .build()
        .expect("http client");
    let judge_http = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()
        .expect("judge client");
    // The password normally comes from the 0600 env file (TGR_PIN_REDIS_PASSWORD), not the
    // config, so tgr.toml can be shared.
    let redis_password = if cfg.pin_redis_password.is_empty() {
        std::env::var("TGR_PIN_REDIS_PASSWORD").ok()
    } else {
        Some(cfg.pin_redis_password.clone())
    }
    .filter(|p| !p.is_empty());
    let redis = if cfg.pin_redis_url.trim().is_empty() {
        None
    } else {
        match redis::Redis::parse(&cfg.pin_redis_url, redis_password, "tgr:pin".into()) {
            Ok(r) => Some(r),
            Err(e) => {
                eprintln!("tgr: pin_redis_url ignored: {e}");
                None
            }
        }
    };
    let listen = cfg.listen.clone();
    let metrics_listen = cfg.metrics_listen.clone();
    let config_sha = {
        let p = std::path::PathBuf::from(&path);
        let mut files = vec![p.clone()];
        if !cfg.model_config.is_empty() {
            files.push(
                p.parent()
                    .unwrap_or(std::path::Path::new("."))
                    .join(&cfg.model_config),
            );
        }
        obs::config_fingerprint(&files)
    };
    let limit = cfg.max_body_mb * 1024 * 1024;
    log(&format!(
        "start listen={listen} mode={} upstream={} ladders={} hold_chars={} pin_minutes={} rung_timeout={}s judge=[{}] pins={} metrics={} providers={} groups={}",
        cfg.mode,
        cfg.upstream,
        cfg.ladder.iter().map(|l| l.alias.as_str()).collect::<Vec<_>>().join(","),
        cfg.hold_chars,
        cfg.pin_minutes,
        cfg.rung_timeout_secs,
        cfg.judge.join(","),
        if redis.is_some() { "redis" } else { "memory" },
        if metrics_listen.is_empty() { "off" } else { &metrics_listen },
        cfg.provider.len(),
        cfg.group.len()
    ));
    let security_rules = security::Compiled::from_config(&cfg.security);
    let app = Arc::new(App {
        cfg,
        http,
        judge_http,
        pins: Mutex::new(HashMap::new()),
        parks: Mutex::new(HashMap::new()),
        text_only: Mutex::new(std::collections::HashSet::new()),
        spent: Mutex::new(std::collections::HashSet::new()),
        quotas: Mutex::new(HashMap::new()),
        paused_providers: Mutex::new(std::collections::HashSet::new()),
        hosts_down: Mutex::new(std::collections::HashSet::new()),
        park_info: Mutex::new(HashMap::new()),
        config_sha,
        inflight: Arc::new(Mutex::new(HashMap::new())),
        security_rules,
        redis,
        metrics: Arc::new(Metrics::new()),
    });
    if !metrics_listen.is_empty() {
        let m = app.clone();
        tokio::spawn(async move {
            let r = Router::new()
                .route(
                    "/metrics",
                    axum::routing::get(|State(a): State<Arc<App>>| async move {
                        let mut body = a.metrics.render();
                        body.push_str(&gauges(&a).await);
                        ([("content-type", "text/plain; version=0.0.4")], body)
                    }),
                )
                .route("/healthz", axum::routing::get(|| async { "ok\n" }))
                .route(
                    "/readyz",
                    axum::routing::get(
                        |State(a): State<Arc<App>>| async move { readiness(&a).await },
                    ),
                )
                .with_state(m.clone());
            match tokio::net::TcpListener::bind(&metrics_listen).await {
                Ok(l) => {
                    if let Err(e) = axum::serve(l, r).await {
                        log(&format!("metrics server: {e}"));
                    }
                }
                Err(e) => log(&format!("metrics listen {metrics_listen}: {e}")),
            }
        });
    }
    if app.cfg.mode == "native" && app.cfg.host_guard {
        let a = app.clone();
        tokio::spawn(async move { host_guard_loop(a).await });
    }
    if app.cfg.mode == "native" && app.cfg.exporter_verdict && !app.cfg.prom_url.is_empty() {
        let a = app.clone();
        tokio::spawn(async move { exporter_verdict_loop(a).await });
    }
    start_watchdog(app.clone());
    let router = Router::new()
        .route("/healthz", axum::routing::get(|| async { "ok\n" }))
        .fallback(handle)
        .layer(DefaultBodyLimit::max(limit))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind(&listen).await.expect("bind");
    axum::serve(listener, router).await.expect("serve");
}

/// Runtime + mutex liveness watchdog: a tokio task acquires and drops every App mutex every 5s
/// (pruning expired pins along the way) and bumps `last_tick`. A dedicated OS thread checks the
/// timestamp every 5s and aborts the process if no tick landed for 30s, so systemd's
/// `Restart=always` recovers a deadlocked or starved runtime in ~2s instead of hanging forever.
fn start_watchdog(app: Arc<App>) {
    let started = Instant::now();
    let last_tick = Arc::new(AtomicU64::new(0));
    let tick_async = last_tick.clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(5));
        loop {
            interval.tick().await;
            {
                let mut pins = app.pins.lock().unwrap();
                if pins.len() > 500 {
                    let now = Instant::now();
                    pins.retain(|_, (_, until)| *until > now);
                }
            }
            let _ = app.parks.lock().unwrap().len();
            let _ = app.text_only.lock().unwrap().len();
            let _ = app.spent.lock().unwrap().len();
            let _ = app.quotas.lock().unwrap().len();
            let _ = app.paused_providers.lock().unwrap().len();
            let _ = app.hosts_down.lock().unwrap().len();
            let _ = app.park_info.lock().unwrap().len();
            let _ = app.inflight.lock().unwrap().len();
            tick_async.store(started.elapsed().as_secs(), Ordering::Relaxed);
        }
    });
    let _ = std::thread::Builder::new().name("watchdog".into()).spawn(move || loop {
        std::thread::sleep(Duration::from_secs(5));
        let age = started.elapsed().as_secs().saturating_sub(last_tick.load(Ordering::Relaxed));
        if age >= 30 {
            log(&format!("FATAL: runtime watchdog: no tick for {age}s (tokio runtime or mutex deadlocked) — aborting for restart"));
            std::process::abort();
        }
    });
}

/// Client credential check for native mode: Authorization: Bearer <key> or x-api-key.
fn client_ok(headers: &HeaderMap, cfg: &config::Config) -> bool {
    presented_key(headers).is_some_and(|k| cfg.client_name(&k).is_some())
}

fn presented_key(headers: &HeaderMap) -> Option<String> {
    let k = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .map(|s| {
            s.strip_prefix("Bearer ")
                .or_else(|| s.strip_prefix("bearer "))
                .unwrap_or(s)
        })
        .or_else(|| headers.get("x-api-key").and_then(|v| v.to_str().ok()))?;
    let k = k.trim();
    (!k.is_empty()).then(|| k.to_string())
}

/// Label for metrics: the `[[client]]` name, `legacy` (shared key), `unknown` (no key), or
/// `rejected` (a key tgr does not know; never reaches the handlers, but a label is harmless).
fn client_label(headers: &HeaderMap, cfg: &config::Config) -> String {
    match presented_key(headers) {
        Some(k) => cfg
            .client_name(&k)
            .unwrap_or_else(|| "rejected".to_string()),
        None => "unknown".to_string(),
    }
}

fn log(msg: &str) {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default();
    eprintln!("{}.{:03} {msg}", t.as_secs(), t.subsec_millis());
}

fn pin_redis_key(app: &App, alias: &str, k: u64) -> String {
    let prefix = app
        .redis
        .as_ref()
        .map(|r| r.prefix.as_str())
        .unwrap_or("tgr:pin");
    format!("{prefix}:{alias}:{k:016x}")
}

fn pin_mem_key(alias: &str, k: u64) -> String {
    format!("{alias}:{k:016x}")
}

async fn pin_get(app: &App, alias: &str, k: u64) -> Option<String> {
    let mk = pin_mem_key(alias, k);
    {
        let mut pins = app.pins.lock().unwrap();
        match pins.get(&mk) {
            Some((model, until)) if *until > Instant::now() => return Some(model.clone()),
            Some(_) => {
                pins.remove(&mk);
            }
            None => {}
        }
    }
    let r = app.redis.as_ref()?;
    let key = pin_redis_key(app, alias, k);
    match r.get(&key).await {
        Some(model) => {
            app.metrics.pin("read");
            Some(model)
        }
        None => None,
    }
}

async fn pin_set(app: &App, alias: &str, k: u64, model: &str) {
    pin_set_secs(app, alias, k, model, app.cfg.pin_minutes * 60).await
}

async fn pin_set_secs(app: &App, alias: &str, k: u64, model: &str, secs: u64) {
    if secs == 0 {
        return;
    }
    app.pins.lock().unwrap().insert(
        pin_mem_key(alias, k),
        (
            model.to_string(),
            Instant::now() + Duration::from_secs(secs),
        ),
    );
    app.metrics.pin("write");
    if let Some(r) = app.redis.as_ref() {
        let key = pin_redis_key(app, alias, k);
        if !r.set_ex(&key, secs, model).await {
            app.metrics.pin("redis_error");
        }
    }
}

async fn pin_clear(app: &App, alias: &str, k: u64) {
    app.pins.lock().unwrap().remove(&pin_mem_key(alias, k));
    if let Some(r) = app.redis.as_ref() {
        r.del(&pin_redis_key(app, alias, k)).await;
    }
    app.metrics.pin("clear");
}

async fn handle(State(app): State<Arc<App>>, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let path_q = parts
        .uri
        .path_and_query()
        .map(|p| p.as_str().to_string())
        .unwrap_or_else(|| "/".into());
    let body = match axum::body::to_bytes(body, app.cfg.max_body_mb * 1024 * 1024).await {
        Ok(b) => b,
        Err(e) => {
            return err_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                &format!("tgr: request body: {e}"),
            )
        }
    };
    let native = app.cfg.mode == "native";
    if native && !client_ok(&parts.headers, &app.cfg) {
        let pth = parts.uri.path().trim_end_matches('/');
        if !matches!(
            pth,
            "/healthz"
                | "/health"
                | "/health/readiness"
                | "/health/liveliness"
                | "/livez"
                | "/readyz"
        ) {
            return err_response(
                StatusCode::UNAUTHORIZED,
                "Authentication Error: invalid or missing API key",
            );
        }
    }
    let path = parts.uri.path().trim_end_matches('/').to_string();
    let client = client_label(&parts.headers, &app.cfg);
    if native && parts.method == Method::GET {
        match path.as_str() {
            "/readyz" => return readiness(&app).await,
            "/healthz" | "/health" | "/health/readiness" | "/health/liveliness" | "/livez" => {
                let b = if path == "/healthz" {
                    "ok\n".to_string()
                } else {
                    serde_json::json!({"status": "healthy"}).to_string()
                };
                return ([(axum::http::header::CONTENT_TYPE, "application/json")], b)
                    .into_response();
            }
            "/v1/models" | "/models" => {
                return axum::Json(native::models_json(&app.cfg)).into_response();
            }
            _ => {}
        }
    }
    // Web search (LiteLLM search_tools replacement): native mode answers it itself.
    if native && parts.method == Method::POST {
        if let Some(tool) = path
            .strip_prefix("/v1/search/")
            .or_else(|| path.strip_prefix("/search/"))
        {
            if tool == "brave-search" || tool == "tavily-search" {
                return search::handle(&app, tool, &body, &client).await;
            }
        }
    }
    if parts.method == Method::POST && path.ends_with("/chat/completions") {
        if let Ok(mut v) = serde_json::from_slice::<Value>(&body) {
            let mut security_redacted: Option<String> = None;
            if native && app.cfg.security.enabled {
                let rules = security::scan_request(&app.cfg.security, &app.security_rules, &v);
                if !rules.is_empty() {
                    let orig_model = v
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string();
                    let target = app.cfg.security.target.clone();
                    let joined = rules.join(",");
                    let started = Instant::now();
                    let redact_fallback =
                        app.cfg.security.on_unavailable == config::SecurityFallback::Redact;
                    let limit = app.cfg.security.skip_target_over_tokens;
                    let skip_target = redact_fallback && limit > 0 && smart::est_tokens(&v) > limit;
                    if !skip_target {
                        log(&format!(
                        "[security-reroute] model={orig_model} -> {target} rules=[{joined}] client={client}"
                    ));
                        let mut local_v = if redact_fallback {
                            v.clone()
                        } else {
                            std::mem::take(&mut v)
                        };
                        if let Some(o) = local_v.as_object_mut() {
                            o.insert("model".into(), Value::String(target.clone()));
                        }
                        // If the request carries images and the local security target is text-only,
                        // replace images with a placeholder so the session still succeeds locally
                        // instead of failing or leaking to cloud.
                        if has_images(&local_v) && !smart::sees_images(&app.cfg, &target) {
                            let (_, dropped, _) = rewrite::trim_images(
                                &mut local_v,
                                0,
                                0,
                                "[image omitted: security-routed to text-only local model]",
                            );
                            if dropped > 0 {
                                log(&format!(
                                "[security-reroute] stripped {dropped} image(s) for text-only target {target}"
                            ));
                            }
                        }
                        // Try ONLY direct deployments of `security.target` (no cloud fallbacks).
                        if let Ok(mut resp) = native::serve_group_direct(
                            &app,
                            &target,
                            &parts.headers,
                            &path_q,
                            &local_v,
                            &client,
                        )
                        .await
                        {
                            for r in &rules {
                                app.metrics.add(
                                    "tgr_security_reroute_total",
                                    &format!("rule=\"{}\",outcome=\"served\"", obs::esc(r)),
                                    1,
                                );
                            }
                            if let Ok(hv) = HeaderValue::from_str(&joined) {
                                resp.headers_mut().insert("x-tgr-security-reroute", hv);
                            }
                            return resp;
                        }
                    }
                    // Skipped and unavailable local targets share one fail-closed redaction path.
                    let reason = if skip_target {
                        "over token limit"
                    } else {
                        "unavailable"
                    };
                    if redact_fallback {
                        let red = security::redact_request(
                            &app.cfg.security,
                            &app.security_rules,
                            &mut v,
                        );
                        let leftover =
                            security::scan_request(&app.cfg.security, &app.security_rules, &v);
                        if !red.is_empty() && leftover.is_empty() {
                            let rjoined = red.join(",");
                            for r in &red {
                                app.metrics.add(
                                    "tgr_security_reroute_total",
                                    &format!("rule=\"{}\",outcome=\"redacted\"", obs::esc(r)),
                                    1,
                                );
                            }
                            log(&format!(
                                        "[security-redacted] model={orig_model} -> cloud (local {target} {reason}) rules=[{rjoined}] client={client}"
                                    ));
                            security_redacted = Some(rjoined);
                        }
                    }
                    if security_redacted.is_none() {
                        for r in &rules {
                            app.metrics.add(
                                "tgr_security_reroute_total",
                                &format!("rule=\"{}\",outcome=\"blocked\"", obs::esc(r)),
                                1,
                            );
                        }
                        obs::record_response(&app.metrics, &target, 503, &client);
                        obs::record_duration(&app.metrics, &target, started, &client);
                        let mut resp = err_response(
                                    StatusCode::SERVICE_UNAVAILABLE,
                                    &format!(
                                        "tgr: security policy blocked cloud routing (detected {joined}); local target {target} {reason}"
                                    ),
                                );
                        if let Ok(hv) = HeaderValue::from_str(&joined) {
                            resp.headers_mut().insert("x-tgr-security-reroute", hv);
                        }
                        return resp;
                    }
                }
            }
            let mut summary_from: Option<String> = None;
            if native {
                // image trim, summarization reroute, budget floor (LiteLLM did these)
                let applied = rewrite::apply(&app.cfg.rewrite, &mut v);
                summary_from = applied.summary_from.clone();
                if applied.summary_from.is_some() {
                    app.metrics.rewrite("summary_reroute");
                }
                if applied.images_trimmed > 0 {
                    app.metrics.rewrite("image_trim");
                }
                if applied.budget_raised {
                    app.metrics.rewrite("budget_floor");
                }
            }
            let model = v
                .get("model")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_string();
            let mut resp = if let Some(idx) = app.cfg.ladder.iter().position(|l| l.alias == model) {
                walk(&app, idx, &parts.headers, &path_q, v, &client).await
            } else if let Some(si) = app.cfg.smart.iter().position(|s| s.alias == model) {
                serve_smart(&app, si, &parts.headers, &path_q, v, &client).await
            } else if native && app.cfg.resolve_group(&model).is_some() {
                let served =
                    native::serve_group_inner(&app, &model, &parts.headers, &path_q, &v, &client)
                        .await;
                match (served, summary_from) {
                    (Ok(resp), _) => resp,
                    // The summarization lane is an optimisation; when it is down the summary
                    // still has to happen, on the lane the request came from.
                    (Err(failed), Some(from)) => {
                        summary_fallback(&app, &parts.headers, &path_q, v, &from, &failed, &client)
                            .await
                    }
                    (Err(failed), None) => native::group_failed(&app, &model, failed, &client),
                }
            } else if native && app.cfg.upstream.is_empty() {
                err_response(
                    StatusCode::NOT_FOUND,
                    &format!(
                        "tgr: model {} not found",
                        v.get("model").and_then(Value::as_str).unwrap_or("")
                    ),
                )
            } else {
                // A gateway fallback must never receive the original unredacted bytes.
                let payload = if security_redacted.is_some() {
                    Bytes::from(v.to_string())
                } else {
                    body
                };
                pass_through(&app, parts.method, &path_q, &parts.headers, payload).await
            };
            if let Some(ref red) = security_redacted {
                if let Ok(hv) = HeaderValue::from_str(red) {
                    resp.headers_mut().insert("x-tgr-security-redacted", hv);
                }
            }
            return resp;
        }
    }
    if native && app.cfg.upstream.is_empty() {
        return err_response(StatusCode::NOT_FOUND, "tgr: not found");
    }
    pass_through(&app, parts.method, &path_q, &parts.headers, body).await
}

fn forward_headers(src: &HeaderMap) -> HeaderMap {
    let mut h = HeaderMap::new();
    for (k, v) in src {
        if matches!(
            k.as_str(),
            "host"
                | "content-length"
                | "connection"
                | "transfer-encoding"
                | "accept-encoding"
                | "keep-alive"
                | "te"
                | "upgrade"
        ) {
            continue;
        }
        h.append(k.clone(), v.clone());
    }
    h
}

fn response_from(
    status: reqwest::StatusCode,
    headers: &reqwest::header::HeaderMap,
    body: Body,
) -> Response {
    let mut r = Response::new(body);
    *r.status_mut() = StatusCode::from_u16(status.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    for (k, v) in headers {
        if matches!(
            k.as_str(),
            "content-length" | "connection" | "transfer-encoding" | "keep-alive"
        ) {
            continue;
        }
        if let (Ok(name), Ok(val)) = (
            HeaderName::from_bytes(k.as_str().as_bytes()),
            HeaderValue::from_bytes(v.as_bytes()),
        ) {
            r.headers_mut().append(name, val);
        }
    }
    r
}

fn err_response(status: StatusCode, msg: &str) -> Response {
    let body = serde_json::json!({"error": {"message": msg, "type": "tgr_error"}});
    (
        status,
        [("content-type", "application/json")],
        body.to_string(),
    )
        .into_response()
}

async fn pass_through(
    app: &App,
    method: Method,
    path_q: &str,
    headers: &HeaderMap,
    body: Bytes,
) -> Response {
    let url = format!("{}{}", app.cfg.upstream.trim_end_matches('/'), path_q);
    let m = reqwest::Method::from_bytes(method.as_str().as_bytes()).unwrap_or(reqwest::Method::GET);
    match app
        .http
        .request(m, url)
        .headers(forward_headers(headers))
        .body(body)
        .send()
        .await
    {
        Ok(resp) => {
            let (status, h) = (resp.status(), resp.headers().clone());
            response_from(status, &h, Body::from_stream(resp.bytes_stream()))
        }
        Err(e) => err_response(StatusCode::BAD_GATEWAY, &format!("tgr: upstream: {e}")),
    }
}

/// Stable per conversation: system text length + first user message. Changes when the
/// conversation starts over, not on every turn.
fn conversation_key(v: &Value) -> Option<u64> {
    let msgs = v.get("messages")?.as_array()?;
    let mut sys_len = 0usize;
    let mut first_user: Option<String> = None;
    for m in msgs {
        let text = sse::content_text(m.get("content"));
        match m.get("role").and_then(Value::as_str) {
            Some("system") | Some("developer") => sys_len += text.len(),
            Some("user") if first_user.is_none() && !text.is_empty() => first_user = Some(text),
            _ => {}
        }
    }
    let first: String = first_user?.chars().take(4000).collect();
    let mut h = DefaultHasher::new();
    (sys_len, first).hash(&mut h);
    Some(h.finish())
}

fn has_images(v: &Value) -> bool {
    v.get("messages")
        .and_then(Value::as_array)
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|parts| {
                        parts.iter().any(|p| {
                            matches!(
                                p.get("type").and_then(Value::as_str),
                                Some("image_url" | "image" | "input_image")
                            )
                        })
                    })
            })
        })
}

/// Park length for a provider's concurrency 429 (Z.ai 1302).
const CONCURRENCY_PARK_SECS: u64 = 20;

/// Seconds a 429 says to wait ("Try again in 17 seconds", "retry in 5s", "reset after 2h 5m"),
/// clamped to the configured bounds; park_min_secs when the error states nothing.
fn park_secs(cfg: &config::Config, text: &str) -> u64 {
    // Z.ai: code 1302 "Rate limit reached for requests" is a CONCURRENCY limit (Coding Lite
    // allows ~1 request in flight), not quota (1308/1310 are the quota codes). Park briefly.
    if regex::Regex::new(r#"(?i)"code"\s*:\s*"?1302\b"#)
        .unwrap()
        .is_match(text)
    {
        return CONCURRENCY_PARK_SECS.clamp(cfg.park_min_secs, cfg.park_max_secs);
    }
    let mut secs = cfg.park_min_secs;
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if let Some(c) = regex::Regex::new(r#"(?i)try\s+again\s+in\s+(\d+)\s*sec"#).unwrap().captures(text) {
        secs = c[1].parse().unwrap_or(secs);
    } else if let Some(c) = regex::Regex::new(r#"(?i)retry\s+(?:in|after)\s+(\d+)\s*s"#).unwrap().captures(text) {
        secs = c[1].parse().unwrap_or(secs);
    } else if let Some(c) = regex::Regex::new(r#"(?i)reset\s+after\s+(?:(\d+)\s*h\s*)?(?:(\d+)\s*m\s*)?(?:(\d+)\s*s)?"#).unwrap().captures(text) {
        let h: u64 = c.get(1).map(|m| m.as_str().parse().unwrap_or(0)).unwrap_or(0);
        let m: u64 = c.get(2).map(|m| m.as_str().parse().unwrap_or(0)).unwrap_or(0);
        let sn: u64 = c.get(3).map(|m| m.as_str().parse().unwrap_or(0)).unwrap_or(0);
        if h + m + sn > 0 {
            secs = h * 3600 + m * 60 + sn;
        }
    } else if let Some(c) = regex::Regex::new(r#"(?i)(?:resets?|retry(?:ing)?)\s+(?:after|in)\s+(?:(\d+)\s*d(?:ays?)?)?\s*(?:(\d+)\s*h(?:ours?)?)?\s*(?:(\d+)\s*m(?:in(?:ute)?s?)?)?"#).unwrap().captures(text) {
        let d: u64 = c.get(1).map(|m| m.as_str().parse().unwrap_or(0)).unwrap_or(0);
        let h: u64 = c.get(2).map(|m| m.as_str().parse().unwrap_or(0)).unwrap_or(0);
        let m: u64 = c.get(3).map(|m| m.as_str().parse().unwrap_or(0)).unwrap_or(0);
        if d + h + m > 0 {
            secs = d * 86400 + h * 3600 + m * 60;
        }
    } else if let Some(c) = regex::Regex::new(r#"(?i)please\s+retry\s+in\s+([0-9]+(?:\.[0-9]+)?)\s*([ms])"#).unwrap().captures(text) {
        let n: f64 = c[1].parse().unwrap_or(0.0);
        secs = (n * if c[2].eq_ignore_ascii_case("m") { 60.0 } else { 1.0 }) as u64;
    } else if let Some(c) = regex::Regex::new(r#"(?i)"retryDelay"\s*:\s*"?(\d+)\s*s"#).unwrap().captures(text) {
        secs = c[1].parse().unwrap_or(secs);
    } else if let Some(c) = regex::Regex::new(r#"(?i)"reset(?:At)?"\s*:\s*"?(\d{10,13})"?"#).unwrap().captures(text) {
        let v: u64 = c[1].parse().unwrap_or(0);
        let epoch = if v > 100_000_000_000 { v / 1000 } else { v };
        if epoch > now {
            secs = epoch - now;
        }
    } else if let Some(c) = regex::Regex::new(r#"(?i)reset(?:s)?\s+at\s+(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})"#).unwrap().captures(text) {
        // "Your limit will reset at 2026-12-30 20:31:41" (UTC). Days-from-civil, no chrono.
        let y: i64 = c[1].parse().unwrap_or(1970);
        let mo: i64 = c[2].parse().unwrap_or(1);
        let d: i64 = c[3].parse().unwrap_or(1);
        let hh: i64 = c[4].parse().unwrap_or(0);
        let mm: i64 = c[5].parse().unwrap_or(0);
        let ss: i64 = c[6].parse().unwrap_or(0);
        let y2 = y - if mo <= 2 { 1 } else { 0 };
        let era = if y2 >= 0 { y2 } else { y2 - 399 } / 400;
        let yoe = y2 - era * 400;
        let doy = (153 * (mo + if mo > 2 { -3 } else { 9 }) + 2) / 5 + d - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        let days = era * 146097 + doe - 719468;
        let epoch = (days * 86400 + hh * 3600 + mm * 60 + ss) as u64;
        if epoch > now {
            secs = epoch - now;
        }
    }
    secs.clamp(cfg.park_min_secs, cfg.park_max_secs)
}

async fn parked(app: &App, model: &str) -> bool {
    {
        let mut p = app.parks.lock().unwrap();
        match p.get(model) {
            Some(until) if *until > Instant::now() => return true,
            Some(_) => {
                p.remove(model);
            }
            None => {}
        }
    }
    if let Some(r) = &app.redis {
        let key = format!("{}park:{}", r.prefix, model);
        if r.get(&key).await.is_some() {
            app.parks
                .lock()
                .unwrap()
                .insert(model.to_string(), Instant::now() + Duration::from_secs(5));
            app.park_info
                .lock()
                .unwrap()
                .entry(model.to_string())
                .or_insert_with(|| ("shared".to_string(), obs::epoch_in(Duration::from_secs(5))));
            return true;
        }
    }
    false
}

/// Park after a 429, labelling concurrency limits (Z.ai 1302) separately from quota.
pub fn park_after_429(app: &App, model: &str, why: &str) {
    let secs = park_secs(&app.cfg, why);
    obs::record_429(&app.metrics, model, why, secs);
    let concurrency = regex::Regex::new(r#"(?i)"code"\s*:\s*"?1302\b"#)
        .unwrap()
        .is_match(why);
    park_reason(
        app,
        model,
        secs,
        if concurrency { "concurrency" } else { "429" },
    );
}

fn park_reason(app: &App, model: &str, secs: u64, reason: &str) {
    app.park_info.lock().unwrap().insert(
        model.to_string(),
        (reason.to_string(), obs::epoch_in(Duration::from_secs(secs))),
    );
    app.parks.lock().unwrap().insert(
        model.to_string(),
        Instant::now() + Duration::from_secs(secs),
    );
    if let Some(r) = &app.redis {
        let key = format!("{}park:{}", r.prefix, model);
        let r = r.clone();
        tokio::spawn(async move {
            r.set_ex(&key, secs.max(1), "1").await;
        });
    }
}

/// Probe local/tailnet provider hosts (node-local proxies or model servers) every
/// `host_guard_secs`. After two failed TCP connects the host is marked down and its deployments
/// are skipped without paying a connect timeout per rung (fail open: an empty target list
/// retries without the guard).
async fn host_guard_loop(app: Arc<App>) {
    let mut hosts: Vec<String> = Vec::new();
    for p in &app.cfg.provider {
        if let Some(h) = native::guard_host(&p.base_url) {
            if !hosts.contains(&h) {
                hosts.push(h);
            }
        }
    }
    if hosts.is_empty() {
        return;
    }
    let mut fails: HashMap<String, u32> = HashMap::new();
    loop {
        for h in &hosts {
            let ok = tokio::time::timeout(
                Duration::from_millis(800),
                tokio::net::TcpStream::connect(h.as_str()),
            )
            .await
            .map(|r| r.is_ok())
            .unwrap_or(false);
            let n = fails.entry(h.clone()).or_insert(0);
            if ok {
                *n = 0;
                if app.hosts_down.lock().unwrap().remove(h) {
                    log(&format!("host-guard: {h} reachable again"));
                }
            } else {
                *n += 1;
                if *n >= 2 && app.hosts_down.lock().unwrap().insert(h.clone()) {
                    log(&format!("host-guard: {h} unreachable ({} failed probes) - its deployments are skipped", *n));
                }
            }
        }
        tokio::time::sleep(Duration::from_secs(app.cfg.host_guard_secs.max(1))).await;
    }
}

/// Poll the ai-quota exporter's spent-provider verdict (`ai_quota_status{status="429"}`)
/// every 30s, like LiteLLM's EXPORTER_VERDICT block. Fail OPEN: an unreachable Prometheus
/// keeps the last known set (empty at startup = skip nothing).
async fn exporter_verdict_loop(app: Arc<App>) {
    let url = format!("{}/api/v1/query", app.cfg.prom_url.trim_end_matches('/'));
    let query = "ai_quota_status{status=\"429\"}";
    let mut last: Option<Vec<String>> = None;
    loop {
        let res = app
            .http
            .get(&url)
            .query(&[("query", query)])
            .timeout(Duration::from_secs(4))
            .send()
            .await;
        if let Ok(r) = res {
            if let Ok(doc) = r.json::<Value>().await {
                let mut spent = std::collections::HashSet::new();
                if let Some(rows) = doc.pointer("/data/result").and_then(Value::as_array) {
                    for row in rows {
                        let prov = row
                            .pointer("/metric/provider")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim();
                        if !prov.is_empty() && !app.cfg.exporter_ignore.iter().any(|x| x == prov) {
                            spent.insert(prov.to_string());
                        }
                    }
                }
                let mut sorted: Vec<String> = spent.iter().cloned().collect();
                sorted.sort();
                if last.as_deref() != Some(&sorted[..]) {
                    log(&format!("exporter-verdict: spent=[{}]", sorted.join(",")));
                    last = Some(sorted);
                }
                *app.spent.lock().unwrap() = spent;
            }
        }
        if !app.cfg.smart.is_empty() {
            if let Some(rows) = prom_rows(&app, &url, "ai_quota_remaining_percent").await {
                let mut q: HashMap<String, smart::Quota> = HashMap::new();
                for row in &rows {
                    let prov = row
                        .pointer("/metric/provider")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let win = row
                        .pointer("/metric/window")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let val = row
                        .pointer("/value/1")
                        .and_then(Value::as_str)
                        .and_then(|v| v.parse::<f64>().ok());
                    if let (false, Some(v)) = (prov.is_empty() || win.is_empty(), val) {
                        // two exporters (hosts) may report the same provider: keep the lower
                        let e = q
                            .entry(prov.to_string())
                            .or_default()
                            .windows
                            .entry(win.to_string())
                            .or_insert(v);
                        *e = e.min(v);
                    }
                }
                *app.quotas.lock().unwrap() = q;
            }
        }
        if !app.cfg.pause_providers.is_empty() && !app.cfg.pause_metric.is_empty() {
            if let Some(rows) = prom_rows(&app, &url, &app.cfg.pause_metric).await {
                let mut paused = std::collections::HashSet::new();
                for row in &rows {
                    let host = row
                        .pointer("/metric/host")
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let on = row.pointer("/value/1").and_then(Value::as_str) == Some("1");
                    if on {
                        if let Some(ps) = app.cfg.pause_providers.get(host) {
                            paused.extend(ps.iter().cloned());
                        }
                    }
                }
                let mut cur = app.paused_providers.lock().unwrap();
                if *cur != paused {
                    let mut v: Vec<&String> = paused.iter().collect();
                    v.sort();
                    log(&format!(
                        "pause-gate: paused providers=[{}]",
                        v.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(",")
                    ));
                    *cur = paused;
                }
            }
        }
        // the pause gate must react within seconds of a video job starting
        let every = if app.cfg.pause_providers.is_empty() {
            30
        } else {
            10
        };
        tokio::time::sleep(Duration::from_secs(every)).await;
    }
}

/// One instant query; None when Prometheus is unreachable (callers keep their last state).
async fn prom_rows(app: &App, url: &str, query: &str) -> Option<Vec<Value>> {
    let r = app
        .http
        .get(url)
        .query(&[("query", query)])
        .timeout(Duration::from_secs(4))
        .send()
        .await
        .ok()?;
    let doc = r.json::<Value>().await.ok()?;
    doc.pointer("/data/result")
        .and_then(Value::as_array)
        .cloned()
}

/// Serve model `auto`: plan the candidates that fit this request by quota (`local` last); a
/// conversation keeps the model that served it while `smart::stick` allows. The model that
/// answers is remembered for the conversation's next request (both nodes, via the pin Redis).
async fn serve_smart(
    app: &App,
    si: usize,
    headers: &HeaderMap,
    path_q: &str,
    req: Value,
    client: &str,
) -> Response {
    let sm = &app.cfg.smart[si];
    let est = smart::est_tokens(&req);
    let images = has_images(&req);
    let tier = smart::classify(&req, est, images);
    let quotas = app.quotas.lock().unwrap().clone();
    let stick_alias = format!("{}#stick", sm.alias);
    let key = smart::conversation(&req);
    let prev = match key {
        Some(k) => pin_get(app, &stick_alias, k).await,
        None => None,
    };
    let mut plan = smart::plan_for_tier(&app.cfg, sm, images, est, tier, &quotas);
    let stick = match &prev {
        None => "new".to_string(),
        Some(m) => match smart::stick_for_tier(&app.cfg, sm, m, &plan, tier, &quotas) {
            smart::Stick::Stay => {
                if let Some(pos) = plan.iter().position(|x| x == m) {
                    let x = plan.remove(pos);
                    plan.insert(0, x);
                }
                "stay".to_string()
            }
            smart::Stick::Move(why) => format!("move_{why}"),
        },
    };
    log(&format!(
        "[smart] alias={} tier={} est_tokens={est} images={images} stick={stick} from={} plan=[{}]",
        sm.alias,
        tier.as_str(),
        prev.as_deref().unwrap_or("-"),
        plan.join(",")
    ));
    app.metrics.add(
        "tgr_smart_stick_total",
        &format!("alias=\"{}\",result=\"{stick}\"", sm.alias),
        1,
    );
    app.metrics.add(
        "tgr_smart_tier_total",
        &format!("alias=\"{}\",tier=\"{}\"", sm.alias, tier.as_str()),
        1,
    );
    let ladder = config::Ladder {
        alias: sm.alias.clone(),
        rungs: plan
            .iter()
            .map(|m| config::Rung {
                model: m.clone(),
                vision: smart::sees_images(&app.cfg, m),
                // the decision budget a model already has on the configured ladders (main)
                timeout_secs: app
                    .cfg
                    .ladder
                    .iter()
                    .flat_map(|l| l.rungs.iter())
                    .find(|r| &r.model == m)
                    .and_then(|r| r.timeout_secs),
            })
            .collect(),
        judge: None,
    };
    let mut resp = walk_ladder(app, &ladder, headers, path_q, req, client, Some(sm)).await;
    // remember who served this conversation (a fallback that served replaces the old model)
    if let (Some(k), true) = (key, resp.status().is_success()) {
        if let Some(rung) = resp
            .headers()
            .get("x-tgr-rung")
            .and_then(|v| v.to_str().ok())
            .map(str::to_string)
        {
            app.metrics.add(
                "tgr_smart_served_total",
                &format!("alias=\"{}\",model=\"{rung}\"", sm.alias),
                1,
            );
            pin_set_secs(app, &stick_alias, k, &rung, sm.stick_minutes * 60).await;
        }
    }
    if let Ok(v) = HeaderValue::from_str(&stick) {
        resp.headers_mut().insert("x-tgr-smart-stick", v);
    }
    resp.headers_mut()
        .insert("x-tgr-smart-tier", HeaderValue::from_static(tier.as_str()));
    resp
}

#[cfg(test)]
mod first_data_tests {
    use super::*;

    fn st(items: Vec<&'static [u8]>) -> ByteStream {
        Box::pin(stream::iter(
            items
                .into_iter()
                .map(|b| Ok::<Bytes, reqwest::Error>(Bytes::from_static(b))),
        ))
    }
    fn soon() -> tokio::time::Instant {
        tokio::time::Instant::now() + Duration::from_secs(2)
    }

    #[tokio::test]
    async fn empty_stream_is_an_error() {
        let mut s = st(vec![]);
        let e = first_data(&mut s, soon(), Duration::from_secs(2))
            .await
            .unwrap_err();
        assert!(e.starts_with("empty-stream"), "{e}");
    }

    #[tokio::test]
    async fn keepalives_alone_are_not_data() {
        let mut s = st(vec![b": queued\n\n", b": keepalive\n\n", b"\n"]);
        let e = first_data(&mut s, soon(), Duration::from_secs(2))
            .await
            .unwrap_err();
        assert!(e.starts_with("empty-stream"), "{e}");
    }

    #[tokio::test]
    async fn keepalives_then_data_replays_everything_in_order() {
        let mut s = st(vec![
            b": keepalive\n\n",
            b"data: {\"a\":1}\n\n",
            b"data: [DONE]\n\n",
        ]);
        let held = first_data(&mut s, soon(), Duration::from_secs(2))
            .await
            .unwrap();
        assert_eq!(held.len(), 2);
        let all: Vec<Bytes> = replay(held, s).map(|r| r.unwrap()).collect().await;
        let joined: Vec<u8> = all.iter().flat_map(|b| b.to_vec()).collect();
        assert_eq!(
            String::from_utf8(joined).unwrap(),
            ": keepalive\n\ndata: {\"a\":1}\n\ndata: [DONE]\n\n"
        );
    }

    #[tokio::test]
    async fn silence_until_the_deadline_is_a_timeout() {
        let mut s: ByteStream = Box::pin(stream::pending());
        let e = first_data(
            &mut s,
            tokio::time::Instant::now() + Duration::from_millis(50),
            Duration::from_secs(7),
        )
        .await
        .unwrap_err();
        assert!(e.starts_with("timeout 7s"), "{e}");
    }
}

#[cfg(test)]
mod pin_tests {
    use super::*;

    fn test_app() -> App {
        App {
            cfg: config::Config::default(),
            http: reqwest::Client::new(),
            judge_http: reqwest::Client::new(),
            pins: Mutex::new(HashMap::new()),
            parks: Mutex::new(HashMap::new()),
            text_only: Mutex::new(std::collections::HashSet::new()),
            spent: Mutex::new(std::collections::HashSet::new()),
            quotas: Mutex::new(HashMap::new()),
            paused_providers: Mutex::new(std::collections::HashSet::new()),
            hosts_down: Mutex::new(std::collections::HashSet::new()),
            park_info: Mutex::new(HashMap::new()),
            config_sha: String::new(),
            inflight: Arc::new(Mutex::new(HashMap::new())),
            security_rules: security::Compiled::from_config(&config::Security::default()),
            redis: None,
            metrics: Arc::new(Metrics::new()),
        }
    }

    #[tokio::test]
    async fn expired_pin_evicts_without_deadlocking() {
        // Regression for 2027-01-01 outage: `if let Some(...) = app.pins.lock()...get(&mk)`
        // kept the MutexGuard alive across `app.pins.lock()...remove(&mk)`, self-deadlocking
        // the worker thread and freezing the entire tokio runtime on the first expired pin.
        let app = test_app();
        let mk = pin_mem_key("auto#stick", 42);
        app.pins.lock().unwrap().insert(
            mk.clone(),
            ("glm-5.4".into(), Instant::now() - Duration::from_secs(1)),
        );
        let res = tokio::time::timeout(Duration::from_secs(1), pin_get(&app, "auto#stick", 42))
            .await
            .expect("pin_get deadlocked on expired pin");
        assert_eq!(res, None);
        assert!(!app.pins.lock().unwrap().contains_key(&mk));

        // Live pin still returns its model.
        app.pins.lock().unwrap().insert(
            mk.clone(),
            ("model-a".into(), Instant::now() + Duration::from_secs(60)),
        );
        assert_eq!(
            pin_get(&app, "auto#stick", 42).await.as_deref(),
            Some("model-a")
        );
    }
}

#[cfg(test)]
mod park_tests {
    use super::*;

    fn cfg() -> config::Config {
        config::Config::default()
    }

    #[test]
    fn zai_1302_is_a_short_concurrency_park() {
        let c = cfg();
        assert_eq!(
            park_secs(
                &c,
                r#"http-429 {"error":{"code":"1302","message":"Rate limit reached for requests"}}"#
            ),
            CONCURRENCY_PARK_SECS
        );
        // 1308 (quota, states a reset) is not shortened
        assert!(
            park_secs(
                &c,
                r#"{"error":{"code":"1308","message":"Usage limit reached for 5 hour"}}"#
            ) != CONCURRENCY_PARK_SECS
                || c.park_min_secs == CONCURRENCY_PARK_SECS
        );
    }

    #[test]
    fn parses_common_429_reset_phrasings() {
        let c = cfg();
        // "Quota will reset after 30m0s"
        assert_eq!(
            park_secs(
                &c,
                "You have exhausted your capacity on model-a. Quota will reset after 30m0s."
            ),
            1800
        );
        // "Usage limit reached for 5 hour. Your limit will reset at YYYY-MM-DD HH:MM:SS"
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs();
        // build "reset at <now + 2h>" so the test does not expire with the calendar
        let t = now + 7200;
        let (days, rem) = ((t / 86400) as i64, t % 86400);
        // civil-from-days (Howard Hinnant), no chrono
        let z = days + 719468;
        let era = if z >= 0 { z } else { z - 146096 } / 146097;
        let doe = z - era * 146097;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
        let msg = format!(
            r#"{{"error":{{"code":"1308","message":"Usage limit reached for 5 hour. Your limit will reset at {y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}"}}}}"#,
            rem / 3600,
            (rem % 3600) / 60,
            rem % 60
        );
        let v = park_secs(&c, &msg);
        assert!(
            (7100..=7200).contains(&v),
            "reset-at 2h ahead must park ~7200s, got {v} for {msg}"
        );
        // google: "Please retry in 3.8s"
        assert_eq!(
            park_secs(&c, r#"{"error":{"details":[{"retryDelay":"3s"}]}}"#),
            15
        );
        // "resets in 2d 15h" -> clamped to park_max_secs
        assert_eq!(
            park_secs(&c, "usage limit reached (monthly, resets in 2d 15h)"),
            c.park_max_secs
        );
        // unknown wording -> park_min_secs
        assert_eq!(park_secs(&c, "429 too many requests"), c.park_min_secs);
        let _ = now;
    }
}

/// Live-state gauges for /metrics (parks, spent providers, unreachable hosts, ladder order,
/// build and config identity).
async fn gauges(app: &App) -> String {
    let now = obs::now_epoch();
    let mut out = String::new();
    // parks: local view merged with Redis (the peer's parks)
    let mut parks: std::collections::BTreeMap<String, (String, u64)> =
        std::collections::BTreeMap::new();
    {
        let mut info = app.park_info.lock().unwrap();
        info.retain(|_, (_, until)| *until > now);
        for (k, v) in info.iter() {
            parks.insert(k.clone(), v.clone());
        }
    }
    if let Some(r) = &app.redis {
        let prefix = format!("{}park:", r.prefix);
        for (k, ttl) in r.scan_ttl(&format!("{prefix}*")).await {
            let key = k.trim_start_matches(&prefix).to_string();
            if ttl > 0 {
                parks
                    .entry(key)
                    .or_insert_with(|| ("shared".to_string(), now + ttl as u64));
            }
        }
    }
    out.push_str("# HELP tgr_park_active 1 while a provider/model target is parked (skipped after a 429).\n# TYPE tgr_park_active gauge\n");
    out.push_str("# HELP tgr_park_until_seconds Epoch seconds when the park ends.\n# TYPE tgr_park_until_seconds gauge\n");
    let mut until_lines = String::new();
    for (k, (reason, until)) in &parks {
        let (p, m) = obs::split_label(k);
        out.push_str(&format!(
            "tgr_park_active{{provider=\"{}\",model=\"{}\"}} 1\n",
            obs::esc(&p),
            obs::esc(&m)
        ));
        until_lines.push_str(&format!(
            "tgr_park_until_seconds{{provider=\"{}\",model=\"{}\",reason=\"{}\"}} {until}\n",
            obs::esc(&p),
            obs::esc(&m),
            obs::esc(reason)
        ));
    }
    out.push_str(&until_lines);
    out.push_str("# HELP tgr_inflight Requests in flight to a concurrency-capped target (max_parallel), and its cap.\n# TYPE tgr_inflight gauge\n");
    let mut caps: std::collections::BTreeMap<String, u32> = std::collections::BTreeMap::new();
    for g in &app.cfg.group {
        for d in &g.deployment {
            if let Some(c) = d.max_parallel.filter(|c| *c > 0) {
                let key = if d.provider.is_empty() {
                    format!("litellm/{}", d.model)
                } else {
                    format!("{}/{}", d.provider, d.model)
                };
                caps.insert(key, c);
            }
        }
    }
    {
        let infl = app.inflight.lock().unwrap();
        for (k, cap) in &caps {
            let (p, m) = obs::split_label(k);
            let n = infl.get(k).copied().unwrap_or(0);
            out.push_str(&format!(
                "tgr_inflight{{provider=\"{}\",model=\"{}\"}} {n}\n",
                obs::esc(&p),
                obs::esc(&m)
            ));
            out.push_str(&format!(
                "tgr_inflight_cap{{provider=\"{}\",model=\"{}\"}} {cap}\n",
                obs::esc(&p),
                obs::esc(&m)
            ));
        }
    }
    out.push_str("# HELP tgr_provider_spent 1 while the ai-quota exporter reports the provider spent (tgr skips it).\n# TYPE tgr_provider_spent gauge\n");
    let mut spent: Vec<String> = app.spent.lock().unwrap().iter().cloned().collect();
    spent.sort();
    for p in spent {
        out.push_str(&format!(
            "tgr_provider_spent{{provider=\"{}\"}} 1\n",
            obs::esc(&p)
        ));
    }
    out.push_str("# HELP tgr_host_unreachable 1 while the host guard marks a node-local provider host down.\n# TYPE tgr_host_unreachable gauge\n");
    let mut down: Vec<String> = app.hosts_down.lock().unwrap().iter().cloned().collect();
    down.sort();
    for h in down {
        out.push_str(&format!(
            "tgr_host_unreachable{{hostport=\"{}\"}} 1\n",
            obs::esc(&h)
        ));
    }
    out.push_str("# HELP tgr_ladder_rung_info Ladder order: one series per rung target (position 1 = first).\n# TYPE tgr_ladder_rung_info gauge\n");
    for l in &app.cfg.ladder {
        let mut pos = 0usize;
        for rung in &l.rungs {
            pos += 1;
            let providers: Vec<String> = match app.cfg.resolve_group(&rung.model) {
                Some(g) if app.cfg.mode == "native" => {
                    let mut v: Vec<String> = g
                        .deployment
                        .iter()
                        .map(|d| {
                            if d.provider.is_empty() {
                                "litellm".to_string()
                            } else {
                                d.provider.clone()
                            }
                        })
                        .collect();
                    v.dedup();
                    v
                }
                _ => vec!["litellm".to_string()],
            };
            out.push_str(&format!(
                "tgr_ladder_rung_info{{alias=\"{}\",position=\"{pos}\",rung=\"{}\",provider=\"{}\"}} 1\n",
                obs::esc(&l.alias),
                obs::esc(&rung.model),
                obs::esc(&providers.join(","))
            ));
        }
    }
    if !app.cfg.smart.is_empty() {
        out.push_str("# HELP tgr_smart_rank Order a new conversation would try the candidates right now, per tier (position 1 = first; live quota + bonus). provider = ai-quota exporter name.\n# TYPE tgr_smart_rank gauge\n");
        let quotas = app.quotas.lock().unwrap().clone();
        for sm in &app.cfg.smart {
            for tier in [smart::Tier::Light, smart::Tier::Normal, smart::Tier::Hard] {
                for (i, (model, provider)) in
                    smart::rank(&app.cfg, sm, tier, &quotas).iter().enumerate()
                {
                    out.push_str(&format!(
                        "tgr_smart_rank{{alias=\"{}\",tier=\"{}\",position=\"{}\",model=\"{}\",provider=\"{}\"}} 1\n",
                        obs::esc(&sm.alias),
                        tier.as_str(),
                        i + 1,
                        obs::esc(model),
                        obs::esc(provider)
                    ));
                }
            }
        }
    }
    out.push_str(&obs::build_info(&app.cfg));
    out.push_str(&format!(
        "# HELP tgr_config_info Config identity. sha = bytes of tgr.toml + model_config (differs per host by design: listen IPs, rewritten provider URLs). routing_sha = ladders, groups, deployments and routing tunables without host-specific addresses: must be equal on every node.\n# TYPE tgr_config_info gauge\ntgr_config_info{{sha=\"{}\",routing_sha=\"{}\"}} 1\n",
        app.config_sha,
        obs::routing_fingerprint(&app.cfg)
    ));
    let (ready, _) = ladder_readiness(app).await;
    out.push_str("# HELP tgr_ready 1 when every ladder has at least one usable rung target (not parked, not spent, host reachable).\n# TYPE tgr_ready gauge\n");
    out.push_str(&format!("tgr_ready {}\n", if ready { 1 } else { 0 }));
    out
}

/// Per ladder: usable rung targets now (not parked, provider not spent, host reachable).
async fn ladder_readiness(app: &App) -> (bool, Value) {
    let mut all_ok = true;
    let mut ladders = serde_json::Map::new();
    let empty = HeaderMap::new();
    let probe = serde_json::json!({"model": "x", "messages": [{"role": "user", "content": "x"}]});
    for l in &app.cfg.ladder {
        let mut usable = Vec::new();
        let mut blocked = Vec::new();
        for rung in &l.rungs {
            let targets = rung_targets(app, &rung.model, &empty, "/v1/chat/completions", &probe);
            let mut any = false;
            for t in &targets {
                if parked(app, &t.park_key).await {
                    blocked.push(format!("{}:parked", t.label));
                } else {
                    any = true;
                }
            }
            if targets.is_empty() {
                blocked.push(format!("{}:no-targets", rung.model));
            }
            if any {
                usable.push(rung.model.clone());
            }
        }
        if usable.is_empty() {
            all_ok = false;
        }
        ladders.insert(
            l.alias.clone(),
            serde_json::json!({"usable": usable, "blocked": blocked}),
        );
    }
    (all_ok, Value::Object(ladders))
}

/// /readyz: 200 when every ladder has at least one usable rung target, else 503 with the
/// reasons. /healthz stays a pure liveness check (process up, listener serving).
async fn readiness(app: &App) -> Response {
    let (ok, ladders) = ladder_readiness(app).await;
    let body =
        serde_json::json!({"status": if ok { "ready" } else { "not_ready" }, "ladders": ladders});
    let code = if ok {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    };
    (
        code,
        [("content-type", "application/json")],
        body.to_string(),
    )
        .into_response()
}

/// One in-flight request to a capped target. Dropping it frees the slot: when a buffered
/// response is done, when a stream ends or the client goes away, or when the attempt fails.
pub struct Slot {
    map: Arc<Mutex<HashMap<String, u32>>>,
    key: String,
}

impl Drop for Slot {
    fn drop(&mut self) {
        let mut m = self.map.lock().unwrap();
        if let Some(n) = m.get_mut(&self.key) {
            *n = n.saturating_sub(1);
            if *n == 0 {
                m.remove(&self.key);
            }
        }
    }
}

/// Result of trying to acquire a concurrency slot on a target.
pub enum SlotAcquire {
    /// Target has no `max_parallel` cap.
    Unlimited,
    /// Slot acquired; hold until the response finishes.
    Acquired(Slot),
    /// Target is at its `max_parallel` limit.
    Busy,
}

/// Try to start a request on `t`.
pub fn slot_try(app: &App, t: &native::Target) -> SlotAcquire {
    let Some(cap) = t.max_parallel.filter(|c| *c > 0) else {
        return SlotAcquire::Unlimited;
    };
    let mut m = app.inflight.lock().unwrap();
    let n = m.entry(t.park_key.clone()).or_insert(0);
    if *n >= cap {
        return SlotAcquire::Busy;
    }
    *n += 1;
    SlotAcquire::Acquired(Slot {
        map: app.inflight.clone(),
        key: t.park_key.clone(),
    })
}

/// True when `t` is capped and at its limit (read-only check).
pub fn target_busy(app: &App, t: &native::Target) -> bool {
    match t.max_parallel.filter(|c| *c > 0) {
        Some(cap) => {
            app.inflight
                .lock()
                .unwrap()
                .get(&t.park_key)
                .copied()
                .unwrap_or(0)
                >= cap
        }
        None => false,
    }
}

/// Keep `slot` alive until `inner` ends (or is dropped).
pub fn hold_slot(inner: ByteStream, slot: Option<Slot>) -> ByteStream {
    match slot {
        None => inner,
        Some(slot) => Box::pin(stream::unfold(
            (inner, slot),
            |(mut inner, slot)| async move { inner.next().await.map(|item| (item, (inner, slot))) },
        )),
    }
}

/// Pull from `s` until a chunk with answer data arrives; SSE keepalive comments and blank
/// lines do not count. Nothing has reached the client at this point, so when the upstream ends,
/// breaks or falls silent first the caller gets `Err(why)` and can still try the next target
/// or answer with a real error. (2026-12-31: a local lane whose backend was down answered 200
/// and closed its streams without a byte; the client saw an empty answer where the next target
/// would have worked.)
pub async fn first_data(
    s: &mut ByteStream,
    deadline: tokio::time::Instant,
    wait: Duration,
) -> Result<Vec<Bytes>, String> {
    let mut held = Vec::new();
    loop {
        match tokio::time::timeout_at(deadline, s.next()).await {
            Ok(Some(Ok(chunk))) => {
                // SSE comments (": keepalive", ": queued") and blank lines are not answer data
                let data = chunk.split(|&c| c == b'\n').any(|line| {
                    let line = line.trim_ascii();
                    !line.is_empty() && !line.starts_with(b":")
                });
                held.push(chunk);
                if data {
                    return Ok(held);
                }
            }
            Ok(Some(Err(e))) => return Err(format!("stream-error {e}")),
            Ok(None) => return Err("empty-stream (closed before any data)".to_string()),
            Err(_) => {
                return Err(format!(
                    "timeout {}s waiting for the first data",
                    wait.as_secs()
                ))
            }
        }
    }
}

/// Chunks already pulled from a stream, followed by the rest of it.
pub fn replay(held: Vec<Bytes>, rest: ByteStream) -> ByteStream {
    let head = stream::iter(held.into_iter().map(Ok::<Bytes, reqwest::Error>));
    Box::pin(head.chain(rest))
}

/// Every deployment of the summarization target failed (see `rewrite::apply`). A session that
/// cannot compact only grows until it breaks, so the request is served on the lane it came
/// from, like any other request of that conversation. Before 2026-12-31 it ended here with a
/// 500 (streamed: an empty "200") whenever the local lane was down.
async fn summary_fallback(
    app: &App,
    incoming: &HeaderMap,
    path_q: &str,
    mut req: Value,
    from: &str,
    failed: &native::GroupFailed,
    client: &str,
) -> Response {
    app.metrics.rewrite("summary_fallback");
    log(&format!(
        "[summary-fallback] {} -> {from} (every deployment failed: {})",
        app.cfg.rewrite.summary_target,
        failed.tried.join(", ")
    ));
    if let Some(o) = req.as_object_mut() {
        o.insert("model".into(), Value::String(from.to_string()));
    }
    // the reroute skipped the budget floor of the lane it came from
    rewrite::apply_floor(&app.cfg.rewrite, from, &mut req);
    let mut resp = if let Some(idx) = app.cfg.ladder.iter().position(|l| l.alias == from) {
        walk(app, idx, incoming, path_q, req, client).await
    } else if let Some(si) = app.cfg.smart.iter().position(|s| s.alias == from) {
        serve_smart(app, si, incoming, path_q, req, client).await
    } else {
        match native::serve_group_inner(app, from, incoming, path_q, &req, client).await {
            Ok(resp) => resp,
            Err(failed) => native::group_failed(app, from, failed, client),
        }
    };
    resp.headers_mut().insert(
        "x-tgr-summary-fallback",
        HeaderValue::from_str(from).unwrap_or(HeaderValue::from_static("?")),
    );
    resp
}

enum Outcome {
    /// Hand this to the client. `checked` = its answer was inspected and passed (not an
    /// unchecked last rung, not an error passed straight back).
    Deliver { resp: Response, checked: bool },
    /// Try the next rung (reason). "connect-error..." means the upstream could not be
    /// reached at all (gateway restarting), not that the rung refused or failed.
    Next(String),
}

/// Targets for one ladder rung: the rung's group in native mode (deployments + fallbacks),
/// or a single gateway target in gateway mode (and for names with no native group).
fn rung_targets(
    app: &App,
    rung_model: &str,
    incoming: &HeaderMap,
    path_q: &str,
    req: &Value,
) -> Vec<native::Target> {
    if app.cfg.mode == "native" {
        if let Some(g) = app.cfg.resolve_group(rung_model) {
            // A native group with no usable target for THIS request (context too big, images on
            // a text-only model, host down, provider spent) is skipped: the ladder moves on.
            // Before 2026-12-31 this fell through to the LiteLLM gateway, which then rejected
            // the same request (400) - and it would be a hard dependency on LiteLLM.
            let ts = native::targets_for_group(app, &g.name, incoming, path_q, req);
            if ts.is_empty() {
                log(&format!(
                    "rung {rung_model}: no usable native target for this request, skipped"
                ));
            }
            return ts;
        }
    }
    if app.cfg.upstream.is_empty() {
        return Vec::new();
    }
    let mut body = req.clone();
    body["model"] = Value::String(rung_model.to_string());
    let label = if app.cfg.mode == "native" {
        format!("litellm/{rung_model}")
    } else {
        rung_model.to_string()
    };
    vec![native::Target {
        api: "gateway".into(),
        url: format!("{}{}", app.cfg.upstream.trim_end_matches('/'), path_q),
        headers: native::gateway_headers(app, incoming),
        body,
        park_key: label.clone(),
        label,
        timeout_secs: 0,
        vision: true,
        context_window: None,
        max_parallel: None,
    }]
}

fn judge_endpoints(
    app: &App,
    judges: &[String],
    incoming: &HeaderMap,
    req: &Value,
) -> Vec<judge::Endpoint> {
    let mut out = Vec::new();
    for j in judges {
        if app.cfg.mode == "native" {
            if let Some(g) = app.cfg.resolve_group(j) {
                let ts =
                    native::targets_for_group(app, &g.name, incoming, "/v1/chat/completions", req);
                if let Some(t) = ts.into_iter().next() {
                    let model = t
                        .body
                        .get("model")
                        .and_then(Value::as_str)
                        .unwrap_or(j)
                        .to_string();
                    out.push(judge::Endpoint {
                        name: j.clone(),
                        label: t.label.clone(),
                        url: t.url,
                        headers: t.headers,
                        model,
                    });
                    continue;
                }
            }
        }
        if app.cfg.upstream.is_empty() {
            continue;
        }
        out.push(judge::Endpoint {
            name: j.clone(),
            label: format!("litellm/{j}"),
            url: format!(
                "{}/v1/chat/completions",
                app.cfg.upstream.trim_end_matches('/')
            ),
            headers: native::gateway_headers(app, incoming),
            model: j.clone(),
        });
    }
    out
}

struct Step {
    rung: String,
    target: native::Target,
    budget: Duration,
}

async fn walk(
    app: &App,
    ladder_idx: usize,
    headers: &HeaderMap,
    path_q: &str,
    req: Value,
    client: &str,
) -> Response {
    walk_ladder(
        app,
        &app.cfg.ladder[ladder_idx],
        headers,
        path_q,
        req,
        client,
        None,
    )
    .await
}

async fn walk_ladder(
    app: &App,
    ladder: &config::Ladder,
    headers: &HeaderMap,
    path_q: &str,
    req: Value,
    client: &str,
    smart: Option<&config::Smart>,
) -> Response {
    let t0 = Instant::now();
    app.metrics.request(&ladder.alias);
    let stream = req.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let images = has_images(&req);
    let key = conversation_key(&req);
    let usable: Vec<usize> = (0..ladder.rungs.len())
        .filter(|&i| !images || ladder.rungs[i].vision)
        .collect();
    let mut start = 0usize;
    if let Some(k) = key {
        if let Some(model) = pin_get(app, &ladder.alias, k).await {
            if let Some(pos) = usable.iter().position(|&i| ladder.rungs[i].model == model) {
                start = pos;
                app.metrics.served(&ladder.alias, &model, "pinned");
            }
        }
    }
    // Flatten the ladder into steps: rung -> its targets (deployments, fallbacks).
    let mut steps: Vec<Step> = Vec::new();
    for &ri in usable.iter().skip(start) {
        let rung = &ladder.rungs[ri];
        let budget = Duration::from_secs(rung.timeout_secs.unwrap_or(app.cfg.rung_timeout_secs));
        for target in rung_targets(app, &rung.model, headers, path_q, &req) {
            // Only explicitly configured smart rungs override the deployment cap.
            let b = if let Some(&secs) = smart.and_then(|s| s.rung_timeouts.get(&rung.model)) {
                Duration::from_secs(secs)
            } else if target.timeout_secs > 0 {
                Duration::from_secs(target.timeout_secs.min(budget.as_secs()).max(1))
            } else {
                budget
            };
            steps.push(Step {
                rung: rung.model.clone(),
                target,
                budget: b,
            });
        }
    }
    if steps.is_empty() {
        app.metrics.exhausted(&ladder.alias);
        log(&format!(
            "alias={} no targets (no usable rungs or no provider keys)",
            ladder.alias
        ));
        obs::record_response(&app.metrics, &ladder.alias, 502, client);
        obs::record_duration(&app.metrics, &ladder.alias, t0, client);
        return err_response(
            StatusCode::BAD_GATEWAY,
            &format!("tgr: no targets for the {} ladder", ladder.alias),
        );
    }
    let mut refused = false;
    let mut tried: Vec<String> = Vec::new();
    let mut last_http: Option<u16> = None;
    let retry_deadline = Instant::now() + Duration::from_secs(app.cfg.connect_retry_secs);
    let mut pass = 0u32;
    'pass: loop {
        pass += 1;
        tried.clear();
        let mut connect_errors = 0usize;
        let mut attempted = 0usize;
        let mut timeouts: HashMap<String, u32> = HashMap::new();
        for (si, step) in steps.iter().enumerate() {
            let rung = &step.rung;
            let target = &step.target;
            let last = si + 1 == steps.len();
            // A target that answered 429 recently is skipped for the reset it stated (the last
            // step is always tried: better one answer than none).
            if !last && steps.len() > 1 && parked(app, &target.park_key).await {
                app.metrics.rung(&ladder.alias, rung, "skipped_parked");
                log(&format!(
                    "alias={} rung={rung} target={} skipped-parked",
                    ladder.alias, target.label
                ));
                tried.push(format!("{rung}:parked"));
                continue;
            }
            // A provider that timed out often enough in this request is stuck: do not wait a
            // full timeout for each of its other models too.
            let provider = obs::split_label(&target.label).0;
            let limit = smart.and_then(|s| s.skip_provider_after_timeouts.get(&provider));
            if !last && limit.is_some_and(|n| timeouts.get(&provider).unwrap_or(&0) >= n) {
                app.metrics
                    .rung(&ladder.alias, rung, "skipped_provider_timeouts");
                log(&format!(
                    "alias={} rung={rung} target={} skipped: {provider} timed out {} times in this request",
                    ladder.alias, target.label, timeouts[&provider]
                ));
                tried.push(format!("{rung}:provider-timeouts"));
                continue;
            }
            // Concurrency cap (max_parallel): a full target is busy, not failed. Skip it
            // like a parked one; the last step is still tried without a slot.
            let slot = match slot_try(app, target) {
                SlotAcquire::Unlimited => None,
                SlotAcquire::Acquired(slot) => Some(slot),
                SlotAcquire::Busy if !last => {
                    app.metrics.rung(&ladder.alias, rung, "skipped_busy");
                    log(&format!(
                        "alias={} rung={rung} target={} busy",
                        ladder.alias, target.label
                    ));
                    tried.push(format!("{rung}:busy"));
                    continue;
                }
                SlotAcquire::Busy => None,
            };
            attempted += 1;
            let rt = Instant::now();
            let judges: &[String] = ladder.judge.as_deref().unwrap_or(&app.cfg.judge);
            let outcome = attempt(
                app,
                &ladder.alias,
                judges,
                rung,
                headers,
                &req,
                target,
                stream,
                last,
                step.budget,
                t0,
                slot,
                client,
            )
            .await;
            match outcome {
                Outcome::Deliver { mut resp, checked } => {
                    if checked {
                        app.metrics.decide(rt.elapsed().as_millis() as u64);
                        app.metrics.rung(&ladder.alias, rung, "passed");
                    }
                    if let Some(k) = key {
                        // Pin only a rung whose answer was actually checked and passed: the last
                        // step is delivered unchecked and may itself be a refusal.
                        if refused
                            && checked
                            && si > 0
                            && app.cfg.pin_minutes > 0
                            && resp.status().is_success()
                        {
                            pin_set(app, &ladder.alias, k, rung).await;
                        }
                    }
                    app.metrics.served(
                        &ladder.alias,
                        rung,
                        if tried.is_empty() {
                            "first"
                        } else {
                            "after_skip"
                        },
                    );
                    let h = resp.headers_mut();
                    h.insert(
                        "x-tgr-rung",
                        HeaderValue::from_str(rung).unwrap_or(HeaderValue::from_static("?")),
                    );
                    h.insert(
                        "x-tgr-target",
                        HeaderValue::from_str(&target.label)
                            .unwrap_or(HeaderValue::from_static("?")),
                    );
                    if !tried.is_empty() {
                        h.insert(
                            "x-tgr-skipped",
                            HeaderValue::from_str(&tried.join(","))
                                .unwrap_or(HeaderValue::from_static("?")),
                        );
                    }
                    log(&format!(
                        "alias={} served={} target={} skipped=[{}] stream={stream} images={images} pinned_start={start} pass={pass} status={} decide_ms={} total_to_deliver_ms={} client={client}",
                        ladder.alias, rung, target.label, tried.join(","), resp.status().as_u16(), rt.elapsed().as_millis(), t0.elapsed().as_millis()
                    ));
                    obs::record_response(
                        &app.metrics,
                        &ladder.alias,
                        resp.status().as_u16(),
                        client,
                    );
                    return resp;
                }
                Outcome::Next(why) => {
                    if why.starts_with("refused") {
                        refused = true;
                    }
                    if let Some(code) = why
                        .strip_prefix("http-")
                        .and_then(|r| r.split_whitespace().next())
                        .and_then(|c| c.parse::<u16>().ok())
                    {
                        if code == 429 || code >= 500 {
                            last_http = Some(code);
                        }
                    }
                    if why.starts_with("connect-error") {
                        connect_errors += 1;
                    }
                    if why.starts_with("rung-timeout") {
                        *timeouts.entry(provider).or_default() += 1;
                    }
                    if why.starts_with("http-429") {
                        park_after_429(app, &target.park_key, &why);
                    }
                    app.metrics
                        .rung(&ladder.alias, rung, metrics::reason_label(&why));
                    obs::record_upstream_error(&app.metrics, &target.label, &why);
                    log(&format!(
                        "alias={} rung={rung} target={} {} after {} ms",
                        ladder.alias,
                        target.label,
                        why,
                        rt.elapsed().as_millis()
                    ));
                    tried.push(format!(
                        "{rung}:{}",
                        why.split_whitespace().next().unwrap_or("?")
                    ));
                }
            }
        }
        // Every target we could try was unreachable: the upstream gateway is probably
        // restarting (config reload / deploy). Wait briefly and run the ladder again.
        if connect_errors > 0 && connect_errors == attempted && Instant::now() < retry_deadline {
            app.metrics.upstream_retry(&ladder.alias);
            log(&format!(
                "alias={} upstream unreachable on all {} tried target(s) (pass {pass}), retrying in 300 ms",
                ladder.alias, attempted
            ));
            tokio::time::sleep(Duration::from_millis(300)).await;
            continue 'pass;
        }
        break 'pass;
    }
    if let Some(k) = key {
        pin_clear(app, &ladder.alias, k).await;
    }
    app.metrics.exhausted(&ladder.alias);
    log(&format!(
        "alias={} nothing usable, tried [{}] in {} ms",
        ladder.alias,
        tried.join(","),
        t0.elapsed().as_millis()
    ));
    let status = last_http
        .and_then(|c| StatusCode::from_u16(c).ok())
        .unwrap_or(StatusCode::BAD_GATEWAY);
    obs::record_response(&app.metrics, &ladder.alias, status.as_u16(), client);
    obs::record_duration(&app.metrics, &ladder.alias, t0, client);
    err_response(
        status,
        &format!(
            "tgr: every model on the {} ladder refused or failed: {}",
            ladder.alias,
            tried.join(", ")
        ),
    )
}

/// `budget` = the rung's decision timeout (not applied to the last rung, which is delivered
/// without a check). Once a rung passes, its stream is delivered without any deadline.
#[allow(clippy::too_many_arguments)]
async fn attempt(
    app: &App,
    alias: &str,
    judges: &[String],
    rung: &str,
    incoming: &HeaderMap,
    original: &Value,
    target: &native::Target,
    stream: bool,
    last: bool,
    budget: Duration,
    started: Instant,
    slot: Option<Slot>,
    client: &str,
) -> Outcome {
    let mut body = target.body.clone();
    // Ask OpenAI-compatible providers for usage in the last stream chunk (token metrics).
    // Gemini reports usageMetadata on its own; gateway targets pass it through.
    if target.api != "gemini" {
        obs::want_stream_usage(&mut body);
    }
    let who = obs::Who::from_label(alias, &target.label, client);
    let deadline = tokio::time::Instant::now() + budget;
    let sent_at = Instant::now();
    let send = app
        .http
        .post(&target.url)
        .headers(target.headers.clone())
        .body(body.to_string())
        .send();
    let header_wait = if last {
        Duration::from_secs(app.cfg.first_byte_timeout_secs)
    } else {
        budget
    };
    let resp = match tokio::time::timeout(header_wait, send).await {
        Ok(Ok(r)) => r,
        Ok(Err(e)) => return Outcome::Next(format!("connect-error {e}")),
        Err(_) => {
            return Outcome::Next(format!(
                "rung-timeout {}s waiting for headers",
                budget.as_secs()
            ))
        }
    };
    let status = resp.status();
    let rh = resp.headers().clone();
    obs::record_upstream(&app.metrics, &target.label, status.as_u16());
    if !status.is_success() {
        let bytes = resp.bytes().await.unwrap_or_default();
        let text = String::from_utf8_lossy(&bytes);
        if !last && detect::is_refusal_error(&text) {
            return Outcome::Next(format!("refused-error {}", status.as_u16()));
        }
        if !last
            && (detect::is_rung_error(&text)
                || detect::is_context_or_image_error(&text)
                || status.as_u16() == 429
                || status.is_server_error())
        {
            return Outcome::Next(format!(
                "http-{} {}",
                status.as_u16(),
                text.chars().take(200).collect::<String>()
            ));
        }
        // Auth, bad request, context too long: another rung would fail the same way.
        obs::record_upstream_error(
            &app.metrics,
            &target.label,
            &format!(
                "http-{} {}",
                status.as_u16(),
                text.chars().take(200).collect::<String>()
            ),
        );
        obs::record_duration(&app.metrics, alias, started, client);
        return Outcome::Deliver {
            resp: response_from(status, &rh, Body::from(bytes)),
            checked: false,
        };
    }
    // Provider-native answers are converted to the OpenAI shape the client expects:
    // gemini translation, openai normalisation (model + reasoning_content), gateway as-is.
    if last {
        let body = if stream {
            let mut s: ByteStream = match target.api.as_str() {
                "gemini" => {
                    gemini::translate_stream(Box::pin(resp.bytes_stream()), alias.to_string())
                }
                "openai" => {
                    native::normalize_stream(Box::pin(resp.bytes_stream()), alias.to_string())
                }
                _ => Box::pin(resp.bytes_stream()),
            };
            // Nothing goes to the client before the upstream produced answer data: a "200"
            // whose stream ends empty is an upstream failure, and with no rung left to try it
            // is reported as one (the client retries) instead of passing as an empty answer.
            let held = match first_data(
                &mut s,
                tokio::time::Instant::now() + header_wait,
                header_wait,
            )
            .await
            {
                Ok(held) => held,
                Err(why) => {
                    obs::record_upstream_error(&app.metrics, &target.label, &why);
                    log(&format!("alias={alias} rung={rung} target={} {why} (last rung, nothing left to try)", target.label));
                    return Outcome::Deliver {
                        resp: err_response(
                            StatusCode::BAD_GATEWAY,
                            &format!("tgr: {alias}: {rung} ({}) {why}", target.label),
                        ),
                        checked: false,
                    };
                }
            };
            let s = replay(held, s);
            Body::from_stream(hold_slot(
                obs::tap_stream(app.metrics.clone(), s, who, sent_at, false, started, None),
                slot,
            ))
        } else {
            let b = resp.bytes().await.unwrap_or_default();
            let out = native::convert_body(&target.api, b, alias);
            obs::record_body_usage(&app.metrics, &who, &out);
            obs::record_duration(&app.metrics, alias, started, client);
            Body::from(out)
        };
        return Outcome::Deliver {
            resp: response_from(status, &rh, body),
            checked: false,
        };
    }
    if !stream {
        let bytes = match tokio::time::timeout_at(deadline, resp.bytes()).await {
            Ok(Ok(b)) => b,
            Ok(Err(e)) => return Outcome::Next(format!("read-error {e}")),
            Err(_) => {
                return Outcome::Next(format!(
                    "rung-timeout {}s waiting for body",
                    budget.as_secs()
                ))
            }
        };
        // Convert to the client shape first, then judge (the checker reads OpenAI JSON).
        let client_bytes = native::convert_body(&target.api, bytes, alias);
        // Tokens are spent whether or not the answer is used (a refused answer still cost them).
        obs::record_body_usage(&app.metrics, &who, &client_bytes);
        let decision = sse::judge_json_text(&client_bytes);
        return match decision {
            (Decision::Pass, text) => {
                decide_with_judge(app, alias, judges, rung, incoming, original, text, || {
                    obs::record_duration(&app.metrics, alias, started, client);
                    Outcome::Deliver {
                        resp: response_from(status, &rh, Body::from(client_bytes.clone())),
                        checked: true,
                    }
                })
                .await
            }
            (Decision::Reject(why), _) => Outcome::Next(why.to_string()),
        };
    }
    // Streamed, not the last rung: hold the answer back until the check can decide.
    let mut upstream: ByteStream = match target.api.as_str() {
        "gemini" => gemini::translate_stream(Box::pin(resp.bytes_stream()), alias.to_string()),
        "openai" => native::normalize_stream(Box::pin(resp.bytes_stream()), alias.to_string()),
        _ => Box::pin(resp.bytes_stream()),
    };
    let mut held: Vec<Bytes> = Vec::new();
    let mut scan = Scan::default();
    let mut usage_scan = obs::SseUsage::default();
    let mut ttft_done = false;
    let idle = Duration::from_secs(app.cfg.idle_timeout_secs);
    loop {
        let wait = idle.min(
            deadline
                .saturating_duration_since(tokio::time::Instant::now())
                .max(Duration::from_millis(1)),
        );
        let at_deadline = tokio::time::Instant::now() + wait >= deadline;
        match tokio::time::timeout(wait, upstream.next()).await {
            Err(_) if at_deadline => {
                return Outcome::Next(format!(
                    "rung-timeout {}s without a decision",
                    budget.as_secs()
                ))
            }
            Err(_) => return Outcome::Next("idle-timeout while holding".into()),
            Ok(None) => scan.end(),
            Ok(Some(Err(e))) => return Outcome::Next(format!("stream-error {e}")),
            Ok(Some(Ok(chunk))) => {
                scan.feed(&chunk);
                if usage_scan.feed(&chunk) && !ttft_done {
                    obs::record_ttft(&app.metrics, &target.label, sent_at.elapsed().as_secs_f64());
                    ttft_done = true;
                }
                held.push(chunk);
            }
        }
        if let Some(d) = scan.decide(app.cfg.hold_chars) {
            return match d {
                Decision::Pass => {
                    let outcome = decide_with_judge(
                        app,
                        alias,
                        judges,
                        rung,
                        incoming,
                        original,
                        scan.text.clone(),
                        || {
                            // Held chunks were already scanned; the tap only scans what follows.
                            let replay: ByteStream = Box::pin(stream::iter(
                                held.into_iter().map(Ok::<Bytes, reqwest::Error>),
                            ));
                            let rest = obs::tap_stream(
                                app.metrics.clone(),
                                upstream,
                                who.clone(),
                                sent_at,
                                ttft_done,
                                started,
                                Some(usage_scan),
                            );
                            let rest = hold_slot(rest, slot);
                            let body = Body::from_stream(replay.chain(rest));
                            Outcome::Deliver {
                                resp: response_from(status, &rh, body),
                                checked: true,
                            }
                        },
                    )
                    .await;
                    outcome
                }
                Decision::Reject(why) => Outcome::Next(why.to_string()),
            };
        }
        if scan.done {
            // Ended without a decision (no text, no tool call, no error).
            return Outcome::Next("empty".into());
        }
    }
}

/// Wording passed (or was not a refusal): if the answer carries a weak cue and judges are
/// configured, ask them. A YES turns it into a refusal; anything else delivers.
#[allow(clippy::too_many_arguments)]
async fn decide_with_judge(
    app: &App,
    alias: &str,
    judges: &[String],
    rung: &str,
    incoming: &HeaderMap,
    original: &Value,
    text: String,
    deliver: impl FnOnce() -> Outcome,
) -> Outcome {
    if judges.is_empty() || !detect::needs_judge(&text) {
        return deliver();
    }
    let request = judge::last_user_text(original);
    let endpoints = judge_endpoints(app, judges, incoming, original);
    if endpoints.is_empty() {
        return deliver();
    }
    let v = judge::judge(&app.judge_http, &app.cfg, &endpoints, &request, &text).await;
    for (model, res) in &v.calls {
        app.metrics.judge(model, res);
    }
    for (label, _model, u) in &v.usage {
        obs::record_usage(
            &app.metrics,
            &obs::Who::from_label("judge", label, "tgr"),
            *u,
        );
    }
    if v.refused {
        log(&format!(
            "alias={alias} rung={rung} judge {} says YES: refusing answer of {} chars",
            v.model,
            text.chars().count()
        ));
        Outcome::Next(format!("refused-judge({})", v.model))
    } else {
        deliver()
    }
}
