//! Web search endpoints (`/v1/search/brave-search`, `/v1/search/tavily-search`), compatible
//! with LiteLLM's `search_tools` request/response format so existing callers work unchanged.
//!
//!   POST /v1/search/brave-search   {query, max_results?, country?, search_domain_filter?, ...}
//!   POST /v1/search/tavily-search  {query, max_results?, country?, ...}
//!
//! Response (both): {"object": "search", "results": [{title, url, snippet, date, last_updated}]}
//! Brave: GET api.search.brave.com/res/v1/web/search, X-Subscription-Token = BRAVE_API_KEY,
//! results gathered from the web/discussions/faqs/faq/news/videos sections up to `count`.
//! Tavily: POST api.tavily.com/search, Bearer TAVILY_API_KEY, `content` -> `snippet`, no dates.
//! API keys are read from `BRAVE_API_KEY` and `TAVILY_API_KEY` in the environment.

use crate::App;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use std::time::Duration;

const BRAVE_BASE: &str = "https://api.search.brave.com/res/v1/web/search";
const TAVILY_BASE: &str = "https://api.tavily.com";
const BRAVE_SECTIONS: &[&str] = &["web", "discussions", "faqs", "faq", "news", "videos"];

/// Brave's free plan allows 1 request per second. Calls from this process are spaced at
/// least this far apart; a per-second 429 (the other node, or a burst) is retried.
const BRAVE_SPACING: Duration = Duration::from_millis(1100);
static BRAVE_LAST: tokio::sync::Mutex<Option<std::time::Instant>> =
    tokio::sync::Mutex::const_new(None);

/// True for Brave's per-second limit, false for a spent monthly quota (no point retrying).
fn brave_rate_limited(body: &str) -> bool {
    let v: Value = serde_json::from_str(body).unwrap_or(Value::Null);
    let meta = v.pointer("/error/meta");
    let q_cur = meta
        .and_then(|m| m.get("quota_current"))
        .and_then(Value::as_u64);
    let q_lim = meta
        .and_then(|m| m.get("quota_limit"))
        .and_then(Value::as_u64);
    if let (Some(c), Some(l)) = (q_cur, q_lim) {
        if l > 0 && c >= l {
            return false;
        }
    }
    body.to_ascii_lowercase().contains("rate limit")
}

fn err(code: StatusCode, msg: &str) -> Response {
    (
        code,
        [("content-type", "application/json")],
        json!({"error": {"message": msg, "type": "tgr_search_error"}}).to_string(),
    )
        .into_response()
}

fn query_text(v: &Value) -> Option<String> {
    match v.get("query")? {
        Value::String(s) => Some(s.clone()),
        Value::Array(a) => Some(
            a.iter()
                .filter_map(Value::as_str)
                .collect::<Vec<_>>()
                .join(" "),
        ),
        _ => None,
    }
}

/// YYYY-MM-DD from a Brave `page_age`/`age`/timestamp value; None when it does not parse.
/// Handles unix seconds/millis and ISO-like dates (the shapes Brave returns).
pub fn to_ymd(v: &Value) -> Option<String> {
    let s = match v {
        Value::String(s) => s.trim().to_string(),
        Value::Number(n) => n.to_string(),
        _ => return None,
    };
    if s.is_empty() {
        return None;
    }
    if let Ok(mut ts) = s.parse::<f64>() {
        if ts.abs() > 1e11 {
            ts /= 1000.0;
        }
        let days = (ts / 86400.0).floor() as i64;
        return Some(civil(days));
    }
    // ISO-ish: take the leading YYYY-MM-DD
    let b = s.as_bytes();
    if b.len() >= 10 && b[4] == b'-' && b[7] == b'-' && s[..4].parse::<u32>().is_ok() {
        let (y, m, d) = (&s[..4], &s[5..7], &s[8..10]);
        if m.parse::<u32>().is_ok_and(|m| (1..=12).contains(&m))
            && d.parse::<u32>().is_ok_and(|d| (1..=31).contains(&d))
        {
            return Some(format!("{y}-{m}-{d}"));
        }
    }
    None
}

fn civil(days: i64) -> String {
    let z = days + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + if m <= 2 { 1 } else { 0 };
    format!("{y:04}-{m:02}-{d:02}")
}

/// Brave response -> results, honouring `result_filter` and the `count` limit per section
/// walk (same as LiteLLM: stop once `max_results` results are collected).
pub fn brave_results(resp: &Value, result_filter: Option<&str>, max_results: usize) -> Vec<Value> {
    let requested: Vec<String> = result_filter
        .map(|f| {
            f.split(',')
                .map(|p| p.trim().to_lowercase())
                .filter(|p| BRAVE_SECTIONS.contains(&p.as_str()))
                .collect()
        })
        .unwrap_or_default();
    let sections: Vec<String> = if requested.is_empty() {
        BRAVE_SECTIONS.iter().map(|s| s.to_string()).collect()
    } else {
        requested
    };
    let mut out = Vec::new();
    'outer: for sec in &sections {
        let Some(items) = resp
            .pointer(&format!("/{sec}/results"))
            .and_then(Value::as_array)
        else {
            continue;
        };
        for r in items {
            if out.len() >= max_results {
                break 'outer;
            }
            let age = r
                .get("page_age")
                .filter(|v| !v.is_null())
                .or_else(|| r.get("age"));
            out.push(json!({
                "title": r.get("title").and_then(Value::as_str).unwrap_or(""),
                "url": r.get("url").and_then(Value::as_str).unwrap_or(""),
                "snippet": r.get("description").and_then(Value::as_str).unwrap_or(""),
                "date": age.and_then(to_ymd),
                "last_updated": r.get("fetched_content_timestamp").and_then(to_ymd),
            }));
        }
    }
    out
}

pub fn tavily_results(resp: &Value) -> Vec<Value> {
    resp.get("results")
        .and_then(Value::as_array)
        .map(|a| {
            a.iter()
                .map(|r| {
                    json!({
                        "title": r.get("title").and_then(Value::as_str).unwrap_or(""),
                        "url": r.get("url").and_then(Value::as_str).unwrap_or(""),
                        "snippet": r.get("content").and_then(Value::as_str).unwrap_or(""),
                        "date": Value::Null,
                        "last_updated": Value::Null,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Brave `q` with site: filters appended (LiteLLM `search_domain_filter`).
fn brave_query(q: &str, domains: Option<&Value>) -> String {
    let ds: Vec<&str> = domains
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    if ds.is_empty() {
        return q.to_string();
    }
    let filt = ds
        .iter()
        .map(|d| format!("site:{d}"))
        .collect::<Vec<_>>()
        .join(" OR ");
    format!("({q}) AND ({filt})")
}

pub async fn handle(app: &App, tool: &str, body: &[u8], client: &str) -> Response {
    let Ok(req) = serde_json::from_slice::<Value>(body) else {
        return err(StatusCode::BAD_REQUEST, "tgr search: body must be JSON");
    };
    let Some(query) = query_text(&req) else {
        return err(StatusCode::BAD_REQUEST, "tgr search: `query` is required");
    };
    let started = std::time::Instant::now();
    let res = match tool {
        "brave-search" => brave(app, &req, &query).await,
        "tavily-search" => tavily(app, &req, &query).await,
        _ => {
            return err(
                StatusCode::NOT_FOUND,
                &format!("tgr search: unknown search tool {tool}"),
            )
        }
    };
    let (status, out) = match res {
        Ok(results) => (200, json!({"object": "search", "results": results})),
        Err((code, msg)) => {
            crate::obs::record_response(&app.metrics, tool, code, client);
            return err(
                StatusCode::from_u16(code).unwrap_or(StatusCode::BAD_GATEWAY),
                &msg,
            );
        }
    };
    crate::obs::record_response(&app.metrics, tool, status, client);
    crate::obs::record_duration(&app.metrics, tool, started, client);
    (
        StatusCode::OK,
        [("content-type", "application/json")],
        out.to_string(),
    )
        .into_response()
}

fn key(var: &str) -> Result<String, (u16, String)> {
    std::env::var(var)
        .ok()
        .filter(|k| !k.is_empty())
        .ok_or((503, format!("tgr search: {var} is not set")))
}

async fn brave(app: &App, req: &Value, query: &str) -> Result<Vec<Value>, (u16, String)> {
    let k = key("BRAVE_API_KEY")?;
    let max_results = req
        .get("max_results")
        .and_then(Value::as_u64)
        .map(|n| n.min(20))
        .unwrap_or(20) as usize;
    let mut params: Vec<(String, String)> = vec![
        (
            "q".into(),
            brave_query(query, req.get("search_domain_filter")),
        ),
        ("count".into(), max_results.to_string()),
    ];
    let fetch_meta = req
        .get("include_fetch_metadata")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    params.push(("include_fetch_metadata".into(), fetch_meta.to_string()));
    // other Brave-native params pass through (country, search_lang, ui_lang, result_filter, ...)
    let skip = [
        "query",
        "max_results",
        "search_domain_filter",
        "include_fetch_metadata",
        "max_tokens_per_page",
        "model",
    ];
    if let Some(o) = req.as_object() {
        for (k2, v) in o {
            if skip.contains(&k2.as_str()) {
                continue;
            }
            let s = match v {
                Value::String(s) => s.clone(),
                Value::Bool(b) => b.to_string(),
                Value::Number(n) => n.to_string(),
                _ => continue,
            };
            params.push((k2.clone(), s));
        }
    }
    let label = "brave/search";
    let base = std::env::var("BRAVE_API_BASE").unwrap_or_else(|_| BRAVE_BASE.to_string());
    let mut status = 0u16;
    let mut text = String::new();
    for attempt in 0..3 {
        {
            // one Brave call at a time per process, >= BRAVE_SPACING apart
            let mut last = BRAVE_LAST.lock().await;
            if let Some(t) = *last {
                let since = t.elapsed();
                if since < BRAVE_SPACING {
                    tokio::time::sleep(BRAVE_SPACING - since).await;
                }
            }
            let resp = app
                .http
                .get(&base)
                .query(&params)
                .header("X-Subscription-Token", &k)
                .header("Accept", "application/json")
                .timeout(Duration::from_secs(30))
                .send()
                .await;
            *last = Some(std::time::Instant::now());
            let resp = resp.map_err(|e| {
                crate::obs::record_upstream_error(
                    &app.metrics,
                    label,
                    &format!("connect-error {e}"),
                );
                (502, format!("tgr search: brave: {e}"))
            })?;
            status = resp.status().as_u16();
            crate::obs::record_upstream(&app.metrics, label, status);
            text = resp.text().await.unwrap_or_default();
        }
        if status == 429 && attempt < 2 && brave_rate_limited(&text) {
            continue; // the next pass waits out the spacing
        }
        break;
    }
    if status != 200 {
        crate::obs::record_upstream_error(
            &app.metrics,
            label,
            &format!(
                "http-{status} {}",
                text.chars().take(200).collect::<String>()
            ),
        );
        return Err((
            status,
            format!(
                "tgr search: brave {status}: {}",
                text.chars().take(300).collect::<String>()
            ),
        ));
    }
    let v: Value = serde_json::from_str(&text)
        .map_err(|e| (502, format!("tgr search: brave returned non-JSON: {e}")))?;
    let filter = req.get("result_filter").and_then(Value::as_str);
    Ok(brave_results(&v, filter, max_results.max(1)))
}

async fn tavily(app: &App, req: &Value, query: &str) -> Result<Vec<Value>, (u16, String)> {
    let k = key("TAVILY_API_KEY")?;
    let mut body = Map::new();
    body.insert("query".into(), Value::String(query.to_string()));
    if let Some(n) = req.get("max_results") {
        body.insert("max_results".into(), n.clone());
    }
    if let Some(c) = req.get("country").and_then(Value::as_str) {
        body.insert("country".into(), Value::String(c.to_lowercase()));
    }
    if let Some(d) = req.get("search_domain_filter") {
        body.insert("include_domains".into(), d.clone());
    }
    let skip = [
        "query",
        "max_results",
        "country",
        "search_domain_filter",
        "max_tokens_per_page",
        "model",
    ];
    if let Some(o) = req.as_object() {
        for (k2, v) in o {
            if !skip.contains(&k2.as_str()) {
                body.entry(k2.clone()).or_insert(v.clone());
            }
        }
    }
    let base = std::env::var("TAVILY_API_BASE").unwrap_or_else(|_| TAVILY_BASE.to_string());
    let label = "tavily/search";
    let resp = app
        .http
        .post(format!("{}/search", base.trim_end_matches('/')))
        .bearer_auth(k)
        .json(&Value::Object(body))
        .timeout(Duration::from_secs(60))
        .send()
        .await
        .map_err(|e| {
            crate::obs::record_upstream_error(&app.metrics, label, &format!("connect-error {e}"));
            (502, format!("tgr search: tavily: {e}"))
        })?;
    let status = resp.status().as_u16();
    crate::obs::record_upstream(&app.metrics, label, status);
    let text = resp.text().await.unwrap_or_default();
    if status != 200 {
        crate::obs::record_upstream_error(
            &app.metrics,
            label,
            &format!(
                "http-{status} {}",
                text.chars().take(200).collect::<String>()
            ),
        );
        return Err((
            status,
            format!(
                "tgr search: tavily {status}: {}",
                text.chars().take(300).collect::<String>()
            ),
        ));
    }
    let v: Value = serde_json::from_str(&text)
        .map_err(|e| (502, format!("tgr search: tavily returned non-JSON: {e}")))?;
    Ok(tavily_results(&v))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(
            to_ymd(&json!("2026-10-07T12:00:00")).as_deref(),
            Some("2026-10-07")
        );
        assert_eq!(to_ymd(&json!("1798632000")).as_deref(), Some("2026-12-30"));
        assert_eq!(
            to_ymd(&json!(1798632000000_i64)).as_deref(),
            Some("2026-12-30")
        );
        assert_eq!(to_ymd(&json!("2 days ago")), None);
        assert_eq!(to_ymd(&json!("")), None);
    }

    #[test]
    fn brave_sections_and_limit() {
        let r = json!({
            "news": {"results": [{"title": "n1", "url": "u3", "description": "d3"}]},
            "web": {"results": [
                {"title": "a", "url": "u1", "description": "d1", "page_age": "2026-10-07T00:00:00", "fetched_content_timestamp": 1798632000},
                {"title": "b", "url": "u2", "description": "d2"}
            ]}
        });
        let out = brave_results(&r, None, 2);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0]["title"], "a");
        assert_eq!(out[0]["snippet"], "d1");
        assert_eq!(out[0]["date"], "2026-10-07");
        assert_eq!(out[0]["last_updated"], "2026-12-30");
        assert_eq!(out[1]["date"], Value::Null);
        let only_news = brave_results(&r, Some("news"), 5);
        assert_eq!(only_news.len(), 1);
        assert_eq!(only_news[0]["title"], "n1");
    }

    #[test]
    fn tavily_maps_content_to_snippet() {
        let out = tavily_results(
            &json!({"results": [{"title": "t", "url": "u", "content": "c", "score": 0.9}]}),
        );
        assert_eq!(
            out[0],
            json!({"title": "t", "url": "u", "snippet": "c", "date": null, "last_updated": null})
        );
    }

    #[test]
    fn brave_429_kinds() {
        let per_sec = r#"{"type":"ErrorResponse","error":{"status":429,"detail":"Request rate limit exceeded for plan","meta":{"plan":"Free","rate_limit":1,"rate_current":1,"quota_limit":2000,"quota_current":361}}}"#;
        let spent = r#"{"type":"ErrorResponse","error":{"status":429,"detail":"Request rate limit exceeded for plan","meta":{"plan":"Free","rate_limit":1,"rate_current":0,"quota_limit":2000,"quota_current":2000}}}"#;
        assert!(brave_rate_limited(per_sec));
        assert!(!brave_rate_limited(spent));
    }

    #[test]
    fn domain_filter() {
        assert_eq!(
            brave_query("x", Some(&json!(["a.com", "b.org"]))),
            "(x) AND (site:a.com OR site:b.org)"
        );
        assert_eq!(brave_query("x", None), "x");
    }
}
