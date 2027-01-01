//! Prometheus text metrics (no dependency): counters by label pair + one histogram.

use regex::Regex;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

pub struct Metrics {
    start: Option<Instant>,
    /// tgr_upstream_ttft_seconds{provider} (streamed answers only)
    pub ttft: crate::obs::Histo,
    /// tgr_request_duration_seconds{alias} (client request in -> response body fully sent)
    pub duration: crate::obs::Histo,
    /// metric name -> ("label=\"v\",..." -> value)
    series: Mutex<BTreeMap<String, BTreeMap<String, u64>>>,
    requests: Mutex<BTreeMap<String, u64>>,
    decide_buckets: Mutex<BTreeMap<u64, u64>>, // bucket upper bound (ms) -> count
    decide_sum_ms: AtomicU64,
    decide_count: AtomicU64,
}

pub const DECIDE_BUCKETS_MS: &[u64] = &[50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000, 60000];

impl Metrics {
    pub fn new() -> Metrics {
        let m = Metrics {
            start: Some(Instant::now()),
            ttft: crate::obs::Histo::new(crate::obs::TTFT_BUCKETS),
            duration: crate::obs::Histo::new(crate::obs::DURATION_BUCKETS),
            series: Mutex::new(BTreeMap::new()),
            requests: Mutex::new(BTreeMap::new()),
            decide_buckets: Mutex::new(BTreeMap::new()),
            decide_sum_ms: AtomicU64::new(0),
            decide_count: AtomicU64::new(0),
        };
        {
            let mut b = m.decide_buckets.lock().unwrap();
            for &x in DECIDE_BUCKETS_MS {
                b.insert(x, 0);
            }
        }
        m
    }

    /// Add `n` to counter `name{labels}` (labels already rendered and escaped).
    pub fn add(&self, name: &str, labels: &str, n: u64) {
        *self
            .series
            .lock()
            .unwrap()
            .entry(name.to_string())
            .or_default()
            .entry(labels.to_string())
            .or_insert(0) += n;
    }

    /// `tgr_served_total{alias,rung,how}`: how = first | after_skip
    pub fn served(&self, alias: &str, rung: &str, how: &str) {
        *self
            .series
            .lock()
            .unwrap()
            .entry("tgr_served_total".into())
            .or_default()
            .entry(format!("alias=\"{alias}\",rung=\"{rung}\",how=\"{how}\""))
            .or_insert(0) += 1;
    }

    /// `tgr_rung_total{alias,rung,result}`: result = passed | refused | refused_error | error | empty | timeout | skipped_images | skipped_parked | stuck
    pub fn rung(&self, alias: &str, rung: &str, result: &str) {
        *self
            .series
            .lock()
            .unwrap()
            .entry("tgr_rung_total".into())
            .or_default()
            .entry(format!(
                "alias=\"{alias}\",rung=\"{rung}\",result=\"{result}\""
            ))
            .or_insert(0) += 1;
    }

    /// `tgr_judge_total{model,result}`: result = yes | no | error | bad-verdict
    pub fn judge(&self, model: &str, result: &str) {
        *self
            .series
            .lock()
            .unwrap()
            .entry("tgr_judge_total".into())
            .or_default()
            .entry(format!("model=\"{model}\",result=\"{result}\""))
            .or_insert(0) += 1;
    }

    /// `tgr_upstream_retry_total{alias}`: whole-ladder retries because the gateway was unreachable
    pub fn upstream_retry(&self, alias: &str) {
        *self
            .series
            .lock()
            .unwrap()
            .entry("tgr_upstream_retry_total".into())
            .or_default()
            .entry(format!("alias=\"{alias}\""))
            .or_insert(0) += 1;
    }

    /// `tgr_rewrite_total{kind}`: summary_reroute | image_trim | budget_floor
    pub fn rewrite(&self, kind: &str) {
        *self
            .series
            .lock()
            .unwrap()
            .entry("tgr_rewrite_total".into())
            .or_default()
            .entry(format!("kind=\"{kind}\""))
            .or_insert(0) += 1;
    }

    /// `tgr_ladder_exhausted_total{alias}`
    pub fn exhausted(&self, alias: &str) {
        *self
            .series
            .lock()
            .unwrap()
            .entry("tgr_ladder_exhausted_total".into())
            .or_default()
            .entry(format!("alias=\"{alias}\""))
            .or_insert(0) += 1;
    }

    /// `tgr_requests_total{alias}` (chat requests that hit a ladder)
    pub fn request(&self, alias: &str) {
        *self
            .requests
            .lock()
            .unwrap()
            .entry(alias.to_string())
            .or_insert(0) += 1;
    }

    /// `tgr_pin_total{action}`: action = read | write | clear | redis_error
    pub fn pin(&self, action: &str) {
        *self
            .series
            .lock()
            .unwrap()
            .entry("tgr_pin_total".into())
            .or_default()
            .entry(format!("action=\"{action}\""))
            .or_insert(0) += 1;
    }

    pub fn decide(&self, ms: u64) {
        self.decide_sum_ms.fetch_add(ms, Ordering::Relaxed);
        self.decide_count.fetch_add(1, Ordering::Relaxed);
        let mut b = self.decide_buckets.lock().unwrap();
        for (bound, n) in b.iter_mut() {
            if ms <= *bound {
                *n += 1;
            }
        }
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str("# HELP tgr_requests_total Chat requests handled by a ladder.\n# TYPE tgr_requests_total counter\n");
        for (alias, v) in self.requests.lock().unwrap().iter() {
            out.push_str(&format!("tgr_requests_total{{alias=\"{alias}\"}} {v}\n"));
        }
        {
            let series = self.series.lock().unwrap();
            let mut names: Vec<&String> = series.keys().collect();
            names.sort();
            for name in names {
                out.push_str(&format!("# TYPE {name} counter\n"));
                for (labels, v) in &series[name] {
                    out.push_str(&format!("{name}{{{labels}}} {v}\n"));
                }
            }
        }
        out.push_str("# TYPE tgr_decide_seconds histogram\n");
        let count = self.decide_count.load(Ordering::Relaxed);
        let sum = self.decide_sum_ms.load(Ordering::Relaxed) as f64 / 1000.0;
        for (bound, n) in self.decide_buckets.lock().unwrap().iter() {
            // 50 ms and 100 ms both round to "0.1" at one decimal: duplicate le values break
            // histogram_quantile. Print the exact seconds instead (0.05, 0.1, 0.25, ...).
            let secs = *bound as f64 / 1000.0;
            let label = if secs.fract() == 0.0 {
                format!("{}", secs as u64)
            } else {
                format!("{}", secs)
            };
            out.push_str(&format!(
                "tgr_decide_seconds_bucket{{le=\"{label}\"}} {n}\n"
            ));
        }
        out.push_str(&format!(
            "tgr_decide_seconds_bucket{{le=\"+Inf\"}} {count}\n"
        ));
        out.push_str(&format!("tgr_decide_seconds_sum {sum:.3}\n"));
        out.push_str(&format!("tgr_decide_seconds_count {count}\n"));
        self.ttft.render(
            "tgr_upstream_ttft_seconds",
            "Upstream request sent -> first answer byte (streamed answers).",
            &mut out,
        );
        self.duration.render(
            "tgr_request_duration_seconds",
            "Client request received -> response body fully sent.",
            &mut out,
        );
        if let Some(s) = self.start {
            out.push_str(&format!(
                "# TYPE tgr_uptime_seconds gauge\ntgr_uptime_seconds {}\n",
                s.elapsed().as_secs()
            ));
        }
        out
    }
}

/// Render a reason string from an Outcome::Next into the metric label.
pub fn reason_label(why: &str) -> &'static str {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"^[a-z_]+").unwrap());
    let head = re.find(why).map(|m| m.as_str()).unwrap_or("other");
    match head {
        "refused" => "refused",
        "refused-error" => "refused_error",
        "empty" => "empty",
        "rung-timeout" => "timeout",
        "http" => "error",
        _ => "error",
    }
}
