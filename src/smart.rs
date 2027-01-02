//! Smart routing (model `auto`): tgr picks a model per conversation from quota and fit.
//!
//! 2026-12-31, after calibration on 8,658 real ta turns: the difficulty of a request cannot be
//! read from it (asks are short - "go", "fix both gaps" - and the real task lives in the
//! session), so `auto` routes on what tgr can actually know:
//!  1. Candidates: one list in preference order (paid subscriptions; `local` separately, last).
//!  2. Fit: a model whose context window cannot hold the request, or that cannot see its
//!     images, is left out.
//!  3. Quota (ai-quota exporter, `ai_quota_remaining_percent`): healthy candidates keep the
//!     preference order; low ones (emptiest window < `low_pct`) move behind, most quota
//!     first; reserved ones (below their `pct`) after that; spent for the week last.
//!  4. Stickiness: a conversation stays on the model that served it (provider prompt cache, no
//!     re-prefill) until that model can no longer take it (fit) or its quota turns low/spent.
//!     A compaction starts a new conversation (the cache is gone anyway).
//!  5. `local` is the last step only, used when every subscription failed.
//!
//! Each planned model is walked like a ladder rung (refusal check, fallbacks, parks).

use crate::config::{Config, Smart};
use regex::Regex;
use serde_json::Value;
use std::collections::HashMap;
use std::sync::OnceLock;

/// Quota readings of one provider, from the ai-quota exporter.
#[derive(Debug, Clone, Default)]
pub struct Quota {
    /// remaining percent per window label (e.g. "5h", "7d")
    pub windows: HashMap<String, f64>,
}

/// How much of a provider is left: its emptiest window (0 = spent, 100 = full). The emptiest
/// window is the one that refuses first, so a full week must not hide a nearly empty 5h window.
/// `order` lists the window labels that count. None without quota data.
pub fn health(q: &Quota, order: &[String]) -> Option<f64> {
    order
        .iter()
        .filter_map(|w| q.windows.get(w).copied())
        .reduce(f64::min)
}

/// The longest window is used up: waiting for a short reset does not help.
fn long_window_spent(q: &Quota, order: &[String]) -> bool {
    order
        .iter()
        .rev()
        .find_map(|w| q.windows.get(w))
        .is_some_and(|p| *p <= 0.5)
}

/// A window at 0 right now: the provider refuses until that window resets, however much the
/// longer windows still hold.
pub fn blocked_now(q: &Quota) -> bool {
    q.windows.values().any(|p| *p <= 0.5)
}

/// Characters per token of real ta traffic, measured 2026-12-31 on Claude with session text
/// (logs, JSON, code, prose): 60k chars = 27.0k tokens, 120k chars = 51.9k tokens (2.2-2.3).
/// chars/4 and chars/3.5 undercounted by about half. Used for every context-window check;
/// on 7,739 replayed turns it lands at median 1.01x of the provider's own count.
pub const CHARS_PER_TOKEN: f64 = 2.2;

/// Estimated prompt tokens of a request: message text, tool-call arguments, images.
pub fn est_tokens(req: &Value) -> u64 {
    let Some(msgs) = req.get("messages").and_then(Value::as_array) else {
        return 0;
    };
    let mut chars = 0usize;
    let mut images = 0u64;
    for m in msgs {
        chars += crate::sse::content_text(m.get("content")).chars().count();
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                chars += c
                    .pointer("/function/arguments")
                    .and_then(Value::as_str)
                    .map_or(0, |a| a.chars().count());
            }
        }
        if let Some(parts) = m.get("content").and_then(Value::as_array) {
            images += parts
                .iter()
                .filter(|x| {
                    matches!(
                        x.get("type").and_then(Value::as_str),
                        Some("image_url" | "image" | "input_image")
                    )
                })
                .count() as u64;
        }
    }
    (chars as f64 / CHARS_PER_TOKEN) as u64 + images * 1024
}

/// Request complexity tier used when `hard_bonus` / `light_bonus` are configured on `[[smart]]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Tier {
    Light,
    Normal,
    Hard,
}

impl Tier {
    pub fn as_str(self) -> &'static str {
        match self {
            Tier::Light => "light",
            Tier::Normal => "normal",
            Tier::Hard => "hard",
        }
    }
}

/// Fast deterministic classifier: does this request need a flagship/best model (`Hard`),
/// a fast/cheap model (`Light`), or a balanced default (`Normal`)?
pub fn classify(req: &Value, est_tokens: u64, images: bool) -> Tier {
    let effort = req
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .or_else(|| req.pointer("/reasoning/effort").and_then(Value::as_str))
        .unwrap_or("")
        .to_ascii_lowercase();
    let has_tools = req
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|a| !a.is_empty());

    let msgs = req.get("messages").and_then(Value::as_array);
    let mut tool_turns = 0usize;
    let mut last_user = String::new();
    if let Some(msgs) = msgs {
        for m in msgs {
            let role = m.get("role").and_then(Value::as_str).unwrap_or("");
            if matches!(role, "tool" | "toolResult") || m.get("tool_calls").is_some() {
                tool_turns += 1;
            }
            if role == "user" {
                last_user = crate::sse::content_text(m.get("content"));
            }
        }
    }
    let newlines = last_user.bytes().filter(|&b| b == b'\n').count();
    let low = last_user.to_ascii_lowercase();
    static HARD_INTENT: OnceLock<Regex> = OnceLock::new();
    let hard_intent = HARD_INTENT
        .get_or_init(|| {
            Regex::new(
                r"(?i)\b(?:plan|planning|architect|architecture|design|refactor|debug|debugging|audit|investigate|root\s+cause|migrate|migration)\b",
            )
            .unwrap()
        })
        .is_match(&last_user);
    let has_code_or_trace = last_user.chars().count() >= 250
        || newlines >= 3
        || [
            "```",
            "diff --git",
            "traceback",
            "panic",
            "error:",
            "exception",
            "stack trace",
            ".rs:",
            ".py:",
            ".ts:",
            "src/",
        ]
        .iter()
        .any(|k| low.contains(k));

    if images
        || matches!(effort.as_str(), "xhigh" | "max")
        || (effort == "high"
            && (est_tokens >= 60_000 || tool_turns >= 3 || has_code_or_trace || hard_intent))
        || (has_tools && (est_tokens >= 120_000 || tool_turns >= 6 || hard_intent))
    {
        return Tier::Hard;
    }
    if !images
        && est_tokens < 30_000
        && tool_turns == 0
        && !has_code_or_trace
        && (matches!(effort.as_str(), "" | "off" | "none" | "minimal" | "low") || !has_tools)
    {
        return Tier::Light;
    }
    Tier::Normal
}

/// One JSON line for `tgr score` (offline calibration): the size estimate and tier.
pub fn explain(req: &Value) -> String {
    let est = est_tokens(req);
    let images = req
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|parts| {
                        parts.iter().any(|x| {
                            matches!(
                                x.get("type").and_then(Value::as_str),
                                Some("image_url" | "image" | "input_image")
                            )
                        })
                    })
            })
        });
    serde_json::json!({"est_tokens": est, "tier": classify(req, est, images).as_str()}).to_string()
}

/// Key of a conversation for stickiness: the FIRST system message and the first user message.
/// (The refusal-pin key sums every system message; ta appends a system message when rules files
/// change mid-session, which would make a session look new.) After a compaction the first user
/// message is the summary, so a compacted session is planned fresh - the cache is gone anyway.
pub fn conversation(req: &Value) -> Option<u64> {
    use std::hash::{Hash, Hasher};
    let msgs = req.get("messages")?.as_array()?;
    let text = |m: &Value| crate::sse::content_text(m.get("content"));
    let sys = msgs
        .iter()
        .find(|m| {
            matches!(
                m.get("role").and_then(Value::as_str),
                Some("system" | "developer")
            )
        })
        .map(text)
        .unwrap_or_default();
    let first = msgs
        .iter()
        .find(|m| m.get("role").and_then(Value::as_str) == Some("user"))
        .map(text)?;
    let mut h = std::collections::hash_map::DefaultHasher::new();
    sys.chars().count().hash(&mut h);
    first.chars().take(4000).collect::<String>().hash(&mut h);
    Some(h.finish())
}

/// Largest context window among a model group's deployments (None = unknown, no limit).
pub fn context_of(cfg: &Config, model: &str) -> Option<u64> {
    cfg.resolve_group(model)?
        .deployment
        .iter()
        .map(|d| d.context_window)
        .collect::<Option<Vec<u64>>>()?
        .into_iter()
        .max()
}

/// The request fits a model: estimated prompt + a reserve for the answer below its window.
pub fn fits(cfg: &Config, model: &str, est_tokens: u64) -> bool {
    context_of(cfg, model).is_none_or(|cw| est_tokens + 8_000 <= cw)
}

/// Exporter provider names behind a model group's own deployments (fallbacks are NOT
/// included: otherwise a nearly-spent group inherits the quota health of its fallback groups
/// instead of moving behind healthy candidates).
pub fn providers_of(cfg: &Config, model: &str) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(g) = cfg.resolve_group(model) {
        for d in &g.deployment {
            if let Some(ep) = crate::native::exporter_provider_for(cfg, &d.provider) {
                if !out.contains(&ep) {
                    out.push(ep);
                }
            }
        }
    }
    out
}

/// Whether a model can take images (any deployment of its group with vision).
pub fn sees_images(cfg: &Config, model: &str) -> bool {
    cfg.resolve_group(model)
        .is_some_and(|g| g.deployment.iter().any(|d| d.vision))
}

/// How much quota a model has left: its best provider's health (None = no quota data).
pub fn model_health(
    cfg: &Config,
    smart: &Smart,
    m: &str,
    quotas: &HashMap<String, Quota>,
) -> Option<f64> {
    providers_of(cfg, m)
        .iter()
        .filter_map(|p| health(quotas.get(p)?, &smart.windows))
        .fold(None::<f64>, |a, b| Some(a.map_or(b, |a| a.max(b))))
}

/// Quota class of a model: 0 healthy, 1 low (or a window at 0 now), 2 below its reserve,
/// 3 spent for the week. No quota data = healthy (fail open).
pub fn bucket(cfg: &Config, smart: &Smart, m: &str, quotas: &HashMap<String, Quota>) -> u8 {
    let Some(h) = model_health(cfg, smart, m, quotas) else {
        return 0;
    };
    let ps = providers_of(cfg, m);
    if ps
        .iter()
        .filter_map(|p| quotas.get(p))
        .all(|q| long_window_spent(q, &smart.windows))
    {
        return 3;
    }
    if smart.reserve.iter().any(|r| r.model == m && h <= r.pct) {
        return 2;
    }
    let blocked = !ps.is_empty() && ps.iter().all(|p| quotas.get(p).is_some_and(blocked_now));
    if h < smart.low_pct || blocked {
        1
    } else {
        0
    }
}

/// What a conversation does with the model that served it so far.
#[derive(Debug, PartialEq)]
pub enum Stick {
    /// keep it: it goes first in the plan
    Stay,
    /// leave it; the reason is logged and counted
    Move(&'static str),
}

/// Keep a conversation on its model (provider prompt cache, no re-prefill) unless it can no
/// longer serve this request (context, images, removed from the config), its quota is no
/// longer healthy, or `stick_upgrade` promotes a light-pinned session on a `Hard` request.
#[cfg(test)]
pub fn stick(
    cfg: &Config,
    smart: &Smart,
    model: &str,
    plan: &[String],
    quotas: &HashMap<String, Quota>,
) -> Stick {
    stick_for_tier(cfg, smart, model, plan, Tier::Normal, quotas)
}

pub fn stick_for_tier(
    cfg: &Config,
    smart: &Smart,
    model: &str,
    plan: &[String],
    tier: Tier,
    quotas: &HashMap<String, Quota>,
) -> Stick {
    if !plan.iter().any(|m| m == model) {
        return Stick::Move("unusable");
    }
    // A running conversation may use its provider down to `stick_low_pct`; `low_pct` and the
    // reserve only keep NEW conversations away.
    if model_health(cfg, smart, model, quotas).is_some_and(|h| h < smart.stick_low_pct) {
        return Stick::Move("quota");
    }
    if smart.stick_upgrade && tier == Tier::Hard && !smart.hard_bonus.is_empty() {
        let cur_b = smart.hard_bonus.get(model).copied().unwrap_or(0.0);
        if cur_b < 0.0 {
            if let Some(top) = plan.first() {
                if top != model
                    && smart.hard_bonus.get(top).copied().unwrap_or(0.0) > 0.0
                    && bucket(cfg, smart, top, quotas) == 0
                {
                    return Stick::Move("upgrade");
                }
            }
        }
    }
    Stick::Stay
}

fn bonus_for(smart: &Smart, m: &str, tier: Tier) -> f64 {
    let map = match tier {
        Tier::Hard if !smart.hard_bonus.is_empty() => &smart.hard_bonus,
        Tier::Light if !smart.light_bonus.is_empty() => &smart.light_bonus,
        _ => &smart.bonus,
    };
    map.get(m).copied().unwrap_or(0.0)
}

pub fn effective_health_for_tier(
    cfg: &Config,
    smart: &Smart,
    m: &str,
    tier: Tier,
    quotas: &HashMap<String, Quota>,
) -> Option<f64> {
    let h = model_health(cfg, smart, m, quotas)?;
    Some(h + bonus_for(smart, m, tier))
}

/// The models to try, in order: candidates that fit the request, grouped by quota bucket
/// (healthy -> low -> reserved -> week-spent). Within healthy: `order = "quota"` (default)
/// puts the highest `remaining_quota% + bonus` first (ties and missing data keep configured
/// order), spreading new conversations across subscriptions while favoring better models when
/// quotas are close; `order = "preference"` keeps configured order while healthy. `local` is last.
#[cfg(test)]
pub fn plan(
    cfg: &Config,
    smart: &Smart,
    images: bool,
    est: u64,
    quotas: &HashMap<String, Quota>,
) -> Vec<String> {
    plan_for_tier(cfg, smart, images, est, Tier::Normal, quotas)
}

pub fn plan_for_tier(
    cfg: &Config,
    smart: &Smart,
    images: bool,
    est: u64,
    tier: Tier,
    quotas: &HashMap<String, Quota>,
) -> Vec<String> {
    let mut v: Vec<(usize, &String)> = smart
        .candidates
        .iter()
        .filter(|m| (!images || sees_images(cfg, m)) && fits(cfg, m, est))
        .enumerate()
        .collect();
    v.sort_by(|(ia, a), (ib, b)| {
        let (ba, bb) = (bucket(cfg, smart, a, quotas), bucket(cfg, smart, b, quotas));
        ba.cmp(&bb).then_with(|| {
            if ba == 0 && smart.order == "preference" {
                ia.cmp(ib)
            } else {
                let score = |m: &str| {
                    if ba == 0 {
                        effective_health_for_tier(cfg, smart, m, tier, quotas)
                    } else {
                        model_health(cfg, smart, m, quotas)
                    }
                };
                match (score(a), score(b)) {
                    (Some(x), Some(y)) => y
                        .partial_cmp(&x)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(ia.cmp(ib)),
                    (Some(_), None) => std::cmp::Ordering::Less,
                    (None, Some(_)) => std::cmp::Ordering::Greater,
                    (None, None) => ia.cmp(ib),
                }
            }
        })
    });
    let mut plan: Vec<String> = Vec::new();
    for (_, m) in v {
        if !plan.contains(m) {
            plan.push(m.clone());
        }
    }
    if !smart.local.is_empty()
        && !plan.contains(&smart.local)
        && (!images || sees_images(cfg, &smart.local))
        && fits(cfg, &smart.local, est)
    {
        plan.push(smart.local.clone());
    }
    plan
}

/// The order a new conversation of this tier would try the candidates right now, each with the
/// exporter provider names behind it (`local` for the last-step model). For the
/// `tgr_smart_rank` gauge: no request, so nothing is left out for size or images.
pub fn rank(
    cfg: &Config,
    smart: &Smart,
    tier: Tier,
    quotas: &HashMap<String, Quota>,
) -> Vec<(String, String)> {
    plan_for_tier(cfg, smart, false, 0, tier, quotas)
        .into_iter()
        .map(|m| {
            let provider = if m == smart.local {
                "local".to_string()
            } else {
                providers_of(cfg, &m).join(",")
            };
            (m, provider)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg() -> Config {
        toml::from_str(
            r#"
            [[provider]]
            name = "provider-a"
            base_url = "http://127.0.0.1:1/v1"
            quota_provider = "claude"
            [[provider]]
            name = "provider-b"
            base_url = "http://127.0.0.1:1/v1"
            quota_provider = "zai"
            [[provider]]
            name = "provider-c"
            base_url = "http://127.0.0.1:1/v1"
            quota_provider = "minimax"
            [[provider]]
            name = "local-srv"
            base_url = "http://127.0.0.1:1/v1"
            [[group]]
            name = "claude"
            [[group.deployment]]
            provider = "provider-a"
            model = "opus"
            context_window = 1000000
            [[group]]
            name = "glm"
            [[group.deployment]]
            provider = "provider-b"
            model = "glm"
            context_window = 150000
            [[group]]
            name = "mm"
            [[group.deployment]]
            provider = "provider-c"
            model = "m4"
            [[group]]
            name = "qwen"
            [[group.deployment]]
            provider = "local-srv"
            model = "local-m"
            vision = false
            [[smart]]
            alias = "auto"
            local = "qwen"
            candidates = ["claude", "glm", "mm"]
            [[smart.reserve]]
            model = "claude"
            pct = 10
        "#,
        )
        .unwrap()
    }

    fn q(pcts: &[(&str, f64)]) -> Quota {
        Quota {
            windows: pcts.iter().map(|(w, p)| (w.to_string(), *p)).collect(),
        }
    }

    fn quotas(qs: &[(&str, &[(&str, f64)])]) -> HashMap<String, Quota> {
        qs.iter().map(|(p, w)| (p.to_string(), q(w))).collect()
    }

    fn plan_for(images: bool, est: u64, qs: &[(&str, &[(&str, f64)])]) -> Vec<String> {
        let c = cfg();
        plan(&c, &c.smart[0], images, est, &quotas(qs))
    }

    #[test]
    fn rank_follows_live_quota_and_names_exporter_providers() {
        let c = cfg();
        let r = |qs: &[(&str, &[(&str, f64)])]| -> Vec<String> {
            rank(&c, &c.smart[0], Tier::Hard, &quotas(qs))
                .into_iter()
                .map(|(m, p)| format!("{m}={p}"))
                .collect()
        };
        assert_eq!(
            r(&[
                ("claude", &[("5h", 90.0), ("7d", 90.0)]),
                ("zai", &[("5h", 50.0), ("7d", 50.0)]),
                ("minimax", &[("5h", 70.0), ("7d", 70.0)]),
            ]),
            ["claude=claude", "mm=minimax", "glm=zai", "qwen=local"]
        );
        // a window at 0 moves the provider behind the healthy ones, still before local
        assert_eq!(
            r(&[
                ("claude", &[("5h", 0.0), ("7d", 90.0)]),
                ("zai", &[("5h", 50.0), ("7d", 50.0)]),
                ("minimax", &[("5h", 70.0), ("7d", 70.0)]),
            ]),
            ["mm=minimax", "glm=zai", "claude=claude", "qwen=local"]
        );
    }

    #[test]
    fn health_spent_for_the_week_is_zero_short_window_only_ranks_low() {
        let w: Vec<String> = ["5h", "24h", "7d"].iter().map(|s| s.to_string()).collect();
        assert_eq!(health(&q(&[("5h", 0.0), ("7d", 88.0)]), &w), Some(0.0));
        // the emptiest window decides, whichever it is
        assert_eq!(health(&q(&[("5h", 21.0), ("7d", 72.0)]), &w), Some(21.0));
        assert_eq!(health(&q(&[("5h", 96.0), ("7d", 22.0)]), &w), Some(22.0));
        assert_eq!(health(&q(&[("5h", 0.0), ("7d", 0.0)]), &w), Some(0.0));
        assert_eq!(health(&q(&[("7d", 50.0)]), &w), Some(50.0));
        assert_eq!(health(&q(&[]), &w), None);
    }

    #[test]
    fn est_tokens_uses_the_measured_ratio() {
        let req = json!({"messages": [{"role": "user", "content": "x".repeat(22_000)}]});
        assert_eq!(est_tokens(&req), 10_000);
        let img = json!({"messages": [{"role": "user", "content": [{"type": "text", "text": ""}, {"type": "image_url", "image_url": {"url": "data:,"}}]}]});
        assert_eq!(est_tokens(&img), 1024);
    }

    #[test]
    fn healthy_candidates_sort_by_quota_by_default_and_local_is_last() {
        // without quota data: configured preference order
        assert_eq!(
            plan_for(false, 1_000, &[]),
            vec!["claude", "glm", "mm", "qwen"]
        );
        // with quota data (default order = "quota"): highest remaining quota first; ties keep order
        assert_eq!(
            plan_for(
                false,
                1_000,
                &[
                    ("claude", &[("5h", 50.0), ("7d", 60.0)]),
                    ("zai", &[("5h", 99.0), ("7d", 99.0)]),
                    ("minimax", &[("5h", 80.0), ("7d", 80.0)])
                ]
            ),
            vec!["glm", "mm", "claude", "qwen"]
        );
        // preference mode still keeps configured order while healthy
        let mut c = cfg();
        c.smart[0].order = "preference".into();
        let qs = quotas(&[
            ("claude", &[("5h", 50.0), ("7d", 60.0)]),
            ("zai", &[("5h", 99.0), ("7d", 99.0)]),
        ]);
        assert_eq!(
            plan(&c, &c.smart[0], false, 1_000, &qs),
            vec!["claude", "glm", "mm", "qwen"]
        );
    }

    #[test]
    fn quality_bonus_prefers_better_model_when_quotas_close_without_overriding_buckets() {
        let mut c = cfg();
        c.smart[0].bonus.insert("claude".into(), 20.0);
        c.smart[0].bonus.insert("glm".into(), -5.0);
        // claude 65 + 20 = 85 > mm 80 + 0 = 80 > glm 80 - 5 = 75 -> claude wins
        let qs = quotas(&[
            ("claude", &[("5h", 65.0), ("7d", 65.0)]),
            ("minimax", &[("5h", 80.0), ("7d", 80.0)]),
            ("zai", &[("5h", 80.0), ("7d", 80.0)]),
        ]);
        assert_eq!(
            plan(&c, &c.smart[0], false, 1_000, &qs),
            vec!["claude", "mm", "glm", "qwen"]
        );
        // once claude drops to 50 (+20 = 70 < mm 85), mm takes new sessions
        let qs2 = quotas(&[
            ("claude", &[("5h", 50.0), ("7d", 50.0)]),
            ("minimax", &[("5h", 85.0), ("7d", 85.0)]),
            ("zai", &[("5h", 70.0), ("7d", 70.0)]),
        ]);
        assert_eq!(
            plan(&c, &c.smart[0], false, 1_000, &qs2),
            vec!["mm", "claude", "glm", "qwen"]
        );
        // bonus NEVER makes a low/reserved model (<20% / <=10%) look healthy
        let qs3 = quotas(&[
            ("claude", &[("5h", 15.0), ("7d", 15.0)]),
            ("minimax", &[("5h", 30.0), ("7d", 30.0)]),
            ("zai", &[("5h", 30.0), ("7d", 30.0)]),
        ]);
        assert_eq!(
            plan(&c, &c.smart[0], false, 1_000, &qs3),
            vec!["mm", "glm", "claude", "qwen"]
        );
    }

    #[test]
    fn low_quota_moves_behind_healthy() {
        // claude's 5h window spent (week fine) -> waits for the reset, glm and mm first
        assert_eq!(
            plan_for(
                false,
                1_000,
                &[
                    ("claude", &[("5h", 0.0), ("7d", 60.0)]),
                    ("zai", &[("5h", 90.0), ("7d", 80.0)]),
                    ("minimax", &[("5h", 70.0), ("7d", 70.0)])
                ]
            ),
            vec!["glm", "mm", "claude", "qwen"]
        );
    }

    #[test]
    fn reserve_and_week_spent_go_last_before_local() {
        let qs: &[(&str, &[(&str, f64)])] = &[
            ("claude", &[("5h", 5.0), ("7d", 8.0)]),
            ("zai", &[("5h", 100.0), ("7d", 0.0)]),
            ("minimax", &[("5h", 80.0), ("7d", 80.0)]),
        ];
        // claude 6.8 <= reserve 10 -> bucket 2; glm spent for the week -> bucket 3
        assert_eq!(
            plan_for(false, 1_000, qs),
            vec!["mm", "claude", "glm", "qwen"]
        );
    }

    #[test]
    fn models_the_request_does_not_fit_are_left_out() {
        assert_eq!(
            plan_for(false, 200_000, &[]),
            vec!["claude", "mm", "qwen"],
            "glm (150k) cannot take 200k"
        );
        assert_eq!(
            plan_for(false, 145_000, &[]),
            vec!["claude", "mm", "qwen"],
            "8k reserve for the answer"
        );
    }

    #[test]
    fn images_skip_text_only_models() {
        assert_eq!(plan_for(true, 1_000, &[]), vec!["claude", "glm", "mm"]);
    }

    #[test]
    fn conversation_key_ignores_later_system_messages_and_history() {
        let a = json!({"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]});
        let b = json!({"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"},
            {"role": "assistant", "content": "ok"}, {"role": "system", "content": "rules changed"}, {"role": "user", "content": "go"}]});
        let compacted = json!({"messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "summary of the work so far"}]});
        assert_eq!(conversation(&a), conversation(&b));
        assert_ne!(conversation(&a), conversation(&compacted));
    }

    #[test]
    fn a_conversation_stays_on_its_model_unless_it_cannot_or_quota_says_no() {
        let c = cfg();
        let s = &c.smart[0];
        let none = HashMap::new();
        let all = plan(&c, s, false, 1_000, &none);
        // mm served it before: stays even though claude is first in preference
        assert_eq!(stick(&c, s, "mm", &all, &none), Stick::Stay);
        // the session grew past glm's window: glm is not in the plan any more -> move
        let big = plan(&c, s, false, 200_000, &none);
        assert_eq!(stick(&c, s, "glm", &big, &none), Stick::Move("unusable"));
        // quota: a window at 0, below the reserve, spent for the week -> move
        assert_eq!(
            stick(
                &c,
                s,
                "claude",
                &all,
                &quotas(&[("claude", &[("5h", 0.0), ("7d", 80.0)])])
            ),
            Stick::Move("quota")
        );
        assert_eq!(
            stick(
                &c,
                s,
                "claude",
                &all,
                &quotas(&[("claude", &[("5h", 4.0), ("7d", 80.0)])])
            ),
            Stick::Move("quota")
        );
        // low for NEW conversations (< 20%), but a running one stays until 5%
        let low = quotas(&[
            ("claude", &[("5h", 96.0), ("7d", 8.0)]),
            ("zai", &[("5h", 50.0), ("7d", 50.0)]),
        ]);
        assert_eq!(plan(&c, s, false, 1_000, &low)[0], "glm");
        assert_eq!(stick(&c, s, "claude", &all, &low), Stick::Stay);
        // healthy again: stays
        assert_eq!(
            stick(
                &c,
                s,
                "claude",
                &all,
                &quotas(&[("claude", &[("5h", 70.0), ("7d", 80.0)])])
            ),
            Stick::Stay
        );
    }

    #[test]
    fn providers_of_maps_to_exporter_names() {
        let mut c = cfg();
        c.group
            .iter_mut()
            .find(|g| g.name == "glm")
            .unwrap()
            .fallbacks = vec!["mm".into()];
        assert_eq!(providers_of(&c, "claude"), vec!["claude"]);
        assert_eq!(
            providers_of(&c, "glm"),
            vec!["zai"],
            "must not inherit fallback provider's quota"
        );
        assert!(
            providers_of(&c, "qwen").is_empty(),
            "local providers have no exporter entry"
        );
    }

    #[test]
    fn tier_classification_and_hard_bonus_with_stick_upgrade() {
        // Light: short, low/absent reasoning, no tools/images
        let light = json!({"messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(classify(&light, 100, false), Tier::Light);
        // Normal: high reasoning with short follow-up in a small session
        let normal = json!({"reasoning_effort": "high", "tools": [{"type": "function"}], "messages": [{"role": "user", "content": "go"}]});
        assert_eq!(classify(&normal, 5_000, false), Tier::Normal);
        // Hard: xhigh, images, or high + code/trace or deep context
        let xh =
            json!({"reasoning_effort": "xhigh", "messages": [{"role": "user", "content": "fix"}]});
        assert_eq!(classify(&xh, 5_000, false), Tier::Hard);
        let code_high = json!({"reasoning_effort": "high", "tools": [{"type": "function"}], "messages": [{"role": "user", "content": "debug:\n```rust\nfn main() {}\n```"}]});
        assert_eq!(classify(&code_high, 5_000, false), Tier::Hard);
        // Planning/design intent with tools or high reasoning -> Hard; casual chat without tools/high -> Light
        let plan_high = json!({"reasoning_effort": "high", "tools": [{"type": "function"}], "messages": [{"role": "user", "content": "plan the migration"}]});
        assert_eq!(classify(&plan_high, 5_000, false), Tier::Hard);
        let plan_casual =
            json!({"messages": [{"role": "user", "content": "what is my phone plan?"}]});
        assert_eq!(classify(&plan_casual, 100, false), Tier::Light);
        // Substring like "planet" must not match word-boundary "plan"
        let planet_high = json!({"reasoning_effort": "high", "tools": [{"type": "function"}], "messages": [{"role": "user", "content": "planet"}]});
        assert_eq!(classify(&planet_high, 5_000, false), Tier::Normal);
        assert_eq!(classify(&light, 5_000, true), Tier::Hard);

        // With hard_bonus + light_bonus + stick_upgrade:
        // claude is at 40%, mm at 95%, glm at 90%
        let mut c = cfg();
        c.smart[0].stick_upgrade = true;
        c.smart[0].light_bonus.insert("glm".into(), 20.0);
        c.smart[0].light_bonus.insert("claude".into(), -30.0);
        c.smart[0].hard_bonus.insert("claude".into(), 70.0);
        c.smart[0].hard_bonus.insert("glm".into(), -50.0);
        let qs = quotas(&[
            ("claude", &[("5h", 40.0), ("7d", 40.0)]),
            ("zai", &[("5h", 90.0), ("7d", 90.0)]),
            ("minimax", &[("5h", 95.0), ("7d", 95.0)]),
        ]);
        // Light prefers glm (90+20=110 > mm 95 > claude 10)
        let light_plan = plan_for_tier(&c, &c.smart[0], false, 1_000, Tier::Light, &qs);
        assert_eq!(light_plan[0], "glm");
        // Hard prefers claude (40+70=110 > mm 95 > glm 40)
        let hard_plan = plan_for_tier(&c, &c.smart[0], false, 1_000, Tier::Hard, &qs);
        assert_eq!(hard_plan[0], "claude");
        // Session pinned on light-tier glm upgrades to claude on a Hard turn
        assert_eq!(
            stick_for_tier(&c, &c.smart[0], "glm", &hard_plan, Tier::Hard, &qs),
            Stick::Move("upgrade")
        );
        // Session already on flagship claude stays
        assert_eq!(
            stick_for_tier(&c, &c.smart[0], "claude", &hard_plan, Tier::Hard, &qs),
            Stick::Stay
        );
    }
}
