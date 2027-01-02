//! tgr configuration (TOML). See tgr.example.toml.

use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Config {
    /// Address tgr listens on.
    pub listen: String,
    /// "gateway" (default): chat requests go to `upstream` (LiteLLM) and tgr only walks the
    /// refusal ladders. "native": groups are served directly from the provider table below;
    /// `upstream` is kept for `via = "litellm"` deployments and non-chat paths.
    pub mode: String,
    /// Path (relative to this file) of the generated provider/group model file.
    pub model_config: String,
    /// Native mode: clients must present a key. Value read from the env var named here
    /// (default LITELLM_MASTER_KEY); `client_auth_keys` adds literal keys.
    pub client_auth_env: String,
    pub client_auth_keys: Vec<String>,
    /// Named clients with their own key (`[[client]]`). Requests are labelled with the
    /// matching name in every metric (`client="..."`); anything that still presents the
    /// shared key is labelled `legacy`.
    #[serde(default)]
    pub client: Vec<Client>,
    /// Env var with the gateway key, used for `via = "litellm"` targets and for the judge
    /// when the client request carries no key.
    pub upstream_api_key_env: String,
    /// Native providers and groups (filled by `model_config` or inline [[provider]] / [[group]]).
    pub provider: Vec<Provider>,
    pub group: Vec<Group>,
    pub group_alias: Vec<GroupAlias>,
    /// Native-mode request rewrites (image trim, summary reroute, budget floor).
    #[serde(default)]
    pub rewrite: Rewrite,
    /// Pre-routing credential/secret guard (disabled by default; fail-closed to a local target).
    #[serde(default)]
    pub security: Security,
    /// Base URL of the gateway behind tgr, without /v1 (e.g. http://127.0.0.1:4000).
    /// Client paths are appended as-is; the client's Authorization header is forwarded.
    pub upstream: String,
    /// A streamed answer on a non-final rung is held back until this many characters of
    /// answer text have arrived (or the answer ends, or a tool call starts), then checked.
    pub hold_chars: usize,
    /// After a refusal, later requests of the same conversation start on the rung that
    /// answered, for this many minutes. 0 disables pinning.
    pub pin_minutes: u64,
    /// Redis for pins shared between tgr instances (e.g. redis://127.0.0.1:6380/0).
    /// Empty = pins live in this process only.
    pub pin_redis_url: String,
    /// Redis password. Leave empty and set TGR_PIN_REDIS_PASSWORD in a 0600 env file instead.
    pub pin_redis_password: String,
    /// Judge model names on the upstream gateway, tried in order. Empty = no judge
    /// (ambiguous "I can't ..." answers are delivered as they are).
    pub judge: Vec<String>,
    pub judge_timeout_secs: u64,
    pub judge_max_tokens: u32,
    /// Prometheus text endpoint. Empty = off.
    pub metrics_listen: String,
    /// A rung that answered 429 is skipped for the reset it states, clamped to these.
    pub park_min_secs: u64,
    pub park_max_secs: u64,
    /// Prometheus URL for the ai-quota exporter (e.g. http://127.0.0.1:9090). Empty = off.
    pub prom_url: String,
    /// Skip deployments the exporter reports as spent (ai_quota_status{status="429"}).
    pub exporter_verdict: bool,
    /// Exporter provider names to ignore in `exporter_verdict` (e.g. a provider with a spent
    /// free bucket that still answers on a paid balance).
    #[serde(default)]
    pub exporter_ignore: Vec<String>,
    /// Probe local/tailnet provider hosts in the background and skip deployments whose
    /// host is unreachable (node-local providers that only run on one host).
    pub host_guard: bool,
    pub host_guard_secs: u64,
    /// Max wait for the response headers of one rung.
    pub first_byte_timeout_secs: u64,
    /// When every rung tried failed with a connection error (the local gateway is
    /// restarting), retry the walk for this many seconds instead of returning 502.
    pub connect_retry_secs: u64,
    /// Max silence between stream chunks while an answer is held back.
    pub idle_timeout_secs: u64,
    /// Max time a rung gets to reach a decision (checked and passed / refused / failed).
    /// Covers connect + headers + the held start of the answer. Once a rung has passed,
    /// the rest of its answer may take as long as it likes. Default for rungs without
    /// their own `timeout_secs`.
    pub rung_timeout_secs: u64,
    /// Request body limit (images make requests large).
    pub max_body_mb: usize,
    pub ladder: Vec<Ladder>,
    /// Request routing by difficulty and remaining quota (model `auto`). Empty = off.
    #[serde(default)]
    pub smart: Vec<Smart>,
    /// Prometheus metric name polled for deliberate local-model pauses (default `llm_paused`).
    #[serde(default = "default_pause_metric")]
    pub pause_metric: String,
    /// Deliberate local-model pauses: host label of `pause_metric` -> tgr providers on it.
    /// While the host reports 1 (e.g. GPU taken for another workload), those providers are
    /// skipped at once.
    #[serde(default)]
    pub pause_providers: std::collections::BTreeMap<String, Vec<String>>,
}

fn default_pause_metric() -> String {
    "llm_paused".into()
}

/// Smart routing for one model name (e.g. "auto"): per conversation, the first candidate in
/// preference order that fits the request and has healthy quota; the conversation then stays on
/// it until it cannot take the request or its quota turns low. `local` is the last step only.
#[derive(Debug, Clone, Deserialize)]
pub struct Smart {
    /// Model name clients send (e.g. "auto").
    pub alias: String,
    /// Paid models (groups or ladders) in preference order.
    pub candidates: Vec<String>,
    /// The free local model: always the last step.
    #[serde(default)]
    pub local: String,
    /// A candidate at or below `pct` remaining quota is tried only after the healthy ones.
    #[serde(default)]
    pub reserve: Vec<SmartReserve>,
    /// A candidate whose provider has less than this share of quota left (percent) moves
    /// behind the healthy ones.
    #[serde(default = "twenty")]
    pub low_pct: f64,
    /// A running conversation keeps its model until the provider's emptiest window falls below
    /// this share (percent). Lower than `low_pct`, so a switch (cold prompt cache) is rare.
    #[serde(default = "five")]
    pub stick_low_pct: f64,
    /// Provider name -> timeouts. After this many decision timeouts of a provider within one
    /// request, its remaining models are skipped (a stuck provider would cost a full timeout
    /// per model). Providers not listed are never skipped.
    #[serde(default)]
    pub skip_provider_after_timeouts: std::collections::BTreeMap<String, u32>,
    /// ai-quota window labels, shortest first.
    #[serde(default = "quota_windows")]
    pub windows: Vec<String>,
    /// A conversation keeps the model that served it (prompt cache) for this long after its
    /// last request (shared between nodes through the pin Redis).
    #[serde(default = "stick_minutes")]
    pub stick_minutes: u64,
    /// Ordering among healthy candidates: "quota" (most remaining quota first, ties broken by
    /// configured order) or "preference" (keep configured order while healthy). Default: "quota".
    #[serde(default = "quota_order")]
    pub order: String,
    /// Per-model quality bonus (percentage points) added to remaining quota when ranking
    /// healthy candidates in `order = "quota"` mode. Never overrides low/reserve/spent buckets.
    #[serde(default)]
    pub bonus: std::collections::BTreeMap<String, f64>,
    /// Bonus map used instead of `bonus` when a request is classified as `Hard` (requires a
    /// flagship/best model: xhigh/max thinking, images, deep tool session, or complex code ask).
    #[serde(default)]
    pub hard_bonus: std::collections::BTreeMap<String, f64>,
    /// Bonus map used instead of `bonus` when a request is classified as `Light` (routine/low
    /// thinking, <30k tokens, no images/tools).
    #[serde(default)]
    pub light_bonus: std::collections::BTreeMap<String, f64>,
    /// Decision timeout for these models when this smart alias walks them, overriding the
    /// deployment's own `timeout_secs` and the global `rung_timeout_secs`.
    #[serde(default)]
    pub rung_timeouts: std::collections::BTreeMap<String, u64>,
    /// If true, a sticky conversation pinned on a fast/light model (`hard_bonus < 0`) upgrades
    /// to the top healthy model when a `Hard` request arrives.
    #[serde(default)]
    pub stick_upgrade: bool,
}

fn twenty() -> f64 {
    20.0
}

fn five() -> f64 {
    5.0
}

fn quota_windows() -> Vec<String> {
    ["5h", "24h", "7d"].iter().map(|s| s.to_string()).collect()
}

fn stick_minutes() -> u64 {
    120
}

fn quota_order() -> String {
    "quota".into()
}

#[derive(Debug, Clone, Deserialize)]
pub struct SmartReserve {
    pub model: String,
    pub pct: f64,
}

/// A named caller with its own key. The key is either literal (`key`) or read from the
/// environment variable named by `key_env` (preferred; tgr.service loads it from /etc/tgr/env).
#[derive(Debug, Clone, Deserialize)]
pub struct Client {
    pub name: String,
    #[serde(default)]
    pub key: String,
    #[serde(default)]
    pub key_env: String,
}

/// A provider: an OpenAI-compatible or native Google Gemini chat endpoint.
#[derive(Debug, Clone, Deserialize)]
pub struct Provider {
    pub name: String,
    /// "openai" (default) or "gemini" (native Google Generative Language API v1beta).
    #[serde(default = "openai_api")]
    pub api: String,
    /// Base URL up to (and including) the version segment: POST {base_url}/chat/completions.
    pub base_url: String,
    /// Env var holding the key (preferred).
    #[serde(default)]
    pub api_key_env: String,
    /// Literal key (local proxies only).
    #[serde(default)]
    pub api_key: String,
    /// Optional Prometheus `ai_quota_*` `provider` label for this provider (when it differs
    /// from `name` or is not in the built-in mapping).
    #[serde(default)]
    pub quota_provider: String,
}

fn openai_api() -> String {
    "openai".into()
}

/// A model group: the name clients send, with its deployments in try order.
#[derive(Debug, Clone, Deserialize)]
pub struct Group {
    pub name: String,
    #[serde(default)]
    pub deployment: Vec<Deployment>,
    /// Other groups to try when every deployment of this one failed (LiteLLM fallbacks).
    #[serde(default)]
    pub fallbacks: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Deployment {
    /// Native provider name. Empty = send to the `upstream` gateway (`via = "litellm"`).
    #[serde(default)]
    pub provider: String,
    /// Optional marker in exported model files: "litellm" marks a gateway deployment.
    #[serde(default)]
    #[allow(dead_code)]
    pub via: String,
    /// Model id sent upstream. For a gateway deployment this is the LiteLLM model group.
    pub model: String,
    /// LiteLLM order: lower first; 0/absent = last.
    #[serde(default)]
    pub order: i32,
    /// Per-deployment timeout (LiteLLM `timeout`).
    #[serde(default)]
    pub timeout_secs: Option<u64>,
    /// Default max_tokens when the client did not send one (LiteLLM `max_tokens`).
    #[serde(default)]
    pub max_tokens: Option<u32>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Extra top-level JSON keys merged into the request (LiteLLM `extra_body`).
    #[serde(default)]
    pub extra_body: Option<toml::Value>,
    /// Merged into the request as `chat_template_kwargs`.
    #[serde(default)]
    pub chat_template_kwargs: Option<toml::Value>,
    #[serde(default = "yes")]
    pub vision: bool,
    #[serde(default)]
    pub context_window: Option<u64>,
    #[serde(default)]
    pub max_output: Option<u64>,
    /// At most this many requests in flight to this deployment from one tgr process
    /// (LiteLLM `max_parallel_requests`). A busy target is skipped like a parked one.
    #[serde(default)]
    pub max_parallel: Option<u32>,
}

/// Pre-routing rewrites LiteLLM's custom_callbacks.py used to do (native mode only).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Rewrite {
    pub enabled: bool,
    /// Keep at most this many images and this many bytes; older ones become a text placeholder.
    pub img_keep_max: usize,
    pub img_keep_bytes: usize,
    pub img_placeholder: String,
    /// pi compaction requests from these lanes go to `summary_target` when the estimate fits.
    pub summary_lanes: Vec<String>,
    pub local_summary_lanes: Vec<String>,
    pub summary_target: String,
    pub summary_max_est: f64,
    /// These lanes get max_tokens raised to `thinking_floor` when a client asks for less.
    pub floor_lanes: Vec<String>,
    pub thinking_floor: u32,
}

impl Default for Rewrite {
    fn default() -> Self {
        Rewrite {
            enabled: true,
            img_keep_max: 20,
            img_keep_bytes: 16 * 1024 * 1024,
            img_placeholder:
                "[older image omitted by the router to keep the request within provider limits]"
                    .into(),
            summary_lanes: vec!["main".into(), "auto".into()],
            local_summary_lanes: vec!["local".into()],
            summary_target: "local".into(),
            summary_max_est: 38000.0,
            floor_lanes: vec!["main".into(), "auto".into()],
            thinking_floor: 2048,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum SecurityFallback {
    /// Fail closed with HTTP 503 if `target` is unavailable (default).
    #[default]
    Block,
    /// Anonymise matched credentials/patterns in-place and fall back to cloud routing.
    Redact,
}

/// Pre-routing credential/secret guard (`[security]`). When enabled, scans messages (user,
/// assistant, tool outputs, tool-call arguments, and system/developer prompts unless
/// `scan_system = false`) for high-confidence credentials and routes matching requests exclusively
/// to `target` with fallbacks disabled (or anonymises and falls back to cloud if
/// `on_unavailable = "redact"`).
#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct Security {
    /// Disabled by default; set `enabled = true` in `tgr.toml` to turn on.
    pub enabled: bool,
    /// Local-only model group to serve matching requests (direct deployments only; fallbacks ignored).
    pub target: String,
    /// Behavior when `target` is unavailable, paused, or cannot fit the prompt.
    pub on_unavailable: SecurityFallback,
    /// Enable the built-in credential detectors (private keys, cloud/API tokens, JWTs, URL creds).
    pub builtin_rules: bool,
    /// Scan and redact `system` and `developer` messages in addition to conversation turns.
    pub scan_system: bool,
    /// Exact-value matching for secret environment variables (from process env and `env_file`),
    /// reporting only the variable name (`env:<VAR>`) and never the value.
    pub env_secrets: bool,
    /// Optional `KEY=VALUE` env file (e.g. `/etc/tgr/env`) watched for mtime/size changes so
    /// rotated secrets are masked immediately without restarting tgr.
    pub env_file: String,
    /// Estimated prompt tokens above which the local `target` is skipped and matched secrets are
    /// redacted immediately (when `on_unavailable = "redact"`). A local model takes too long to
    /// answer a very large prompt, so waiting only delays the cloud call. Zero disables it.
    #[serde(default)]
    pub skip_target_over_tokens: u64,
    /// Additional regexes (`"regex"` or `"rule_name:regex"`).
    pub extra_patterns: Vec<String>,
    /// Regexes masked out before scanning (e.g. known safe test fixtures).
    pub ignore_patterns: Vec<String>,
}

impl Default for Security {
    fn default() -> Self {
        Security {
            enabled: false,
            target: "local".into(),
            on_unavailable: SecurityFallback::Block,
            builtin_rules: true,
            scan_system: true,
            env_secrets: true,
            env_file: String::new(),
            extra_patterns: Vec::new(),
            ignore_patterns: Vec::new(),
            skip_target_over_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct GroupAlias {
    pub alias: String,
    pub target: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct ModelFile {
    #[serde(default)]
    pub provider: Vec<Provider>,
    #[serde(default)]
    pub group: Vec<Group>,
    #[serde(default)]
    pub group_alias: Vec<GroupAlias>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Ladder {
    /// Model name clients send (e.g. "main").
    pub alias: String,
    /// Tried in order. The last usable rung is delivered without a refusal check.
    pub rungs: Vec<Rung>,
    /// Judge models for this ladder (default: the global `judge`). An empty list disables
    /// the judge for the ladder.
    #[serde(default)]
    pub judge: Option<Vec<String>>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Rung {
    /// Model name sent to the upstream gateway.
    pub model: String,
    /// false = text-only model: skipped for requests that carry images.
    #[serde(default = "yes")]
    pub vision: bool,
    /// This rung's decision timeout in seconds (default: rung_timeout_secs).
    #[serde(default)]
    pub timeout_secs: Option<u64>,
}

fn yes() -> bool {
    true
}

impl Default for Config {
    fn default() -> Self {
        Config {
            listen: "127.0.0.1:4090".into(),
            mode: "gateway".into(),
            model_config: String::new(),
            upstream_api_key_env: "LITELLM_MASTER_KEY".into(),
            client_auth_env: "LITELLM_MASTER_KEY".into(),
            client_auth_keys: Vec::new(),
            client: Vec::new(),
            provider: Vec::new(),
            group: Vec::new(),
            group_alias: Vec::new(),
            rewrite: Rewrite::default(),
            security: Security::default(),
            upstream: "http://127.0.0.1:4000".into(),
            hold_chars: 300,
            pin_minutes: 60,
            pin_redis_url: String::new(),
            pin_redis_password: String::new(),
            judge: Vec::new(),
            judge_timeout_secs: 8,
            judge_max_tokens: 512,
            metrics_listen: "127.0.0.1:9091".into(),
            park_min_secs: 15,
            park_max_secs: 21600,
            prom_url: String::new(),
            exporter_verdict: true,
            exporter_ignore: Vec::new(),
            host_guard: true,
            host_guard_secs: 10,
            first_byte_timeout_secs: 300,
            connect_retry_secs: 20,
            idle_timeout_secs: 300,
            rung_timeout_secs: 45,
            max_body_mb: 512,
            ladder: Vec::new(),
            smart: Vec::new(),
            pause_metric: default_pause_metric(),
            pause_providers: Default::default(),
        }
    }
}

impl Config {
    pub fn load(path: &str) -> Result<Config, String> {
        let text = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
        let mut cfg: Config = toml::from_str(&text).map_err(|e| format!("{path}: {e}"))?;
        if !cfg.model_config.is_empty() {
            let dir = std::path::Path::new(path)
                .parent()
                .unwrap_or(std::path::Path::new("."));
            let mp = dir.join(&cfg.model_config);
            let mt = std::fs::read_to_string(&mp).map_err(|e| format!("{}: {e}", mp.display()))?;
            let mf: ModelFile =
                toml::from_str(&mt).map_err(|e| format!("{}: {e}", mp.display()))?;
            cfg.provider.extend(mf.provider);
            cfg.group.extend(mf.group);
            cfg.group_alias.extend(mf.group_alias);
        }
        if cfg.mode != "gateway" && cfg.mode != "native" {
            return Err(format!(
                "{path}: mode must be gateway or native, got {:?}",
                cfg.mode
            ));
        }
        if cfg.mode == "native" && cfg.group.is_empty() {
            return Err(format!(
                "{path}: mode = native needs providers/groups (set model_config)"
            ));
        }
        for l in &cfg.ladder {
            if l.rungs.is_empty() {
                return Err(format!("{path}: ladder {} has no rungs", l.alias));
            }
        }
        for sm in &cfg.smart {
            if sm.candidates.is_empty() {
                return Err(format!("{path}: smart {} has no candidates", sm.alias));
            }
            if sm.order != "quota" && sm.order != "preference" {
                return Err(format!(
                    "{path}: smart {}: order must be \"quota\" or \"preference\", got {:?}",
                    sm.alias, sm.order
                ));
            }
            for m in sm.rung_timeouts.keys().chain(sm.bonus.keys()) {
                if !sm.candidates.iter().any(|c| c == m) {
                    return Err(format!(
                        "{path}: smart {}: timeout/bonus for unknown candidate {m}",
                        sm.alias
                    ));
                }
            }
            for (p, n) in &sm.skip_provider_after_timeouts {
                if *n == 0 || !cfg.provider.iter().any(|x| &x.name == p) {
                    return Err(format!(
                        "{path}: smart {}: skip_provider_after_timeouts needs a configured provider and a count above 0, got {p} = {n}",
                        sm.alias
                    ));
                }
            }
            if cfg.ladder.iter().any(|l| l.alias == sm.alias)
                || cfg.group.iter().any(|g| g.name == sm.alias)
            {
                return Err(format!(
                    "{path}: smart {} has the name of a ladder or group",
                    sm.alias
                ));
            }
            // every model it can route to must exist (a typo would silently drop a candidate)
            let local = (!sm.local.is_empty()).then_some(&sm.local);
            for m in sm.candidates.iter().chain(local) {
                if cfg.mode == "native" && cfg.resolve_group(m).is_none() {
                    return Err(format!("{path}: smart {}: no group {m}", sm.alias));
                }
            }
        }
        crate::security::validate(&cfg.security)?;
        if cfg.security.enabled {
            if cfg.security.target.is_empty() {
                return Err(format!("{path}: security.enabled requires security.target"));
            }
            if cfg.mode == "native" && cfg.resolve_group(&cfg.security.target).is_none() {
                return Err(format!(
                    "{path}: security.target {:?} is not a configured group",
                    cfg.security.target
                ));
            }
        }
        Ok(cfg)
    }

    pub fn provider(&self, name: &str) -> Option<&Provider> {
        self.provider.iter().find(|p| p.name == name)
    }

    /// Group a client name refers to, following group_alias once.
    pub fn resolve_group(&self, name: &str) -> Option<&Group> {
        if let Some(g) = self.group.iter().find(|g| g.name == name) {
            return Some(g);
        }
        let a = self.group_alias.iter().find(|a| a.alias == name)?;
        self.group.iter().find(|g| g.name == a.target)
    }

    /// Keys accepted from clients in native mode (env var value + literal keys).
    /// Name of the client a presented key belongs to: a `[[client]]` name, or `legacy` for
    /// the shared key(s) from `client_auth_keys` / `client_auth_env`. None = not allowed.
    pub fn client_name(&self, presented: &str) -> Option<String> {
        for c in &self.client {
            let k = if !c.key.is_empty() {
                Some(c.key.clone())
            } else if !c.key_env.is_empty() {
                std::env::var(&c.key_env).ok().filter(|v| !v.is_empty())
            } else {
                None
            };
            if k.as_deref() == Some(presented) {
                return Some(c.name.clone());
            }
        }
        if self.client_keys().iter().any(|v| v == presented) {
            return Some("legacy".to_string());
        }
        None
    }

    pub fn client_keys(&self) -> Vec<String> {
        let mut out: Vec<String> = self
            .client_auth_keys
            .iter()
            .filter(|k| !k.is_empty())
            .cloned()
            .collect();
        if !self.client_auth_env.is_empty() {
            if let Ok(v) = std::env::var(&self.client_auth_env) {
                if !v.is_empty() {
                    out.push(v);
                }
            }
        }
        out
    }

    /// True when at least one client key (named `[[client]]` or shared `client_auth_*`) is
    /// configured and non-empty. Used at startup so native mode can drop `client_auth_env`
    /// once every caller has a named `[[client]]` key.
    pub fn has_any_client_key(&self) -> bool {
        if !self.client_keys().is_empty() {
            return true;
        }
        self.client.iter().any(|c| {
            !c.key.is_empty()
                || (!c.key_env.is_empty()
                    && std::env::var(&c.key_env)
                        .ok()
                        .is_some_and(|v| !v.is_empty()))
        })
    }
}

#[cfg(test)]
mod client_tests {
    use super::*;

    #[test]
    fn named_clients_and_legacy() {
        let mut c = Config {
            client_auth_env: String::new(),
            ..Config::default()
        };
        assert!(!c.has_any_client_key());
        c.client_auth_keys = vec!["shared".into()];
        c.client = vec![
            Client {
                name: "app-a".into(),
                key: String::new(),
                key_env: "TGR_TEST_APP_A_KEY".into(),
            },
            Client {
                name: "probe".into(),
                key: "literal-key".into(),
                key_env: String::new(),
            },
        ];
        std::env::set_var("TGR_TEST_APP_A_KEY", "env-key");
        assert!(c.has_any_client_key());
        assert_eq!(c.client_name("env-key").as_deref(), Some("app-a"));
        assert_eq!(c.client_name("literal-key").as_deref(), Some("probe"));
        assert_eq!(c.client_name("shared").as_deref(), Some("legacy"));
        assert_eq!(c.client_name("wrong"), None);
        // dropping the shared key leaves only named clients (master key -> None = 401)
        c.client_auth_keys.clear();
        assert!(c.has_any_client_key());
        assert_eq!(c.client_name("shared"), None);
        assert_eq!(c.client_name("env-key").as_deref(), Some("app-a"));
        // a named client never matches when its env var is empty
        std::env::remove_var("TGR_TEST_APP_A_KEY");
        assert_eq!(c.client_name("env-key"), None);
    }
}
