//! Pre-routing credential & secret scanner (`[security]`).
//!
//! Scans messages (user prompts, assistant replies, tool outputs, tool-call arguments, and
//! system/developer prompts unless `scan_system = false`) for high-confidence credentials and
//! exact-value matches of `tgr`'s own environment secrets before routing. Any match redirects
//! the request exclusively to `security.target` with fallbacks disabled (or anonymises in-place
//! and falls back to cloud when `on_unavailable = "redact"`; fail-closed 503 if anything remains).
//!
//! Matched values are NEVER logged, returned in headers, or exported in metrics; only the rule
//! name (e.g. `private_key`, `google_oauth`, `env:GLM_API_KEY`) is recorded.

use crate::config::Security;
use regex::Regex;
use serde_json::Value;
use std::collections::{BTreeSet, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, RwLock};
use std::time::{Duration, Instant, SystemTime};

const ENV_RELOAD_INTERVAL: Duration = Duration::from_secs(5);
const MIN_ENV_SECRET_LEN: usize = 16;

struct BuiltinRule {
    name: &'static str,
    re: Regex,
    /// Optional post-check on the full match (or capture group 1) to reject obvious placeholders.
    accept: fn(&regex::Captures<'_>) -> bool,
}

fn always(_: &regex::Captures<'_>) -> bool {
    true
}

fn is_placeholder(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    const WORDS: &[&str] = &[
        "example",
        "placeholder",
        "changeme",
        "your_",
        "your-",
        "redacted",
        "dummy",
        "fake",
        "sample",
        "replace_me",
        "insert_",
        "not-a-real",
        "not_a_real",
        "password",
        "secret",
        "token",
        "my-client-key",
        "local-dev-key",
    ];
    if WORDS.iter().any(|w| low.contains(w)) {
        return true;
    }
    // Repeated single character like "xxxxxxxx..." or "00000000..."
    let bytes = s.as_bytes();
    bytes.len() >= 8 && bytes.iter().all(|&b| b == bytes[0])
}

fn accept_api_key(caps: &regex::Captures<'_>) -> bool {
    let Some(s) = caps.get(0).map(|m| m.as_str()) else {
        return false;
    };
    if is_placeholder(s) {
        return false;
    }
    // Reject pure-lowercase CSS classes / hyphenated slugs such as `sk-` + lowercase words.
    if let Some(body) = s.strip_prefix("sk-") {
        let has_digit = body.bytes().any(|b| b.is_ascii_digit());
        let has_lower = body.bytes().any(|b| b.is_ascii_lowercase());
        let has_upper = body.bytes().any(|b| b.is_ascii_uppercase());
        if !has_digit && !(has_lower && has_upper) {
            return false;
        }
    }
    if let Some(body) = s.strip_prefix("AQ.") {
        let has_digit = body.bytes().any(|b| b.is_ascii_digit());
        let has_lower = body.bytes().any(|b| b.is_ascii_lowercase());
        let has_upper = body.bytes().any(|b| b.is_ascii_uppercase());
        if !(has_digit && has_lower && has_upper) {
            return false;
        }
    }
    true
}

fn accept_url_cred(caps: &regex::Captures<'_>) -> bool {
    let Some(pass) = caps.get(1).map(|m| m.as_str()) else {
        return false;
    };
    if is_placeholder(pass) {
        return false;
    }
    // Skip template variables / env interpolations
    if pass.contains("${") || pass.contains("{{") || pass.starts_with('$') {
        return false;
    }
    true
}

fn accept_mixed_secret(val: &str) -> bool {
    if is_placeholder(val) {
        return false;
    }
    // File paths, URLs, env-var references, or ALL_CAPS env var names are not literal secrets.
    if val.starts_with('/')
        || val.starts_with("./")
        || val.starts_with("http")
        || val.starts_with("os.environ/")
        || val.starts_with("env:")
        || val.starts_with("secret/")
    {
        return false;
    }
    if val
        .bytes()
        .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        return false;
    }
    // Require mixed character classes (at least one digit AND one letter) to avoid matching
    // long snake_case/kebab-case identifiers or prose tokens.
    let has_digit = val.bytes().any(|b| b.is_ascii_digit());
    let has_lower = val.bytes().any(|b| b.is_ascii_lowercase());
    let has_upper = val.bytes().any(|b| b.is_ascii_uppercase());
    has_digit && (has_lower || has_upper)
}

fn accept_assignment(caps: &regex::Captures<'_>) -> bool {
    let Some(val) = caps.get(1).map(|m| m.as_str()) else {
        return false;
    };
    accept_mixed_secret(val)
}

fn accept_bearer(caps: &regex::Captures<'_>) -> bool {
    let Some(val) = caps.get(1).map(|m| m.as_str()) else {
        return false;
    };
    accept_mixed_secret(val)
}

fn accept_generic_value(val: &str) -> bool {
    if val.len() < 32 || !accept_mixed_secret(val) {
        return false;
    }
    // File paths like hosts/b550/monitoring/Ai_Quota_Exporter_V2.py are not secrets.
    if val.contains('/') {
        const EXTENSIONS: &[&str] = &[".py", ".ts", ".js", ".json", ".md", ".rs", ".go", ".sh", ".yaml", ".yml", ".toml", ".html", ".css", ".lock", ".txt"];
        if EXTENSIONS.iter().any(|ext| val.ends_with(ext)) {
            return false;
        }
    }
    let mut digits = 0usize;
    let mut lowers = 0usize;
    let mut uppers = 0usize;
    let mut has_non_hex = false;
    let mut seen = [false; 128];
    let mut unique = 0usize;
    for b in val.bytes() {
        if b.is_ascii_digit() {
            digits += 1;
        } else if b.is_ascii_lowercase() {
            lowers += 1;
            if b > b'f' {
                has_non_hex = true;
            }
        } else if b.is_ascii_uppercase() {
            uppers += 1;
            if b > b'F' {
                has_non_hex = true;
            }
        }
        if (b as usize) < 128 && !seen[b as usize] {
            seen[b as usize] = true;
            unique += 1;
        }
    }
    digits >= 2 && lowers >= 3 && uppers >= 3 && has_non_hex && unique >= 16
}

/// Strict filter for generic JSON `"key": "<value>"` fields so random vendor API keys are caught
/// without false-positiving on hashes, UUIDs, camelCase identifiers, paths, or URLs.
fn accept_generic_key(caps: &regex::Captures<'_>) -> bool {
    let Some(val) = caps.get(1).map(|m| m.as_str()) else {
        return false;
    };
    accept_generic_value(val)
}

/// For the main `secret_assignment` rule: camelCase names (`apiKey = <expression>`) with an
/// unquoted value must pass the strict generic-key randomness check, otherwise code like
/// `const apiKey = getApiKeyFromVault1234567890;` false-positives. Quoted values and
/// UPPER_SNAKE names keep the looser `accept_assignment` check.
fn accept_camel_assignment(caps: &regex::Captures<'_>) -> bool {
    let Some(full) = caps.get(0).map(|m| m.as_str()) else {
        return false;
    };
    let Some(val) = caps.get(1).map(|m| m.as_str()) else {
        return false;
    };
    if !accept_assignment(caps) {
        return false;
    }
    // Find the name (before `:` or `=`) and whether the value was quoted.
    let Some(sep_idx) = full.find([':', '=']) else {
        return true;
    };
    let name = full[..sep_idx].trim_end_matches(['"', '\'']);
    let rest = &full[sep_idx + 1..];
    let quoted = rest.trim_start().starts_with(['"', '\'']);
    let is_camel = name.bytes().any(|b| b.is_ascii_lowercase()) && name.bytes().any(|b| b.is_ascii_uppercase());
    if is_camel && !quoted {
        // Apply strict randomness: 32+ chars, digits, mixed case, non-hex, 16+ unique.
        return accept_generic_value(val);
    }
    true
}

fn builtin_rules() -> &'static [BuiltinRule] {
    static RULES: OnceLock<Vec<BuiltinRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            BuiltinRule {
                name: "private_key",
                re: Regex::new(
                    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----(?:(?:\\r|\\n|\s)*(?:Proc-Type:|DEK-Info:)[^\r\n]*|(?:\\r|\\n|\s)*[A-Za-z0-9+/=]{16,})+(?:(?:\\r|\\n|\s)*[A-Za-z0-9+/=]{1,15}(?:(?:\\r|\\n|\s)*-----END (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----)|(?:\\r|\\n|\s)*-----END (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----)?",
                )
                .unwrap(),
                accept: always,
            },
            BuiltinRule {
                name: "aws_key",
                re: Regex::new(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b").unwrap(),
                accept: |caps| !is_placeholder(caps.get(0).map_or("", |m| m.as_str())),
            },
            BuiltinRule {
                name: "github_token",
                re: Regex::new(
                    r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})",
                )
                .unwrap(),
                accept: always,
            },
            BuiltinRule {
                name: "google_oauth",
                re: Regex::new(
                    r"\b(?:1//0[A-Za-z0-9_-]{30,}|ya29\.[A-Za-z0-9._-]{29,}[A-Za-z0-9_-]|GOCSPX-[A-Za-z0-9_-]{20,})",
                )
                .unwrap(),
                accept: |caps| !is_placeholder(caps.get(0).map_or("", |m| m.as_str())),
            },
            BuiltinRule {
                name: "api_key",
                re: Regex::new(
                    r"\b(?:sk-(?:proj-|ant-|live-|tgr-[a-z0-9-]+-)?[A-Za-z0-9_-]{20,}|sk_live_[A-Za-z0-9]{20,}|ctx7sk-[A-Za-z0-9_-]{20,}|AIza[0-9A-Za-z_-]{35}|AQ\.[A-Za-z0-9_-]{35,}|xox[baprs]-[0-9A-Za-z-]{12,}|tskey-(?:auth|api|client)-[A-Za-z0-9_-]{16,}|hvs\.[A-Za-z0-9_-]{20,}|tvly-[A-Za-z0-9_-]{20,}|BSA[A-Za-z0-9_-]{24,})",
                )
                .unwrap(),
                accept: accept_api_key,
            },
            BuiltinRule {
                name: "telegram_token",
                re: Regex::new(r"\b[0-9]{8,10}:AA[A-Za-z0-9_-]{33}\b").unwrap(),
                accept: always,
            },
            BuiltinRule {
                name: "jwt",
                re: Regex::new(
                    r"\beyJ[A-Za-z0-9_-]{12,}\.eyJ[A-Za-z0-9_-]{12,}\.[A-Za-z0-9_-]{16,}\b",
                )
                .unwrap(),
                accept: always,
            },
            BuiltinRule {
                name: "url_credentials",
                re: Regex::new(
                    r#"\b(?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|https?)://[^:\s/@"'<>]{1,64}:([^@\s"'<>{}$]{8,})@[A-Za-z0-9._-]{2,}"#,
                )
                .unwrap(),
                accept: accept_url_cred,
            },
            BuiltinRule {
                name: "bearer_token",
                re: Regex::new(r"(?i)\bBearer\s+([A-Za-z0-9._~+/=-]{20,})").unwrap(),
                accept: accept_bearer,
            },
            BuiltinRule {
                name: "secret_assignment",
                re: Regex::new(
                    r#"(?i)(?:\b|_)(?:api_?key|api_?secret|secret_?key|private_?key|access_?token|refresh_?token|client_?secret|master_?key|(?:db|database|redis)_?password|auth_?token|signing_?key|bot_?token|webhook_?secret|oauth_?token)["']?\s*[:=]\s*["']?([A-Za-z0-9/+_.-]{20,})["']?"#,
                )
                .unwrap(),
                accept: accept_camel_assignment,
            },
            BuiltinRule {
                name: "secret_assignment",
                re: Regex::new(r#"["']key["']\s*:\s*["']([A-Za-z0-9/+_.-]{32,})["']"#).unwrap(),
                accept: accept_generic_key,
            },
        ]
    })
}

/// Returns true if an environment variable name holds a secret (skipping URLs, paths, ports, etc.).
pub fn is_secret_env_name(name: &str) -> bool {
    let up = name.to_ascii_uppercase();
    const NON_SECRET_SUFFIXES: &[&str] = &[
        "_URL",
        "_URI",
        "_HOST",
        "_PORT",
        "_ADDR",
        "_PATH",
        "_DIR",
        "_FILE",
        "_SOCK",
        "_SOCKET",
        "_BASE",
        "_ENDPOINT",
        "_NAME",
        "_ENV",
        "_MODE",
        "_ENABLED",
        "_TIMEOUT",
        "_COUNT",
        "_LIMIT",
        "_INDEX",
        "_ID",
        "_TYPE",
        "_FORMAT",
        "_LEVEL",
        "_VERSION",
    ];
    if NON_SECRET_SUFFIXES.iter().any(|s| up.ends_with(s)) {
        return false;
    }
    if up.starts_with("TGR_CLIENT_") {
        return true;
    }
    const SECRET_SUFFIXES: &[&str] = &[
        "_KEY",
        "_TOKEN",
        "_SECRET",
        "_PASSWORD",
        "_PASS",
        "_PASSWD",
        "_CREDENTIAL",
        "_CREDENTIALS",
        "_COOKIE",
        "_APIKEY",
    ];
    if SECRET_SUFFIXES.iter().any(|s| up.ends_with(s)) {
        return true;
    }
    matches!(up.as_str(), "API_KEY" | "SECRET" | "TOKEN" | "PASSWORD")
}

fn is_secret_env_value(val: &str) -> bool {
    if val.len() < MIN_ENV_SECRET_LEN {
        return false;
    }
    if val.chars().any(char::is_whitespace) {
        return false;
    }
    if val.starts_with('/') || val.starts_with("./") {
        return false;
    }
    if (val.starts_with("http://") || val.starts_with("https://")) && !val.contains('@') {
        return false;
    }
    !is_placeholder(val)
}

fn parse_env_file(contents: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for raw_line in contents.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let line = line.strip_prefix("export ").map(str::trim).unwrap_or(line);
        let Some((k, v)) = line.split_once('=') else {
            continue;
        };
        let k = k.trim();
        if k.is_empty() {
            continue;
        }
        let mut v = v.trim();
        if v.len() >= 2
            && ((v.starts_with('"') && v.ends_with('"'))
                || (v.starts_with('\'') && v.ends_with('\'')))
        {
            v = &v[1..v.len() - 1];
        }
        out.push((k.to_string(), v.to_string()));
    }
    out
}

/// Exact-value secret loaded from the process environment or `env_file`.
/// Custom `Debug` omits `value` so secret bytes can never appear in logs or diagnostics.
#[derive(Clone)]
struct EnvSecret {
    /// Rule name reported in logs/metrics/headers/redactions: `env:<VAR_NAME>`.
    rule: String,
    value: String,
}

impl fmt::Debug for EnvSecret {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EnvSecret")
            .field("rule", &self.rule)
            .finish_non_exhaustive()
    }
}

fn collect_env_secrets(pairs: impl IntoIterator<Item = (String, String)>) -> Vec<EnvSecret> {
    let mut out = Vec::new();
    for (k, v) in pairs {
        if is_secret_env_name(&k) && is_secret_env_value(&v) {
            out.push(EnvSecret {
                rule: format!("env:{k}"),
                value: v,
            });
        }
    }
    out
}

fn merge_env_secrets(primary: &[EnvSecret], secondary: &[EnvSecret]) -> Vec<EnvSecret> {
    // Keep both process env and env_file values (deduplicated by exact value, preferring the
    // env_file rule name if a value appears in both) so rotated keys are masked immediately
    // while pre-rotation values still sitting in open sessions stay masked until restart.
    let mut by_val: HashMap<&str, &str> = HashMap::new();
    for e in secondary {
        by_val.insert(e.value.as_str(), e.rule.as_str());
    }
    for e in primary {
        by_val.insert(e.value.as_str(), e.rule.as_str());
    }
    let mut merged: Vec<EnvSecret> = by_val
        .into_iter()
        .map(|(v, r)| EnvSecret {
            rule: r.to_string(),
            value: v.to_string(),
        })
        .collect();
    // Longest value first so a superstring secret wins over any shorter substring.
    merged.sort_by(|a, b| {
        b.value
            .len()
            .cmp(&a.value.len())
            .then_with(|| a.rule.cmp(&b.rule))
    });
    merged
}

type FileStamp = (Option<SystemTime>, u64);

fn file_stamp(path: &Path) -> Option<FileStamp> {
    let md = std::fs::metadata(path).ok()?;
    Some((md.modified().ok(), md.len()))
}

fn load_env_file_secrets(path: &Path) -> Option<Vec<EnvSecret>> {
    let text = std::fs::read_to_string(path).ok()?;
    Some(collect_env_secrets(parse_env_file(&text)))
}

struct EnvCache {
    last_checked: Instant,
    stamp: Option<FileStamp>,
    merged: Arc<Vec<EnvSecret>>,
}

/// Parse an `extra_patterns` entry: optional `"name:regex"` (when `name` is ASCII `[a-z0-9_-]+`
/// followed by `:`), otherwise rule name `"custom"`.
fn parse_extra(spec: &str) -> (&str, &str) {
    if let Some((name, pat)) = spec.split_once(':') {
        if !name.is_empty()
            && !pat.is_empty()
            && name
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        {
            return (name, pat);
        }
    }
    ("custom", spec)
}

/// Validate regex syntax for `extra_patterns` and `ignore_patterns` at config load time.
pub fn validate(cfg: &Security) -> Result<(), String> {
    for spec in &cfg.extra_patterns {
        let (_, pat) = parse_extra(spec);
        Regex::new(pat).map_err(|e| format!("security.extra_patterns {spec:?}: {e}"))?;
    }
    for pat in &cfg.ignore_patterns {
        Regex::new(pat).map_err(|e| format!("security.ignore_patterns {pat:?}: {e}"))?;
    }
    Ok(())
}

/// Pre-compiled user rules and exact-value env secret cache stored on `App`.
pub struct Compiled {
    extra: Vec<(String, Regex)>,
    ignore: Vec<Regex>,
    process_env: Vec<EnvSecret>,
    env_file: Option<PathBuf>,
    reload_interval: Duration,
    env_cache: RwLock<EnvCache>,
}

impl Compiled {
    pub fn from_config(cfg: &Security) -> Self {
        let proc_pairs: Vec<(String, String)> = if cfg.env_secrets {
            std::env::vars().collect()
        } else {
            Vec::new()
        };
        Self::from_config_with_env(cfg, proc_pairs, ENV_RELOAD_INTERVAL)
    }

    fn from_config_with_env(
        cfg: &Security,
        proc_pairs: Vec<(String, String)>,
        reload_interval: Duration,
    ) -> Self {
        let extra = cfg
            .extra_patterns
            .iter()
            .filter_map(|spec| {
                let (name, pat) = parse_extra(spec);
                Regex::new(pat).ok().map(|re| (name.to_string(), re))
            })
            .collect();
        let ignore = cfg
            .ignore_patterns
            .iter()
            .filter_map(|pat| Regex::new(pat).ok())
            .collect();
        let process_env = if cfg.env_secrets {
            collect_env_secrets(proc_pairs)
        } else {
            Vec::new()
        };
        let env_file = if cfg.env_secrets && !cfg.env_file.is_empty() {
            Some(PathBuf::from(&cfg.env_file))
        } else {
            None
        };
        let (stamp, file_entries) = match env_file.as_deref() {
            Some(p) => (file_stamp(p), load_env_file_secrets(p).unwrap_or_default()),
            None => (None, Vec::new()),
        };
        let merged = Arc::new(merge_env_secrets(&file_entries, &process_env));
        Compiled {
            extra,
            ignore,
            process_env,
            env_file,
            reload_interval,
            env_cache: RwLock::new(EnvCache {
                last_checked: Instant::now(),
                stamp,
                merged,
            }),
        }
    }

    /// Returns the current exact-value env secret list, reloading `env_file` if its
    /// `(mtime, len)` changed since the last check.
    fn env_secrets(&self) -> Arc<Vec<EnvSecret>> {
        let Some(ref path) = self.env_file else {
            return Arc::clone(&self.env_cache.read().unwrap().merged);
        };
        {
            let guard = self.env_cache.read().unwrap();
            if guard.last_checked.elapsed() < self.reload_interval {
                return Arc::clone(&guard.merged);
            }
        }
        let mut guard = self.env_cache.write().unwrap();
        if guard.last_checked.elapsed() < self.reload_interval {
            return Arc::clone(&guard.merged);
        }
        guard.last_checked = Instant::now();
        let cur_stamp = file_stamp(path);
        if cur_stamp != guard.stamp {
            if let Some(file_entries) = load_env_file_secrets(path) {
                guard.stamp = cur_stamp;
                guard.merged = Arc::new(merge_env_secrets(&file_entries, &self.process_env));
            }
        }
        Arc::clone(&guard.merged)
    }
}

/// Scan every message in `req` (user text, assistant text, reasoning_content, tool outputs,
/// tool-call arguments, and system/developer prompts when `cfg.scan_system` is true).
/// Returns sorted, deduplicated rule names that matched (empty = clean).
pub fn scan_request(cfg: &Security, compiled: &Compiled, req: &Value) -> Vec<String> {
    let Some(msgs) = req.get("messages").and_then(Value::as_array) else {
        return Vec::new();
    };
    let env_list = if cfg.env_secrets {
        Some(compiled.env_secrets())
    } else {
        None
    };
    let env_slice: &[EnvSecret] = env_list.as_deref().map_or(&[], Vec::as_slice);
    let mut hits: BTreeSet<String> = BTreeSet::new();
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if !cfg.scan_system && (role == "system" || role == "developer") {
            continue;
        }
        let text = crate::sse::content_text(m.get("content"));
        if !text.is_empty() {
            scan_text(cfg, compiled, env_slice, &text, &mut hits);
        }
        if let Some(rc) = m.get("reasoning_content").and_then(Value::as_str) {
            if !rc.is_empty() {
                scan_text(cfg, compiled, env_slice, rc, &mut hits);
            }
        }
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                if let Some(args) = c.pointer("/function/arguments").and_then(Value::as_str) {
                    if !args.is_empty() {
                        scan_text(cfg, compiled, env_slice, args, &mut hits);
                    }
                }
            }
        }
    }
    hits.into_iter().collect()
}

/// Anonymise every credential/secret match across messages in `req` in-place (replacing secret
/// spans with stable `<REDACTED:rule#N>` placeholders) so the request can safely fall back to
/// cloud routing when the local target is unavailable. Returns the sorted, deduplicated list of
/// rules that triggered a redaction.
pub fn redact_request(cfg: &Security, compiled: &Compiled, req: &mut Value) -> Vec<String> {
    let Some(msgs) = req.get_mut("messages").and_then(Value::as_array_mut) else {
        return Vec::new();
    };
    let env_list = if cfg.env_secrets {
        Some(compiled.env_secrets())
    } else {
        None
    };
    let env_slice: &[EnvSecret] = env_list.as_deref().map_or(&[], Vec::as_slice);
    let mut state = RedactState::default();
    for m in msgs.iter_mut() {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if !cfg.scan_system && (role == "system" || role == "developer") {
            continue;
        }
        match m.get_mut("content") {
            Some(Value::String(s)) if !s.is_empty() => {
                *s = redact_text(cfg, compiled, env_slice, s, &mut state);
            }
            Some(Value::Array(parts)) => {
                for p in parts.iter_mut() {
                    let is_text = p
                        .get("type")
                        .and_then(Value::as_str)
                        .is_none_or(|t| t == "text");
                    if is_text {
                        if let Some(Value::String(s)) = p.get_mut("text") {
                            if !s.is_empty() {
                                *s = redact_text(cfg, compiled, env_slice, s, &mut state);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        if let Some(Value::String(rc)) = m.get_mut("reasoning_content") {
            if !rc.is_empty() {
                *rc = redact_text(cfg, compiled, env_slice, rc, &mut state);
            }
        }
        if let Some(calls) = m.get_mut("tool_calls").and_then(Value::as_array_mut) {
            for c in calls.iter_mut() {
                if let Some(Value::String(args)) = c.pointer_mut("/function/arguments") {
                    if !args.is_empty() {
                        *args = redact_text(cfg, compiled, env_slice, args, &mut state);
                    }
                }
            }
        }
    }
    state.hits.into_iter().collect()
}

#[derive(Default)]
struct RedactState {
    hits: BTreeSet<String>,
    counts: HashMap<String, usize>,
    seen: HashMap<(String, String), String>,
}

impl RedactState {
    fn placeholder(&mut self, rule: &str, secret: &str) -> String {
        let key = (rule.to_string(), secret.to_string());
        if let Some(p) = self.seen.get(&key) {
            return p.clone();
        }
        let n = self.counts.entry(rule.to_string()).or_insert(0);
        *n += 1;
        let p = format!("<REDACTED:{rule}#{n}>");
        self.seen.insert(key, p.clone());
        p
    }
}

fn redact_text(
    cfg: &Security,
    compiled: &Compiled,
    env_secrets: &[EnvSecret],
    raw: &str,
    st: &mut RedactState,
) -> String {
    let ignore_ranges: Vec<(usize, usize)> = compiled
        .ignore
        .iter()
        .flat_map(|ig| ig.find_iter(raw).map(|m| (m.start(), m.end())))
        .collect();
    let overlaps_ignore =
        |s: usize, e: usize| -> bool { ignore_ranges.iter().any(|&(is, ie)| s < ie && is < e) };

    // Collect (start, end, rule_name) spans across env secrets, built-in rules, and extra rules.
    let mut spans: Vec<(usize, usize, String)> = Vec::new();
    for env in env_secrets {
        for (start, _) in raw.match_indices(&env.value) {
            let end = start + env.value.len();
            if !overlaps_ignore(start, end) {
                spans.push((start, end, env.rule.clone()));
            }
        }
    }
    if cfg.builtin_rules {
        for r in builtin_rules() {
            for caps in r.re.captures_iter(raw) {
                if !(r.accept)(&caps) {
                    continue;
                }
                let Some(m) = caps
                    .get(1)
                    .filter(|m| !m.as_str().is_empty())
                    .or_else(|| caps.get(0))
                else {
                    continue;
                };
                if !overlaps_ignore(m.start(), m.end()) {
                    spans.push((m.start(), m.end(), r.name.to_string()));
                }
            }
        }
    }
    for (name, re) in &compiled.extra {
        for caps in re.captures_iter(raw) {
            let Some(m) = caps
                .get(1)
                .filter(|m| !m.as_str().is_empty())
                .or_else(|| caps.get(0))
            else {
                continue;
            };
            if !overlaps_ignore(m.start(), m.end()) {
                spans.push((m.start(), m.end(), name.clone()));
            }
        }
    }
    if spans.is_empty() {
        return raw.to_string();
    }
    // Sort by start ascending, then longest span first so wider rules (and exact env matches on
    // ties, since Rust sort is stable) win. Merge partially overlapping spans so no secret tail
    // bytes can survive redaction.
    spans.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));
    let mut merged: Vec<(usize, usize, String)> = Vec::with_capacity(spans.len());
    for (s, e, rule) in spans {
        st.hits.insert(rule.clone());
        if let Some(last) = merged.last_mut() {
            if s < last.1 {
                if e > last.1 {
                    last.1 = e;
                }
                continue;
            }
        }
        merged.push((s, e, rule));
    }

    let mut out = String::with_capacity(raw.len());
    let mut cur = 0;
    for (s, e, rule) in merged {
        out.push_str(&raw[cur..s]);
        let ph = st.placeholder(&rule, &raw[s..e]);
        out.push_str(&ph);
        cur = e;
    }
    out.push_str(&raw[cur..]);
    out
}

fn scan_text(
    cfg: &Security,
    compiled: &Compiled,
    env_secrets: &[EnvSecret],
    raw: &str,
    hits: &mut BTreeSet<String>,
) {
    let owned: String;
    let text: &str = if compiled.ignore.is_empty() {
        raw
    } else {
        let mut s = raw.to_string();
        for ig in &compiled.ignore {
            s = ig.replace_all(&s, " ").into_owned();
        }
        owned = s;
        &owned
    };
    for env in env_secrets {
        if !hits.contains(&env.rule) && text.contains(&env.value) {
            hits.insert(env.rule.clone());
        }
    }
    if cfg.builtin_rules {
        for r in builtin_rules() {
            if hits.contains(r.name) {
                continue;
            }
            for caps in r.re.captures_iter(text) {
                if (r.accept)(&caps) {
                    hits.insert(r.name.to_string());
                    break;
                }
            }
        }
    }
    for (name, re) in &compiled.extra {
        if !hits.contains(name) && re.is_match(text) {
            hits.insert(name.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn cfg() -> Security {
        Security {
            enabled: true,
            target: "local".into(),
            env_secrets: false,
            ..Security::default()
        }
    }

    fn scan(c: &Security, req: &Value) -> Vec<String> {
        let comp = Compiled::from_config_with_env(c, Vec::new(), ENV_RELOAD_INTERVAL);
        scan_request(c, &comp, req)
    }

    #[test]
    fn clean_coding_prompts_do_not_trigger() {
        let c = cfg();
        let req = json!({"messages": [
            {"role": "system", "content": "Follow instructions. Never print real keys; example placeholder sk-ant-api03-example1234567890abcdef12345"},
            {"role": "user", "content": format!("Check commit 2eb3362a792ca329ffc18c8eab3984aea8d623a9, sha256 e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855, uuid 550e8400-e29b-41d4-a716-446655440000, CSS class {slug}, division 1//0 and explain api_key = os.environ/LITELLM_MASTER_KEY and api_key: os.environ/GEMINI_25_API_KEY. Also: generic key field with \"key\": \"2eb3362a792ca329ffc18c8eab3984aea8d623a9\" and \"key\": \"550e8400-e29b-41d4-a716-446655440000\" and \"key\": \"e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855\" and \"key\": \"myVariableNameForSomeConfigOption\"", slug = concat!("sk-", "loading-skeleton-container"))},
            {"role": "assistant", "content": "Sure, also see postgres://user:password@localhost:5432/app and api_key = \"YOUR_API_KEY_HERE_12345678\" and LITELLM_MINIMAX_BASE_URL=https://api.minimax.io/v1"},
            {"role": "tool", "tool_call_id": "t1", "content": "-----BEGIN PRIVATE KEY-----\n1 key imported.\napi_key = /etc/tgr/secret_file_path_here\nmaster_key = ALL_CAPS_ENV_VAR_NAME_123\nGLM_API_KEY=ALL_CAPS_PLACEHOLDER_99999\nAWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE\nAuthorization: Bearer YOUR_TOKEN_HERE_12345\nAuthorization: Bearer ALL_CAPS_ENV_NAME_HERE_1"}
        ]});
        assert!(scan(&c, &req).is_empty(), "got {:?}", scan(&c, &req));
    }

    #[test]
    fn detects_private_keys_tokens_jwts_urls_bearer_google_oauth_ctx7_short_sk_and_tool_outputs() {
        let c = cfg();
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("-----BEGIN OPENSSH ", "PRIVATE KEY-----\nb3BlbnNzaC1rZXktdjEAAAAABG5vbmU=")}]})
            ),
            vec!["private_key"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "tool", "content": concat!("AWS_ACCESS_KEY_ID=", "AKIA", "9X7M2K4P8Q1R5T3V")}]})
            ),
            vec!["aws_key"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("token ", "ghp_", "1234567890abcdefghijklmnopqrstuvwxyz")}]})
            ),
            vec!["github_token"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("key ", "sk-proj-", "AbCdEf0123456789GhIjKlMnOpQrStUv")}]})
            ),
            vec!["api_key"]
        );
        // Short 25-char sk- key (22 chars after `sk-`, like APICLAW_API_KEY)
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("val ", "sk-", "Ab12Cd34Ef56Gh78Ij90Kl", " end")}]})
            ),
            vec!["api_key"]
        );
        // Context7 key
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("ctx ", "ctx7sk-", "1a2b3c4d-5e6f-7a8b-9c0d-1e2f3a4b5c6d")}]})
            ),
            vec!["api_key"]
        );
        // Google OAuth refresh token (1//0...), access token (ya29.), client secret (GOCSPX-)
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("rt ", "1//0", "4aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789-_AbCd")}]})
            ),
            vec!["google_oauth"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("at ", "ya29.", "a0AfH6SMBxYz0123456789_-AbCdEfGhIjKlMnOp.")}]})
            ),
            vec!["google_oauth"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("cs ", "GOCSPX-", "AbCdEf0123456789GhIjKlMnOpQr")}]})
            ),
            vec!["google_oauth"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("postgres://", "admin:S3cur3P4ss99", "@db.internal:5432/prod")}]})
            ),
            vec!["url_credentials"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("Authorization: Bearer ", "mF_9.B5f-4.1JqM2x9kL0pQz")}]})
            ),
            vec!["bearer_token"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("eyJ", "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.", "eyJzdWIiOiIxMjM0NTY3ODkwIn0.", "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c")}]})
            ),
            vec!["jwt"]
        );
        // Google AI Studio key (AQ. format, 53 chars: two capitals, dot, mixed-case/digit body)
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("AQ.", "AbCdEfGhIjKlMnOpQrStUvWxYz0123456789-_AbCdEfGhIjKlMn")}]})
            ),
            vec!["api_key"]
        );
        // Classic Google AIza key (AIza + 35 chars)
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("AIza", "AbCdEfGhIjKlMnOpQrStUvWxYz012345678")}]})
            ),
            vec!["api_key"]
        );
        // Generic JSON "key": "<random>" catches unknown vendors
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("{\"type\": \"api_key\", \"key\": \"", "aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789-_AbCd", "\"}")}]})
            ),
            vec!["secret_assignment"]
        );
        // Prefixed env var assignment + JSON key assignment
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": "GLM_API_KEY=9a8b7c6d5e4f3a2b1c0d9e8f.AbCdEf012345"}]})
            ),
            vec!["secret_assignment"]
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": "{\"client_secret\": \"k9X2mP7qR4vL8nT1wZ5cA3\"}"}]})
            ),
            vec!["secret_assignment"]
        );
        // False positives: file path in JSON "key" field, and unquoted camelCase expression.
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": "{\"key\": \"hosts/b550/monitoring/Ai_Quota_Exporter_V2.py\"}"}]})
            ),
            Vec::<String>::new()
        );
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": "const apiKey = getApiKeyFromVault1234567890;"}]})
            ),
            Vec::<String>::new()
        );
        // Real camelCase unquoted key still matches (32+ chars, random).
        assert_eq!(
            scan(
                &c,
                &json!({"messages": [{"role": "user", "content": concat!("const apiKey = ", "a1B2c3D4e5F6g7H8i9J0k1L2m3N4o5P6q7R8s9T0u1V2w3X4y5Z6")}]})
            ),
            vec!["secret_assignment"]
        );
        // secret inside a tool_call's arguments (e.g. bash command)
        let tc = json!({"messages": [
            {"role": "assistant", "content": null, "tool_calls": [
                {"id": "1", "type": "function", "function": {"name": "bash", "arguments": concat!("{\"command\":\"export ", "db_password=", "k9X2mP7qR4vL8nT1wZ5c\"}")}}
            ]}
        ]});
        assert_eq!(scan(&c, &tc), vec!["secret_assignment"]);
    }

    #[test]
    fn scans_and_redacts_system_prompts_by_default_and_can_disable() {
        let mut c = cfg();
        let sys_tok = concat!("sk-ant-api03-", "1234567890abcdef1234567890");
        let mut req = json!({"messages": [
            {"role": "system", "content": format!("sys {sys_tok}")},
            {"role": "user", "content": "hello"}
        ]});
        assert_eq!(scan(&c, &req), vec!["api_key"]);
        let comp = Compiled::from_config_with_env(&c, Vec::new(), ENV_RELOAD_INTERVAL);
        let red = redact_request(&c, &comp, &mut req);
        assert_eq!(red, vec!["api_key"]);
        assert!(!req.to_string().contains(sys_tok));
        assert!(scan_request(&c, &comp, &req).is_empty());

        // When scan_system = false, system messages are skipped.
        c.scan_system = false;
        let req2 = json!({"messages": [
            {"role": "system", "content": format!("sys {sys_tok}")},
            {"role": "user", "content": "hello"}
        ]});
        assert!(scan(&c, &req2).is_empty());
    }

    #[test]
    fn exact_env_secret_masking_and_hot_reload_without_leaking_values() {
        let dir = std::env::temp_dir().join(format!("tgr_sec_test_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let env_path = dir.join("test.env");

        let glm_v1 = "9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d.XyZ12345AbCdEf01";
        let gemma_v1 = "f1e2d3c4b5a69788796a5b4c3d2e1f0a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e";
        let redis_v1 = "r3d1sP4ssW0rd9x8y7z6w5v4u3t2s1r0q9p8o7n6m5l4k3j2";
        let base_url = "https://api.minimax.io/v1";
        std::fs::write(
            &env_path,
            format!(
                "# comment\nGLM_API_KEY={glm_v1}\nB550_GEMMA_API_KEY=\"{gemma_v1}\"\nTGR_PIN_REDIS_PASSWORD='{redis_v1}'\nLITELLM_MINIMAX_BASE_URL={base_url}\n"
            ),
        )
        .unwrap();

        let c = Security {
            enabled: true,
            target: "local".into(),
            env_secrets: true,
            env_file: env_path.to_string_lossy().into_owned(),
            ..Security::default()
        };
        let proc_env = vec![
            ("TGR_CLIENT_TA_MYMAC".into(), concat!("sk-", "tgr-mymac-11223344556677889900aabbccdd").into()),
            ("HOME".into(), "/Users/someone_with_a_long_home_directory".into()),
            ("SSH_AUTH_SOCK".into(), "/private/tmp/com.apple.launchd.12345/Listeners".into()),
        ];
        let comp = Compiled::from_config_with_env(&c, proc_env, Duration::from_millis(0));

        // Non-secrets like LITELLM_MINIMAX_BASE_URL must NOT trigger.
        let clean = json!({"messages": [{"role": "user", "content": format!("url {base_url} home /Users/someone_with_a_long_home_directory")}]});
        assert!(scan_request(&c, &comp, &clean).is_empty());

        // Arbitrary surrounding text (no prefix, no assignment, glued to punctuation/letters) must match!
        let mut req = json!({"messages": [{
            "role": "user",
            "content": format!("bare({glm_v1}) and glued{gemma_v1}tail and [{redis_v1}]")
        }]});
        let hits = scan_request(&c, &comp, &req);
        assert_eq!(
            hits,
            vec!["env:B550_GEMMA_API_KEY", "env:GLM_API_KEY", "env:TGR_PIN_REDIS_PASSWORD"]
        );
        // Rule names must never contain the secret values.
        for h in &hits {
            assert!(!h.contains(glm_v1) && !h.contains(gemma_v1) && !h.contains(redis_v1));
        }

        let red = redact_request(&c, &comp, &mut req);
        assert_eq!(
            red,
            vec!["env:B550_GEMMA_API_KEY", "env:GLM_API_KEY", "env:TGR_PIN_REDIS_PASSWORD"]
        );
        let s = req.to_string();
        assert!(!s.contains(glm_v1) && !s.contains(gemma_v1) && !s.contains(redis_v1));
        assert!(s.contains("<REDACTED:env:GLM_API_KEY#1>"));
        assert!(s.contains("<REDACTED:env:B550_GEMMA_API_KEY#1>"));
        assert!(s.contains("<REDACTED:env:TGR_PIN_REDIS_PASSWORD#1>"));
        assert!(scan_request(&c, &comp, &req).is_empty());

        // Rotate GLM_API_KEY in env_file (change length so file_stamp definitely changes).
        let glm_v2 = "11223344556677889900aabbccddeeff.RotatedKey9988776655";
        std::fs::write(&env_path, format!("GLM_API_KEY={glm_v2}\n")).unwrap();
        let req_v2 = json!({"messages": [{"role": "user", "content": format!("new {glm_v2}")}]});
        assert_eq!(scan_request(&c, &comp, &req_v2), vec!["env:GLM_API_KEY"]);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn redact_request_anonymises_all_secret_spans_and_leaves_clean_prompt() {
        let mut c = cfg();
        c.scan_system = false;
        c.ignore_patterns = vec![concat!("AKIA", "00000000IGNORED1").into()];
        let pem = concat!(
            "-----BEGIN RSA ",
            "PRIVATE KEY-----\nMIIEowIBAAKCAQEAtestlineone1234\nABCD==\n-----END RSA ",
            "PRIVATE KEY-----"
        );
        let tok = concat!("ghp_", "1234567890abcdefghijklmnopqrstuvwxyz");
        let bearer = "mF_9.B5f-4.1JqM2x9kL0pQz";
        let dbpass = "S3cur3P4ss99";
        let assign = "k9X2mP7qR4vL8nT1wZ5c";
        let g_refresh = concat!("1//0", "4aBcDeFgHiJkLmNoPqRsTuVwXyZ0123456789-_AbCd");
        let g_secret = concat!("GOCSPX-", "AbCdEf0123456789GhIjKlMnOpQr");
        let ctx7 = concat!("ctx7sk-", "1a2b3c4d-5e6f-7a8b-9c0d-1e2f3a4b5c6d");
        let ignored = concat!("AKIA", "00000000IGNORED1");
        let sys_tok = concat!("sk-ant-api03-", "1234567890abcdef1234567890");
        let mut req = json!({"messages": [
            {"role": "system", "content": format!("sys {sys_tok}")},
            {"role": "user", "content": format!("key:\n{pem}\ndb: postgres://admin:{dbpass}@db.internal:5432/app\nhdr: Bearer {bearer}\ng: {g_refresh} {g_secret} {ctx7}\nok: {ignored}")},
            {"role": "assistant", "content": [{"type": "text", "text": format!("reusing {tok} and {tok}")}],
             "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": format!("{{\"cmd\":\"export db_password={assign}\"}}")}}]}
        ]});
        let comp = Compiled::from_config_with_env(&c, Vec::new(), ENV_RELOAD_INTERVAL);
        let rules = redact_request(&c, &comp, &mut req);
        assert!(rules.contains(&"private_key".to_string()));
        assert!(rules.contains(&"url_credentials".to_string()));
        assert!(rules.contains(&"bearer_token".to_string()));
        assert!(rules.contains(&"github_token".to_string()));
        assert!(rules.contains(&"google_oauth".to_string()));
        assert!(rules.contains(&"api_key".to_string()));
        assert!(rules.contains(&"secret_assignment".to_string()));
        let s = req.to_string();
        assert!(!s.contains("MIIEowIBAAKCAQEA"), "PEM leaked: {s}");
        assert!(!s.contains(dbpass), "dbpass leaked: {s}");
        assert!(!s.contains(bearer), "bearer leaked: {s}");
        assert!(!s.contains(tok), "tok leaked: {s}");
        assert!(!s.contains(assign), "assign leaked: {s}");
        assert!(!s.contains(g_refresh), "g_refresh leaked: {s}");
        assert!(!s.contains(g_secret), "g_secret leaked: {s}");
        assert!(!s.contains(ctx7), "ctx7 leaked: {s}");
        assert!(s.contains("postgres://admin:<REDACTED:url_credentials#1>@db.internal:5432/app"));
        assert!(s.contains("Bearer <REDACTED:bearer_token#1>"));
        assert!(s.contains("reusing <REDACTED:github_token#1> and <REDACTED:github_token#1>"));
        assert!(s.contains("export db_password=<REDACTED:secret_assignment#1>"));
        assert!(s.contains(ignored), "ignored fixture should stay");
        assert!(s.contains(sys_tok), "system message stays untouched when scan_system=false");
        // Re-scan must now be completely clean
        assert!(
            scan_request(&c, &comp, &req).is_empty(),
            "post-redact hits: {:?}",
            scan_request(&c, &comp, &req)
        );
    }

    #[test]
    fn extra_and_ignore_patterns_work() {
        let mut c = cfg();
        c.extra_patterns = vec!["internal_tag:CONFIDENTIAL-PROJ-[0-9]{4}".into()];
        let tok = concat!("AKIA", "9X7M2K4P8Q1R5T3V");
        c.ignore_patterns = vec![tok.into()];
        let req = json!({"messages": [
            {"role": "user", "content": format!("doc {tok} and CONFIDENTIAL-PROJ-4201")}
        ]});
        assert_eq!(scan(&c, &req), vec!["internal_tag"]);
    }
}
