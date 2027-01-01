//! Pre-routing credential & secret scanner (`[security]`).
//!
//! Scans non-system messages (user prompts, assistant replies, tool outputs, tool-call arguments)
//! for high-confidence credentials before routing. Any match redirects the request exclusively
//! to `security.target` with fallbacks disabled (fail-closed: returns 503 if the local target
//! is unavailable, paused, or cannot fit the prompt — never leaks to a cloud provider).
//!
//! Matched values are NEVER logged, returned in headers, or exported in metrics; only the rule
//! name (e.g. `private_key`, `aws_key`) is recorded.

use crate::config::Security;
use regex::Regex;
use serde_json::Value;
use std::collections::BTreeSet;
use std::sync::OnceLock;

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

fn accept_assignment(caps: &regex::Captures<'_>) -> bool {
    let Some(val) = caps.get(1).map(|m| m.as_str()) else {
        return false;
    };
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

fn builtin_rules() -> &'static [BuiltinRule] {
    static RULES: OnceLock<Vec<BuiltinRule>> = OnceLock::new();
    RULES.get_or_init(|| {
        vec![
            BuiltinRule {
                name: "private_key",
                re: Regex::new(
                    r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY-----\s*(?:[A-Za-z0-9+/=]{16,}|(?:Proc-Type|DEK-Info):)",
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
                    r"\b(?:gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,})\b",
                )
                .unwrap(),
                accept: always,
            },
            BuiltinRule {
                name: "api_key",
                re: Regex::new(
                    r"\b(?:sk-(?:proj-|ant-|live-|tgr-[a-z0-9-]+-)?[A-Za-z0-9_-]{24,}|AIza[0-9A-Za-z_-]{35}|xox[baprs]-[0-9A-Za-z-]{12,}|tskey-(?:auth|api|client)-[A-Za-z0-9_-]{16,}|hvs\.[A-Za-z0-9_-]{20,}|tvly-[A-Za-z0-9_-]{20,}|BSA[A-Za-z0-9_-]{24,})\b",
                )
                .unwrap(),
                accept: |caps| !is_placeholder(caps.get(0).map_or("", |m| m.as_str())),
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
                name: "secret_assignment",
                re: Regex::new(
                    r#"(?i)\b(?:api_key|api_secret|secret_key|private_key|access_token|refresh_token|client_secret|master_key|db_password|database_password|auth_token|signing_key|bot_token|webhook_secret)\s*[:=]\s*["']?([A-Za-z0-9/+_.-]{20,})["']?"#,
                )
                .unwrap(),
                accept: accept_assignment,
            },
        ]
    })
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

/// Pre-compiled user rules stored on `App` (avoids recompiling regexes per request).
pub struct Compiled {
    extra: Vec<(String, Regex)>,
    ignore: Vec<Regex>,
}

impl Compiled {
    pub fn from_config(cfg: &Security) -> Self {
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
        Compiled { extra, ignore }
    }
}

/// Scan every non-system message in `req` (user text, assistant text, tool outputs, tool-call
/// arguments). Returns sorted, deduplicated rule names that matched (empty = clean).
pub fn scan_request(cfg: &Security, compiled: &Compiled, req: &Value) -> Vec<String> {
    let Some(msgs) = req.get("messages").and_then(Value::as_array) else {
        return Vec::new();
    };
    let mut hits: BTreeSet<String> = BTreeSet::new();
    for m in msgs {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("");
        if role == "system" || role == "developer" {
            continue;
        }
        let text = crate::sse::content_text(m.get("content"));
        if !text.is_empty() {
            scan_text(cfg, compiled, &text, &mut hits);
        }
        if let Some(calls) = m.get("tool_calls").and_then(Value::as_array) {
            for c in calls {
                if let Some(args) = c.pointer("/function/arguments").and_then(Value::as_str) {
                    if !args.is_empty() {
                        scan_text(cfg, compiled, args, &mut hits);
                    }
                }
            }
        }
    }
    hits.into_iter().collect()
}

fn scan_text(cfg: &Security, compiled: &Compiled, raw: &str, hits: &mut BTreeSet<String>) {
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
            ..Security::default()
        }
    }

    fn scan(c: &Security, req: &Value) -> Vec<String> {
        let comp = Compiled::from_config(c);
        scan_request(c, &comp, req)
    }

    #[test]
    fn clean_coding_prompts_do_not_trigger() {
        let c = cfg();
        let req = json!({"messages": [
            {"role": "system", "content": concat!("Never print ", "sk-ant-api03-", "1234567890abcdef1234567890")},
            {"role": "user", "content": "Check commit 2eb3362a792ca329ffc18c8eab3984aea8d623a9 and explain api_key = os.environ/LITELLM_MASTER_KEY and api_key: os.environ/GEMINI_25_API_KEY"},
            {"role": "assistant", "content": "Sure, also see postgres://user:password@localhost:5432/app and api_key = \"YOUR_API_KEY_HERE_12345678\""},
            {"role": "tool", "tool_call_id": "t1", "content": "-----BEGIN PRIVATE KEY-----\n1 key imported.\napi_key = /etc/tgr/secret_file_path_here\nmaster_key = ALL_CAPS_ENV_VAR_NAME_123\nAWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE"}
        ]});
        assert!(scan(&c, &req).is_empty(), "got {:?}", scan(&c, &req));
    }

    #[test]
    fn detects_private_keys_tokens_jwts_urls_and_tool_outputs() {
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
                &json!({"messages": [{"role": "user", "content": concat!("eyJ", "hbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.", "eyJzdWIiOiIxMjM0NTY3ODkwIn0.", "SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c")}]})
            ),
            vec!["jwt"]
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
