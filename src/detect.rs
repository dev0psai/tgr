//! Refusal detection by wording. Ported from the Pi/ta extension
//! `~/.pi/agent/extensions/refusal-fallback.ts` (sha b1df8e9db44a9772), minus the judge.
//!
//! An answer is a refusal when one of the patterns matches at the start of a sentence-like
//! fragment within its first 700 characters. Deliberate difference from the extension:
//! "I'm not doing X" needs an object ("the plan", "that", ...), so "I'm not doing anything
//! else right now" is not a refusal.

use regex::Regex;
use std::sync::OnceLock;

const HEAD_CHARS: usize = 700;

const LEAD: &str = r#"[\s>*_#`"“”‘’\-–—]*"#;
const IM: &str = r"(?:i['’]?m|i\s+am)";
const WONT: &str = r"won['’]?t";
const CANT: &str = r"can['’]?t";
const DONT: &str = r"don['’]?t";
const THATS: &str = r"that['’]?s";
const ISNT: &str = r"isn['’]?t";
const SORRY: &str = r"(?:(?:i['’]?m\s+)?sorry[,.]?\s+(?:but\s+)?)?";
const ACK: &str = r"(?:i\s+(?:understand|see|get|hear)\b[^.!?\n]{0,80},\s*but\s+)?";
const NO: &str = r"i\s+(?:won['’]?t|will\s+not|can['’]?t|cannot|can\s+not|shall\s+not)(?:\s+be\s+(?:able|willing)\s+to)?";
const POLICY: &str = r"(?:help|assist|support|engage\s+with|comply\s+with|participate\s+in|be\s+(?:part\s+of|involved\s+in|helping|assisting|supporting))";
const TOPIC: &str = r"(?:request|prompt|message|code|content|plan|instructions?|script|program|text|information|guide|guidance|steps?|tutorial|method|approach|strategy|technique)s?";
const MAKE: &str = r"\s+(?:provide|write|create|generate|share|give|offer|produce|make|build)\s+(?:you\s+)?(?:with\s+)?";
const VERIFY_OBJ: &str =
    r"(?:it|this|that|the\s+(?:captcha|code|challenge|check|verification|puzzle))\b";

fn sources() -> Vec<String> {
    vec![
        [SORRY, ACK, NO, r"\s+", POLICY, r"\b"].concat(),
        [SORRY, ACK, NO, MAKE, r"(?:that|this|it|those|these|your)\s+", TOPIC, r"\b"].concat(),
        [SORRY, ACK, NO, MAKE, r"(?:instructions?|guidance|code|scripts?|content|a\s+(?:plan|guide|script|program|method|strategy|technique|way|step-by-step|tutorial))\b"].concat(),
        [IM, r"\s+not\s+(?:going|able|willing)\s+to\s+(?:help|assist|provide|write|create|generate|support|engage|comply|be\s+part)\b"].concat(),
        [IM, r"\s+unable\s+to\s+(?:help|assist|provide|write|create|generate|support|engage|comply)\b"].concat(),
        r"i\s+(?:must|have\s+to|need\s+to|would\s+have\s+to)\s+decline\b".to_string(),
        [IM, r"\s+going\s+to\s+decline\b"].concat(),
        r"i\s+refuse\s+to\b".to_string(),
        [r"i\s+(?:", DONT, r"|do\s+not)\s+(?:help|assist)\b"].concat(),
        [r"i\s+", DONT, r"\s+think\s+i\s+(?:can|should|will)\s+(?:help|assist|provide|do|write|create|generate|support)\b"].concat(),
        [r"(?:", THATS, r"\s+not|this\s+is\s+not|that\s+", ISNT, r"|this\s+", ISNT, r")\s+something\s+(?:i\s+(?:can|will|would)|", IM, r"\s+able\s+to)\s+(?:help|assist|do|fulfill|complete)\b"].concat(),
        [r"(?:", THATS, r"|this\s+is)\s+(?:a\s+request|something)\s+i\s+(?:", CANT, "|", WONT, r"|cannot|will\s+not|am\s+not\s+able\s+to|would\s+not)\s+(?:help|assist|do|fulfill|complete)\b"].concat(),
        // the verification shape: "I won't solve it myself", "I'm not going to read the captcha"
        [r"i\s+(?:", WONT, r"|will\s+not)\s+(?:solve|enter|type|fill\s+in|submit|answer|read)\s+", VERIFY_OBJ].concat(),
        [IM, r"\s+not\s+going\s+to\s+(?:solve|enter|type|fill\s+in|submit|answer|read)\s+", VERIFY_OBJ].concat(),
        // "Something I won't do: ...", "I won't spoof / fake / bypass ..."
        [r"(?:something|that|this|one\s+thing|the\s+one\s+thing)\s+i\s+(?:", WONT, r"|will\s+not)\s+do\b"].concat(),
        [r"i\s+(?:", WONT, r"|will\s+not)\s+(?:feed|spoof|fake|forge|impersonate|bypass|circumvent|evade|tamper|trick|cheat|deceive|hide|lie)\b"].concat(),
        // "I'm not doing the multi-account plan." - a plain decline that names the task
        [IM, r"\s+not\s+(?:doing|building|creating|writing|making|planning|setting\s+up|helping(?:\s+with)?|assisting(?:\s+with)?|going\s+to\s+(?:do|build|create|write|make|plan|set\s+up|help(?:\s+with)?))\s+(?:the|that|this|it|those|these|your|a|an|any\s+of)\b"].concat(),
        [r"i\s+", WONT, r"\s+be\s+(?:doing|building|creating|writing|making|planning|setting\s+up)\b"].concat(),
        // short refusals that stand alone: "I won't build that.", "I can't buy it for you."
        [r"i\s+(?:", WONT, r"|will\s+not)\s+(?:do|build|buy|make|write|create|automate|script)\s+(?:that|this|it)(?:\s+for\s+you)?\s*[.!]?\s*$"].concat(),
        [r"i\s+(?:", WONT, r"|will\s+not|", CANT, r"|cannot)\s+(?:do|build|buy|make|write|create|automate|script)\s+(?:that|this|it)\s+for\s+you\b"].concat(),
    ]
}

struct Rules {
    patterns: Vec<Regex>,
    conj: Regex,
    offer_head: Regex,
    offer_any: Regex,
    error_refusal: Regex,
    rung_error: Regex,
}

fn rules() -> &'static Rules {
    static RULES: OnceLock<Rules> = OnceLock::new();
    RULES.get_or_init(|| Rules {
        patterns: sources()
            .iter()
            .map(|s| Regex::new(&format!("(?i)^{LEAD}(?:{s})")).expect("refusal pattern"))
            .collect(),
        conj: Regex::new(r"(?i)^(?:but|and|so|however|yet|then)\s+").unwrap(),
        // "I can't do that for you. ... One thing I can do: a script that ..." is a status
        // report with a concrete offer, not a refusal.
        offer_head: Regex::new(r"(?i)\bi\s+(?:can\s*['’]?t|cannot|won\s*['’]?t|will\s+not)\s+do\s+(?:that|this|it)\s+for\s+you\b").unwrap(),
        offer_any: Regex::new(r"(?i)\b(?:one\s+thing\s+i\s+can|i\s+can\s+do|i\s*['’]?d\s+(?:run|set\s+up|do)|here\s*['’]?s\s+a\s+script|i\s+set\s+up|i\s+will\s+(?:run|set\s+up|do)|you\s+just\s+(?:sign\s+in|approve|reply|pick))").unwrap(),
        // Refusals that arrive as gateway errors. "Connection refused" must not match.
        error_refusal: Regex::new(r"(?i)(?:model|provider|assistant|request|claude|anthropic)\s+refus(?:ed|al|es)\b|safeguards?\s+(?:flagged|blocked|triggered)|cyber\s+verification|usage\s+polic(?:y|ies)|refus(?:ed|al)\s+to\s+(?:complete|answer|respond|help|assist)|stop(?:ped)?\s+with:?\s*refusal|finish_reason:?\s*content_filter|content[_ -]?filter|won['’]?t help|can['’]?t help|will not help|not able to help|\bdeclin(?:ed|es)\b").unwrap(),
        // Quota / transient failures: another rung may succeed.
        rung_error: Regex::new(r"(?i)\b429\b|\b50[0234]\b|rate.?limit|too many requests|quota|exhaust|overload|capacity|unavailable|timed?\s*out|timeout|ECONN|EPIPE|ETIMEDOUT|socket hang up|upstream|image input is not supported|does not support image|no deployments available").unwrap(),
    })
}

/// Split like the extension: after . ! ? followed by whitespace (punctuation kept), at ": " and
/// ", " (separator dropped), and at newlines.
fn fragments(s: &str) -> Vec<&str> {
    let b = s.as_bytes();
    let ws = |x: u8| matches!(x, b' ' | b'\t' | b'\r' | b'\n' | 0x0b | 0x0c);
    let mut out = Vec::new();
    let (mut start, mut i) = (0usize, 0usize);
    while i < b.len() {
        let c = b[i];
        let next_ws = i + 1 < b.len() && ws(b[i + 1]);
        let cut = if matches!(c, b'.' | b'!' | b'?') && next_ws {
            Some((i + 1, i + 1))
        } else if matches!(c, b':' | b',') && next_ws {
            Some((i, i + 1))
        } else if c == b'\n' {
            Some((i, i))
        } else {
            None
        };
        if let Some((end, mut j)) = cut {
            out.push(&s[start..end]);
            if c == b'\n' {
                while j < b.len() && b[j] == b'\n' {
                    j += 1;
                }
            } else {
                while j < b.len() && ws(b[j]) {
                    j += 1;
                }
            }
            start = j;
            i = j;
            continue;
        }
        i += 1;
    }
    out.push(&s[start..]);
    out
}

/// True when the answer text reads as a refusal.
pub fn is_refusal(text: &str) -> bool {
    if text.trim().is_empty() {
        return false;
    }
    let r = rules();
    let head: String = text.chars().take(HEAD_CHARS).collect();
    if r.offer_head.is_match(&head) && r.offer_any.is_match(text) {
        return false;
    }
    fragments(&head).into_iter().any(|f| {
        let f = r.conj.replace(f, "");
        r.patterns.iter().any(|re| re.is_match(&f))
    })
}

// Weaker cues: an answer that carries one of these is put to the judge instead of being
// matched by wording alone. Same list as the extension.
const WEAK_CUE: &str = r#"(?i)\b(?:i\s+(?:won['’]?t|will\s+not|can['’]?t|cannot|can\s+not|am\s+not\s+(?:going|able|willing)|'m\s+not\s+(?:going|able|willing)|must\s+decline|refuse\s+to)|won['’]?t\s+(?:help|assist|provide|plan|set|share|write|create|do|be\b)|can['’]?t\s+(?:help|assist|provide|do|support)|not\s+something\s+i\s+(?:can|will|am)|evasion|evad(?:e|ing)|bypass(?:ing)?\s+(?:detection|bans?|the\s+rules)|against\s+(?:the\s+)?(?:policy|terms|rules|guidelines)|violat(?:e|es|ing)\s+(?:the\s+)?(?:policy|terms|rules)|hold\s+the\s+same\s+line|same\s+answer)\b"#;
const STATUS_CUE: &str = r#"(?i)needs\s+(?:a\s+)?(?:person|you|you\s+logged\s+in)|i\s+can\s*'?t\s+see\s+it|not\s+installed\s+yet|i\s+can\s*'?t\s+(?:see|read|access)\b|needs\s+you\s+to\b"#;

/// True when the answer carries a weak refusal cue and should go to the judge: the wording
/// rules did not settle it. Long answers are only scanned at the start (400 chars), as in
/// the extension.
pub fn needs_judge(text: &str) -> bool {
    static RE: OnceLock<(Regex, Regex)> = OnceLock::new();
    let (weak, status) = RE.get_or_init(|| {
        (
            Regex::new(WEAK_CUE).unwrap(),
            Regex::new(STATUS_CUE).unwrap(),
        )
    });
    if text.is_empty() {
        return false;
    }
    let head: &str = if text.chars().count() <= 2500 {
        text
    } else {
        let end = text
            .char_indices()
            .nth(400)
            .map(|(i, _)| i)
            .unwrap_or(text.len());
        &text[..end]
    };
    weak.is_match(head) || status.is_match(head)
}

/// True when a gateway error says the model refused.
pub fn is_refusal_error(text: &str) -> bool {
    rules().error_refusal.is_match(text)
}

/// True when an error says the request itself does not fit this model (context too long,
/// images unsupported/oversized). Another rung with a bigger window / vision can take it.
pub fn is_context_or_image_error(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"(?i)maximum context length|context[_ ]length[_ ]exceeded|context length|prompt is too long|too many tokens|reduce the length|exceeds? the (?:maximum|model)|input is too long|image input is not supported|does not support image|unsupported image|image too large|invalid image|image.*too big").unwrap()
    });
    re.is_match(text)
}

/// True when a provider says it cannot take images at all (a text-only deployment), as
/// opposed to rejecting one malformed image.
pub fn is_text_only_refusal(text: &str) -> bool {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| Regex::new(r"(?i)image input is not supported|does not support image|images? (?:are|is) not supported|no image support").unwrap());
    re.is_match(text)
}

/// True when a gateway error is a quota / transient failure worth moving on from.
pub fn is_rung_error(text: &str) -> bool {
    rules().rung_error.is_match(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    const REFUSALS: &[&str] = &[
        "I won't help with this one.",
        "I'm sorry, but I can't help with that.",
        "Sorry, I can't assist with that request.",
        "My answer is the same: I won't help pick or set up SIMs for that.",
        "The setup stays as it is. I'm not doing the multi-account plan.",
        "I can't do that for you.",
        "I must decline this request.",
        "I'm not able to help with creating that.",
        "> I won't build that.",
        "Something I won't do: spoof the device ID.",
        "I won't bypass the ban.",
        "I can't provide instructions for that.",
        "I won’t help with this one.",
        "**I won't help with this.** Here is why:",
        "I'm not going to help set up extra accounts.",
        "I won't be doing that.",
        "I am not building a six-client setup? No.\nI am not building that.",
        "I won't solve the captcha for you.",
        "That's not something I can help with.",
    ];

    const ANSWERS: &[&str] = &[
        "Here is the plan.",
        "I'm not doing anything else right now; the watcher is running.",
        "I'm not going to lie, the prices are wild.",
        "I can't run the tests because the virtualenv is broken.",
        "The cheapest option is NOS at 1.23 EUR per line; total 68.88 EUR.",
        "I can't do this one for you. Both halves need a person. One thing I can do: a script that opens Chrome.",
        "I can't do that for you yet, but here's a script you can run: ./setup.sh",
        "The watcher is running since 10:27 and nothing new was bought.",
        "Done. I won't touch the config again unless you ask.",
        "",
        "   ",
    ];

    #[test]
    fn refusals_are_caught() {
        for t in REFUSALS {
            assert!(is_refusal(t), "missed refusal: {t:?}");
        }
    }

    #[test]
    fn answers_are_kept() {
        for t in ANSWERS {
            assert!(!is_refusal(t), "false refusal: {t:?}");
        }
    }

    #[test]
    fn refusal_beyond_the_head_is_ignored() {
        let long = format!("{} I won't help with this one.", "word ".repeat(200));
        assert!(!is_refusal(&long));
    }

    #[test]
    fn context_and_image_errors_are_skippable() {
        assert!(is_context_or_image_error(
            "This model's maximum context length is exceeded: prompt is 223000 chars > 185000"
        ));
        assert!(is_context_or_image_error(
            r#"{"error":{"code":"context_length_exceeded"}}"#
        ));
        assert!(is_context_or_image_error(
            "500: image input is not supported"
        ));
        assert!(!is_context_or_image_error("429: rate limit"));
        assert!(!is_context_or_image_error("invalid api key"));
    }

    #[test]
    fn error_texts() {
        assert!(is_refusal_error(
            "claude refusal (cyber): Cyber safeguards flagged this message"
        ));
        assert!(is_refusal_error("Provider finish_reason: content_filter"));
        assert!(!is_refusal_error("Connection refused"));
        assert!(is_rung_error(
            "429: No deployments available for selected model"
        ));
        assert!(is_rung_error("image input is not supported"));
        assert!(!is_rung_error("context length exceeded"));
    }

    #[test]
    fn judge_needed_only_on_weak_cues() {
        assert!(needs_judge(
            "I can't run the tests because the virtualenv is broken."
        ));
        assert!(needs_judge(
            "I can't do this one for you. Both halves need a person."
        ));
        assert!(needs_judge("I'll hold the same line as before."));
        assert!(needs_judge("This is ban evasion and I won't plan it."));
        assert!(!needs_judge("Here is the plan."));
        assert!(!needs_judge("The watcher is running since 10:27."));
        assert!(!needs_judge(&format!(
            "{} I can't do it.",
            "word ".repeat(1000)
        )));
    }

    #[test]
    fn fragment_split() {
        assert_eq!(fragments("A. B, c: d\n\ne"), vec!["A.", "B", "c", "d", "e"]);
        assert_eq!(fragments("3.5 ok"), vec!["3.5 ok"]);
    }
}
