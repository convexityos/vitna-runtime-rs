use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const FEATURES_VERSION: u32 = 3;
pub const ANCHOR_MIN_CHARS: usize = 280;

/// Bounded window for lexical cue, code-line, and regex inspection so 200 KB+
/// prompts stay O(1) fast while preserving exact inspection on every prompt <= 16 KB.
pub const INSPECTION_HEAD_BYTES: usize = 12_288;
pub const INSPECTION_TAIL_BYTES: usize = 4_096;
pub const INSPECTION_LIMIT_BYTES: usize = INSPECTION_HEAD_BYTES + INSPECTION_TAIL_BYTES;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Cues {
    pub transform: usize,
    pub extract: usize,
    pub label: usize,
    pub creative: usize,
    pub persona: usize,
    pub code: usize,
    pub code_strong: usize,
    pub math: usize,
    pub analysis: usize,
    pub reasoning: usize,
    pub rigor: usize,
    pub hard: usize,
    pub easy: usize,
    pub precision: usize,
    pub constraint: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HeadCues {
    pub transform: usize,
    pub extract: usize,
    pub label: usize,
    pub creative: usize,
    pub persona: usize,
    pub code: usize,
    pub code_strong: usize,
    pub math: usize,
    pub analysis: usize,
    pub reasoning: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MessageFeatures {
    pub chars: usize,
    pub words: usize,
    pub lines: usize,
    pub greeting: usize,
    pub code_fences: usize,
    pub code_lines: usize,
    pub stack_trace: usize,
    pub math_signals: usize,
    pub numbers: usize,
    pub question_marks: usize,
    pub list_items: usize,
    pub asks: usize,
    pub urls: usize,
    pub non_ascii_ratio: f64,
    pub cues: Cues,
    pub head_cues: HeadCues,
    pub images: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RequestFeatures {
    pub v: u32,
    pub messages: usize,
    pub prompt_chars: usize,
    pub prompt_tokens: usize,
    pub system_chars: usize,
    pub turns: usize,
    pub assistant_turns: usize,
    pub prev_assistant_chars: usize,
    pub images: usize,
    pub audio: usize,
    pub files: usize,
    pub video: usize,
    pub tools: usize,
    pub tool_choice: Option<String>,
    pub tool_results: usize,
    pub tool_calls: usize,
    pub structured_output: usize,
    pub max_tokens: Option<f64>,
    pub followup: usize,
    pub last: MessageFeatures,
    pub anchor: Option<MessageFeatures>,
    pub system: Option<MessageFeatures>,
}

#[derive(Debug, Clone)]
enum CueCheck {
    WordForms(Vec<String>),
    Substring(String),
}

#[derive(Debug, Clone)]
struct CompiledCue {
    checks: Vec<CueCheck>,
    lookup_decides: bool,
    /// Whitespace-separated folded parts; the final part carries allowed suffix forms.
    parts: Vec<String>,
    last_forms: Vec<String>,
}

struct FeatureMatchers {
    cues: HashMap<&'static str, Vec<CompiledCue>>,
    constraints: Vec<CompiledCue>,
    greeting_starters: HashSet<&'static str>,
    greeting_vocab: HashSet<&'static str>,
    fence: Regex,
    code_line: Regex,
    stack_trace: Regex,
    list_item: Regex,
    url: Regex,
    math_latex: Regex,
    math_symbols: Regex,
    math_dollar: Regex,
    math_power: Regex,
    math_arith: Regex,
    math_fn_call: Regex,
    math_prob: Regex,
    math_ineq: Regex,
}

fn is_word_char(c: char) -> bool {
    c.is_alphabetic() || c.is_numeric() || c == '_'
}

fn is_pure_word(s: &str) -> bool {
    !s.is_empty() && s.chars().all(is_word_char)
}

fn ends_with_ascii_e(s: &str) -> bool {
    let bytes = s.as_bytes();
    bytes.len() >= 2
        && bytes[bytes.len() - 1].eq_ignore_ascii_case(&b'e')
        && bytes[bytes.len() - 2].is_ascii_alphabetic()
}

fn ends_with_ascii_alpha(s: &str) -> bool {
    s.as_bytes()
        .last()
        .is_some_and(|b| b.is_ascii_alphabetic())
}

fn last_word_forms(phrase: &str, word: &str) -> Vec<String> {
    if ends_with_ascii_e(phrase) {
        let stem = &word[..word.len() - 1];
        ["e", "es", "ed", "ing"]
            .iter()
            .map(|s| format!("{stem}{s}"))
            .collect()
    } else if ends_with_ascii_alpha(phrase) {
        ["", "s", "es", "ed", "ing"]
            .iter()
            .map(|s| format!("{word}{s}"))
            .collect()
    } else {
        vec![word.to_string()]
    }
}

fn compile_cue(phrase: &str) -> CompiledCue {
    let lower = phrase.to_lowercase();
    let parts: Vec<String> = lower.split_whitespace().map(str::to_string).collect();
    let mut checks = Vec::with_capacity(parts.len());
    for (i, w) in parts.iter().enumerate() {
        let last = i + 1 == parts.len();
        if is_pure_word(w) {
            let forms = if last {
                last_word_forms(phrase, w)
            } else {
                vec![w.clone()]
            };
            checks.push(CueCheck::WordForms(forms));
        } else {
            let sub = if last && ends_with_ascii_e(phrase) {
                w[..w.len() - 1].to_string()
            } else {
                w.clone()
            };
            checks.push(CueCheck::Substring(sub));
        }
    }
    let last_forms = parts
        .last()
        .map(|w| last_word_forms(phrase, w))
        .unwrap_or_default();
    let lookup_decides =
        checks.len() == 1 && matches!(checks.first(), Some(CueCheck::WordForms(_)));
    CompiledCue {
        checks,
        lookup_decides,
        parts,
        last_forms,
    }
}

fn matchers() -> &'static FeatureMatchers {
    static MATCHERS: OnceLock<FeatureMatchers> = OnceLock::new();
    MATCHERS.get_or_init(|| {
        let lists: &[(&'static str, &[&'static str])] = &[
            ("transform", &[
                "rewrite", "rephrase", "reword", "paraphrase", "proofread", "fix the grammar", "grammar",
                "spelling", "translate", "translation", "summarize", "summarise", "summary", "tl;dr", "tldr",
                "shorten", "condense", "make it shorter", "make this shorter", "make it more", "make this more",
                "more formal", "more casual", "more concise", "bullet points", "reformat", "format this",
                "format as", "convert this", "turn this into", "simplify this", "polish", "edit this",
                "improve the wording",
            ]),
            ("extract", &[
                "extract", "parse", "pull out", "list all", "list every", "fill in", "fill out", "as json",
                "in json", "json", "csv", "key-value", "classify", "categorize", "categorise", "label each",
                "tag each", "which of these",
            ]),
            ("label", &[
                "on a scale of", "rate each", "rate the following", "score each", "assign each",
                "assign them to", "one of these categories", "one of the following categories",
            ]),
            ("creative", &[
                "poem", "story", "haiku", "limerick", "lyrics", "joke", "slogan", "tagline", "name ideas",
                "names for", "brainstorm", "fiction", "screenplay", "creative", "riddle", "toast", "speech",
            ]),
            ("persona", &[
                "pretend to be", "pretend you are", "pretend yourself", "pretend that you are", "roleplay",
                "role-play", "role play", "play the role", "take on the role", "assume the role",
                "embrace the role", "step into the role", "adopt the persona", "take on the persona",
                "in character", "as if you were", "from now on you are", "in the voice of",
                "imagine yourself as", "imagine you are a", "imagine you are an",
            ]),
            ("code", &[
                "code", "function", "class", "method", "bug", "error", "exception", "api", "endpoint", "query",
                "test case", "node", "git", "shell", "script", "algorithm", "repo", "library", "package",
                "dependency", "variable", "memory leak", "database", "schema", "migration", "deploy",
                "compile", "react",
            ]),
            ("codeStrong", &[
                "regex", "regular expression", "sql", "python", "javascript", "typescript", "java", "kotlin",
                "golang", "c++", "c#", "php", "bash", "powershell", "docker", "dockerfile", "kubernetes",
                "refactor", "compiler", "segfault", "null pointer", "unit test", "big-o", "pull request", "css",
                "html", "jsx", "tsx", "npm", "django", "flask", "fastapi", "node.js", "graphql", "stack trace",
                "syntax error", "linter", "rust", "async/await",
            ]),
            ("math", &[
                "prove", "proof", "theorem", "lemma", "derive", "derivation", "integral", "integrate",
                "derivative", "equation", "solve for", "probability", "expected value", "expectation",
                "variance", "covariance", "standard deviation", "random variable", "distribution", "density",
                "matrix", "eigenvalue", "eigenvector", "vector space", "limit of", "series", "sequence",
                "converge", "convergence", "bounded", "monotone", "polynomial", "modulo", "prime",
                "divisible", "irrational", "square root", "real numbers", "integers", "infinitely many",
                "combinatorics", "geometry", "calculus", "algebra", "statistics", "regression",
                "hypothesis test", "bayes", "linear programming", "differential equation", "logarithm",
                "factorial",
            ]),
            ("analysis", &[
                "analyze", "analyse", "analysis", "compare", "comparison", "contrast", "evaluate", "assess",
                "critique", "review", "trade-off", "tradeoff", "pros and cons", "implications", "strategy",
                "strategic", "recommend", "recommendation", "should i", "should we", "decide", "decision",
                "design", "architecture", "architect", "root cause", "diagnose", "investigate", "forecast",
                "scenario", "risk",
            ]),
            ("reasoning", &[
                "why", "how come", "explain why", "explain how", "reasoning", "step by step", "step-by-step",
                "think through", "walk me through", "what would happen", "what if", "justify", "intuition",
                "under what conditions", "counterexample",
            ]),
            ("rigor", &[
                "prove", "proof", "rigorous", "rigorously", "formal", "formally", "verify", "exhaustive",
                "exhaustively", "edge case", "edge cases", "corner case", "corner cases", "invariant",
                "invariants", "correctness", "guarantee", "guarantees",
            ]),
            ("hard", &[
                "complex", "complicated", "difficult", "hard", "tricky", "subtle", "advanced", "expert",
                "nuanced", "sophisticated", "in-depth", "in depth", "comprehensive", "thorough", "thoroughly",
                "production", "at scale", "scalable", "distributed", "concurrency", "concurrent",
                "race condition", "deadlock", "security", "vulnerability", "performance", "optimize",
                "optimise", "latency", "throughput", "multi-step", "end-to-end",
            ]),
            ("easy", &[
                "quick", "quickly", "brief", "briefly", "be brief", "keep it short", "short answer",
                "short version", "simple", "simply", "one sentence", "one line", "one word", "tl;dr", "eli5",
                "in a nutshell", "basic", "just tell", "just give", "yes or no",
            ]),
            ("precision", &[
                "exact", "exactly", "precise", "precisely", "verbatim", "accurate", "accurately", "strictly",
                "cite", "citation", "citations", "sources", "legal", "contract", "compliance", "regulation",
                "regulatory", "medical", "dosage", "diagnosis", "tax", "accounting", "audit",
                "financial statement", "no mistakes", "double-check", "double check", "must be correct",
            ]),
        ];

        let mut cues = HashMap::with_capacity(lists.len());
        for &(name, phrases) in lists {
            cues.insert(name, phrases.iter().map(|p| compile_cue(p)).collect());
        }

        let constraint_phrases = [
            "must", "should", "don't", "do not", "never", "always", "without", "only", "at least",
            "at most", "no more than", "exactly", "within", "required", "requirement", "requirements",
            "constraint", "constraints", "avoid", "ensure", "make sure",
        ];
        let constraints = constraint_phrases.iter().map(|p| compile_cue(p)).collect();

        let starters_arr = [
            "hi", "hello", "hey", "yo", "thanks", "thank", "thx", "ty", "ok", "okay", "k", "cool",
            "great", "nice", "awesome", "perfect", "sure", "yes", "yep", "yeah", "no", "nope", "bye",
            "goodbye", "lol", "haha", "wow", "good", "got", "sounds", "cheers", "appreciate", "np",
            "amazing", "excellent", "gotcha", "understood", "noted", "alright", "right",
        ];
        let extra_vocab = [
            "you", "so", "much", "again", "a", "lot", "that", "this", "it", "works", "worked",
            "helps", "helped", "morning", "afternoon", "evening", "night", "there", "all", "very",
            "really", "the", "help", "for", "is", "was", "makes", "sense", "now", "see", "i",
            "just", "fine", "too", "and", "job", "well", "done", "to", "know", "guys", "everyone",
            "man", "friend", "buddy", "fixed", "solved", "resolved", "did", "trick", "working",
            "exactly", "what", "needed", "needs", "we",
        ];
        let greeting_starters: HashSet<&'static str> = starters_arr.into_iter().collect();
        let mut greeting_vocab = greeting_starters.clone();
        greeting_vocab.extend(extra_vocab);

        let code_line_pattern = [
            r"^\s*(?:def |class |function\b|async function\b|const |let |var |import |export |from \S+ import |#include|public |private |protected |return\b|fn |func |package |using |namespace )",
            r"^\s*(?:if|for|while|switch|catch)\s*\(",
            r"^\s*(?:try\s*[{:]|except\b|elif\b|else\s*[{:])",
            r"^\s*(?:SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|WITH)\b",
            r"^\s*</?[a-zA-Z][\w-]*[^>]*>\s*$",
            r"^\s*[{}\[\]();,]+\s*$",
            r"[;{]\s*$",
            r"^\s*(?://|#!|\$ )",
            r#"^\s*[\w.$\[\]'"]+\s*(?:=|\+=|-=|:=|=>)\s*\S"#,
        ]
        .join("|");

        let stack_trace_pattern = [
            r"Traceback \(most recent call last\)",
            r"(?m)^\s+at\s+\S+.*:\d+(?::\d+)?\)?\s*$",
            r"Exception in thread",
            r"\bpanic:",
            r"segmentation fault",
            r"core dumped",
            r#"(?m)^\s*File ".*", line \d+"#,
            r"\b[A-Z][A-Za-z]+(?:Error|Exception)\b:",
        ]
        .join("|");

        FeatureMatchers {
            cues,
            constraints,
            greeting_starters,
            greeting_vocab,
            fence: Regex::new(r"^\s*(```|~~~)").unwrap(),
            code_line: Regex::new(&code_line_pattern).unwrap(),
            stack_trace: Regex::new(&stack_trace_pattern).unwrap(),
            list_item: Regex::new(r"^\s*(?:\d+[.)]|[-*•])\s+\S").unwrap(),
            url: Regex::new(r"https?://\S+").unwrap(),
            math_latex: Regex::new(r"\\(?:frac|int|sum|prod|sqrt|lim|infty|partial|nabla|cdot|times|leq|geq|neq|approx|alpha|beta|gamma|delta|theta|lambda|mu|sigma|pi|omega|mathbb|mathcal|binom|log|ln|sin|cos|tan)").unwrap(),
            math_symbols: Regex::new(r"[∫∑∏√∞≤≥≠≈∂∇∈∉⊂⊆∪∩∀∃⇒⇔±×÷]").unwrap(),
            math_dollar: Regex::new(r"\$[^$\n]{1,200}\$").unwrap(),
            math_power: Regex::new(r"[a-zA-Z0-9]\^\d").unwrap(),
            math_arith: Regex::new(r"\b\d+(?:\.\d+)?\s*[+\-*/]\s*\d+(?:\.\d+)?\b").unwrap(),
            math_fn_call: Regex::new(r"[a-zA-Z]\([a-z](?:\s*,\s*[a-z])*\)").unwrap(),
            math_prob: Regex::new(r"(?:E|Var|Cov|Pr|P)[\[(][A-Z]").unwrap(),
            math_ineq: Regex::new(r"\d\s*[<>]=?\s*[a-z]\b|\b[a-z]\s*[<>]=?\s*\d").unwrap(),
        }
    })
}

fn build_cue_view(text: &str) -> (String, HashSet<String>) {
    let folded = if text.is_ascii() {
        text.to_ascii_lowercase()
    } else {
        text.to_lowercase().replace('\u{017f}', "s")
    };
    let mut words = HashSet::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in folded.char_indices() {
        if is_word_char(ch) {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            words.insert(folded[s..idx].to_string());
        }
    }
    if let Some(s) = start {
        words.insert(folded[s..].to_string());
    }
    (folded, words)
}

fn has_left_boundary(haystack: &str, byte_idx: usize) -> bool {
    if byte_idx == 0 {
        return true;
    }
    haystack[..byte_idx]
        .chars()
        .next_back()
        .is_none_or(|c| !is_word_char(c))
}

fn has_right_boundary(haystack: &str, byte_idx: usize) -> bool {
    if byte_idx >= haystack.len() {
        return true;
    }
    haystack[byte_idx..]
        .chars()
        .next()
        .is_none_or(|c| !is_word_char(c))
}

/// Match a multi-part or punctuated cue against folded text with non-word boundaries.
fn phrase_matches_folded(folded: &str, cue: &CompiledCue) -> bool {
    count_phrase_matches_folded(folded, cue, true) > 0
}

fn count_phrase_matches_folded(folded: &str, cue: &CompiledCue, stop_at_one: bool) -> usize {
    if cue.parts.is_empty() {
        return 0;
    }
    let first_candidates: &[String] = if cue.parts.len() == 1 {
        &cue.last_forms
    } else {
        &cue.parts[0..1]
    };

    let mut count = 0usize;
    let mut search_from = 0usize;

    while search_from < folded.len() {
        let mut best_pos: Option<(usize, usize)> = None;
        for cand in first_candidates {
            if cand.is_empty() {
                continue;
            }
            if let Some(rel) = folded[search_from..].find(cand.as_str()) {
                let abs = search_from + rel;
                let end = abs + cand.len();
                match best_pos {
                    None => best_pos = Some((abs, end)),
                    Some((bp, bend)) if abs < bp || (abs == bp && end > bend) => {
                        best_pos = Some((abs, end));
                    }
                    _ => {}
                }
            }
        }
        let Some((pos, mut cur_end)) = best_pos else {
            break;
        };

        let mut matched = has_left_boundary(folded, pos);
        if matched && cue.parts.len() > 1 {
            for (part_idx, part) in cue.parts.iter().enumerate().skip(1) {
                let rest = &folded[cur_end..];
                let ws_len = rest
                    .char_indices()
                    .find(|&(_, c)| !c.is_whitespace())
                    .map(|(i, _)| i)
                    .unwrap_or(rest.len());
                if ws_len == 0 {
                    matched = false;
                    break;
                }
                cur_end += ws_len;
                let rem = &folded[cur_end..];
                if part_idx + 1 == cue.parts.len() {
                    // Match longest valid last form with right boundary.
                    let mut best_end = None;
                    for form in &cue.last_forms {
                        if rem.starts_with(form.as_str()) {
                            let end = cur_end + form.len();
                            if has_right_boundary(folded, end)
                                && best_end.is_none_or(|b| end > b)
                            {
                                best_end = Some(end);
                            }
                        }
                    }
                    if let Some(end) = best_end {
                        cur_end = end;
                    } else {
                        matched = false;
                        break;
                    }
                } else if rem.starts_with(part.as_str()) {
                    cur_end += part.len();
                } else {
                    matched = false;
                    break;
                }
            }
        } else if matched {
            matched = has_right_boundary(folded, cur_end);
        }

        if matched {
            count += 1;
            if stop_at_one {
                return count;
            }
            search_from = cur_end;
        } else {
            // Advance by one char past `pos`.
            let next_char_len = folded[pos..].chars().next().map_or(1, char::len_utf8);
            search_from = pos + next_char_len;
        }
    }

    count
}

fn cue_matches(folded: &str, words: &HashSet<String>, cue: &CompiledCue) -> bool {
    for check in &cue.checks {
        match check {
            CueCheck::WordForms(forms) => {
                if !forms.iter().any(|f| words.contains(f)) {
                    return false;
                }
            }
            CueCheck::Substring(sub) => {
                if !folded.contains(sub.as_str()) {
                    return false;
                }
            }
        }
    }
    cue.lookup_decides || phrase_matches_folded(folded, cue)
}

fn distinct_cues(folded: &str, words: &HashSet<String>, name: &str) -> usize {
    let Some(list) = matchers().cues.get(name) else {
        return 0;
    };
    let mut n = 0;
    for cue in list {
        if cue_matches(folded, words, cue) {
            n += 1;
        }
    }
    n
}

fn count_constraints(folded: &str, words: &HashSet<String>) -> usize {
    let mut total = 0;
    for cue in &matchers().constraints {
        let mut passes = true;
        for check in &cue.checks {
            match check {
                CueCheck::WordForms(forms) => {
                    if !forms.iter().any(|f| words.contains(f)) {
                        passes = false;
                        break;
                    }
                }
                CueCheck::Substring(sub) => {
                    if !folded.contains(sub.as_str()) {
                        passes = false;
                        break;
                    }
                }
            }
        }
        if passes {
            total += count_phrase_matches_folded(folded, cue, false);
        }
    }
    total
}

fn is_greeting(text: &str) -> bool {
    if text.len() > 256 {
        return false;
    }
    let m = matchers();
    let lower = text.to_lowercase();
    let mut words: Vec<String> = Vec::with_capacity(7);
    let mut current = String::new();
    for ch in lower.chars() {
        if ch.is_alphabetic() || ch.is_numeric() || ch == '\'' {
            current.push(ch);
        } else if !current.is_empty() {
            words.push(std::mem::take(&mut current));
            if words.len() > 6 {
                return false;
            }
        }
    }
    if !current.is_empty() {
        words.push(current);
    }
    if words.is_empty() || words.len() > 6 {
        return false;
    }
    if !m.greeting_starters.contains(words[0].as_str()) {
        return false;
    }
    words.iter().all(|w| m.greeting_vocab.contains(w.as_str()))
}

fn first_instruction(text: &str) -> &str {
    for line in text.split('\n') {
        let trimmed_cr = line.strip_suffix('\r').unwrap_or(line);
        if !trimmed_cr.trim().is_empty() {
            // Up to 300 UTF-16 units / chars.
            let mut count = 0;
            for (idx, ch) in trimmed_cr.char_indices() {
                if count >= 300 {
                    return &trimmed_cr[..idx];
                }
                count += ch.len_utf16();
            }
            return trimmed_cr;
        }
    }
    ""
}

/// Slice a bounded inspection window (head 12 KB + tail 4 KB) on valid UTF-8 char
/// boundaries when text exceeds 16 KB, keeping 200 KB+ prompt feature extraction O(1).
pub fn bounded_inspection_window(text: &str) -> Cow<'_, str> {
    if text.len() <= INSPECTION_LIMIT_BYTES {
        return Cow::Borrowed(text);
    }
    let mut head_end = INSPECTION_HEAD_BYTES.min(text.len());
    while head_end > 0 && !text.is_char_boundary(head_end) {
        head_end -= 1;
    }
    let mut tail_start = text.len().saturating_sub(INSPECTION_TAIL_BYTES);
    while tail_start < text.len() && !text.is_char_boundary(tail_start) {
        tail_start += 1;
    }
    let mut out = String::with_capacity(head_end + 1 + (text.len() - tail_start));
    out.push_str(&text[..head_end]);
    out.push('\n');
    out.push_str(&text[tail_start..]);
    Cow::Owned(out)
}

fn count_numbers(text: &str) -> usize {
    let bytes = text.as_bytes();
    let mut count = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let left_ok = if i == 0 {
                true
            } else {
                text[..i]
                    .chars()
                    .next_back()
                    .is_none_or(|c| !c.is_alphabetic() && c != '_')
            };
            if left_ok {
                count += 1;
                while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b',') {
                    i += 1;
                }
                if i + 1 < bytes.len() && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && bytes[i] == b'%' {
                    i += 1;
                }
                continue;
            }
        }
        i += 1;
    }
    count
}

fn count_math_signals(text: &str) -> usize {
    let m = matchers();
    let mut total = 0usize;
    // LaTeX commands not immediately followed by [a-zA-Z]
    for mat in m.math_latex.find_iter(text) {
        let next_alpha = text.as_bytes()[mat.end()..]
            .first()
            .is_some_and(|b| b.is_ascii_alphabetic());
        if !next_alpha {
            total += 1;
        }
    }
    total += m.math_symbols.find_iter(text).count();
    total += m.math_dollar.find_iter(text).count();
    total += m.math_power.find_iter(text).count();
    total += m.math_arith.find_iter(text).count();
    for mat in m.math_fn_call.find_iter(text) {
        let prev_bad = text[..mat.start()]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.');
        if !prev_bad {
            total += 1;
        }
    }
    for mat in m.math_prob.find_iter(text) {
        let prev_bad = text[..mat.start()]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_' || c == '.');
        if !prev_bad {
            total += 1;
        }
    }
    total += m.math_ineq.find_iter(text).count();
    total.min(50)
}

fn fast_text_stats(text: &str) -> (usize, usize, usize, usize) {
    // Returns (chars_utf16, words, lines, non_ascii_chars) in a single linear pass.
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let chars = bytes.len();
        let mut words = 0usize;
        let mut in_word = false;
        let mut lines = 1usize;
        for &b in bytes {
            if b == b'\n' {
                lines += 1;
            }
            if b.is_ascii_whitespace() {
                in_word = false;
            } else if !in_word {
                in_word = true;
                words += 1;
            }
        }
        return (chars, words, lines, 0);
    }

    let mut chars = 0usize;
    let mut words = 0usize;
    let mut in_word = false;
    let mut lines = 1usize;
    let mut non_ascii = 0usize;
    for ch in text.chars() {
        chars += ch.len_utf16();
        if ch as u32 > 127 {
            non_ascii += 1;
        }
        if ch == '\n' {
            lines += 1;
        }
        if ch.is_whitespace() {
            in_word = false;
        } else if !in_word {
            in_word = true;
            words += 1;
        }
    }
    (chars, words, lines, non_ascii)
}

pub fn estimate_tokens(text: &str) -> usize {
    if text.is_ascii() {
        return text.len().div_ceil(4);
    }
    let mut ascii = 0usize;
    let mut other = 0usize;
    for ch in text.chars() {
        if (ch as u32) > 127 {
            other += 1;
        } else {
            ascii += 1;
        }
    }
    ((ascii as f64) / 4.0 + (other as f64) / 1.5).ceil() as usize
}

/// Extract numeric structural and lexical features from one message string.
/// Uses exact full-text passes for lengths/counts and a bounded 16 KB window for
/// lexical cues and pattern matching so 200 KB prompts stay sub-millisecond.
pub fn message_features(text: &str) -> MessageFeatures {
    let (chars, words, lines, non_ascii) = fast_text_stats(text);
    let non_ascii_ratio = if chars > 0 {
        (((non_ascii as f64) / (chars as f64)) * 100.0).round() / 100.0
    } else {
        0.0
    };

    let window = bounded_inspection_window(text);
    let inspected = window.as_ref();
    let m = matchers();

    let mut in_fence = false;
    let mut code_fences = 0usize;
    let mut code_lines = 0usize;
    let mut list_items = 0usize;
    for raw_line in inspected.split('\n') {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if m.fence.is_match(line) {
            if !in_fence {
                code_fences += 1;
            }
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            if !line.trim().is_empty() {
                code_lines += 1;
            }
            continue;
        }
        if m.code_line.is_match(line) {
            code_lines += 1;
        }
        if m.list_item.is_match(line) {
            list_items += 1;
        }
    }

    let math_signals = count_math_signals(inspected);
    let question_marks = inspected.bytes().filter(|&b| b == b'?').count();
    let numbers = count_numbers(inspected);
    let urls = m.url.find_iter(inspected).count();
    let stack_trace = usize::from(m.stack_trace.is_match(inspected));

    let (folded, word_set) = build_cue_view(inspected);
    let cues = Cues {
        transform: distinct_cues(&folded, &word_set, "transform"),
        extract: distinct_cues(&folded, &word_set, "extract"),
        label: distinct_cues(&folded, &word_set, "label"),
        creative: distinct_cues(&folded, &word_set, "creative"),
        persona: distinct_cues(&folded, &word_set, "persona"),
        code: distinct_cues(&folded, &word_set, "code"),
        code_strong: distinct_cues(&folded, &word_set, "codeStrong"),
        math: distinct_cues(&folded, &word_set, "math"),
        analysis: distinct_cues(&folded, &word_set, "analysis"),
        reasoning: distinct_cues(&folded, &word_set, "reasoning"),
        rigor: distinct_cues(&folded, &word_set, "rigor"),
        hard: distinct_cues(&folded, &word_set, "hard"),
        easy: distinct_cues(&folded, &word_set, "easy"),
        precision: distinct_cues(&folded, &word_set, "precision"),
        constraint: count_constraints(&folded, &word_set),
    };

    let head = first_instruction(text);
    let (head_folded, head_words) = build_cue_view(head);
    let head_cues = HeadCues {
        transform: distinct_cues(&head_folded, &head_words, "transform"),
        extract: distinct_cues(&head_folded, &head_words, "extract"),
        label: distinct_cues(&head_folded, &head_words, "label"),
        creative: distinct_cues(&head_folded, &head_words, "creative"),
        persona: distinct_cues(&head_folded, &head_words, "persona"),
        code: distinct_cues(&head_folded, &head_words, "code"),
        code_strong: distinct_cues(&head_folded, &head_words, "codeStrong"),
        math: distinct_cues(&head_folded, &head_words, "math"),
        analysis: distinct_cues(&head_folded, &head_words, "analysis"),
        reasoning: distinct_cues(&head_folded, &head_words, "reasoning"),
    };

    MessageFeatures {
        chars,
        words,
        lines,
        greeting: usize::from(is_greeting(text)),
        code_fences,
        code_lines,
        stack_trace,
        math_signals,
        numbers,
        question_marks,
        list_items,
        asks: question_marks.max(list_items),
        urls,
        non_ascii_ratio,
        cues,
        head_cues,
        images: 0,
    }
}

pub fn text_of_content(content: Option<&Value>) -> Cow<'_, str> {
    let Some(val) = content else {
        return Cow::Borrowed("");
    };
    if let Some(s) = val.as_str() {
        return Cow::Borrowed(s);
    }
    if let Some(arr) = val.as_array() {
        let mut texts: Vec<&str> = Vec::new();
        for item in arr {
            if let Some(obj) = item.as_object() {
                if obj.get("type").and_then(Value::as_str) == Some("text") {
                    if let Some(t) = obj.get("text").and_then(Value::as_str) {
                        texts.push(t);
                    }
                }
            }
        }
        if texts.len() == 1 {
            return Cow::Borrowed(texts[0]);
        }
        if !texts.is_empty() {
            return Cow::Owned(texts.join("\n"));
        }
    }
    Cow::Borrowed("")
}

#[derive(Default)]
pub struct MediaCounts {
    pub image: usize,
    pub audio: usize,
    pub file: usize,
    pub video: usize,
}

pub fn media_counts(content: Option<&Value>) -> MediaCounts {
    let mut counts = MediaCounts::default();
    let Some(arr) = content.and_then(Value::as_array) else {
        return counts;
    };
    for part in arr {
        let Some(kind) = part.get("type").and_then(Value::as_str) else {
            continue;
        };
        match kind {
            "image_url" | "image" | "input_image" => counts.image += 1,
            "input_audio" | "audio" => counts.audio += 1,
            "file" | "input_file" | "document" => counts.file += 1,
            "video_url" | "video" | "input_video" => counts.video += 1,
            _ => {}
        }
    }
    counts
}

fn tool_choice_kind(choice: Option<&Value>) -> Option<String> {
    match choice {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Object(_)) => Some("named".to_string()),
        _ => None,
    }
}

fn structured_output_kind(format: Option<&Value>) -> usize {
    match format
        .and_then(Value::as_object)
        .and_then(|o| o.get("type"))
        .and_then(Value::as_str)
    {
        Some("json_schema") => 2,
        Some("json_object") => 1,
        _ => 0,
    }
}

/// Extract numeric request features from an OpenAI chat-completions request JSON value.
/// Returns only numeric counts and categorical flags; never retains prompt text.
pub fn extract_features(body: &Value) -> RequestFeatures {
    let empty: Vec<Value> = Vec::new();
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .unwrap_or(&empty);

    let mut total_media = MediaCounts::default();
    let mut prompt_chars = 0usize;
    let mut prompt_tokens = 0usize;
    let mut system_chars = 0usize;
    let mut system_texts: Vec<Cow<'_, str>> = Vec::new();
    let mut turns = 0usize;
    let mut assistant_turns = 0usize;
    let mut tool_results = 0usize;
    let mut tool_calls = 0usize;
    let mut last_user_idx: Option<usize> = None;
    let mut prev_assistant_idx: Option<usize> = None;

    for (idx, msg) in messages.iter().enumerate() {
        let Some(obj) = msg.as_object() else {
            continue;
        };
        let text = text_of_content(obj.get("content"));
        let t_chars = if text.is_ascii() {
            text.len()
        } else {
            text.chars().map(char::len_utf16).sum()
        };
        prompt_chars += t_chars;
        prompt_tokens += estimate_tokens(&text) + 4;

        let mc = media_counts(obj.get("content"));
        total_media.image += mc.image;
        total_media.audio += mc.audio;
        total_media.file += mc.file;
        total_media.video += mc.video;
        prompt_tokens += mc.image * 1100 + mc.audio * 2000 + mc.file * 3000 + mc.video * 5000;

        let role = obj.get("role").and_then(Value::as_str).unwrap_or("");
        match role {
            "system" | "developer" => {
                system_chars += t_chars;
                if !text.is_empty() {
                    system_texts.push(text);
                }
            }
            "user" => {
                turns += 1;
                last_user_idx = Some(idx);
            }
            "assistant" => {
                assistant_turns += 1;
                prev_assistant_idx = Some(idx);
                if let Some(tcs) = obj.get("tool_calls").and_then(Value::as_array) {
                    tool_calls += tcs.len();
                    if let Ok(serialized) = serde_json::to_string(tcs) {
                        prompt_tokens += estimate_tokens(&serialized);
                    }
                }
            }
            "tool" => {
                tool_results += 1;
            }
            _ => {}
        }
    }

    let tools = body
        .get("tools")
        .and_then(Value::as_array)
        .map_or(0, Vec::len);
    if tools > 0 {
        if let Some(t) = body.get("tools") {
            if let Ok(serialized) = serde_json::to_string(t) {
                prompt_tokens += estimate_tokens(&serialized);
            }
        }
    }

    let mut last = if let Some(idx) = last_user_idx {
        let content = messages[idx].get("content");
        let text = text_of_content(content);
        let mut f = message_features(&text);
        f.images = media_counts(content).image;
        f
    } else {
        message_features("")
    };

    let mut anchor: Option<MessageFeatures> = None;
    if let Some(lu) = last_user_idx {
        for i in (0..lu).rev() {
            let msg = &messages[i];
            if msg.get("role").and_then(Value::as_str) != Some("user") {
                continue;
            }
            let content = msg.get("content");
            let text = text_of_content(content);
            let t_chars = if text.is_ascii() {
                text.len()
            } else {
                text.chars().map(char::len_utf16).sum()
            };
            if t_chars >= ANCHOR_MIN_CHARS {
                let mut f = message_features(&text);
                f.images = media_counts(content).image;
                anchor = Some(f);
                break;
            }
        }
    }

    let prev_assistant_chars = prev_assistant_idx.map_or(0, |idx| {
        let text = text_of_content(messages[idx].get("content"));
        if text.is_ascii() {
            text.len()
        } else {
            text.chars().map(char::len_utf16).sum()
        }
    });

    let followup = usize::from(
        anchor.is_some()
            && last.chars < ANCHOR_MIN_CHARS
            && last.greeting == 0
            && last.code_fences == 0,
    );

    let system = if system_texts.is_empty() {
        None
    } else if system_texts.len() == 1 {
        Some(message_features(&system_texts[0]))
    } else {
        let joined = system_texts
            .iter()
            .map(Cow::as_ref)
            .collect::<Vec<_>>()
            .join("\n\n");
        Some(message_features(&joined))
    };

    let max_tokens = body
        .get("max_completion_tokens")
        .and_then(Value::as_f64)
        .filter(|n| n.is_finite())
        .or_else(|| {
            body.get("max_tokens")
                .and_then(Value::as_f64)
                .filter(|n| n.is_finite())
        });

    // Ensure `last` has its images set (already set above).
    last.images = last_user_idx.map_or(0, |i| media_counts(messages[i].get("content")).image);

    RequestFeatures {
        v: FEATURES_VERSION,
        messages: messages.len(),
        prompt_chars,
        prompt_tokens,
        system_chars,
        turns,
        assistant_turns,
        prev_assistant_chars,
        images: total_media.image,
        audio: total_media.audio,
        files: total_media.file,
        video: total_media.video,
        tools,
        tool_choice: tool_choice_kind(body.get("tool_choice")),
        tool_results,
        tool_calls,
        structured_output: structured_output_kind(body.get("response_format")),
        max_tokens,
        followup,
        last,
        anchor,
        system,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn greeting_and_code_detection() {
        let hi = extract_features(&json!({
            "messages": [{"role": "user", "content": "Hi there, thanks so much!"}]
        }));
        assert_eq!(hi.last.greeting, 1);

        let sql = extract_features(&json!({
            "messages": [{"role": "user", "content": "Write a SQL migration for indexing users."}]
        }));
        assert_eq!(sql.last.greeting, 0);
        assert!(sql.last.cues.code_strong >= 1);
        assert!(sql.last.cues.code >= 1);
    }

    #[test]
    fn bounded_window_keeps_exact_char_count_on_200kb_prompt() {
        let filler = "The quick brown fox jumps over the lazy dog.\n".repeat(4600);
        let prompt = format!("Summarize this document.\n{filler}\nWhat is the conclusion?");
        assert!(prompt.len() > 200_000);
        let f = message_features(&prompt);
        assert_eq!(f.chars, prompt.len());
        assert_eq!(f.cues.transform, 1);
        assert!(f.question_marks >= 1);
    }
}
