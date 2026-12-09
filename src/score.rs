use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::default_config::{RoutingPolicyConfig, ScoringConfig, ScoringRule};
use crate::features::{Cues, HeadCues, MessageFeatures, RequestFeatures};

pub const SCORER_VERSION: u32 = 3;

const TIE_ORDER: [&str; 7] = [
    "code",
    "math",
    "extract",
    "analysis",
    "transform",
    "creative",
    "roleplay",
];

fn class_threshold(name: &str) -> f64 {
    match name {
        "code" => 2.0,
        "math" => 2.0,
        "analysis" => 1.5,
        "extract" => 1.5,
        "transform" => 2.0,
        "creative" => 2.0,
        "roleplay" => 2.0,
        _ => f64::INFINITY,
    }
}

struct Strengths {
    code: f64,
    math: f64,
    analysis: f64,
    extract: f64,
    transform: f64,
    creative: f64,
    roleplay: f64,
}

impl Strengths {
    fn get(&self, name: &str) -> f64 {
        match name {
            "code" => self.code,
            "math" => self.math,
            "analysis" => self.analysis,
            "extract" => self.extract,
            "transform" => self.transform,
            "creative" => self.creative,
            "roleplay" => self.roleplay,
            _ => 0.0,
        }
    }
}

fn strongest(s: &Strengths) -> Option<&'static str> {
    let mut best: Option<&'static str> = None;
    let mut best_val = f64::NEG_INFINITY;
    for &name in &TIE_ORDER {
        let val = s.get(name);
        if val < class_threshold(name) {
            continue;
        }
        if best.is_none() || val > best_val {
            best = Some(name);
            best_val = val;
        }
    }
    best
}

fn cue_strength_head(c: &HeadCues, structured_output: usize) -> Strengths {
    Strengths {
        code: (c.code + c.code_strong * 2) as f64,
        math: (c.math as f64) * 1.5,
        analysis: (c.analysis as f64) * 1.5 + (c.reasoning as f64) * 0.5,
        extract: (structured_output * 3) as f64
            + (c.extract as f64) * 1.5
            + (c.label * 3) as f64,
        transform: (c.transform * 2) as f64,
        creative: (c.creative * 2) as f64,
        roleplay: (c.persona * 2) as f64,
    }
}

fn cue_strength_whole(c: &Cues, structured_output: usize) -> Strengths {
    Strengths {
        code: (c.code + c.code_strong * 2) as f64,
        math: (c.math as f64) * 1.5,
        analysis: (c.analysis as f64) * 1.5 + (c.reasoning as f64) * 0.5,
        extract: (structured_output * 3) as f64
            + (c.extract as f64) * 1.5
            + (c.label * 3) as f64,
        transform: (c.transform * 2) as f64,
        creative: (c.creative * 2) as f64,
        roleplay: (c.persona * 2) as f64,
    }
}

pub struct ScoreViewInput<'a> {
    pub features: &'a RequestFeatures,
    pub msg: &'a MessageFeatures,
    pub override_tools_zero: bool,
}

pub fn classify_msg(
    tools: usize,
    tool_results: usize,
    tool_choice: Option<&str>,
    structured_output: usize,
    m: &MessageFeatures,
) -> &'static str {
    let in_tool_loop = tools > 0
        && (tool_results > 0
            || matches!(tool_choice, Some("required") | Some("named")));
    if in_tool_loop {
        return "agentic";
    }
    if m.greeting > 0 {
        return "chitchat";
    }

    if (m.code_fences > 0 && m.code_lines >= 3) || m.stack_trace > 0 || m.code_lines >= 10 {
        return "code";
    }
    if m.math_signals >= 6 {
        return "math";
    }

    if let Some(from_head) = strongest(&cue_strength_head(&m.head_cues, structured_output)) {
        return from_head;
    }

    let mut whole = cue_strength_whole(&m.cues, structured_output);
    whole.code += (m.code_fences * 3) as f64 + (m.code_lines.min(30) as f64) / 5.0;
    whole.math += (m.math_signals as f64) / 2.0;
    strongest(&whole).unwrap_or("qa")
}

fn value_at(input: &ScoreViewInput<'_>, path: &str) -> f64 {
    let f = input.features;
    let m = input.msg;
    match path {
        "messages" => f.messages as f64,
        "promptChars" => f.prompt_chars as f64,
        "promptTokens" => f.prompt_tokens as f64,
        "systemChars" => f.system_chars as f64,
        "turns" => f.turns as f64,
        "assistantTurns" => f.assistant_turns as f64,
        "prevAssistantChars" => f.prev_assistant_chars as f64,
        "images" => f.images as f64,
        "audio" => f.audio as f64,
        "files" => f.files as f64,
        "video" => f.video as f64,
        "tools" => {
            if input.override_tools_zero {
                0.0
            } else {
                f.tools as f64
            }
        }
        "toolResults" => f.tool_results as f64,
        "toolCalls" => f.tool_calls as f64,
        "structuredOutput" => {
            if input.override_tools_zero {
                0.0
            } else {
                f.structured_output as f64
            }
        }
        "followup" => f.followup as f64,
        "msg.chars" => m.chars as f64,
        "msg.words" => m.words as f64,
        "msg.lines" => m.lines as f64,
        "msg.greeting" => m.greeting as f64,
        "msg.codeFences" => m.code_fences as f64,
        "msg.codeLines" => m.code_lines as f64,
        "msg.stackTrace" => m.stack_trace as f64,
        "msg.mathSignals" => m.math_signals as f64,
        "msg.numbers" => m.numbers as f64,
        "msg.questionMarks" => m.question_marks as f64,
        "msg.listItems" => m.list_items as f64,
        "msg.asks" => m.asks as f64,
        "msg.urls" => m.urls as f64,
        "msg.nonAsciiRatio" => m.non_ascii_ratio,
        "msg.images" => m.images as f64,
        "msg.cues.transform" => m.cues.transform as f64,
        "msg.cues.extract" => m.cues.extract as f64,
        "msg.cues.label" => m.cues.label as f64,
        "msg.cues.creative" => m.cues.creative as f64,
        "msg.cues.persona" => m.cues.persona as f64,
        "msg.cues.code" => m.cues.code as f64,
        "msg.cues.codeStrong" => m.cues.code_strong as f64,
        "msg.cues.math" => m.cues.math as f64,
        "msg.cues.analysis" => m.cues.analysis as f64,
        "msg.cues.reasoning" => m.cues.reasoning as f64,
        "msg.cues.rigor" => m.cues.rigor as f64,
        "msg.cues.hard" => m.cues.hard as f64,
        "msg.cues.easy" => m.cues.easy as f64,
        "msg.cues.precision" => m.cues.precision as f64,
        "msg.cues.constraint" => m.cues.constraint as f64,
        _ => 0.0,
    }
}

pub fn rule_points(rule: &ScoringRule, input: &ScoreViewInput<'_>, task_class: &str) -> f64 {
    if let Some(class_in) = &rule.class_in {
        return if class_in.iter().any(|c| c == task_class) {
            rule.points.unwrap_or(0.0)
        } else {
            0.0
        };
    }
    let Some(feature) = rule.feature.as_deref() else {
        return 0.0;
    };
    let x = value_at(input, feature);
    if let Some(bands) = &rule.bands {
        let mut points = 0.0;
        for &[threshold, p] in bands {
            if x >= threshold {
                points = p;
            }
        }
        return points;
    }
    if let Some(per) = rule.per {
        let mut points = x * per;
        if let Some(cap) = rule.cap {
            points = points.min(cap);
        }
        if let Some(floor) = rule.floor {
            points = points.max(floor);
        }
        return points;
    }
    0.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScoreReason {
    pub id: String,
    pub points: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScoreResult {
    pub task_class: String,
    pub difficulty: i64,
    pub precision: i64,
    pub reasons: Vec<ScoreReason>,
    pub precision_reasons: Vec<ScoreReason>,
    pub basis: String,
}

fn js_round(x: f64) -> i64 {
    (x + 0.5).floor() as i64
}

pub fn score_view(
    input: &ScoreViewInput<'_>,
    scoring: &ScoringConfig,
    override_class: Option<&str>,
    skip: Option<&HashSet<&str>>,
) -> ScoreResult {
    let task_class = override_class.unwrap_or_else(|| {
        classify_msg(
            input.features.tools,
            input.features.tool_results,
            input.features.tool_choice.as_deref(),
            input.features.structured_output,
            input.msg,
        )
    });
    let base = scoring.class_base.get(task_class).copied().unwrap_or(0.0);
    let mut reasons = vec![ScoreReason {
        id: format!("class:{task_class}"),
        points: base,
    }];
    let mut difficulty = base;
    for rule in &scoring.difficulty {
        if skip.is_some_and(|s| s.contains(rule.id.as_str())) {
            continue;
        }
        let p = rule_points(rule, input, task_class);
        if p != 0.0 {
            reasons.push(ScoreReason {
                id: rule.id.clone(),
                points: p,
            });
            difficulty += p;
        }
    }
    let mut precision = 0.0;
    let mut precision_reasons = Vec::new();
    for rule in &scoring.precision {
        if skip.is_some_and(|s| s.contains(rule.id.as_str())) {
            continue;
        }
        let p = rule_points(rule, input, task_class);
        if p != 0.0 {
            precision_reasons.push(ScoreReason {
                id: rule.id.clone(),
                points: p,
            });
            precision += p;
        }
    }
    ScoreResult {
        task_class: task_class.to_string(),
        difficulty: js_round(difficulty).clamp(0, 100),
        precision: (precision as i64).clamp(0, 3),
        reasons,
        precision_reasons,
        basis: "last".to_string(),
    }
}

pub fn document_mode(features: &RequestFeatures, policy: &RoutingPolicyConfig) -> bool {
    let Some(dm) = &policy.document_mode else {
        return false;
    };
    let Some(sys) = &features.system else {
        return false;
    };
    if features.last.chars < dm.min_chars {
        return false;
    }
    if strongest(&cue_strength_head(&features.last.head_cues, 0)).is_some() {
        return false;
    }
    let named = classify_msg(0, 0, None, 0, sys);
    named != "qa" && named != "chitchat"
}

pub fn score(features: &RequestFeatures, policy: &RoutingPolicyConfig) -> ScoreResult {
    let scoring = &policy.scoring;
    if document_mode(features, policy) {
        if let Some(sys) = &features.system {
            let task_class = classify_msg(
                features.tools,
                features.tool_results,
                features.tool_choice.as_deref(),
                features.structured_output,
                sys,
            );
            let skip_set: HashSet<&str> = policy
                .document_mode
                .as_ref()
                .map(|dm| dm.skip_rules.iter().map(String::as_str).collect())
                .unwrap_or_default();
            let view = ScoreViewInput {
                features,
                msg: &features.last,
                override_tools_zero: false,
            };
            let mut res = score_view(&view, scoring, Some(task_class), Some(&skip_set));
            res.basis = "document".to_string();
            return res;
        }
    }

    let own_view = ScoreViewInput {
        features,
        msg: &features.last,
        override_tools_zero: false,
    };
    let own = score_view(&own_view, scoring, None, None);
    if features.followup == 0 {
        return own;
    }
    let Some(anchor_msg) = &features.anchor else {
        return own;
    };
    let anchor_view = ScoreViewInput {
        features,
        msg: anchor_msg,
        override_tools_zero: false,
    };
    let anchored = score_view(&anchor_view, scoring, None, None);
    let task_class = if own.task_class == "qa" || own.task_class == "chitchat" {
        anchored.task_class.clone()
    } else {
        own.task_class.clone()
    };
    let decay = policy.followup_decay;
    let floor = (anchored.difficulty as f64) - decay;
    if floor <= own.difficulty as f64 {
        return ScoreResult {
            task_class,
            difficulty: own.difficulty,
            precision: own.precision.max(anchored.precision),
            reasons: own.reasons,
            precision_reasons: own.precision_reasons,
            basis: "last".to_string(),
        };
    }
    let mut reasons = anchored.reasons;
    reasons.push(ScoreReason {
        id: "followup_decay".to_string(),
        points: -decay,
    });
    ScoreResult {
        task_class,
        difficulty: (floor.round() as i64).clamp(0, 100),
        precision: own.precision.max(anchored.precision),
        reasons,
        precision_reasons: anchored.precision_reasons,
        basis: "anchor".to_string(),
    }
}
