//! Layer 0 deterministic prosody heuristics (zero model memory, <0.05ms) and intensity gating.

use voice_contract::{ProsodyDecision, ProsodyDecisionSource, ProsodyIntensity};
use crate::schema::{ProsodyLabelSpec, ProsodyRulesSpec};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SentenceRole {
    Dialogue,
    Narration,
}

/// Detect whether an original unstripped sentence is primarily dialogue or narration.
pub fn detect_sentence_role(raw: &str) -> SentenceRole {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return SentenceRole::Narration;
    }
    if trimmed.starts_with('“')
        || trimmed.starts_with('「')
        || trimmed.starts_with('『')
        || trimmed.starts_with('"')
    {
        return SentenceRole::Dialogue;
    }
    // Check if the sentence contains a substantial quoted utterance (e.g. `他怒道：“放肆！”`)
    if let (Some(a), Some(b)) = (trimmed.find('“'), trimmed.rfind('”')) {
        if b > a && (b - a) * 2 >= trimmed.len() {
            return SentenceRole::Dialogue;
        }
    }
    if let (Some(a), Some(b)) = (trimmed.find('「'), trimmed.rfind('」')) {
        if b > a && (b - a) * 2 >= trimmed.len() {
            return SentenceRole::Dialogue;
        }
    }
    SentenceRole::Narration
}

/// Default built-in whisper keywords used when running `ProsodyMode::RulesOnly`.
pub fn default_rules_spec() -> ProsodyRulesSpec {
    ProsodyRulesSpec {
        whisper_keywords: vec![
            "嘘".into(),
            "小声点".into(),
            "小声".into(),
            "轻声".into(),
            "低声".into(),
            "悄悄".into(),
            "别出声".into(),
            "别点灯".into(),
        ],
        whisper_control: "极轻的耳语声，气声明显，小心翼翼".into(),
        whisper_pause_ms: 320,
        whisper_gain_db: -1.5,
    }
}

/// Apply Layer 0 deterministic whisper detection before invoking any neural classifier.
pub fn check_layer0_whisper(
    raw: &str,
    role: SentenceRole,
    rules: &ProsodyRulesSpec,
) -> Option<ProsodyDecision> {
    if rules.whisper_control.is_empty() || rules.whisper_keywords.is_empty() {
        return None;
    }
    // Require dialogue OR explicit low-voice stage cue for whisper trigger
    let matched = rules.whisper_keywords.iter().any(|kw| raw.contains(kw.as_str()));
    if !matched {
        return None;
    }
    if role == SentenceRole::Dialogue || raw.contains("嘘") || raw.contains("轻声") || raw.contains("低声") {
        return Some(ProsodyDecision {
            control_prompt: Some(rules.whisper_control.clone()),
            pause_after_ms: rules.whisper_pause_ms,
            gain_db: rules.whisper_gain_db,
            source: ProsodyDecisionSource::Rules,
        });
    }
    None
}

/// Lightweight zero-model RulesOnly fallback when user selects `ProsodyMode::RulesOnly`
/// or when thermal pressure degrades `AutoModel`.
pub fn rules_only_classify(raw: &str, intensity: ProsodyIntensity) -> ProsodyDecision {
    let rules = default_rules_spec();
    let role = detect_sentence_role(raw);
    if let Some(d) = check_layer0_whisper(raw, role, &rules) {
        return d;
    }
    let scale = match intensity {
        ProsodyIntensity::Subtle => 0.85,
        ProsodyIntensity::Standard => 1.0,
        ProsodyIntensity::Dramatic => 1.15,
    };
    if role == SentenceRole::Dialogue && (raw.contains('！') || raw.contains('!')) {
        return ProsodyDecision {
            control_prompt: Some("语气激动，情绪鲜明".into()),
            pause_after_ms: (210.0 * scale) as u32,
            gain_db: 0.0,
            source: ProsodyDecisionSource::Rules,
        };
    }
    ProsodyDecision {
        control_prompt: None,
        pause_after_ms: 260,
        gain_db: 0.0,
        source: ProsodyDecisionSource::Rules,
    }
}

/// Apply role-aware & intensity-scaled confidence gating to model label probabilities.
pub fn gate_model_probabilities(
    probs: &[f32],
    labels: &[ProsodyLabelSpec],
    role: SentenceRole,
    intensity: ProsodyIntensity,
) -> ProsodyDecision {
    debug_assert_eq!(probs.len(), labels.len());
    let neutral_idx = labels
        .iter()
        .position(|l| l.control.is_empty() || l.id.eq_ignore_ascii_case("neutral"))
        .unwrap_or(0);
    let neutral_spec = &labels[neutral_idx];

    let (best_idx, &best_prob) = probs
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap_or((neutral_idx, &1.0));

    let chosen = &labels[best_idx];
    if best_idx == neutral_idx || chosen.control.is_empty() {
        return ProsodyDecision {
            control_prompt: None,
            pause_after_ms: neutral_spec.pause_ms,
            gain_db: neutral_spec.gain_db,
            source: ProsodyDecisionSource::AutoModel,
        };
    }

    let delta = match intensity {
        ProsodyIntensity::Subtle => 0.12,
        ProsodyIntensity::Standard => 0.0,
        ProsodyIntensity::Dramatic => -0.10,
    };
    let base_thresh = match role {
        SentenceRole::Narration => chosen.narration_min_conf,
        SentenceRole::Dialogue => chosen.dialogue_min_conf,
    };
    let eff_thresh = (base_thresh + delta).clamp(0.20, 0.96);

    if best_prob < eff_thresh {
        return ProsodyDecision {
            control_prompt: None,
            pause_after_ms: neutral_spec.pause_ms,
            gain_db: neutral_spec.gain_db,
            source: ProsodyDecisionSource::AutoModel,
        };
    }

    ProsodyDecision {
        control_prompt: Some(chosen.control.clone()),
        pause_after_ms: chosen.pause_ms,
        gain_db: chosen.gain_db,
        source: ProsodyDecisionSource::AutoModel,
    }
}
