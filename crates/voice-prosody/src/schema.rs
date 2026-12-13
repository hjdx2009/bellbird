//! Strongly-typed, versioned `model_config.prosody_lm` schema and strict validation.

use serde::Deserialize;
use voice_contract::{ProsodyModelSummary, TtsError};
use voice_models::qtts_format::{ModelArch, QttsMetadata};
use voice_models::style::sanitize_control_prompt;

pub const SUPPORTED_SCHEMA_VERSION: u32 = 1;
pub const MAX_PROSODY_LABELS: usize = 16;
pub const MAX_PROSODY_SEQ_LEN: usize = 1024;
pub const MAX_PREFIX_TOKENS: usize = 512;
pub const MAX_TEMPLATE_TOKENS: usize = 64;
pub const MAX_PAUSE_MS: u32 = 1_500;
pub const MAX_ABS_GAIN_DB: f32 = 6.0;

#[derive(Debug, Clone, Deserialize)]
pub struct ProsodyChatTemplate {
    /// Static system-prompt prefix tokens (cached once into Prefix KV).
    pub prefix_ids: Vec<u32>,
    /// Tokens prepended before raw sentence body (e.g. `<|im_start|>user\n`).
    pub user_prefix_ids: Vec<u32>,
    /// Tokens appended after raw sentence body (e.g. `<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n`).
    pub user_suffix_ids: Vec<u32>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProsodyLabelSpec {
    /// Stable label ID (e.g. `"Neutral"`, `"Warm"`, `"Tense"`, `"Angry"`, `"Sad"`, `"Happy"`).
    pub id: String,
    /// Original vocabulary token ID corresponding to this row of `sys1.label_head.weight`.
    pub orig_token_id: u32,
    /// VoxCPM2 natural language control instruction without enclosing parentheses (`""` = neutral).
    #[serde(default)]
    pub control: String,
    /// Post-sentence pause duration in milliseconds.
    #[serde(default = "default_pause_ms")]
    pub pause_ms: u32,
    /// Optional gentle loudness gain offset in dB (`0.0` = neutral).
    #[serde(default)]
    pub gain_db: f32,
    /// Minimum probability required to override Neutral on narration sentences (`0.0..=1.0`).
    #[serde(default = "default_narr_min_conf")]
    pub narration_min_conf: f32,
    /// Minimum probability required to override Neutral on dialogue sentences (`0.0..=1.0`).
    #[serde(default = "default_dial_min_conf")]
    pub dialogue_min_conf: f32,
}

fn default_pause_ms() -> u32 {
    260
}
fn default_narr_min_conf() -> f32 {
    0.75
}
fn default_dial_min_conf() -> f32 {
    0.35
}

#[derive(Debug, Clone, Deserialize, Default)]
pub struct ProsodyRulesSpec {
    #[serde(default)]
    pub whisper_keywords: Vec<String>,
    #[serde(default)]
    pub whisper_control: String,
    #[serde(default = "default_whisper_pause")]
    pub whisper_pause_ms: u32,
    #[serde(default = "default_whisper_gain")]
    pub whisper_gain_db: f32,
}

fn default_whisper_pause() -> u32 {
    320
}
fn default_whisper_gain() -> f32 {
    -1.5
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProsodyBackboneDims {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    #[serde(default = "default_rms_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_max_seq")]
    pub max_seq: usize,
}

fn default_rms_eps() -> f32 {
    1e-6
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_max_seq() -> usize {
    512
}

#[derive(Debug, Clone, Deserialize)]
pub struct ProsodyLmProfile {
    pub schema_version: u32,
    pub backbone: String,
    pub quant: String,
    pub display_name: String,
    pub dims: ProsodyBackboneDims,
    pub chat_template: ProsodyChatTemplate,
    pub labels: Vec<ProsodyLabelSpec>,
    #[serde(default)]
    pub rules: ProsodyRulesSpec,
}

impl ProsodyLmProfile {
    /// Extract and strictly validate `model_config.prosody_lm` from a QTTS metadata header.
    pub fn from_metadata(meta: &QttsMetadata) -> Result<Self, TtsError> {
        if meta.arch() != ModelArch::ProsodyLm {
            return Err(TtsError::InvalidModel(format!(
                "expected model_arch=prosody_lm, got {}",
                meta.model_arch
            )));
        }
        let raw = meta
            .model_config
            .get("prosody_lm")
            .ok_or_else(|| TtsError::InvalidModel("missing model_config.prosody_lm section".into()))?;
        let mut profile: Self = serde_json::from_value(raw.clone())
            .map_err(|e| TtsError::InvalidModel(format!("invalid prosody_lm profile: {e}")))?;
        profile.validate_and_sanitize()?;
        Ok(profile)
    }

    pub fn to_summary(&self, meta: &QttsMetadata, file_size_bytes: u64) -> ProsodyModelSummary {
        ProsodyModelSummary {
            model_id: meta.model_id.clone(),
            display_name: self.display_name.clone(),
            backbone: self.backbone.clone(),
            quant: self.quant.clone(),
            schema_version: self.schema_version,
            file_size_bytes,
            label_count: self.labels.len(),
        }
    }

    fn validate_and_sanitize(&mut self) -> Result<(), TtsError> {
        if self.schema_version != SUPPORTED_SCHEMA_VERSION {
            return Err(TtsError::InvalidModel(format!(
                "unsupported prosody_lm schema_version {} (expected {})",
                self.schema_version, SUPPORTED_SCHEMA_VERSION
            )));
        }
        let backbone = self.backbone.trim().to_ascii_lowercase();
        if backbone != "qwen3" {
            return Err(TtsError::InvalidModel(format!(
                "unsupported prosody backbone '{}' (supported: qwen3)",
                self.backbone
            )));
        }
        self.backbone = backbone;

        let quant = self.quant.trim().to_ascii_lowercase();
        if quant != "q8_0_g32" {
            return Err(TtsError::InvalidModel(format!(
                "unsupported prosody quant '{}' (supported: q8_0_g32)",
                self.quant
            )));
        }
        self.quant = quant;

        if self.display_name.trim().is_empty() || self.display_name.chars().count() > 64 {
            return Err(TtsError::InvalidModel("invalid prosody display_name".into()));
        }

        // Validate verified Qwen3 dimensions (prevent pathological/corrupt allocations)
        let d = &self.dims;
        if d.vocab_size == 0
            || d.vocab_size > 262_144
            || d.hidden_size == 0
            || !d.hidden_size.is_multiple_of(32)
            || d.hidden_size > 4096
            || d.intermediate_size == 0
            || !d.intermediate_size.is_multiple_of(32)
            || d.intermediate_size > 16384
            || d.num_hidden_layers == 0
            || d.num_hidden_layers > 48
            || d.num_attention_heads == 0
            || d.num_key_value_heads == 0
            || !d.num_attention_heads.is_multiple_of(d.num_key_value_heads)
            || d.head_dim != 128
            || !d.rms_norm_eps.is_finite()
            || d.rms_norm_eps <= 0.0
            || !d.rope_theta.is_finite()
            || d.rope_theta <= 1.0
            || d.max_seq < 64
            || d.max_seq > MAX_PROSODY_SEQ_LEN
        {
            return Err(TtsError::InvalidModel(
                "prosody_lm backbone dims outside verified Qwen3 bounds".into(),
            ));
        }

        // Validate chat template token IDs
        let t = &self.chat_template;
        if t.prefix_ids.is_empty()
            || t.prefix_ids.len() > MAX_PREFIX_TOKENS
            || t.user_prefix_ids.len() > MAX_TEMPLATE_TOKENS
            || t.user_suffix_ids.is_empty()
            || t.user_suffix_ids.len() > MAX_TEMPLATE_TOKENS
        {
            return Err(TtsError::InvalidModel("invalid prosody chat_template lengths".into()));
        }
        if t.prefix_ids.len() + t.user_prefix_ids.len() + t.user_suffix_ids.len() + 8 > d.max_seq {
            return Err(TtsError::InvalidModel(
                "prosody chat_template exceeds max_seq budget".into(),
            ));
        }
        let max_id = d.vocab_size as u32;
        for &id in t
            .prefix_ids
            .iter()
            .chain(&t.user_prefix_ids)
            .chain(&t.user_suffix_ids)
        {
            if id >= max_id {
                return Err(TtsError::InvalidModel(format!(
                    "chat_template token id {id} out of vocab bounds ({max_id})"
                )));
            }
        }

        // Validate label specs
        if self.labels.len() < 2 || self.labels.len() > MAX_PROSODY_LABELS {
            return Err(TtsError::InvalidModel(format!(
                "invalid prosody label count {}",
                self.labels.len()
            )));
        }
        let mut seen_ids = std::collections::HashSet::new();
        let mut seen_toks = std::collections::HashSet::new();
        for lbl in &mut self.labels {
            if lbl.id.trim().is_empty() || !seen_ids.insert(lbl.id.clone()) {
                return Err(TtsError::InvalidModel(format!(
                    "duplicate or empty label id '{}'",
                    lbl.id
                )));
            }
            if lbl.orig_token_id >= max_id || !seen_toks.insert(lbl.orig_token_id) {
                return Err(TtsError::InvalidModel(format!(
                    "invalid or duplicate label orig_token_id {}",
                    lbl.orig_token_id
                )));
            }
            lbl.control = sanitize_control_prompt(&lbl.control).unwrap_or_default();
            lbl.pause_ms = lbl.pause_ms.min(MAX_PAUSE_MS);
            if !lbl.gain_db.is_finite() {
                return Err(TtsError::InvalidModel("non-finite label gain_db".into()));
            }
            lbl.gain_db = lbl.gain_db.clamp(-MAX_ABS_GAIN_DB, MAX_ABS_GAIN_DB);
            if !lbl.narration_min_conf.is_finite()
                || !(0.0..=1.0).contains(&lbl.narration_min_conf)
                || !lbl.dialogue_min_conf.is_finite()
                || !(0.0..=1.0).contains(&lbl.dialogue_min_conf)
            {
                return Err(TtsError::InvalidModel("invalid label confidence threshold".into()));
            }
        }

        // Sanitize whisper rules
        self.rules.whisper_control =
            sanitize_control_prompt(&self.rules.whisper_control).unwrap_or_default();
        self.rules.whisper_pause_ms = self.rules.whisper_pause_ms.min(MAX_PAUSE_MS);
        if !self.rules.whisper_gain_db.is_finite() {
            self.rules.whisper_gain_db = 0.0;
        }
        self.rules.whisper_gain_db = self
            .rules
            .whisper_gain_db
            .clamp(-MAX_ABS_GAIN_DB, MAX_ABS_GAIN_DB);
        self.rules.whisper_keywords.retain(|k| !k.trim().is_empty() && k.chars().count() <= 16);
        self.rules.whisper_keywords.truncate(32);
        Ok(())
    }
}
