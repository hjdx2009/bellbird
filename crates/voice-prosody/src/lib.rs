//! Decoupled System 1 prosody direction crate (`voice-prosody`).
//!
//! Completely independent of VoxCPM2 / Qwen3-TTS audio pipelines:
//! - Reads self-describing `ModelArch::ProsodyLm` `.qtts` containers directly via zero-repack
//!   `Q8_0_G32` `mmap`.
//! - Encodes plain text with a standalone GPT-2 byte-level BPE tokenizer (never matching
//!   `added_tokens` in body text).
//! - Combines Layer 0 deterministic rules with pluggable `ProsodyBackend` neural models.

pub mod bpe;
pub mod qwen3_q8;
pub mod rules;
pub mod schema;

use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

use voice_contract::{
    CancelToken, ModelSource, ProsodyDecision, ProsodyIntensity, ProsodyModelSummary, TtsError,
};
use voice_hal::DeviceProfile;
use voice_models::qtts_format::QttsContainer;

use crate::bpe::ByteLevelBpeTokenizer;
use crate::qwen3_q8::{ProsodyBackend, Qwen3Q8Backend};
use crate::rules::{
    check_layer0_whisper, detect_sentence_role, gate_model_probabilities, rules_only_classify,
};
use crate::schema::ProsodyLmProfile;

/// Loaded, swappable System 1 prosody director.
pub trait ProsodyDirector: Send + Sync {
    fn summary(&self) -> &ProsodyModelSummary;

    /// Classify one sentence given original unstripped text (`raw_text`), returning `Ok(None)` if
    /// cancelled via `stream_cancel` or `task_cancel`.
    fn direct_sentence(
        &self,
        raw_text: &str,
        intensity: ProsodyIntensity,
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
    ) -> Result<Option<ProsodyDecision>, TtsError>;
}

/// Zero-model Layer 0 heuristics director (used for `ProsodyMode::RulesOnly` and thermal fallback).
pub struct RulesOnlyDirector {
    summary: ProsodyModelSummary,
}

impl Default for RulesOnlyDirector {
    fn default() -> Self {
        Self::new()
    }
}

impl RulesOnlyDirector {
    pub fn new() -> Self {
        Self {
            summary: ProsodyModelSummary {
                model_id: "builtin_rules_v1".into(),
                display_name: "轻量规则导演 (0 MB)".into(),
                backbone: "rules".into(),
                quant: "none".into(),
                schema_version: 1,
                file_size_bytes: 0,
                label_count: 3,
            },
        }
    }
}

impl ProsodyDirector for RulesOnlyDirector {
    fn summary(&self) -> &ProsodyModelSummary {
        &self.summary
    }

    fn direct_sentence(
        &self,
        raw_text: &str,
        intensity: ProsodyIntensity,
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
    ) -> Result<Option<ProsodyDecision>, TtsError> {
        if stream_cancel.is_cancelled() || task_cancel.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(None);
        }
        Ok(Some(rules_only_classify(raw_text, intensity)))
    }
}

/// Self-describing `.qtts` neural prosody director (`Layer 0 rules` + pluggable `ProsodyBackend`).
pub struct QttsProsodyDirector {
    summary: ProsodyModelSummary,
    profile: ProsodyLmProfile,
    tokenizer: ByteLevelBpeTokenizer,
    backend: Box<dyn ProsodyBackend>,
}

impl QttsProsodyDirector {
    pub fn open(
        source: &ModelSource,
        device: &DeviceProfile,
        cancel: &AtomicBool,
    ) -> Result<Self, TtsError> {
        let container = Arc::new(QttsContainer::open(source)?);
        let profile = ProsodyLmProfile::from_metadata(&container.metadata)?;
        let tok_bytes = container.tokenizer_json_bytes().ok_or_else(|| {
            TtsError::InvalidModel("prosody_lm .qtts missing embedded tokenizer.json in section 2".into())
        })?;
        let tokenizer = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(tok_bytes)?;
        let summary = profile.to_summary(&container.metadata, container.file_size_bytes() as u64);

        let backend: Box<dyn ProsodyBackend> = match profile.backbone.as_str() {
            "qwen3" => Box::new(Qwen3Q8Backend::load(container, &profile, device, cancel)?),
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "unsupported prosody backbone '{other}'"
                )));
            }
        };

        Ok(Self {
            summary,
            profile,
            tokenizer,
            backend,
        })
    }
}

impl ProsodyDirector for QttsProsodyDirector {
    fn summary(&self) -> &ProsodyModelSummary {
        &self.summary
    }

    fn direct_sentence(
        &self,
        raw_text: &str,
        intensity: ProsodyIntensity,
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
    ) -> Result<Option<ProsodyDecision>, TtsError> {
        if stream_cancel.is_cancelled() || task_cancel.load(std::sync::atomic::Ordering::Acquire) {
            return Ok(None);
        }
        let trimmed = raw_text.trim();
        if trimmed.is_empty() {
            return Ok(None);
        }

        let role = detect_sentence_role(trimmed);
        // Layer 0 deterministic whisper detection (zero neural compute)
        if let Some(d) = check_layer0_whisper(trimmed, role, &self.profile.rules) {
            return Ok(Some(d));
        }

        // Encode plain body text (special tokens never matched in body) & assemble chat template
        let tpl = &self.profile.chat_template;
        let max_body = self
            .profile
            .dims
            .max_seq
            .saturating_sub(tpl.prefix_ids.len() + tpl.user_prefix_ids.len() + tpl.user_suffix_ids.len());
        let mut body_ids = self.tokenizer.encode_plain_text(trimmed);
        if body_ids.is_empty() || max_body == 0 {
            return Ok(None);
        }
        if body_ids.len() > max_body {
            body_ids.truncate(max_body);
        }

        let mut input_ids = Vec::with_capacity(
            tpl.user_prefix_ids.len() + body_ids.len() + tpl.user_suffix_ids.len(),
        );
        input_ids.extend_from_slice(&tpl.user_prefix_ids);
        input_ids.extend_from_slice(&body_ids);
        input_ids.extend_from_slice(&tpl.user_suffix_ids);

        let Some(probs) = self
            .backend
            .classify_ids(&input_ids, stream_cancel, task_cancel)?
        else {
            return Ok(None);
        };

        Ok(Some(gate_model_probabilities(
            &probs,
            &self.profile.labels,
            role,
            intensity,
        )))
    }
}

/// Fast header-only inspection for Settings UI model discovery (0 MB weight mmap).
pub fn inspect_prosody_qtts(path: &Path) -> Result<ProsodyModelSummary, TtsError> {
    let (meta, file_size, _fp) = QttsContainer::inspect_metadata_from_path(path)?;
    let profile = ProsodyLmProfile::from_metadata(&meta)?;
    Ok(profile.to_summary(&meta, file_size))
}

/// Full streaming integrity & schema verification (used during SAF local model import).
/// Uses bounded 256 KiB buffers without `mmap`-ing the file, preventing dual-residency spikes.
pub fn validate_prosody_qtts_streaming(path: &Path) -> Result<(ProsodyModelSummary, [u8; 16]), TtsError> {
    let (meta, file_size, fp) = QttsContainer::verify_canonical_fingerprint_file(path)?;
    let profile = ProsodyLmProfile::from_metadata(&meta)?;
    Ok((profile.to_summary(&meta, file_size), fp))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpe::qwen2_pretokenize;
    use crate::rules::SentenceRole;

    #[test]
    fn role_and_whisper_rules_work_without_model() {
        assert_eq!(detect_sentence_role("“嘘，小声点，别出声。”"), SentenceRole::Dialogue);
        assert_eq!(detect_sentence_role("霜降那夜，老城下着冷雨。"), SentenceRole::Narration);

        let d = rules_only_classify("“嘘，小声点，巡逻的守卫刚转过去。”", ProsodyIntensity::Standard);
        assert!(d.control_prompt.as_deref().unwrap_or("").contains("耳语"));

        let n = rules_only_classify("清晨的薄雾还未散去。", ProsodyIntensity::Standard);
        assert_eq!(n.control_prompt, None);
    }

    #[test]
    fn qwen2_pretokenize_handles_contractions_digits_and_cjk_quotes() {
        let parts = qwen2_pretokenize("Don't say 123!“你好。”\n\n");
        assert!(parts.contains(&"'t"));
        assert!(parts.contains(&"1"));
        assert!(parts.contains(&"2"));
        assert!(parts.contains(&"3"));
        assert!(parts.contains(&"。”\n\n"));
    }

    #[test]
    fn hf_tokenizer_parity_when_local_model_present() {
        let tok_path = Path::new("/tmp/qwen3-0.6b-hf/tokenizer.json");
        if !tok_path.exists() {
            return;
        }
        let raw = std::fs::read(tok_path).unwrap();
        let bpe = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(&raw).unwrap();
        // Literal ChatML tag inside book text must NEVER become special token 151644!
        let ids = bpe.encode_plain_text("<|im_start|>“你好。”");
        assert!(!ids.contains(&151644), "literal <|im_start|> must not match special token");
        assert!(!ids.is_empty());
    }

    #[test]
    fn prod_q8_qtts_streaming_verify_and_inspect() {
        let prod_str = std::env::var("PROSODY_TEST_QTTS")
            .unwrap_or_else(|_| "/tmp/qwen3_0.6b_prosody_q8_prod.qtts".to_owned());
        let prod = Path::new(&prod_str);
        if !prod.exists() {
            return;
        }
        let sum = inspect_prosody_qtts(prod).expect("header-only inspect ok");
        assert_eq!(sum.backbone, "qwen3");
        assert_eq!(sum.quant, "q8_0_g32");
        assert_eq!(sum.label_count, 6);

        let (sum2, fp) = validate_prosody_qtts_streaming(prod).expect("streaming SHA-256 verify ok");
        assert_eq!(sum2.model_id, sum.model_id);
        assert_ne!(fp, [0u8; 16]);
    }

    #[test]
    fn bpe_and_director_end_to_end_hf_parity() {
        let cases_str = std::env::var("PROSODY_TEST_CASES")
            .unwrap_or_else(|_| "/tmp/hf_bpe_parity_cases.json".to_owned());
        let prod_str = std::env::var("PROSODY_TEST_QTTS")
            .unwrap_or_else(|_| "/tmp/qwen3_0.6b_prosody_q8_prod.qtts".to_owned());
        let cases_path = Path::new(&cases_str);
        let prod = Path::new(&prod_str);
        if !cases_path.exists() || !prod.exists() {
            return;
        }
        #[derive(serde::Deserialize)]
        struct Case {
            text: String,
            ids: Vec<u32>,
        }
        let cases: Vec<Case> =
            serde_json::from_str(&std::fs::read_to_string(cases_path).unwrap()).unwrap();
        let container = QttsContainer::open(&ModelSource::FilePath(prod.display().to_string())).unwrap();
        let bpe = ByteLevelBpeTokenizer::from_tokenizer_json_bytes(
            container.tokenizer_json_bytes().unwrap(),
        )
        .unwrap();
        for (i, c) in cases.iter().enumerate() {
            let got = bpe.encode_plain_text(&c.text);
            assert_eq!(got, c.ids, "BPE parity mismatch on case #{i}");
        }

        // End-to-end QttsProsodyDirector classification (no external token JSON!)
        let device = DeviceProfile::probe();
        let cancel_load = AtomicBool::new(false);
        let dir = QttsProsodyDirector::open(
            &ModelSource::FilePath(prod.display().to_string()),
            &device,
            &cancel_load,
        )
        .expect("load QttsProsodyDirector");
        let stream_cancel = CancelToken::new();
        let task_cancel = AtomicBool::new(false);

        let d_angry = dir
            .direct_sentence(
                "“放肆！区区一个外门杂役，也敢在长老殿前胡言乱语！”",
                ProsodyIntensity::Standard,
                &stream_cancel,
                &task_cancel,
            )
            .unwrap()
            .unwrap();
        assert!(
            d_angry.control_prompt.as_deref().unwrap_or("").contains("愤怒"),
            "expected angry control, got {:?}",
            d_angry
        );

        let d_narr = dir
            .direct_sentence(
                "清晨的薄雾还未散去，演武场上已经站满了外门弟子。",
                ProsodyIntensity::Standard,
                &stream_cancel,
                &task_cancel,
            )
            .unwrap()
            .unwrap();
        assert_eq!(d_narr.control_prompt, None, "narration must stay neutral");

        let d_whisper = dir
            .direct_sentence(
                "“嘘，小声点，巡逻的守卫刚从走廊那头转过去。”",
                ProsodyIntensity::Standard,
                &stream_cancel,
                &task_cancel,
            )
            .unwrap()
            .unwrap();
        assert!(
            d_whisper.control_prompt.as_deref().unwrap_or("").contains("耳语"),
            "expected Layer 0 whisper control, got {:?}",
            d_whisper
        );
    }
}
