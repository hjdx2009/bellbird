//! Model-independent execution resources and typed stage boundaries.
pub mod buffering;
pub mod decoder;
pub(crate) mod profile;
pub(crate) mod stream;
pub mod subgraph;
pub(crate) mod thermal;

use voice_contract::TtsError;

pub const INTER_SENTENCE_PAUSE_MS: usize = 180;

/// Vocoder convolution precision requested at model load (never changes mid-stream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VocoderPrecision {
    /// Use the floating-point path on every device.
    #[default]
    Fp16,
    /// Use W8A8 (`i8mm SMMLA`) for eligible layers on supported devices with FP16 fallback.
    Auto,
}

impl VocoderPrecision {
    pub fn parse(value: &str) -> Result<Self, TtsError> {
        match value.trim().to_ascii_lowercase().as_str() {
            "fp16" | "0" | "false" | "off" => Ok(Self::Fp16),
            "auto" | "int8" | "1" | "true" | "on" => Ok(Self::Auto),
            other => Err(TtsError::InvalidArgument(format!(
                "invalid vocoder precision `{other}` (expected `fp16` or `auto`)"
            ))),
        }
    }

    pub const fn use_int8(self, available: bool) -> bool {
        matches!(self, Self::Auto) && available
    }
}

/// Explicit load-time configuration for Voice model pipelines (zero process-global env vars).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelLoadConfig {
    /// Override model default vocoder precision (`None` keeps Qwen3=`Fp16`, VoxCPM=`Auto`).
    pub vocoder_precision: Option<VocoderPrecision>,
    /// Optional HTP accelerator offload policy (used by VoxCPM2).
    pub htp: subgraph::HtpOffloadConfig,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_load_config_defaults_are_explicit_and_env_free() {
        let cfg = ModelLoadConfig::default();
        assert_eq!(cfg.vocoder_precision, None);
        assert!(cfg.htp.plugin_dir.is_none());
        assert!(cfg.htp.enable_locenc);
        assert_eq!(cfg.htp.enable_batch4, None);
        assert!(cfg.htp.enable_lm);
        assert_eq!(cfg.htp.initial_perf_hint, subgraph::PerfHint::Balanced);
    }
}
