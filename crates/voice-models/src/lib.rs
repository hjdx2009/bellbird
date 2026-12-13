//! Layer 1: Voice Model Pipelines built on top of `voice-hal`.
//!
//! - `mock`: Day-1 zero-weight mock pipeline so Track B (Client/UI/Kotlin Shell) can test
//!   end-to-end with Legado without waiting for quantized weights.
//! - `qwen3_tts`: Flagship `Qwen3-TTS-12Hz-1.7B-CustomVoice` pipeline (Track A target).

pub mod code2wav;
mod diagnostics;
pub mod mock;
pub(crate) mod nn;
pub mod qtts_format;
pub mod qwen3_ar;
pub mod qwen3_tokenizer;
pub mod qwen3_tts;
pub mod runtime;
pub mod style;
mod text_frontend;
pub mod voxcpm15;

use voice_contract::{CancelToken, ChunkMeta, SynthesisRequest, ThermalLevel, TtsError, VoiceInfo};

/// Pull-mode PCM stream returned by any Voice pipeline.
pub trait PcmStream: Send {
    /// Configure a queued stream before its first read. On-demand sources have no queue.
    fn configure_buffering(&mut self, _: runtime::buffering::Buffering) -> Result<(), TtsError> {
        Ok(())
    }

    fn read_pcm_into(&mut self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError>;
}

/// Model-agnostic Voice synthesis pipeline trait.
pub trait VoicePipeline: Send + Sync {
    fn pipeline_name(&self) -> &'static str;
    fn list_voices(&self) -> Vec<VoiceInfo>;

    /// Whether this pipeline natively supports semantic style/pace control prompts
    /// (e.g. VoxCPM2 `({control})text` inside its reference-isolated KV prefix cache).
    fn supports_style_control(&self) -> bool {
        false
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError>;

    /// Open a synthesis stream with an optional semantic style/pace control prompt.
    /// Pipelines that do not natively support style control fall back to [`Self::synthesize_stream`].
    fn synthesize_stream_with_control(
        &self,
        req: SynthesisRequest,
        _control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream(req, cancel, thermal)
    }
}
