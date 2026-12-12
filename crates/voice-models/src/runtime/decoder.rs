//! Stateful decoder boundary. A factory creates one session per utterance.
//! Implementations must complete device work before returning owned mono PCM.
//! No borrowed input or CPU pool may be retained after a call.
use crate::code2wav::{Code2WavDecoder, Code2WavStreamState};
use crate::qwen3_ar::NUM_CODEBOOKS;
use crate::voxcpm15::{AudioVaeDecoder, AudioVaeStreamState};
use std::sync::Arc;
use voice_contract::{CancelToken, TtsError};
use voice_hal::ClusterThreadPool;

pub type CodeFrames = [[u16; NUM_CODEBOOKS]];

/// Input is either Qwen RVQ frames or flattened time-major Vox latent vectors.
/// Reset clears all causal history at a sentence boundary.
pub trait StreamingDecoder<I: ?Sized>: Send {
    fn backend(&self) -> &'static str;
    fn reset(&mut self);
    fn decode(
        &mut self,
        input: &I,
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError>;
}

/// A backend may share prepared device weights in the captured environment.
/// Each call must return a fresh, independent session. Errors stop the stream.
pub type DecoderFactory<I> =
    Arc<dyn Fn() -> Result<Box<dyn StreamingDecoder<I>>, TtsError> + Send + Sync>;

pub struct Code2WavStage<'a> {
    model: &'a Code2WavDecoder<'a>,
    state: Code2WavStreamState,
}

impl<'a> Code2WavStage<'a> {
    pub fn new(model: &'a Code2WavDecoder<'a>) -> Self {
        Self {
            model,
            state: model.new_stream_state(),
        }
    }
}

impl StreamingDecoder<CodeFrames> for Code2WavStage<'_> {
    fn backend(&self) -> &'static str {
        "cpu"
    }
    fn reset(&mut self) {
        self.state.reset();
    }
    fn decode(
        &mut self,
        input: &CodeFrames,
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        self.model
            .decode_step_cancellable(&mut self.state, pool, input, Some(cancel))
    }
}

pub struct AudioVaeStage<'a> {
    model: &'a AudioVaeDecoder<'a>,
    state: AudioVaeStreamState,
}

impl<'a> AudioVaeStage<'a> {
    pub fn new(model: &'a AudioVaeDecoder<'a>) -> Self {
        Self {
            model,
            state: model.new_stream_state(),
        }
    }
}

impl StreamingDecoder<[f32]> for AudioVaeStage<'_> {
    fn backend(&self) -> &'static str {
        "cpu"
    }
    fn reset(&mut self) {
        self.state = self.model.new_stream_state();
    }
    fn decode(
        &mut self,
        input: &[f32],
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let width = self.model.latent_dim;
        if width == 0 || input.len() % width != 0 {
            return Err(TtsError::InvalidArgument(
                "incomplete AudioVAE latent frame".into(),
            ));
        }
        self.model
            .decode_chunk_stateful(pool, &mut self.state, input, input.len() / width, cancel)
    }
}
