//! Layer 2: Cross-platform Global Singleton Voice Service implementing the 6 frozen APIs.

pub mod ffi;

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

use voice_contract::{
    CancelToken, ChunkMeta, ModelSource, SynthesisRequest, ThermalLevel, TtsError, VoiceInfo,
};
use voice_hal::DeviceProfile;
#[cfg(feature = "mock-backend")]
use voice_models::mock::MockPipeline;
#[cfg(all(not(feature = "mock-backend"), feature = "kleidiai-backend"))]
use voice_models::qtts_format::{ModelArch, QttsContainer};
#[cfg(all(not(feature = "mock-backend"), feature = "kleidiai-backend"))]
use voice_models::qwen3_tts::Qwen3TtsPipeline;
#[cfg(all(not(feature = "mock-backend"), feature = "kleidiai-backend"))]
use voice_models::voxcpm15::VoxCpm15Pipeline;
use voice_models::{PcmStream, VoicePipeline};

/// Opaque Pull-mode stream handle exposed across the contract boundary.
pub struct StreamHandle {
    inner: Box<dyn PcmStream>,
}

struct EngineState {
    profile: DeviceProfile,
    pipeline: Arc<dyn VoicePipeline>,
    thermal: AtomicU8,
}

static GLOBAL_ENGINE: OnceLock<RwLock<Option<Arc<EngineState>>>> = OnceLock::new();

fn slot() -> &'static RwLock<Option<Arc<EngineState>>> {
    GLOBAL_ENGINE.get_or_init(|| RwLock::new(None))
}

/// API #1: Initialize the global singleton engine from a cross-platform `ModelSource`.
/// Idempotent when already initialized so Kotlin Service and Flutter UI share one instance.
pub fn init_engine(source: ModelSource, cache_dir: String) -> Result<(), TtsError> {
    let mut guard = slot()
        .write()
        .map_err(|_| TtsError::Internal("engine lock poisoned".into()))?;
    if guard.is_some() {
        return Ok(());
    }

    let profile = DeviceProfile::probe();

    #[cfg(feature = "mock-backend")]
    let pipeline: Arc<dyn VoicePipeline> = {
        let _ = (source, cache_dir); // Mock accepts any ModelSource without requiring weights on disk
        Arc::new(MockPipeline::new())
    };

    #[cfg(all(not(feature = "mock-backend"), feature = "kleidiai-backend"))]
    let pipeline: Arc<dyn VoicePipeline> = {
        let cache_path = std::path::Path::new(&cache_dir);
        let container = Arc::new(QttsContainer::open(&source)?);
        match container.arch() {
            ModelArch::Qwen3Tts => Arc::new(Qwen3TtsPipeline::from_container(
                container,
                cache_path,
                profile.clone(),
            )?),
            ModelArch::VoxCpm15 => Arc::new(VoxCpm15Pipeline::from_container(
                container,
                cache_path,
                profile.clone(),
            )?),
            ModelArch::Unknown(other) => {
                return Err(TtsError::InvalidModel(format!(
                    "unsupported .qtts model_arch: {other}"
                )));
            }
        }
    };

    #[cfg(all(not(feature = "mock-backend"), not(feature = "kleidiai-backend")))]
    let pipeline: Arc<dyn VoicePipeline> = {
        let _ = (source, cache_dir);
        return Err(TtsError::InvalidModel(
            "no compute backend feature enabled".into(),
        ));
    };

    *guard = Some(Arc::new(EngineState {
        profile,
        pipeline,
        thermal: AtomicU8::new(ThermalLevel::None as u8),
    }));
    Ok(())
}

fn current_engine() -> Result<Arc<EngineState>, TtsError> {
    let guard = slot()
        .read()
        .map_err(|_| TtsError::Internal("engine lock poisoned".into()))?;
    guard.clone().ok_or(TtsError::NotInitialized)
}

/// Inspect discovered hardware profile (used by CLI bench & internal adaptive policy).
pub fn device_profile() -> Result<DeviceProfile, TtsError> {
    Ok(current_engine()?.profile.clone())
}

/// API #2: List built-in curated voices (Single Source of Truth).
pub fn list_voices() -> Vec<VoiceInfo> {
    match current_engine() {
        Ok(eng) => eng.pipeline.list_voices(),
        Err(_) => Vec::new(),
    }
}

/// API #3: Open a non-blocking Pull-mode synthesis stream.
pub fn synthesize_stream(
    req: SynthesisRequest,
    cancel: CancelToken,
) -> Result<StreamHandle, TtsError> {
    let eng = current_engine()?;
    let thermal = ThermalLevel::from(eng.thermal.load(Ordering::Acquire));
    let stream = eng.pipeline.synthesize_stream(req, cancel, thermal)?;
    Ok(StreamHandle { inner: stream })
}

/// API #4: Zero-copy Pull into caller-owned buffer (e.g. Android DirectByteBuffer).
pub fn read_pcm_into(
    handle: &mut StreamHandle,
    out_buf: &mut [u8],
) -> Result<Option<ChunkMeta>, TtsError> {
    handle.inner.read_pcm_into(out_buf)
}

/// API #5: Trigger atomic cancellation (< 20ms latency target).
pub fn cancel(token: &CancelToken) {
    token.cancel();
}

/// API #6: Forward OS thermal status (0=None .. 4=Critical) for automatic adaptation.
pub fn notify_thermal_status(level: u8) {
    if let Ok(eng) = current_engine() {
        eng.thermal.store(level, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "mock-backend")]
    #[test]
    fn end_to_end_6_api_mock_flow() {
        init_engine(
            ModelSource::FilePath("mock.qtts".into()),
            "/tmp/voice_cache".into(),
        )
        .expect("init succeeds");

        // Idempotent second init (UI + Kotlin Service sharing singleton)
        init_engine(
            ModelSource::MemoryMappedFd {
                fd: 0,
                offset: 0,
                len: 0,
            },
            "/tmp/voice_cache".into(),
        )
        .expect("idempotent init");

        let voices = list_voices();
        assert!(!voices.is_empty());

        let token = CancelToken::new();
        let mut stream = synthesize_stream(
            SynthesisRequest {
                text: "夜色如墨，风穿过青石长街。".into(),
                voice_id: voices[0].voice_id.clone(),
                speech_rate: 1.25,
            },
            token.clone(),
        )
        .expect("stream opens");

        let mut buf = vec![0u8; 9600]; // 200ms @ 24kHz PCM16 mono
        let mut total_bytes = 0usize;
        while let Some(meta) = read_pcm_into(&mut stream, &mut buf).expect("read ok") {
            total_bytes += meta.bytes_written as usize;
            if meta.is_final {
                break;
            }
        }
        assert!(total_bytes > 0);

        // Test immediate cancellation
        let cancel_tok = CancelToken::new();
        let mut s2 = synthesize_stream(
            SynthesisRequest {
                text: "这是一段很长的测试文本用于验证即时取消能力。".into(),
                voice_id: voices[0].voice_id.clone(),
                speech_rate: 1.0,
            },
            cancel_tok.clone(),
        )
        .expect("stream 2 opens");
        cancel(&cancel_tok);
        let err = read_pcm_into(&mut s2, &mut buf).unwrap_err();
        assert_eq!(err, TtsError::Cancelled);

        notify_thermal_status(2);
    }

    #[cfg(all(not(feature = "mock-backend"), feature = "kleidiai-backend"))]
    #[test]
    fn kleidiai_backend_6_api_contract_and_error_handling() {
        // Uninitialized engine rejects synthesis cleanly
        let err = synthesize_stream(
            SynthesisRequest {
                text: "测试".into(),
                voice_id: "zh_narrator_calm".into(),
                speech_rate: 1.0,
            },
            CancelToken::new(),
        );
        assert!(matches!(err, Err(TtsError::NotInitialized)));

        // Missing .qtts file returns InvalidModel
        let bad = init_engine(
            ModelSource::FilePath("/tmp/definitely_missing_qwen3_model.qtts".into()),
            "/tmp/voice_cache_test".into(),
        );
        assert!(matches!(bad, Err(TtsError::InvalidModel(_))));

        // Thermal notification and cancel are always safe
        let tok = CancelToken::new();
        cancel(&tok);
        assert!(tok.is_cancelled());
        notify_thermal_status(2);
    }
}
