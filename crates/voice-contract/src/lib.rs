//! Frozen 6-API contract shared between Track A (Voice Core) and Track B (Client/OS Shell).
//!
//! Standard audio output format across all platforms:
//! - Sample Rate: 24,000 Hz
//! - Format: 16-bit Signed Little-Endian PCM (`i16`)
//! - Channels: 1 (Mono)

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub const AUDIO_SAMPLE_RATE: u32 = 24_000;
pub const AUDIO_CHANNELS: u16 = 1;
pub const AUDIO_BYTES_PER_SAMPLE: usize = 2;

/// Cross-platform model weight source.
#[derive(Debug, Clone)]
pub enum ModelSource {
    /// Standard filesystem path (iOS, macOS, Linux, Windows, automotive, B2B SDK).
    FilePath(String),
    /// Zero-copy mmap directly from an open file descriptor (e.g. Android APK AssetFileDescriptor).
    MemoryMappedFd { fd: i32, offset: u64, len: u64 },
}

/// Built-in curated voice descriptor (Single Source of Truth in Rust Service).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VoiceInfo {
    pub voice_id: String,
    pub display_name: String,
    pub language_tag: String,
    pub preview_text: String,
}

/// Synthesis request accepted by the engine.
/// Supports short utterances (<50 chars -> Batch=1 streaming) and full audiobook
/// paragraphs (150~500 chars -> S1 streaming + S2..S5 intra-paragraph Batch=4).
#[derive(Debug, Clone)]
pub struct SynthesisRequest {
    pub text: String,
    pub voice_id: String,
    /// Playback speed multiplier (0.5 ..= 2.5, default 1.0). Handled by Rust exit Sonic filter.
    pub speech_rate: f32,
}

impl SynthesisRequest {
    pub fn clamped_rate(&self) -> f32 {
        if self.speech_rate.is_finite() {
            self.speech_rate.clamp(0.5, 2.5)
        } else {
            1.0
        }
    }
}

/// Metadata returned per zero-copy `read_pcm_into` pull.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChunkMeta {
    /// Number of valid PCM bytes written into caller's buffer (always even, 2 bytes per i16 sample).
    pub bytes_written: u32,
    /// True if this chunk completes the stream (or stream was cancelled cleanly).
    pub is_final: bool,
}

/// Lock-free atomic cancellation handle wired directly to Android `TextToSpeechService.onStop()`.
#[derive(Debug, Clone, Default)]
pub struct CancelToken {
    cancelled: Arc<AtomicBool>,
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }

    #[inline]
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire)
    }
}

/// Normalized OS thermal pressure level (maps directly from Android PowerManager.THERMAL_STATUS_*).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub enum ThermalLevel {
    None = 0,
    Light = 1,
    Moderate = 2,
    Severe = 3,
    Critical = 4,
}

impl From<u8> for ThermalLevel {
    fn from(v: u8) -> Self {
        match v {
            0 => Self::None,
            1 => Self::Light,
            2 => Self::Moderate,
            3 => Self::Severe,
            _ => Self::Critical,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TtsError {
    NotInitialized,
    AlreadyInitialized,
    InvalidModel(String),
    UnknownVoice(String),
    InvalidArgument(String),
    Cancelled,
    Internal(String),
}

impl fmt::Display for TtsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotInitialized => write!(f, "voice engine not initialized"),
            Self::AlreadyInitialized => write!(f, "voice engine already initialized"),
            Self::InvalidModel(m) => write!(f, "invalid model: {m}"),
            Self::UnknownVoice(v) => write!(f, "unknown voice_id: {v}"),
            Self::InvalidArgument(a) => write!(f, "invalid argument: {a}"),
            Self::Cancelled => write!(f, "synthesis cancelled"),
            Self::Internal(e) => write!(f, "internal error: {e}"),
        }
    }
}

impl std::error::Error for TtsError {}
