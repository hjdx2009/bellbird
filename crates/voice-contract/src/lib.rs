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

// ---------------------------------------------------------------------------
// Pluggable Prosody / System 1 Direction Contracts (zero model coupling)
// ---------------------------------------------------------------------------

/// Operating mode for optional System 1 prosody / emotion direction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ProsodyMode {
    /// Completely disabled: zero model memory, zero rules/DSP overhead, pure manual preset path.
    Off = 0,
    /// Lightweight zero-model Layer 0 heuristics only (dialogue/whisper cues).
    RulesOnly = 1,
    /// Layer 0 rules + swappable on-device System 1 model (with automatic thermal/timeout fallback).
    AutoModel = 2,
}

impl From<u8> for ProsodyMode {
    fn from(v: u8) -> Self {
        match v {
            1 => Self::RulesOnly,
            2 => Self::AutoModel,
            _ => Self::Off,
        }
    }
}

/// Expressiveness intensity scaling for System 1 prosody gating and pauses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ProsodyIntensity {
    Subtle = 0,
    Standard = 1,
    Dramatic = 2,
}

impl From<u8> for ProsodyIntensity {
    fn from(v: u8) -> Self {
        match v {
            0 => Self::Subtle,
            2 => Self::Dramatic,
            _ => Self::Standard,
        }
    }
}

/// Runtime lifecycle state of the optional System 1 prosody subsystem.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProsodyState {
    Off,
    Loading,
    Ready,
    Degraded,
    Unloading,
    Unloaded,
    Error,
}

impl ProsodyState {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Loading => "loading",
            Self::Ready => "ready",
            Self::Degraded => "degraded",
            Self::Unloading => "unloading",
            Self::Unloaded => "unloaded",
            Self::Error => "error",
        }
    }
}

/// Caller intent distinguishing explicit manual preview overrides from normal settings-driven reading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProsodyControlIntent {
    /// Explicit manual preset (including `None` for explicit `"natural"` neutral preview).
    /// Always bypasses System 1 prosody direction.
    ManualOverride(Option<String>),
    /// Normal audiobook/TTS playback: use System 1 when enabled and ready within budget,
    /// otherwise fall back to `fallback_control` (the user's saved manual preset).
    FollowSettings { fallback_control: Option<String> },
}

/// Origin of a per-sentence [`ProsodyDecision`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProsodyDecisionSource {
    AutoModel,
    Rules,
    Fallback,
    ManualOverride,
}

/// Per-sentence direction returned by a [`ProsodyResolver`] for TTS synthesis.
#[derive(Debug, Clone, PartialEq)]
pub struct ProsodyDecision {
    /// Sanitized semantic control prompt (`None` = intentional neutral reading).
    pub control_prompt: Option<String>,
    /// Post-sentence silence duration in milliseconds (bounded).
    pub pause_after_ms: u32,
    /// Optional bounded linear loudness adjustment in dB (`0.0` = bypass).
    pub gain_db: f32,
    pub source: ProsodyDecisionSource,
}

/// Read-only context for resolving one sentence's prosody directive.
pub struct ProsodyRequest<'a> {
    /// Original unstripped sentence slice (retains quotation marks for dialogue/narration cues).
    pub raw_text: &'a str,
    /// Cleaned spoken text that will actually be synthesized.
    pub spoken_text: &'a str,
    /// Monotonic stream identifier (prevents cross-stream state bleed).
    pub stream_id: u64,
    /// Zero-based sentence index within the current stream.
    pub sentence_index: usize,
    /// Current OS thermal status.
    pub thermal: ThermalLevel,
    /// Read-only stream cancellation handle (never mutated by classifier OFF/timeout).
    pub cancel: &'a CancelToken,
    /// Maximum wall-clock wait budget in milliseconds before returning `None` (fallback).
    pub timeout_ms: u64,
}

/// Lightweight, model-agnostic per-sentence prosody resolver injected into TTS pipelines.
///
/// Implementations live outside `voice-models` (e.g., in `voice-service` / `voice-prosody`) so
/// TTS pipelines remain completely decoupled from any System 1 model or lifecycle management.
pub trait ProsodyResolver: Send + Sync {
    /// Resolve prosody for a single sentence.
    ///
    /// Returns:
    /// - `Some(decision)` when a definitive decision was produced (including intentional AI Neutral
    ///   with `control_prompt: None`).
    /// - `None` when prosody is OFF, unavailable, degraded, timed out, or cancelled — signaling
    ///   the pipeline to fall back to the saved manual preset.
    fn resolve(&self, req: &ProsodyRequest<'_>) -> Option<ProsodyDecision>;

    /// Optional non-blocking hint to asynchronously pre-classify the next sentence (`i + 1`)
    /// within the same synthesis stream while the current sentence synthesizes.
    fn prefetch(&self, _req: &ProsodyRequest<'_>) {}
}

/// Safe metadata summary for a discoverable or loaded System 1 prosody model package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProsodyModelSummary {
    pub model_id: String,
    pub display_name: String,
    pub backbone: String,
    pub quant: String,
    pub schema_version: u32,
    pub file_size_bytes: u64,
    pub label_count: usize,
}
