//! End-to-end `Qwen3-TTS-12Hz-1.7B-CustomVoice` Pipeline (`VoicePipeline` + `PcmStream`).
//!
//! Architecture:
//! - Talker: 28L Qwen3 GQA (`H=2048, I=6144, heads=16, kv=8, head_dim=128`), 1 step/frame @ 12.5Hz
//! - Code Predictor: 5L (`H=1024, I=3072`), 15 sequential steps/frame (`L <= 16` L1-resident KV)
//! - Speech Decoder (`Code2Wav`): 8L causal Transformer + SnakeBeta ConvNet upsampling 1920× -> 24kHz
//! - Exit Time-Scaler: `SonicTimeScaler` (`0.5× .. 2.5×` pitch-preserving WSOLA)
//! - Cancellation: atomic `CancelToken` checked per Talker layer, per AR frame, per Code2Wav stage,
//!   and every 5 ms while awaiting stream chunks (`< 20ms` cancellation SLA).

use std::path::Path;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, SyncSender, TrySendError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use voice_contract::{
    CancelToken, ChunkMeta, ModelSource, SynthesisRequest, ThermalLevel, TtsError, VoiceInfo,
    AUDIO_BYTES_PER_SAMPLE, AUDIO_SAMPLE_RATE,
};
use voice_hal::dsp::{f32_to_pcm16_le, SonicStreamScaler};
use voice_hal::{
    pin_current_thread_to_mask, query_thermal_headroom, AdpfHintSession, ClusterRole,
    ClusterThreadPool, DeviceProfile, RepackCache,
};

use crate::code2wav::{Code2WavDecoder, Code2WavDims, Code2WavTapCache};
use crate::qtts_format::QttsContainer;
use crate::qwen3_ar::{
    ArGenerateConfig, BatchStreamEvent, Qwen3ArDims, Qwen3ArEngine, Qwen3ArSharedCache,
    MAX_AR_BATCH_SIZE, NUM_CODEBOOKS,
};
use crate::{PcmStream, VoicePipeline};

/// Canonical `.qtts` container magic header (`QTTS0001`).
pub const QTTS_MAGIC: &[u8; 8] = b"QTTS0001";

/// Streaming chunking constants for zero-underrun stateful causal dual-cluster synthesis.
/// Because `Code2WavStreamState` preserves exact causal conv + sliding-window KV state across
/// chunks with **0% overlap recompute**, chunk size can stay tight for low TTFA while building
/// positive playback cushion even at `1.25×` and `1.50×` speeds.
pub const FIRST_CHUNK_FRAMES: usize = 12;
pub const STREAM_CHUNK_FRAMES: usize = 12;
pub const LEFT_CONTEXT_FRAMES: usize = 0;
/// Natural inter-sentence silence pause inserted between sentences in an audiobook paragraph (~180 ms).
pub const INTER_SENTENCE_PAUSE_MS: usize = 180;
const STREAM_CHANNEL_CAPACITY: usize = 64;

/// Closed-loop buffer-slack controller for unified-pool audiobook synthesis.
///
/// Tracks real-time EMA compute pace (`b1_ms/f`, `b4_lane_ms/f`, `c2w_ms/f`) and total
/// unplayed audio slack `S_total(t)` (counting BOTH client-accepted PCM and Rust unread PCM,
/// so it remains accurate under M9's `PcmBudget = 3s` unread cap!).
///
/// Invariant: NEVER enters `Batch >= 2` unless `S_total(t)` covers the front-lane deficit of
/// the upcoming batch wave plus a 2.5s safety margin — eliminating premature `Batch=4`
/// starvation under daily/screen-off clock caps (e.g., Xiaomi 15 2.65/2.74 GHz).
#[derive(Debug, Clone)]
struct WatermarkController {
    ema_b1_ms_per_frame: f64,
    ema_b4_lane_ms_per_frame: f64,
    ema_c2w_ms_per_frame: f64,
    observed_b1_waves: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WaveDecision {
    batch_size: usize,
    eco_perf_only: bool,
}

impl Default for WatermarkController {
    fn default() -> Self {
        Self {
            // Conservative daily-clock defaults (e.g. SM8750 @ 2.74 GHz) before live EMA updates
            ema_b1_ms_per_frame: 48.0,
            ema_b4_lane_ms_per_frame: 130.0,
            ema_c2w_ms_per_frame: 20.0,
            observed_b1_waves: 0,
        }
    }
}

impl WatermarkController {
    const EMA_ALPHA: f64 = 0.35;

    #[inline]
    fn update_ema(slot: &mut f64, observed_ms_per_frame: f64) {
        if observed_ms_per_frame.is_finite() && observed_ms_per_frame > 0.5 {
            *slot = Self::EMA_ALPHA * observed_ms_per_frame + (1.0 - Self::EMA_ALPHA) * (*slot);
        }
    }

    fn observe_b1(&mut self, frames: usize, ar_ms: f64) {
        if frames >= 4 && ar_ms > 0.0 {
            let obs = ar_ms / frames as f64;
            if self.observed_b1_waves == 0 {
                self.ema_b1_ms_per_frame = obs;
            } else {
                Self::update_ema(&mut self.ema_b1_ms_per_frame, obs);
            }
            self.observed_b1_waves += 1;
        }
    }

    fn observe_b4_lane(&mut self, front_lane_frames: usize, batch_ar_ms: f64) {
        if front_lane_frames >= 4 && batch_ar_ms > 0.0 {
            Self::update_ema(
                &mut self.ema_b4_lane_ms_per_frame,
                batch_ar_ms / front_lane_frames as f64,
            );
        }
    }

    fn observe_c2w(&mut self, frames: usize, c2w_ms: f64) {
        if frames >= 4 && c2w_ms > 0.0 {
            Self::update_ema(&mut self.ema_c2w_ms_per_frame, c2w_ms / frames as f64);
        }
    }

    /// True if observed `B=1` AR + `Code2Wav` pace is faster than real-time playback at `rate`,
    /// meaning staying in `B=1` can actively build unplayed slack `S_total(t)`.
    fn b1_can_build_slack(&self, rate: f32) -> bool {
        let frame_play_ms = 80.0 / (rate as f64).clamp(0.5, 2.5);
        (self.ema_b1_ms_per_frame + self.ema_c2w_ms_per_frame) < frame_play_ms * 0.96
    }

    /// Required total unplayed audio slack (seconds) before starting a `Batch >= 2` wave.
    fn batch_ready_sec(&self, next_sentence_chars: usize, rate: f32) -> f64 {
        let rate_f = (rate as f64).clamp(0.5, 2.5);
        let r_play = 12.5 * rate_f;
        let step_ms = (self.ema_b4_lane_ms_per_frame + self.ema_c2w_ms_per_frame).max(1.0);
        let r_b4_lane = 1000.0 / step_ms;
        let deficit = (1.0 - r_b4_lane / r_play).clamp(0.20, 0.85);
        let est_frames = (next_sentence_chars.clamp(6, 80) * 4 + 12) as f64;
        let next_est_sec = (est_frames / 12.5) / rate_f;
        (next_est_sec * deficit + 2.5).clamp(4.5, 10.0)
    }

    #[allow(clippy::too_many_arguments)]
    fn decide_wave(
        &self,
        total_lead_sec: Option<f64>,
        next_sentence_chars: usize,
        rate: f32,
        max_batch: usize,
        remaining: usize,
        thermal: ThermalLevel,
        thermal_eco: bool,
        headroom_hot: bool,
    ) -> WaveDecision {
        let force_eco = thermal_eco || thermal >= ThermalLevel::Moderate || headroom_hot;
        if remaining < 2 || max_batch <= 1 || thermal >= ThermalLevel::Severe || headroom_hot {
            return WaveDecision {
                batch_size: 1,
                eco_perf_only: force_eco,
            };
        }
        let s_total = total_lead_sec.unwrap_or(0.0);
        let s_ready = self.batch_ready_sec(next_sentence_chars, rate);
        if s_total >= s_ready {
            // CRUISE_BATCH: proven cushion covers Batch front-lane deficit -> Perf-Only Eco Batch!
            WaveDecision {
                batch_size: max_batch.min(remaining),
                eco_perf_only: true,
            }
        } else if self.observed_b1_waves > 0 && !self.b1_can_build_slack(rate) {
            // Throughput rescue for mid-tier SoCs where B=1 itself is slower than real-time:
            // staying in B=1 can never build slack, so engage batched TinyGEMM on Full Big cores!
            WaveDecision {
                batch_size: max_batch.min(remaining),
                eco_perf_only: force_eco,
            }
        } else {
            // STARTUP / BUILD_RUNWAY: B=1 can build slack faster than real-time; stay on Full Big
            // cores (unless thermal pressure requests Eco) so AudioTrack NEVER starves!
            WaveDecision {
                batch_size: 1,
                eco_perf_only: force_eco,
            }
        }
    }
}

#[inline]
fn stream_chunk_threshold(emitted: usize, is_first_sentence: bool, is_batch_lane: bool, rate: f32) -> usize {
    if is_first_sentence && emitted == 0 {
        if rate > 1.35 {
            16 // 1.28s raw -> 853ms @ 1.50x cushion
        } else if rate > 1.05 {
            14 // 1.12s raw -> 896ms @ 1.25x cushion
        } else {
            FIRST_CHUNK_FRAMES // 960ms @ 1.0x
        }
    } else if is_batch_lane && emitted == 0 {
        // Front lane of a Batch=2..4 wave: emit first 6 frames ASAP (~600ms instead of 1.3s)
        // with 0% overlap cost thanks to stateful Code2WavStreamState + pre-transposed taps!
        6
    } else {
        STREAM_CHUNK_FRAMES
    }
}

/// Producer-side estimate only. Model uninterrupted drain from first PCM delivery.
/// Neither a successful callback nor a pull tells us the device playback position.
/// Samples already include Sonic scaling, so do not divide by speech rate again.
fn estimated_lead_sec(samples: u64, first_ms_plus_one: u64, now_ms: u64) -> Option<f64> {
    let first_ms = first_ms_plus_one.checked_sub(1)?;
    let elapsed_ms = now_ms.checked_sub(first_ms)?;
    let produced = samples as f64 / AUDIO_SAMPLE_RATE as f64;
    Some((produced - elapsed_ms as f64 / 1000.0).max(0.0))
}

/// Opt-in S1 second dispatch only. Keep the cold first chunk, then try 8..11
/// frames (10..11 at higher rates) before resuming the usual 12. Never wait
/// for feedback. A missing first delivery, high heat or >1.5x keeps baseline.
fn early_second_chunk(
    pending: usize,
    rate: f32,
    level: ThermalLevel,
    since_dispatch: Duration,
    delivered_samples: u64,
) -> bool {
    let min_frames = if rate > 1.05 { 10 } else { 8 };
    if !(min_frames..STREAM_CHUNK_FRAMES).contains(&pending)
        || !(0.5..=1.5).contains(&rate)
        || level >= ThermalLevel::Moderate
        || since_dispatch.is_zero()
    {
        return false;
    }
    // The first callback has returned and AR has generated pending frames in
    // parallel. Their shared elapsed time bounds both costs. Require 20% slack
    // against the scaled duration of the shorter span at the observed AR pace.
    let first_frames = stream_chunk_threshold(0, true, false, rate);
    let first_sec = delivered_samples as f64 / AUDIO_SAMPLE_RATE as f64;
    since_dispatch.as_secs_f64() <= 0.8 * first_sec * pending as f64 / first_frames as f64
}

/// Target estimated lead before switching from B=1 to batched AR.
/// Retained for legacy compatibility; production scheduling uses `WatermarkController`.
#[allow(dead_code)]
#[inline]
fn target_batch_cushion_sec(rate: f32) -> f64 {
    if rate > 1.35 {
        2.6
    } else if rate > 1.05 {
        2.4
    } else {
        1.4
    }
}

/// Select intra-paragraph batch size for Qwen3-TTS based on discovered hardware and thermal state.
pub fn select_batch_size(profile: &DeviceProfile, thermal: ThermalLevel, sentence_count: usize) -> usize {
    if sentence_count <= 1 {
        return 1;
    }
    profile
        .effective_batch_size(thermal)
        .min(MAX_AR_BATCH_SIZE)
        .min(sentence_count)
}

/// Select thermal-adaptive thread counts `(ar_threads, vocoder_threads)` for the current device.
pub fn select_thermal_threads(profile: &DeviceProfile, thermal: ThermalLevel) -> (usize, usize) {
    let ar_avail = profile.ar_worker_cores().len().max(1);
    let voc_avail = profile.vocoder_worker_cores().len().max(1);
    match thermal {
        ThermalLevel::None | ThermalLevel::Light => (ar_avail.clamp(1, 6), voc_avail.clamp(1, 4)),
        ThermalLevel::Moderate => (ar_avail.clamp(1, 4), voc_avail.clamp(1, 2)),
        ThermalLevel::Severe | ThermalLevel::Critical => (ar_avail.clamp(1, 2), 1),
    }
}

/// Select thermal-adaptive AR thread count for a specific batch size.
///
/// On SM8750 (2×Prime + 6×Perf):
/// - `batch_size == 1`: up to 6 Perf cores (fastest GEMV for S1 low-TTFA streaming).
/// - `batch_size >= 2`: capped at **4 Perf cores** (empirical M2 L2 sweet spot for `i8mm` TinyGEMM).
pub fn select_ar_threads_for_batch(
    profile: &DeviceProfile,
    thermal: ThermalLevel,
    batch_size: usize,
) -> usize {
    let avail = profile.ar_worker_cores_for_batch(batch_size).len().max(1);
    match thermal {
        ThermalLevel::None | ThermalLevel::Light => {
            if batch_size >= 2 {
                avail.clamp(1, 4)
            } else {
                avail.clamp(1, 6)
            }
        }
        ThermalLevel::Moderate => avail.clamp(1, 4),
        ThermalLevel::Severe | ThermalLevel::Critical => avail.clamp(1, 2),
    }
}

/// A cooler pool can replace the frame computation without discarding the current KV cache.
/// The original pool remains idle until the sentence/batch ends or pressure subsides.
pub(crate) fn frame_pool<'p>(
    original: &'p ClusterThreadPool,
    limited: &'p mut Option<ClusterThreadPool>,
    status: Option<&AtomicU8>,
) -> &'p ClusterThreadPool {
    let Some(status) = status else {
        return original;
    };
    let limit = match ThermalLevel::from(status.load(Ordering::Acquire)) {
        ThermalLevel::Moderate => 4,
        ThermalLevel::Severe | ThermalLevel::Critical => 2,
        _ => return original,
    };
    if original.num_threads() <= limit {
        return original;
    }
    if limited.as_ref().is_none_or(|p| p.num_threads() != limit) {
        *limited = Some(ClusterThreadPool::with_cores(
            original.role(),
            original.core_ids()[..limit].to_vec(),
        ));
    }
    limited.as_ref().unwrap()
}

/// Re-evaluate both role and budget for every chunk, including chunks after takeover.
pub(crate) fn refresh_vocoder_pool(
    pool: &mut ClusterThreadPool,
    profile: &DeviceProfile,
    level: ThermalLevel,
    ar_done: bool,
    eco: bool,
    requested: Option<usize>,
) {
    let (_, voc_limit) = select_thermal_threads(profile, level);
    let (role, threads) = if ar_done && requested.is_none() && level < ThermalLevel::Moderate {
        let role = if eco || level >= ThermalLevel::Light {
            ClusterRole::PerfSteady
        } else {
            ClusterRole::AllNonLittle
        };
        let n = if role == ClusterRole::PerfSteady {
            profile.steady_perf_cores().len()
        } else {
            profile.all_non_little_cores().len()
        };
        if n > voc_limit {
            (role, n)
        } else {
            (ClusterRole::VocoderAsync, voc_limit)
        }
    } else {
        (
            ClusterRole::VocoderAsync,
            requested.unwrap_or(voc_limit).clamp(1, voc_limit),
        )
    };
    if pool.role() != role || pool.num_threads() != threads {
        *pool = ClusterThreadPool::for_role(profile, role, Some(threads));
        let _ = pin_current_thread_to_mask(pool.core_ids());
    }
}

#[cfg(test)]
fn make_ar_pool(profile: &DeviceProfile, batch_size: usize, threads: usize) -> ClusterThreadPool {
    let mut cores = profile.ar_worker_cores_for_batch(batch_size);
    cores.truncate(threads.max(1));
    if cores.is_empty() {
        cores.push(0);
    }
    ClusterThreadPool::with_cores(ClusterRole::PerfSteady, cores)
}

/// Map a curated audiobook voice ID or official speaker name to `(canonical_speaker, default_lang)`.
pub fn resolve_voice_and_language(voice_id: &str, text: &str) -> (&'static str, &'static str) {
    let low = voice_id.trim().to_ascii_lowercase();
    let has_cjk = text.chars().any(|c| {
        ('\u{4E00}'..='\u{9FFF}').contains(&c)
            || ('\u{3400}'..='\u{4DBF}').contains(&c)
            || ('\u{3000}'..='\u{303F}').contains(&c)
    });
    let has_kana = text
        .chars()
        .any(|c| ('\u{3040}'..='\u{30FF}').contains(&c));
    let has_hangul = text
        .chars()
        .any(|c| ('\u{AC00}'..='\u{D7AF}').contains(&c));

    let auto_lang = if has_hangul {
        "korean"
    } else if has_kana {
        "japanese"
    } else if has_cjk {
        "chinese"
    } else {
        "english"
    };

    match low.as_str() {
        "zh_narrator_calm" | "uncle_fu" => ("uncle_fu", if has_cjk { "chinese" } else { auto_lang }),
        "zh_story_warm" | "serena" => ("serena", if has_cjk { "chinese" } else { auto_lang }),
        "zh_youth_clear" | "vivian" => ("vivian", if has_cjk { "chinese" } else { auto_lang }),
        "en_narrator_studio" | "ryan" => ("ryan", if !has_cjk { "english" } else { auto_lang }),
        "aiden" => ("aiden", if !has_cjk { "english" } else { auto_lang }),
        "ono_anna" => ("ono_anna", if has_kana { "japanese" } else { auto_lang }),
        "sohee" => ("sohee", if has_hangul { "korean" } else { auto_lang }),
        "eric" => ("eric", "chinese"),
        "dylan" => ("dylan", "chinese"),
        _ => ("", auto_lang),
    }
}

/// Curated audiobook voices presented via `list_voices()` (Single Source of Truth).
pub fn curated_voices() -> Vec<VoiceInfo> {
    vec![
        VoiceInfo {
            voice_id: "zh_narrator_calm".into(),
            display_name: "沉稳男旁白（悬疑 / 历史）".into(),
            language_tag: "zh-CN".into(),
            preview_text: "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。".into(),
        },
        VoiceInfo {
            voice_id: "zh_story_warm".into(),
            display_name: "温润女播音（文学 / 都市）".into(),
            language_tag: "zh-CN".into(),
            preview_text: "那年秋天的风总是来得很轻，像一封迟迟没有寄出的旧信。".into(),
        },
        VoiceInfo {
            voice_id: "zh_youth_clear".into(),
            display_name: "清朗青年音（玄幻 / 轻小说）".into(),
            language_tag: "zh-CN".into(),
            preview_text: "少年抬起头望向云海深处，剑鸣声在山谷间久久回荡。".into(),
        },
        VoiceInfo {
            voice_id: "en_narrator_studio".into(),
            display_name: "Studio English Narrator".into(),
            language_tag: "en-US".into(),
            preview_text: "Across the quiet harbor, the first morning light touched the sails.".into(),
        },
    ]
}

#[derive(Debug, Clone)]
pub struct Qwen3TtsConfig {
    pub talker_layers: usize,
    pub talker_hidden: usize,
    pub talker_intermediate: usize,
    pub cp_layers: usize,
    pub cp_hidden: usize,
    pub cp_steps_per_frame: usize,
    pub num_codebooks: usize,
}

impl Qwen3TtsConfig {
    pub const fn preset_1_7b_12hz() -> Self {
        Self {
            talker_layers: 28,
            talker_hidden: 2048,
            talker_intermediate: 6144,
            cp_layers: 5,
            cp_hidden: 1024,
            cp_steps_per_frame: 15,
            num_codebooks: 16,
        }
    }

    pub const fn preset_0_6b_12hz() -> Self {
        Self {
            talker_layers: 28,
            talker_hidden: 1024,
            talker_intermediate: 3072,
            cp_layers: 5,
            cp_hidden: 1024,
            cp_steps_per_frame: 15,
            num_codebooks: 16,
        }
    }
}

/// Load-time profiling telemetry captured when initializing `Qwen3TtsPipeline`.
#[derive(Debug, Clone)]
pub struct Qwen3LoadStats {
    pub open_ms: f64,
    pub repack_ms: f64,
    pub repack_cache_hit: bool,
    pub ar_dims: Qwen3ArDims,
    pub code2wav_dims: Code2WavDims,
}

// Bind once against stable owners. No stream or decoder history lives in the cell.
struct QwenWeights<'a> {
    ar: Qwen3ArEngine<'a>,
    decoder: Code2WavDecoder<'a>,
}

self_cell::self_cell! {
    struct PreparedQwen {
        owner: (Arc<QttsContainer>, Arc<RepackCache>, Arc<Code2WavTapCache>),
        #[covariant]
        dependent: QwenWeights,
    }
}

/// Production `Qwen3-TTS-12Hz` end-to-end synthesis pipeline backed by zero-copy `.qtts` + `.repack`.
pub struct Qwen3TtsPipeline {
    prepared: Arc<std::sync::Mutex<PreparedQwen>>,
    thermal_status: Option<Arc<AtomicU8>>,
    container: Arc<QttsContainer>,
    repack: Arc<RepackCache>,
    c2w_taps: Arc<Code2WavTapCache>,
    shared_ar: Arc<Qwen3ArSharedCache>,
    profile: DeviceProfile,
    voices: Vec<VoiceInfo>,
    pub load_stats: Qwen3LoadStats,
}

impl Qwen3TtsPipeline {
    /// Subscribe service streams to thermal changes. Standalone callers retain their snapshot.
    pub fn with_thermal_status(mut self, status: Arc<AtomicU8>) -> Self {
        self.thermal_status = Some(status);
        self
    }

    /// Open `.qtts` container, build/open ISA `.repack` cache, and validate AR + Code2Wav weights.
    pub fn load(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        let t_open = Instant::now();
        let container = Arc::new(QttsContainer::open(source)?);
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        Self::from_container_with_open_ms(container, open_ms, cache_dir, profile)
    }

    /// Initialize `Qwen3TtsPipeline` from an already-opened `QttsContainer` (used by dynamic arch dispatch).
    pub fn from_container(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::from_container_with_open_ms(container, 0.0, cache_dir, profile)
    }

    fn from_container_with_open_ms(
        container: Arc<QttsContainer>,
        open_ms: f64,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        let t_repack = Instant::now();
        let repack = Arc::new(container.open_or_build_repack_cache(cache_dir, profile.isa_tier)?);
        let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;
        let repack_cache_hit = repack.was_cache_hit();

        // Eagerly validate both engines and retain parsed 45K BPE tokenizer + Prefix KV cache
        // + pre-transposed FP16 Code2Wav tap mmap cache across all future `synthesize_stream` calls!
        let c2w_taps = Arc::new(Code2WavTapCache::open_or_build(&container, cache_dir)?);
        let shared_ar = Arc::new(Qwen3ArSharedCache::from_qtts(&container)?);
        let prepared = PreparedQwen::try_new(
            (container.clone(), repack.clone(), c2w_taps.clone()),
            |(model, cache, taps)| -> Result<_, TtsError> {
                Ok(QwenWeights {
                    ar: Qwen3ArEngine::load_with_shared(model, cache, profile.isa_tier, &shared_ar)?,
                    decoder: Code2WavDecoder::load_with_tap_cache(model, Some(taps))?,
                })
            },
        )?;
        let weights = prepared.borrow_dependent();
        let load_stats = Qwen3LoadStats {
            open_ms,
            repack_ms,
            repack_cache_hit,
            ar_dims: weights.ar.dims.clone(),
            code2wav_dims: weights.decoder.dims.clone(),
        };

        let voices = curated_voices();

        Ok(Self {
            prepared: Arc::new(std::sync::Mutex::new(prepared)),
            thermal_status: None,
            container,
            repack,
            c2w_taps,
            shared_ar,
            profile,
            voices,
            load_stats,
        })
    }

    pub fn container(&self) -> &QttsContainer {
        &self.container
    }

    pub fn repack_cache(&self) -> &RepackCache {
        &self.repack
    }

    pub fn profile(&self) -> &DeviceProfile {
        &self.profile
    }

    /// Resolve a requested `voice_id` (curated alias or official speaker name) and validate it.
    fn resolve_validated_voice(&self, voice_id: &str, text: &str) -> Result<(String, String), TtsError> {
        let (canonical, lang) = resolve_voice_and_language(voice_id, text);
        if !canonical.is_empty() {
            return Ok((canonical.to_string(), lang.to_string()));
        }
        // Check if container metadata declares additional custom speaker IDs
        let low = voice_id.trim().to_ascii_lowercase();
        if self.container.metadata.speaker_ids.contains_key(&low) {
            return Ok((low, lang.to_string()));
        }
        Err(TtsError::UnknownVoice(voice_id.to_string()))
    }
}

/// Bound real inference workers across both pipelines before allocating their queues and pools.
/// Allow simultaneous system TTS and preview while cool. Existing streams survive a level change.
pub(crate) struct WorkerPermit(&'static AtomicUsize);

impl WorkerPermit {
    pub(crate) fn acquire(status: &AtomicU8) -> Result<Self, TtsError> {
        static ACTIVE: AtomicUsize = AtomicUsize::new(0);
        Self::reserve(&ACTIVE, ThermalLevel::from(status.load(Ordering::Acquire)))
    }

    fn reserve(active: &'static AtomicUsize, level: ThermalLevel) -> Result<Self, TtsError> {
        let limit = if level >= ThermalLevel::Moderate {
            1
        } else {
            2
        };
        let mut n = active.load(Ordering::Acquire);
        while n < limit {
            match active.compare_exchange_weak(n, n + 1, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return Ok(Self(active)),
                Err(actual) => n = actual,
            }
        }
        Err(TtsError::Internal("synthesis workers busy".into()))
    }
}

impl Drop for WorkerPermit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Release);
    }
}

pub(crate) enum StreamItem {
    PcmBytes(Vec<u8>),
    Error(TtsError),
    Done,
}

/// Bytes ready inside Rust, including the partially consumed block. Android's
/// playback position is unknown. Permit one oversized block on an empty queue.
pub(crate) struct PcmBudget {
    bytes: std::sync::Mutex<usize>,
    changed: std::sync::Condvar,
    limit: usize,
}

impl Default for PcmBudget {
    fn default() -> Self {
        Self::with_limit(Self::MAX)
    }
}

impl PcmBudget {
    const MAX: usize = 3 * AUDIO_SAMPLE_RATE as usize * AUDIO_BYTES_PER_SAMPLE;

    fn with_limit(limit: usize) -> Self {
        Self {
            bytes: std::sync::Mutex::new(0),
            changed: std::sync::Condvar::new(),
            limit: limit.max(AUDIO_SAMPLE_RATE as usize * AUDIO_BYTES_PER_SAMPLE),
        }
    }

    /// Reads optional `VOICE_PCM_BUDGET_SECS` (3..=60s, default 3s) so deep lookahead
    /// Burst-and-Sleep experiments can widen the Rust ring buffer without changing C-ABI.
    fn from_env() -> Self {
        let secs = std::env::var("VOICE_PCM_BUDGET_SECS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .map(|s| s.clamp(3, 60))
            .unwrap_or(3);
        Self::with_limit(secs * AUDIO_SAMPLE_RATE as usize * AUDIO_BYTES_PER_SAMPLE)
    }

    fn reserve(&self, n: usize, cancel: &CancelToken) -> Result<(), TtsError> {
        let mut queued = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        while *queued > 0 && queued.saturating_add(n) > self.limit {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            // External C cancellation is atomic and does not take this mutex.
            queued = self
                .changed
                .wait_timeout(queued, Duration::from_millis(10))
                .unwrap_or_else(|e| e.into_inner())
                .0;
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        *queued += n;
        Ok(())
    }

    fn release(&self, n: usize) {
        let mut queued = self.bytes.lock().unwrap_or_else(|e| e.into_inner());
        *queued = queued.saturating_sub(n);
        self.changed.notify_one();
    }
}

#[derive(Clone)]
pub(crate) struct StreamSender {
    tx: SyncSender<StreamItem>,
    budget: Arc<PcmBudget>,
}

impl StreamSender {
    pub(crate) fn new(tx: SyncSender<StreamItem>) -> Self {
        Self {
            tx,
            budget: Arc::new(PcmBudget::from_env()),
        }
    }

    pub(crate) fn budget(&self) -> Arc<PcmBudget> {
        self.budget.clone()
    }

    pub(crate) fn send(&self, item: StreamItem, cancel: &CancelToken) -> Result<(), TtsError> {
        let n = match &item {
            StreamItem::PcmBytes(bytes) => bytes.len(),
            _ => return send_stream_item_cancellable(&self.tx, item, cancel),
        };
        self.budget.reserve(n, cancel)?;
        let result = send_stream_item_cancellable(&self.tx, item, cancel);
        if result.is_err() {
            self.budget.release(n);
        }
        result
    }
}

enum ReadState {
    Data,
    PendingError(TtsError),
    Done,
    Cancelled,
}

/// Shared pull protocol for both model workers. Only Done is a successful EOF.
pub(crate) struct WorkerPcmStream {
    budget: Arc<PcmBudget>,
    rx: Option<Receiver<StreamItem>>,
    cancel: CancelToken,
    pending: Vec<u8>,
    pending_pos: usize,
    state: ReadState,
    worker: Option<JoinHandle<()>>,
}

impl Drop for WorkerPcmStream {
    fn drop(&mut self) {
        // Cancel AND disconnect the receiver BEFORE joining the worker thread so a full
        // bounded sync_channel can NEVER deadlock `voice_stream_free`.
        self.cancel.cancel();
        self.budget.changed.notify_all();
        drop(self.rx.take());
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

impl WorkerPcmStream {
    pub(crate) fn new(
        rx: Receiver<StreamItem>,
        cancel: CancelToken,
        worker: JoinHandle<()>,
    ) -> Self {
        Self {
            budget: Arc::default(),
            rx: Some(rx),
            cancel,
            pending: Vec::new(),
            pending_pos: 0,
            state: ReadState::Data,
            worker: Some(worker),
        }
    }

    pub(crate) fn with_budget(mut self, budget: Arc<PcmBudget>) -> Self {
        self.budget = budget;
        self
    }

    fn receive(&mut self, timeout: Duration) {
        let rx = self.rx.as_ref().expect("receiver present until drop");
        match rx.recv_timeout(timeout) {
            Ok(StreamItem::PcmBytes(bytes)) => {
                self.pending = bytes;
                self.pending_pos = 0;
            }
            Ok(StreamItem::Done) => self.state = ReadState::Done,
            Ok(StreamItem::Error(TtsError::Cancelled)) => self.state = ReadState::Cancelled,
            Ok(StreamItem::Error(err)) => self.state = ReadState::PendingError(err),
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) => {
                self.state = if self.cancel.is_cancelled() {
                    ReadState::Cancelled
                } else {
                    ReadState::PendingError(TtsError::Internal(
                        "PCM worker disconnected before Done".into(),
                    ))
                };
            }
        }
    }
}

impl PcmStream for WorkerPcmStream {
    fn read_pcm_into(&mut self, out_buf: &mut [u8]) -> Result<Option<ChunkMeta>, TtsError> {
        let max_bytes =
            out_buf.len().min(u32::MAX as usize) / AUDIO_BYTES_PER_SAMPLE * AUDIO_BYTES_PER_SAMPLE;
        loop {
            match &self.state {
                ReadState::PendingError(err) => return Err(err.clone()),
                ReadState::Done => return Ok(None),
                ReadState::Cancelled => return Err(TtsError::Cancelled),
                ReadState::Data => {}
            }
            if self.cancel.is_cancelled() {
                self.state = ReadState::Cancelled;
                return Err(TtsError::Cancelled);
            }
            if max_bytes == 0 {
                return Err(TtsError::InvalidArgument(
                    "buffer must fit one PCM16 sample".into(),
                ));
            }
            if self.pending_pos < self.pending.len() {
                break;
            }
            self.receive(Duration::from_millis(5));
        }

        let n = max_bytes.min(self.pending.len() - self.pending_pos);
        out_buf[..n].copy_from_slice(&self.pending[self.pending_pos..self.pending_pos + n]);
        self.pending_pos += n;
        self.budget.release(n);
        if self.pending_pos == self.pending.len() {
            // Preserve a peeked error across the successful delivery of these bytes.
            self.receive(Duration::ZERO);
        }
        Ok(Some(ChunkMeta {
            bytes_written: n as u32,
            is_final: matches!(self.state, ReadState::Done),
        }))
    }
}

impl VoicePipeline for Qwen3TtsPipeline {
    fn pipeline_name(&self) -> &'static str {
        "qwen3-tts-12hz-kleidiai-v1"
    }

    fn list_voices(&self) -> Vec<VoiceInfo> {
        self.voices.clone()
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if req.text.trim().is_empty() {
            return Err(TtsError::InvalidArgument("synthesis text is empty".into()));
        }
        let (speaker, language) = self.resolve_validated_voice(&req.voice_id, &req.text)?;
        let rate = req.clamped_rate();

        let prepared = self.prepared.clone();
        let container = Arc::clone(&self.container);
        let repack = Arc::clone(&self.repack);
        let c2w_taps = Arc::clone(&self.c2w_taps);
        let shared_ar = Arc::clone(&self.shared_ar);
        let profile = self.profile.clone();
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));
        let permit = WorkerPermit::acquire(&status)?;
        let (tx, rx) = mpsc::sync_channel::<StreamItem>(STREAM_CHANNEL_CAPACITY);
        let tx = StreamSender::new(tx);
        let budget = tx.budget();
        let worker_cancel = cancel.clone();
        let text = req.text;

        let worker = std::thread::Builder::new()
            .name("qwen3-tts-stream".into())
            .spawn(move || {
                let _permit = permit;
                let binding = Instant::now();
                let run = |ar: &mut Qwen3ArEngine<'_>, decoder: &Code2WavDecoder<'_>, reused: bool| {
                    let bind_us = binding.elapsed().as_micros();
                    crate::diagnostics::log(|| format!("stage=qwen_bind reused={reused} bind_us={bind_us}"));
                    ar.thermal_status = Some(status.clone());
                    let result = synthesize_streaming_inner(
                        ar, decoder, &profile, status.clone(), &text, &speaker, &language,
                        rate, &worker_cancel, &tx,
                    );
                    ar.thermal_status = None;
                    result
                };
                let result = if worker_cancel.is_cancelled() {
                    Err(TtsError::Cancelled)
                } else if let Ok(mut cached) = prepared.try_lock() {
                    cached.with_dependent_mut(|_, weights| run(&mut weights.ar, &weights.decoder, true))
                } else {
                    // Do not block another admitted stream behind a stalled PCM consumer.
                    (|| {
                        let mut ar = Qwen3ArEngine::load_with_shared(
                            &container, &repack, profile.isa_tier, &shared_ar,
                        )?;
                        let decoder = Code2WavDecoder::load_with_tap_cache(&container, Some(&c2w_taps))?;
                        run(&mut ar, &decoder, false)
                    })()
                };
                let terminal = match result {
                    Ok(()) => StreamItem::Done,
                    Err(err) => StreamItem::Error(err),
                };
                let _ = tx.send(terminal, &worker_cancel);
            })
            .map_err(|e| TtsError::Internal(format!("failed to spawn synthesis worker: {e}")))?;

        Ok(Box::new(WorkerPcmStream::new(rx, cancel, worker).with_budget(budget)))
    }
}

pub(crate) fn send_stream_item_cancellable(
    tx: &SyncSender<StreamItem>,
    mut item: StreamItem,
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    loop {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        match tx.try_send(item) {
            Ok(()) => return Ok(()),
            Err(TrySendError::Full(returned)) => {
                item = returned;
                std::thread::sleep(Duration::from_millis(2));
            }
            Err(TrySendError::Disconnected(_)) => {
                return Err(TtsError::Cancelled);
            }
        }
    }
}

/// Configuration options for dual-cluster audiobook paragraph synthesis.
#[derive(Debug, Clone)]
pub struct ParagraphSynthOptions {
    pub text: String,
    pub speaker: String,
    pub language: String,
    pub speech_rate: f32,
    pub thermal: ThermalLevel,
    /// Optional explicit per-sentence frame cap (`None` = heuristic `(chars * 6 + 48).clamp(32, 320)`).
    pub max_frames_per_sentence: Option<usize>,
    /// Optional explicit batch size override for `S2..Sn` (`None` = hardware & thermal auto).
    pub batch_size_override: Option<usize>,
    /// Optional override for `B=1` AR Perf thread count.
    pub ar_b1_threads_override: Option<usize>,
    /// Optional override for `B>=2` AR Perf thread count (defaults to 4 on SM8750).
    pub ar_batch_threads_override: Option<usize>,
    /// Optional override for Prime-core Code2Wav Vocoder thread count.
    pub vocoder_threads_override: Option<usize>,
    /// Low-power / cool-thermal audiobook mode (default: `true` for multi-sentence paragraphs):
    /// after AR frees the Perf cluster, tail `Code2Wav` takes over **Perf cores only** (6×Perf
    /// on SM8750, keeping the power-hungry 4.32 GHz Prime cluster asleep to avoid thermal cliffs
    /// and cut Joules/minute by ~40% during multi-hour listening).
    pub eco_cool_mode: bool,
    /// When `true`, skips `split_balanced_sentences` and synthesizes the full text as one `B=1` stream.
    pub force_single_sentence: bool,
    pub do_sample: bool,
    pub subtalker_do_sample: bool,
    pub temperature: f32,
    pub subtalker_temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub subtalker_top_k: usize,
    pub subtalker_top_p: f32,
    pub seed: u64,
    /// Natural silence pause inserted before each sentence after `S1` (default `180 ms`).
    pub inter_sentence_pause_ms: usize,
}

impl Default for ParagraphSynthOptions {
    fn default() -> Self {
        Self {
            text: String::new(),
            speaker: "uncle_fu".to_string(),
            language: "chinese".to_string(),
            speech_rate: 1.0,
            thermal: ThermalLevel::None,
            max_frames_per_sentence: None,
            batch_size_override: None,
            ar_b1_threads_override: None,
            ar_batch_threads_override: None,
            vocoder_threads_override: None,
            eco_cool_mode: true,
            force_single_sentence: false,
            do_sample: true,
            subtalker_do_sample: true,
            // Audiobook-calibrated sampling: preserves warm natural intonation while
            // locking acoustic timbre (`cb1..cb15`) rock-solid across sentences.
            temperature: 0.60,
            subtalker_temperature: 0.40,
            top_k: 24,
            top_p: 0.82,
            subtalker_top_k: 16,
            subtalker_top_p: 0.80,
            seed: 42,
            inter_sentence_pause_ms: INTER_SENTENCE_PAUSE_MS,
        }
    }
}

/// Detailed end-to-end telemetry from dual-cluster audiobook paragraph synthesis.
#[derive(Debug, Clone, Default)]
pub struct ParagraphSynthStats {
    pub sentences: usize,
    pub sentence_texts: Vec<String>,
    /// Effective batch size used for `S2..Sn` (`1` if single sentence or sequential fallback).
    pub batch_size: usize,
    pub ar_b1_threads: usize,
    pub ar_batch_threads: usize,
    pub vocoder_threads: usize,
    pub s1_frames: usize,
    pub batch_frames: usize,
    pub total_frames: usize,
    pub per_sentence_frames: Vec<usize>,
    pub per_sentence_eos: Vec<bool>,
    pub ttfa_ms: f64,
    pub s1_ms: f64,
    pub batch_ar_ms: f64,
    pub code2wav_ms: f64,
    pub wall_ms: f64,
    pub audio_sec: f64,
    pub rtf: f64,
}

/// Execute the full dual-cluster audiobook paragraph pipeline (`S1 @ B=1` low-TTFA streaming on Perf
/// + `S2..Sn @ Batch=2..4` on 4 Perf cores + sentence-level zero-seam NEON `Code2Wav` on 2 Prime cores)
/// and return the stitched 24 kHz `f32` waveform alongside complete timing telemetry.
pub fn synthesize_paragraph_f32(
    ar: &Qwen3ArEngine<'_>,
    c2w: &Code2WavDecoder<'_>,
    profile: &DeviceProfile,
    opts: &ParagraphSynthOptions,
    cancel: &CancelToken,
) -> Result<(Vec<f32>, ParagraphSynthStats), TtsError> {
    let mut pcm_out: Vec<f32> = Vec::new();
    let stats = execute_dual_cluster_audiobook(ar, c2w, profile, opts, cancel, |chunk| {
        pcm_out.extend_from_slice(chunk);
        Ok(())
    })?;
    Ok((pcm_out, stats))
}

#[allow(clippy::too_many_arguments)]
fn synthesize_streaming_inner(
    ar: &Qwen3ArEngine<'_>,
    c2w: &Code2WavDecoder<'_>,
    profile: &DeviceProfile,
    status: Arc<AtomicU8>,
    text: &str,
    speaker: &str,
    language: &str,
    rate: f32,
    cancel: &CancelToken,
    tx: &StreamSender,
) -> Result<(), TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }

    let opts = ParagraphSynthOptions {
        text: text.to_string(),
        speaker: speaker.to_string(),
        language: language.to_string(),
        speech_rate: rate,
        thermal: ThermalLevel::from(status.load(Ordering::Acquire)),
        ..Default::default()
    };

    let stats = execute_dual_cluster_audiobook(ar, c2w, profile, &opts, cancel, |pcm_chunk| {
        if pcm_chunk.is_empty() {
            return Ok(());
        }
        let mut pcm_bytes = vec![0u8; pcm_chunk.len() * AUDIO_BYTES_PER_SAMPLE];
        let nbytes = f32_to_pcm16_le(pcm_chunk, &mut pcm_bytes);
        pcm_bytes.truncate(nbytes);
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        tx.send(StreamItem::PcmBytes(pcm_bytes), cancel)
    })?;
    crate::diagnostics::log(|| format!(
        "stage=qwen sentences={} vocoder_ms={:.2} wall_ms={:.2} first_pcm_ms={:.2}",
        stats.sentences, stats.code2wav_ms, stats.wall_ms, stats.ttfa_ms
    ));
    Ok(())
}

/// Unified big-core audiobook scheduler backing `Qwen3TtsPipeline::synthesize_stream`
/// and `voice-cli synth` / `voice-cli bench-paragraph`.
///
/// Architecture (M10):
/// - **Single Unified Cooperative Pool** (`ClusterThreadPool::with_cluster_mask`): eliminates static
///   dual-pool core partitioning (`6+2`/`4+4`/`3+1`). All non-LITTLE cores are shared via priority
///   time-slicing (`Code2Wav` gets all usable cores via RAII `scoped_worker_cap`, while `Batch=4`
///   AR caps itself to 4 cores for the L2 sweet spot).
/// - **Closed-Loop `WatermarkController`**: tracks total unplayed audio slack `S_total(t)`
///   (counting BOTH client-accepted PCM and Rust unread PCM) + live EMA frame rates, never
///   entering `Batch=4` prematurely when cushion cannot cover the front-lane deficit.
/// - **Cooperative OS / ADPF + Zero-Spin Backpressure**: registers active worker TIDs with Android
///   `APerformanceHintManager` during bursts, polls `AThermal_getThermalHeadroom`, and parks all
///   workers at 0% CPU whenever M9 `PcmBudget` applies backpressure (Burst-and-Sleep).
fn execute_dual_cluster_audiobook<E>(
    ar: &Qwen3ArEngine<'_>,
    c2w: &Code2WavDecoder<'_>,
    profile: &DeviceProfile,
    opts: &ParagraphSynthOptions,
    cancel: &CancelToken,
    on_pcm_chunk: E,
) -> Result<ParagraphSynthStats, TtsError>
where
    E: FnMut(&[f32]) -> Result<(), TtsError> + Send,
{
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }

    let sentences = if opts.force_single_sentence {
        let trimmed = opts.text.trim();
        if trimmed.is_empty() {
            Vec::new()
        } else {
            vec![trimmed.to_string()]
        }
    } else {
        split_balanced_sentences(&opts.text)
    };
    if sentences.is_empty() {
        return Ok(ParagraphSynthStats::default());
    }

    let live_level = || {
        ar.thermal_status.as_ref().map_or(opts.thermal, |status| {
            ThermalLevel::from(status.load(Ordering::Acquire))
        })
    };
    let remaining_init = sentences.len().saturating_sub(1);
    let batch_limit = |level, count| {
        let auto = select_batch_size(profile, level, count);
        let cap = if level >= ThermalLevel::Moderate {
            auto
        } else {
            count.clamp(1, MAX_AR_BATCH_SIZE)
        };
        opts.batch_size_override.unwrap_or(auto).clamp(1, cap)
    };
    let batch_size = batch_limit(live_level(), remaining_init);

    // Cooperative 2-guardrail masks intersected with live OS `Cpus_allowed`:
    // 1. `full_mask`: all non-LITTLE big cores (for ultra-low TTFA & Code2Wav burst)
    // 2. `eco_mask`: high-efficiency Perf cluster (for cool Cruise Batch / thermal headroom)
    let full_mask = profile.cooperative_mask(false);
    let eco_mask = profile.cooperative_mask(true);
    let initial_level = live_level();
    let thermal_max_threads = |level: ThermalLevel, hot: bool| -> usize {
        if hot || level >= ThermalLevel::Severe {
            2
        } else if level == ThermalLevel::Moderate {
            4
        } else {
            8
        }
    };
    let physical_big_cap = profile.all_non_little_cores().len().clamp(1, 8);
    let max_pool_threads = opts
        .vocoder_threads_override
        .or(opts.ar_b1_threads_override)
        .unwrap_or(physical_big_cap)
        .clamp(1, physical_big_cap);
    let pool_threads = max_pool_threads.min(thermal_max_threads(initial_level, false));

    let ar_b1_default = if physical_big_cap <= 4 {
        physical_big_cap
    } else {
        select_ar_threads_for_batch(profile, initial_level, 1)
    };
    let ar_b1_threads = opts
        .ar_b1_threads_override
        .unwrap_or(usize::MAX)
        .clamp(1, ar_b1_default.min(pool_threads));
    let ar_batch_threads = opts.ar_batch_threads_override.unwrap_or(usize::MAX).clamp(
        1,
        select_ar_threads_for_batch(profile, initial_level, batch_size.max(2)).min(pool_threads),
    );
    let voc_threads = opts
        .vocoder_threads_override
        .unwrap_or(pool_threads)
        .clamp(1, pool_threads);

    // Cold start S1 always runs on Full Big cores (for minimum TTFA & rapid runway building),
    // entering Eco Perf-Only only when the device is already warm or once Cruise Batch slack is built.
    let start_eco = initial_level >= ThermalLevel::Moderate
        || query_thermal_headroom(10).is_some_and(|h| h.should_prefer_eco());
    let init_mask = if start_eco { &eco_mask } else { &full_mask };
    if let Some(&slot0) = init_mask.first() {
        if !pin_current_thread_to_mask(&[slot0]) {
            let _ = pin_current_thread_to_mask(init_mask);
        }
    }
    let unified_pool = ClusterThreadPool::with_cluster_mask(
        ClusterRole::AllNonLittle,
        pool_threads,
        init_mask.clone(),
        12_000,
    );

    // Register active worker TIDs with Android ADPF (graceful no-op on host / API < 33).
    // Automatically closed when dropped at the end of synthesis or cancellation.
    let adpf_session = AdpfHintSession::try_new(
        &unified_pool.worker_tids_with_caller(),
        Duration::from_millis(120),
    );

    let rate = opts.speech_rate.clamp(0.5, 2.5);
    let apply_sonic = (rate - 1.0).abs() >= 1e-3;
    let pause_samples = (AUDIO_SAMPLE_RATE as usize * opts.inter_sentence_pause_ms) / 1000;
    let silence_buf = if pause_samples > 0 {
        vec![0.0f32; pause_samples]
    } else {
        Vec::new()
    };

    let make_ar_cfg = |s_idx: usize, sentence: &str| -> ArGenerateConfig {
        let char_count = sentence.chars().count().max(1);
        let max_frames = opts
            .max_frames_per_sentence
            .unwrap_or_else(|| (char_count * 6 + 48).clamp(32, 320));
        ArGenerateConfig {
            text: sentence.to_string(),
            speaker: opts.speaker.clone(),
            language: opts.language.clone(),
            max_frames,
            do_sample: opts.do_sample,
            subtalker_do_sample: opts.subtalker_do_sample,
            temperature: opts.temperature,
            top_k: opts.top_k,
            top_p: opts.top_p,
            subtalker_temperature: opts.subtalker_temperature,
            subtalker_top_k: opts.subtalker_top_k,
            subtalker_top_p: opts.subtalker_top_p,
            seed: opts.seed.wrapping_add(s_idx as u64),
            ..Default::default()
        }
    };

    struct EmitCtx<'a, E> {
        c2w: &'a Code2WavDecoder<'a>,
        pool: &'a ClusterThreadPool,
        adpf: &'a Option<AdpfHintSession>,
        cancel: &'a CancelToken,
        eco_mask_len: usize,
        voc_threads: usize,
        rate: f32,
        apply_sonic: bool,
        silence_buf: &'a [f32],
        t_wall: Instant,
        stream_scaler: SonicStreamScaler,
        c2w_state: crate::code2wav::Code2WavStreamState,
        controller: WatermarkController,
        code2wav_ms: f64,
        ttfa_ms: Option<f64>,
        first_pcm_ms_plus_one: u64,
        total_samples: u64,
        on_pcm_chunk: E,
    }

    impl<E: FnMut(&[f32]) -> Result<(), TtsError>> EmitCtx<'_, E> {
        fn decode_and_emit(
            &mut self,
            frames: &[[u16; NUM_CODEBOOKS]],
            emitted: &mut usize,
            prepend_silence: usize,
            eco_mode: bool,
            level: ThermalLevel,
        ) -> Result<(), TtsError> {
            let total = frames.len();
            if total <= *emitted {
                return Ok(());
            }
            const MAX_STATEFUL_DISPATCH: usize = 24;
            let mut first_sub = true;
            while *emitted < total {
                if self.cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                let start = *emitted;
                let end = (start + MAX_STATEFUL_DISPATCH).min(total);
                let chunk_frames = &frames[start..end];
                if start == 0 {
                    self.c2w_state.reset();
                }

                let headroom = query_thermal_headroom(10);
                let hot = headroom.is_some_and(|h| h.is_hot());
                let max_t = if hot || level >= ThermalLevel::Severe {
                    2
                } else if level == ThermalLevel::Moderate {
                    4
                } else {
                    8
                };
                let c2w_cap = if eco_mode {
                    self.eco_mask_len.clamp(1, self.voc_threads).min(max_t)
                } else {
                    self.voc_threads.min(max_t)
                };

                let t_c2w = Instant::now();
                let raw_pcm = {
                    let _c2w_guard = self.pool.scoped_worker_cap(c2w_cap);
                    self.c2w.decode_step_cancellable(
                        &mut self.c2w_state,
                        self.pool,
                        chunk_frames,
                        Some(self.cancel),
                    )?
                };
                let elapsed_c2w = t_c2w.elapsed();
                let elapsed_c2w_ms = elapsed_c2w.as_secs_f64() * 1000.0;
                self.code2wav_ms += elapsed_c2w_ms;
                self.controller.observe_c2w(chunk_frames.len(), elapsed_c2w_ms);
                if let Some(ref hint) = self.adpf {
                    hint.report_actual(elapsed_c2w);
                }

                if self.cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }

                // Enter 0-spin sleep mode during `on_pcm_chunk` so if M9 `PcmBudget` blocks on
                // backpressure, all pool workers park immediately at 0% CPU (Burst-and-Sleep)!
                self.pool.set_spin_iters(0);
                let emit_res: Result<(), TtsError> = (|| {
                    let prep = if first_sub { prepend_silence } else { 0 };
                    if prep > 0 {
                        if self.apply_sonic {
                            let tail = self.stream_scaler.flush(self.rate);
                            if !tail.is_empty() {
                                (self.on_pcm_chunk)(&tail)?;
                                self.total_samples += tail.len() as u64;
                            }
                        }
                        let s_len = prep.min(self.silence_buf.len());
                        if s_len > 0 {
                            (self.on_pcm_chunk)(&self.silence_buf[..s_len])?;
                            self.total_samples += s_len as u64;
                        }
                    }

                    let scaled_owned;
                    let final_pcm: &[f32] = if self.apply_sonic {
                        scaled_owned = self.stream_scaler.push(&raw_pcm, self.rate);
                        &scaled_owned
                    } else {
                        &raw_pcm
                    };

                    if !final_pcm.is_empty() {
                        (self.on_pcm_chunk)(final_pcm)?;
                        self.total_samples += final_pcm.len() as u64;
                        if self.ttfa_ms.is_none() {
                            let ms = self.t_wall.elapsed().as_secs_f64() * 1000.0;
                            self.ttfa_ms = Some(ms);
                            self.first_pcm_ms_plus_one = (ms as u64) + 1;
                        }
                    }
                    Ok(())
                })();
                self.pool.set_spin_iters(12_000);
                emit_res?;

                *emitted = end;
                first_sub = false;
            }
            Ok(())
        }
    }

    let t_wall = Instant::now();
    let mut ctx = EmitCtx {
        c2w,
        pool: &unified_pool,
        adpf: &adpf_session,
        cancel,
        eco_mask_len: eco_mask.len(),
        voc_threads,
        rate,
        apply_sonic,
        silence_buf: &silence_buf,
        t_wall,
        stream_scaler: SonicStreamScaler::new(AUDIO_SAMPLE_RATE as usize),
        c2w_state: c2w.new_stream_state(),
        controller: WatermarkController::default(),
        code2wav_ms: 0.0,
        ttfa_ms: None,
        first_pcm_ms_plus_one: 0,
        total_samples: 0,
        on_pcm_chunk,
    };
    let mut active_eco_mode = start_eco;

    let mut per_sentence_frames = Vec::with_capacity(sentences.len());
    let mut per_sentence_eos = Vec::with_capacity(sentences.len());

    // --- Phase 1: Stream S1 at B = 1 on unified pool for ultra-low TTFA ---
    let progressive = std::env::var_os("VOICE_QWEN_PROGRESSIVE_CHUNKS")
        .is_some_and(|value| value == "1");
    let t_s1 = Instant::now();
    let c2w_before_s1 = ctx.code2wav_ms;
    let s1_cfg = make_ar_cfg(0, &sentences[0]);
    let mut s1_all_frames: Vec<[u16; NUM_CODEBOOKS]> = Vec::with_capacity(s1_cfg.max_frames);
    let mut s1_emitted = 0usize;
    let mut first_dispatch: Option<Instant> = None;

    let s1_out = {
        let s1_ar_cap = ar_b1_threads.min(thermal_max_threads(live_level(), false));
        let _ar_guard = unified_pool.scoped_worker_cap(s1_ar_cap);
        ar.generate_codes_cancellable(&unified_pool, &s1_cfg, Some(cancel), |frame| {
            s1_all_frames.push(frame);
            let pending = s1_all_frames.len() - s1_emitted;
            let threshold = stream_chunk_threshold(s1_emitted, true, false, rate);
            let level = live_level();
            if pending >= threshold
                || first_dispatch.is_some_and(|start| {
                    early_second_chunk(
                        pending,
                        rate,
                        level,
                        start.elapsed(),
                        ctx.total_samples,
                    )
                })
            {
                first_dispatch = (progressive && s1_emitted == 0).then(Instant::now);
                ctx.decode_and_emit(&s1_all_frames, &mut s1_emitted, 0, active_eco_mode, level)?;
            }
            Ok(())
        })?
    };
    ctx.decode_and_emit(
        &s1_all_frames,
        &mut s1_emitted,
        0,
        active_eco_mode,
        live_level(),
    )?;
    let s1_c2w_ms = ctx.code2wav_ms - c2w_before_s1;
    let s1_ms = (t_s1.elapsed().as_secs_f64() * 1000.0 - s1_c2w_ms).max(0.0);
    let s1_frames = s1_out.frames.len();
    ctx.controller.observe_b1(s1_frames, s1_ms);
    per_sentence_frames.push(s1_frames);
    per_sentence_eos.push(s1_out.stopped_by_eos);

    // --- Phase 2: Closed-Loop Watermark Controlled Body (B=1 Build-Runway <-> Perf-Eco Batch=4) ---
    let mut batch_ar_ms = 0.0f64;
    let mut batch_frames = 0usize;

    if sentences.len() > 1 {
        let t_phase2 = Instant::now();
        let c2w_before_p2 = ctx.code2wav_ms;
        let mut sent_offset = 1usize;

        while sent_offset < sentences.len() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let level = live_level();
            let headroom = query_thermal_headroom(10);
            let headroom_eco = headroom.is_some_and(|h| h.should_prefer_eco());
            let headroom_hot = headroom.is_some_and(|h| h.is_hot());
            let remaining = sentences.len() - sent_offset;
            let max_b = batch_limit(level, remaining);

            // Re-evaluate live OS `Cpus_allowed` before each wave so screen-off cpuset shifts
            // (`0-7 -> 0-3`) are absorbed cleanly without fighting the kernel!
            let total_lead = estimated_lead_sec(
                ctx.total_samples,
                ctx.first_pcm_ms_plus_one,
                t_wall.elapsed().as_millis() as u64,
            );
            let next_chars = sentences[sent_offset].chars().count();
            let decision = if opts.batch_size_override.is_some() {
                WaveDecision {
                    batch_size: max_b,
                    eco_perf_only: opts.eco_cool_mode
                        || headroom_eco
                        || level >= ThermalLevel::Moderate
                        || max_b >= 2,
                }
            } else {
                ctx.controller.decide_wave(
                    total_lead,
                    next_chars,
                    rate,
                    max_b,
                    remaining,
                    level,
                    headroom_eco,
                    headroom_hot,
                )
            };

            let desired_mask = profile.cooperative_mask(decision.eco_perf_only);
            if decision.eco_perf_only != active_eco_mode {
                active_eco_mode = decision.eco_perf_only;
            }
            unified_pool.update_affinity_mask(&desired_mask);

            let eff_batch = decision.batch_size.clamp(1, remaining);
            let chunk = &sentences[sent_offset..sent_offset + eff_batch];
            let batch_cfgs: Vec<ArGenerateConfig> = chunk
                .iter()
                .enumerate()
                .map(|(i, s)| make_ar_cfg(sent_offset + i, s))
                .collect();
            sent_offset += chunk.len();

            if batch_cfgs.len() == 1 {
                let t_b1 = Instant::now();
                let c2w_b1_start = ctx.code2wav_ms;
                let cfg = &batch_cfgs[0];
                let mut all_f: Vec<[u16; NUM_CODEBOOKS]> = Vec::with_capacity(cfg.max_frames);
                let mut emitted = 0usize;
                let mut sent_pause = false;
                let b1_cap = ar_b1_threads
                    .min(desired_mask.len().max(1))
                    .min(thermal_max_threads(level, headroom_hot));
                let out = {
                    let _ar_guard = unified_pool.scoped_worker_cap(b1_cap);
                    ar.generate_codes_cancellable(&unified_pool, cfg, Some(cancel), |frame| {
                        all_f.push(frame);
                        let pending = all_f.len() - emitted;
                        let threshold = stream_chunk_threshold(emitted, false, false, rate);
                        if pending >= threshold {
                            let p = if !sent_pause {
                                sent_pause = true;
                                pause_samples
                            } else {
                                0
                            };
                            ctx.decode_and_emit(
                                &all_f,
                                &mut emitted,
                                p,
                                active_eco_mode,
                                live_level(),
                            )?;
                        }
                        Ok(())
                    })?
                };
                if emitted < all_f.len() {
                    let p = if !sent_pause { pause_samples } else { 0 };
                    ctx.decode_and_emit(&all_f, &mut emitted, p, active_eco_mode, live_level())?;
                }
                let b1_ar_ms = (t_b1.elapsed().as_secs_f64() * 1000.0
                    - (ctx.code2wav_ms - c2w_b1_start))
                    .max(0.0);
                let n = out.frames.len();
                ctx.controller.observe_b1(n, b1_ar_ms);
                per_sentence_frames.push(n);
                per_sentence_eos.push(out.stopped_by_eos);
                batch_frames += n;
            } else {
                let t_b4 = Instant::now();
                let c2w_b4_start = ctx.code2wav_ms;
                let blen = batch_cfgs.len();
                let mut lane_bufs: Vec<Vec<[u16; NUM_CODEBOOKS]>> = (0..blen)
                    .map(|i| Vec::with_capacity(batch_cfgs[i].max_frames))
                    .collect();
                let mut lane_emitted = vec![0usize; blen];
                let mut lane_pause_sent = vec![false; blen];
                let mut lane_done = vec![false; blen];
                let mut next_emit = 0usize;

                let b4_cap = ar_batch_threads
                    .min(desired_mask.len().max(1))
                    .min(thermal_max_threads(level, headroom_hot));
                let outs = {
                    let _ar_guard = unified_pool.scoped_worker_cap(b4_cap);
                    ar.generate_codes_batch_streaming(
                        &unified_pool,
                        &batch_cfgs,
                        Some(cancel),
                        |ev| match ev {
                            BatchStreamEvent::Frame(lane_idx, frame) => {
                                lane_bufs[lane_idx].push(frame);
                                if lane_idx == next_emit {
                                    let emitted = lane_emitted[lane_idx];
                                    let pending = lane_bufs[lane_idx].len() - emitted;
                                    let threshold =
                                        stream_chunk_threshold(emitted, false, true, rate);
                                    if pending >= threshold {
                                        let p = if !lane_pause_sent[lane_idx] {
                                            lane_pause_sent[lane_idx] = true;
                                            pause_samples
                                        } else {
                                            0
                                        };
                                        ctx.decode_and_emit(
                                            &lane_bufs[lane_idx],
                                            &mut lane_emitted[lane_idx],
                                            p,
                                            active_eco_mode,
                                            live_level(),
                                        )?;
                                    }
                                }
                                Ok(())
                            }
                            BatchStreamEvent::LaneComplete(lane_idx, _) => {
                                lane_done[lane_idx] = true;
                                while next_emit < blen && lane_done[next_emit] {
                                    if lane_emitted[next_emit] < lane_bufs[next_emit].len() {
                                        let p = if !lane_pause_sent[next_emit] {
                                            lane_pause_sent[next_emit] = true;
                                            pause_samples
                                        } else {
                                            0
                                        };
                                        ctx.decode_and_emit(
                                            &lane_bufs[next_emit],
                                            &mut lane_emitted[next_emit],
                                            p,
                                            active_eco_mode,
                                            live_level(),
                                        )?;
                                    }
                                    next_emit += 1;
                                }
                                if next_emit < blen {
                                    let cur = next_emit;
                                    let pending = lane_bufs[cur].len() - lane_emitted[cur];
                                    let threshold = stream_chunk_threshold(
                                        lane_emitted[cur],
                                        false,
                                        true,
                                        rate,
                                    );
                                    if pending >= threshold {
                                        let p = if !lane_pause_sent[cur] {
                                            lane_pause_sent[cur] = true;
                                            pause_samples
                                        } else {
                                            0
                                        };
                                        ctx.decode_and_emit(
                                            &lane_bufs[cur],
                                            &mut lane_emitted[cur],
                                            p,
                                            active_eco_mode,
                                            live_level(),
                                        )?;
                                    }
                                }
                                Ok(())
                            }
                        },
                    )?
                };
                let b4_ar_ms = (t_b4.elapsed().as_secs_f64() * 1000.0
                    - (ctx.code2wav_ms - c2w_b4_start))
                    .max(0.0);
                let max_lane_frames = outs.iter().map(|o| o.frames.len()).max().unwrap_or(0);
                ctx.controller.observe_b4_lane(max_lane_frames, b4_ar_ms);

                for out in outs {
                    batch_frames += out.frames.len();
                    per_sentence_frames.push(out.frames.len());
                    per_sentence_eos.push(out.stopped_by_eos);
                }
            }
        }
        batch_ar_ms = (t_phase2.elapsed().as_secs_f64() * 1000.0
            - (ctx.code2wav_ms - c2w_before_p2))
            .max(0.0);
    }

    // Flush final Sonic WSOLA tail so zero final syllables are clipped
    if apply_sonic && !cancel.is_cancelled() {
        let tail = ctx.stream_scaler.flush(rate);
        if !tail.is_empty() {
            unified_pool.set_spin_iters(0);
            (ctx.on_pcm_chunk)(&tail)?;
            ctx.total_samples += tail.len() as u64;
            if ctx.ttfa_ms.is_none() {
                ctx.ttfa_ms = Some(t_wall.elapsed().as_secs_f64() * 1000.0);
            }
        }
    }

    let code2wav_ms = ctx.code2wav_ms;
    let ttfa_ms = ctx.ttfa_ms;
    let total_samples = ctx.total_samples;
    drop(ctx);
    drop(adpf_session);
    drop(unified_pool);

    let wall_ms = t_wall.elapsed().as_secs_f64() * 1000.0;
    let audio_sec = (total_samples as f64) / (AUDIO_SAMPLE_RATE as f64);
    let rtf = if audio_sec > 1e-6 {
        wall_ms / (audio_sec * 1000.0)
    } else {
        0.0
    };

    Ok(ParagraphSynthStats {
        sentences: sentences.len(),
        sentence_texts: sentences,
        batch_size,
        ar_b1_threads,
        ar_batch_threads,
        vocoder_threads: voc_threads,
        s1_frames,
        batch_frames,
        total_frames: s1_frames + batch_frames,
        per_sentence_frames,
        per_sentence_eos,
        ttfa_ms: ttfa_ms.unwrap_or(wall_ms),
        s1_ms,
        batch_ar_ms,
        code2wav_ms,
        wall_ms,
        audio_sec,
        rtf,
    })
}

/// Both pipelines use the same boundaries and conservative spoken forms.
pub fn split_balanced_sentences(text: &str) -> Vec<String> {
    crate::text_frontend::split_sentences(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_budget_allows_large_first_chunk_and_unblocks_on_cancel() {
        let budget = Arc::new(PcmBudget::default());
        let token = CancelToken::new();
        budget.reserve(PcmBudget::MAX + 1, &token).unwrap();
        let other = budget.clone();
        let stop = token.clone();
        let waiter = std::thread::spawn(move || other.reserve(2, &stop));
        budget.release(1);
        token.cancel();
        assert_eq!(waiter.join().unwrap(), Err(TtsError::Cancelled));
        budget.release(2);
        budget.reserve(2, &CancelToken::new()).unwrap();
        assert_eq!(*budget.bytes.lock().unwrap(), PcmBudget::MAX);
    }

    #[test]
    fn lead_uses_scaled_samples_once_and_requires_first_delivery() {
        let second = AUDIO_SAMPLE_RATE as u64;
        assert_eq!(estimated_lead_sec(second, 0, 500), None);
        assert_eq!(estimated_lead_sec(second, 502, 500), None);
        assert_eq!(estimated_lead_sec(second, 1, 250), Some(0.75));
        assert_eq!(estimated_lead_sec(second, 501, 1750), Some(0.0));
    }

    #[test]
    fn progressive_dispatch_preserves_rate_dependent_first_and_batch_sizes() {
        for (rate, first, earliest) in [(1.0, 12, 8), (1.25, 14, 10), (1.5, 16, 10), (2.0, 16, 12)] {
            assert_eq!(stream_chunk_threshold(0, true, false, rate), first);
            assert_eq!(stream_chunk_threshold(first, true, false, rate), 12);
            assert_eq!(stream_chunk_threshold(0, false, true, rate), 6);
            assert_eq!(stream_chunk_threshold(6, false, true, rate), 12);
            let scaled = (first as f32 * 1920.0 / rate) as u64;
            let dispatch = (1..12)
                .find(|&pending| {
                    early_second_chunk(
                        pending,
                        rate,
                        ThermalLevel::None,
                        Duration::from_millis(300),
                        scaled,
                    )
                })
                .unwrap_or(12);
            assert_eq!(dispatch, earliest);
        }
    }

    #[test]
    fn second_chunk_falls_back_without_headroom_or_feedback() {
        let early = |ms, samples, level| {
            early_second_chunk(8, 1.0, level, Duration::from_millis(ms), samples)
        };
        let samples = 12 * 1920;
        assert!(!early(0, samples, ThermalLevel::None));
        assert!(!early(300, 0, ThermalLevel::None));
        assert!(!early(300, samples, ThermalLevel::Moderate));
        assert!(!early(513, samples, ThermalLevel::None));
        assert!(early(511, samples, ThermalLevel::Light));
    }

    #[test]
    fn watermark_controller_blocks_premature_batch4_and_enables_eco_cruise_with_slack() {
        let mut ctrl = WatermarkController::default();
        // Simulate Xiaomi 15 daily 2.65/2.74 GHz measurements: B1 ~42ms/f, B4 lane ~140ms/f, C2W ~16ms/f
        // Total B1 pace = 58ms/f < 64ms/f @ 1.25x -> B=1 CAN build slack!
        ctrl.observe_b1(40, 40.0 * 42.0);
        ctrl.observe_b4_lane(40, 40.0 * 140.0);
        ctrl.observe_c2w(24, 24.0 * 16.0);

        // With thin lead (e.g. 1.5s or 3.8s under PcmBudget=3s + AudioTrack 0.8s), MUST stay in B=1 on Full Big!
        let low = ctrl.decide_wave(Some(1.5), 14, 1.25, 4, 5, ThermalLevel::None, false, false);
        assert_eq!(low.batch_size, 1);
        assert!(!low.eco_perf_only);
        let cap3s = ctrl.decide_wave(Some(3.8), 14, 1.25, 4, 5, ThermalLevel::None, false, false);
        assert_eq!(cap3s.batch_size, 1);
        assert!(!cap3s.eco_perf_only);

        // Once total lead (client-accepted + Rust unread) reaches safe cushion (e.g. 8.0s),
        // enter Perf-Only Eco Batch=4!
        let cruise = ctrl.decide_wave(Some(8.0), 14, 1.25, 4, 5, ThermalLevel::None, false, false);
        assert_eq!(cruise.batch_size, 4);
        assert!(cruise.eco_perf_only);

        // Mid-tier SoC where B=1 is slower than real-time (e.g. 90ms + 25ms = 115ms > 80ms @ 1.0x):
        // MUST NOT get trapped in B=1 forever; upgrades to Batch on Full Big cores for 2-3x throughput!
        let mut mid = WatermarkController::default();
        mid.observe_b1(40, 40.0 * 90.0);
        mid.observe_c2w(24, 24.0 * 25.0);
        let rescue = mid.decide_wave(Some(0.0), 14, 1.0, 2, 5, ThermalLevel::None, false, false);
        assert_eq!(rescue.batch_size, 2);
        assert!(!rescue.eco_perf_only);

        // Severe thermal or ADPF hot headroom always forces cool B=1 + Eco
        let hot = ctrl.decide_wave(Some(12.0), 14, 1.25, 4, 5, ThermalLevel::None, false, true);
        assert_eq!(hot.batch_size, 1);
        assert!(hot.eco_perf_only);
    }

    #[test]
    fn admission_releases_worker_slot_and_respects_heat() {
        static COUNT: AtomicUsize = AtomicUsize::new(0);
        let one = WorkerPermit::reserve(&COUNT, ThermalLevel::None).unwrap();
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::Moderate).is_err());
        let two = WorkerPermit::reserve(&COUNT, ThermalLevel::Light).unwrap();
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::None).is_err());
        drop((one, two));
        assert!(WorkerPermit::reserve(&COUNT, ThermalLevel::Critical).is_ok());
        assert_eq!(COUNT.load(Ordering::Acquire), 0);
    }

    #[test]
    fn shared_stream_drop_unblocks_full_pcm_and_terminal_queues() {
        for terminal in [
            StreamItem::PcmBytes(vec![3, 4]),
            StreamItem::Done,
            StreamItem::Error(TtsError::Internal("worker failed".into())),
        ] {
            let token = CancelToken::new();
            let worker_token = token.clone();
            let (tx, rx) = mpsc::sync_channel(1);
            tx.send(StreamItem::PcmBytes(vec![1, 2])).unwrap();
            let (ready_tx, ready_rx) = mpsc::channel();
            let worker = std::thread::spawn(move || {
                let Err(TrySendError::Full(item)) = tx.try_send(terminal) else {
                    panic!("expected full queue")
                };
                ready_tx.send(()).unwrap();
                assert_eq!(
                    send_stream_item_cancellable(&tx, item, &worker_token),
                    Err(TtsError::Cancelled)
                );
            });
            let stream = WorkerPcmStream::new(rx, token.clone(), worker);
            ready_rx.recv().unwrap();
            let (done_tx, done_rx) = mpsc::channel();
            let dropper = std::thread::spawn(move || {
                drop(stream);
                done_tx.send(()).unwrap();
            });
            done_rx
                .recv_timeout(Duration::from_millis(200))
                .expect("stream drop blocked");
            dropper.join().unwrap();
            assert!(token.is_cancelled());
        }
    }

    #[test]
    fn shared_stream_preserves_peeked_error_even_after_cancellation() {
        let (tx, rx) = mpsc::sync_channel(2);
        let token = CancelToken::new();
        let error = TtsError::Internal("decoder failed".into());
        tx.send(StreamItem::PcmBytes(vec![1, 2, 3, 4])).unwrap();
        tx.send(StreamItem::Error(error.clone())).unwrap();
        let mut stream = WorkerPcmStream::new(rx, token.clone(), std::thread::spawn(|| {}));
        let mut buf = [0; 3];
        for pair in [[1, 2], [3, 4]] {
            assert_eq!(
                stream.read_pcm_into(&mut buf),
                Ok(Some(ChunkMeta {
                    bytes_written: 2,
                    is_final: false
                }))
            );
            assert_eq!(buf[..2], pair);
        }
        token.cancel();
        assert_eq!(stream.read_pcm_into(&mut buf), Err(error));
    }

    #[test]
    fn shared_stream_requires_explicit_done() {
        for done in [false, true] {
            let (tx, rx) = mpsc::sync_channel(1);
            if done {
                tx.send(StreamItem::Done).unwrap();
            }
            drop(tx);
            let mut stream =
                WorkerPcmStream::new(rx, CancelToken::new(), std::thread::spawn(|| {}));
            let result = stream.read_pcm_into(&mut [0; 2]);
            if done {
                assert_eq!(result, Ok(None));
            } else {
                assert!(matches!(result, Err(TtsError::Internal(_))));
            }
        }
    }

    #[test]
    fn splits_audiobook_paragraph_cleanly() {
        let p = "夜色如墨，风穿过青石长街。远处的灯笼在雨雾里轻轻摇晃！他停下脚步，抬头望向黑沉沉的屋檐？片刻后，一阵急促的马蹄声从巷口传来。";
        let s = split_balanced_sentences(p);
        assert_eq!(s.len(), 4);
    }

    #[test]
    fn curated_voice_mapping_resolves_official_speakers() {
        assert_eq!(
            resolve_voice_and_language("zh_narrator_calm", "夜色如墨"),
            ("uncle_fu", "chinese")
        );
        assert_eq!(
            resolve_voice_and_language("zh_story_warm", "那年秋天的风"),
            ("serena", "chinese")
        );
        assert_eq!(
            resolve_voice_and_language("zh_youth_clear", "少年抬起头"),
            ("vivian", "chinese")
        );
        assert_eq!(
            resolve_voice_and_language("en_narrator_studio", "Across the quiet harbor"),
            ("ryan", "english")
        );
        assert_eq!(
            resolve_voice_and_language("uncle_fu", "你好"),
            ("uncle_fu", "chinese")
        );
        assert_eq!(
            resolve_voice_and_language("ono_anna", "こんにちは"),
            ("ono_anna", "japanese")
        );
        assert_eq!(resolve_voice_and_language("nonexistent_voice", "hi").0, "");
    }

    #[test]
    fn thermal_thread_selection_scales_down_under_pressure() {
        let profile = DeviceProfile::probe();
        let (ar_none, voc_none) = select_thermal_threads(&profile, ThermalLevel::None);
        let (ar_crit, voc_crit) = select_thermal_threads(&profile, ThermalLevel::Critical);
        assert!(ar_none >= ar_crit);
        assert!(voc_none >= voc_crit);
        assert_eq!(voc_crit, 1);

        // Verify SM8750 dual-cluster golden rule: B=1 uses 6 Perf cores, B=4 caps at 4 Perf cores!
        use voice_hal::{ClusterKind, CpuCluster, IsaFeatures};
        let sm8750_isa = IsaFeatures::from_arm64_hwcaps((1 << 10) | (1 << 20), 1 << 13);
        let sm8750 = DeviceProfile::from_discovered(
            "aarch64",
            sm8750_isa,
            8,
            vec![
                CpuCluster {
                    kind: ClusterKind::Uniform,
                    max_freq_khz: 3_532_800,
                    l2_cache_kb: 12_288,
                    core_ids: vec![0, 1, 2, 3, 4, 5],
                },
                CpuCluster {
                    kind: ClusterKind::Uniform,
                    max_freq_khz: 4_320_000,
                    l2_cache_kb: 12_288,
                    core_ids: vec![6, 7],
                },
            ],
        );
        assert_eq!(select_ar_threads_for_batch(&sm8750, ThermalLevel::None, 1), 6);
        assert_eq!(select_ar_threads_for_batch(&sm8750, ThermalLevel::None, 4), 4);
        assert_eq!(select_ar_threads_for_batch(&sm8750, ThermalLevel::Severe, 4), 2);
        assert_eq!(select_batch_size(&sm8750, ThermalLevel::None, 4), 4);
        assert_eq!(select_batch_size(&sm8750, ThermalLevel::Moderate, 4), 2);
        assert_eq!(select_batch_size(&sm8750, ThermalLevel::Severe, 4), 1);

        let status = AtomicU8::new(0);
        let pool = make_ar_pool(&sm8750, 1, 6);
        let mut limited = None;
        let mut voc = ClusterThreadPool::for_role(&sm8750, ClusterRole::VocoderAsync, Some(2));
        for (level, ar_threads, tail_threads) in [(0, 6, 6), (2, 4, 2), (4, 2, 1), (0, 6, 6)] {
            status.store(level, Ordering::Release);
            assert_eq!(
                frame_pool(&pool, &mut limited, Some(&status)).num_threads(),
                ar_threads
            );
            refresh_vocoder_pool(&mut voc, &sm8750, level.into(), true, true, None);
            assert_eq!(voc.num_threads(), tail_threads);
        }
    }

    #[test]
    fn qwen3_pipeline_streams_pcm_with_sonic_and_fast_cancel() {
        use crate::qtts_format::{crc32_ieee, QTTS_HEADER_LEN, QTTS_MAGIC, QTTS_VERSION};
        use crate::qwen3_tokenizer::{
            build_gpt2_byte_tables, ORIG_ASSISTANT_ID, ORIG_IM_END_ID, ORIG_IM_START_ID,
            ORIG_NEWLINE_ID, ORIG_TTS_BOS_ID, ORIG_TTS_EOS_ID, ORIG_TTS_PAD_ID,
        };
        use std::io::Write;
        use voice_hal::arena::align_up;
        use voice_hal::quant::{f16_from_f32, CanonicalQ4G32, CanonicalQ8G32, QuantDType};

        let dir = std::env::temp_dir().join(format!(
            "voice_qwen3_pipeline_e2e_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let qtts_path = dir.join("tiny_full.qtts");
        let cache_dir = dir.join("repack");

        // Build minimal combined AR (Talker 1L + CP 1L) + Code2Wav synthetic .qtts
        let th = 64usize;
        let ti = 128usize;
        let cph = 32usize;
        let cpi = 64usize;
        let hd = 16usize;
        let heads = 4usize;
        let kv_heads = 2usize;
        let qd = heads * hd;
        let kvd = kv_heads * hd;
        let codec_vocab = 2200usize;
        let cp_vocab = 32usize;

        let (b2c, _) = build_gpt2_byte_tables();
        let mut vocab_map = serde_json::Map::new();
        let mut remap: Vec<u32> = Vec::new();
        let mut next_orig = 0u32;
        for b in 0..256usize {
            let oid = if b == 0x0A {
                ORIG_NEWLINE_ID
            } else {
                if next_orig == ORIG_NEWLINE_ID {
                    next_orig += 1;
                }
                let v = next_orig;
                next_orig += 1;
                v
            };
            let pid = remap.len() as u32;
            remap.push(oid);
            vocab_map.insert(b2c[b].to_string(), serde_json::Value::from(pid));
        }
        for &(lbl, oid) in &[
            ("<assistant_token_id>", ORIG_ASSISTANT_ID),
            ("<|im_start|>", ORIG_IM_START_ID),
            ("<|im_end|>", ORIG_IM_END_ID),
            ("<tts_pad>", ORIG_TTS_PAD_ID),
            ("<tts_text_bos>", ORIG_TTS_BOS_ID),
            ("<tts_text_eod>", ORIG_TTS_EOS_ID),
        ] {
            let pid = remap.len() as u32;
            remap.push(oid);
            vocab_map.insert(lbl.to_string(), serde_json::Value::from(pid));
        }
        let text_vocab = remap.len();
        let tok_json = serde_json::json!({
            "version": "1.0",
            "model": { "type": "BPE", "vocab": vocab_map }
        })
        .to_string()
        .into_bytes();

        let mut seed = 0xCAFE_BABEu64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (((seed >> 33) as f32) / ((1u64 << 31) as f32)) * 2.0 - 1.0
        };
        let mut rand_vec = |n: usize, scale: f32| -> Vec<f32> {
            (0..n).map(|_| next_f() * scale).collect()
        };

        struct Blob {
            name: String,
            module: u16,
            dtype: QuantDType,
            gs: u16,
            shape: Vec<u64>,
            data: Vec<u8>,
        }
        let mut blobs: Vec<Blob> = Vec::new();
        let push_f32 = |blobs: &mut Vec<Blob>, name: String, module: u16, shape: Vec<u64>, v: &[f32]| {
            let mut data = Vec::with_capacity(v.len() * 4);
            for &x in v {
                data.extend_from_slice(&x.to_le_bytes());
            }
            blobs.push(Blob { name, module, dtype: QuantDType::F32, gs: 0, shape, data });
        };
        let push_f16 = |blobs: &mut Vec<Blob>, name: String, module: u16, shape: Vec<u64>, v: &[f32]| {
            let mut data = Vec::with_capacity(v.len() * 2);
            for &x in v {
                data.extend_from_slice(&f16_from_f32(x).to_le_bytes());
            }
            blobs.push(Blob { name, module, dtype: QuantDType::F16, gs: 0, shape, data });
        };
        let push_q4 = |blobs: &mut Vec<Blob>, name: String, module: u16, w: &[f32], n: usize, k: usize| {
            let q4 = CanonicalQ4G32::quantize_from_f32(w, n, k, 32);
            blobs.push(Blob {
                name,
                module,
                dtype: QuantDType::Q4_0G32,
                gs: 32,
                shape: vec![n as u64, k as u64],
                data: q4.to_payload_bytes(),
            });
        };
        let push_q8 = |blobs: &mut Vec<Blob>, name: String, module: u16, w: &[f32], n: usize, k: usize| {
            let q8 = CanonicalQ8G32::quantize_from_f32(w, n, k, 32);
            blobs.push(Blob {
                name,
                module,
                dtype: QuantDType::Q8_0G32,
                gs: 32,
                shape: vec![n as u64, k as u64],
                data: q8.to_payload_bytes(),
            });
        };

        // --- AR weights ---
        let te = rand_vec(text_vocab * th, 0.1);
        push_f16(&mut blobs, "talker.model.text_embedding.weight".into(), 0, vec![text_vocab as u64, th as u64], &te);
        let ce = rand_vec(codec_vocab * th, 0.1);
        push_q8(&mut blobs, "talker.model.codec_embedding.weight".into(), 1, &ce, codec_vocab, th);
        let ch = rand_vec(codec_vocab * th, 0.05);
        push_q8(&mut blobs, "talker.codec_head.weight".into(), 1, &ch, codec_vocab, th);
        push_f32(&mut blobs, "talker.model.norm.weight".into(), 1, vec![th as u64], &vec![1.0; th]);
        let fc1 = rand_vec(th * th, 0.08);
        push_q8(&mut blobs, "talker.text_projection.linear_fc1.weight".into(), 1, &fc1, th, th);
        push_f32(&mut blobs, "talker.text_projection.linear_fc1.bias".into(), 1, vec![th as u64], &vec![0.0; th]);
        let fc2 = rand_vec(th * th, 0.08);
        push_q8(&mut blobs, "talker.text_projection.linear_fc2.weight".into(), 1, &fc2, th, th);
        push_f32(&mut blobs, "talker.text_projection.linear_fc2.bias".into(), 1, vec![th as u64], &vec![0.0; th]);

        // 1 Talker layer
        let p = "talker.model.layers.0";
        push_f32(&mut blobs, format!("{p}.input_layernorm.weight"), 1, vec![th as u64], &vec![1.0; th]);
        push_f32(&mut blobs, format!("{p}.post_attention_layernorm.weight"), 1, vec![th as u64], &vec![1.0; th]);
        push_f32(&mut blobs, format!("{p}.self_attn.q_norm.weight"), 1, vec![hd as u64], &vec![1.0; hd]);
        push_f32(&mut blobs, format!("{p}.self_attn.k_norm.weight"), 1, vec![hd as u64], &vec![1.0; hd]);
        push_q4(&mut blobs, format!("{p}.self_attn.q_proj.weight"), 1, &rand_vec(qd * th, 0.08), qd, th);
        push_q4(&mut blobs, format!("{p}.self_attn.k_proj.weight"), 1, &rand_vec(kvd * th, 0.08), kvd, th);
        push_q8(&mut blobs, format!("{p}.self_attn.v_proj.weight"), 1, &rand_vec(kvd * th, 0.08), kvd, th);
        push_q4(&mut blobs, format!("{p}.self_attn.o_proj.weight"), 1, &rand_vec(th * qd, 0.08), th, qd);
        push_q4(&mut blobs, format!("{p}.mlp.gate_proj.weight"), 1, &rand_vec(ti * th, 0.08), ti, th);
        push_q4(&mut blobs, format!("{p}.mlp.up_proj.weight"), 1, &rand_vec(ti * th, 0.08), ti, th);
        push_q8(&mut blobs, format!("{p}.mlp.down_proj.weight"), 1, &rand_vec(th * ti, 0.08), th, ti);

        // 1 Code Predictor layer + 15 heads
        push_q8(&mut blobs, "talker.code_predictor.small_to_mtp_projection.weight".into(), 2, &rand_vec(cph * th, 0.08), cph, th);
        push_f32(&mut blobs, "talker.code_predictor.small_to_mtp_projection.bias".into(), 2, vec![cph as u64], &vec![0.0; cph]);
        let cp = "talker.code_predictor.model.layers.0";
        let cp_hd = 8usize;
        let cp_qd = 4 * cp_hd;
        let cp_kvd = 2 * cp_hd;
        push_f32(&mut blobs, format!("{cp}.input_layernorm.weight"), 2, vec![cph as u64], &vec![1.0; cph]);
        push_f32(&mut blobs, format!("{cp}.post_attention_layernorm.weight"), 2, vec![cph as u64], &vec![1.0; cph]);
        push_f32(&mut blobs, format!("{cp}.self_attn.q_norm.weight"), 2, vec![cp_hd as u64], &vec![1.0; cp_hd]);
        push_f32(&mut blobs, format!("{cp}.self_attn.k_norm.weight"), 2, vec![cp_hd as u64], &vec![1.0; cp_hd]);
        push_q4(&mut blobs, format!("{cp}.self_attn.q_proj.weight"), 2, &rand_vec(cp_qd * cph, 0.08), cp_qd, cph);
        push_q4(&mut blobs, format!("{cp}.self_attn.k_proj.weight"), 2, &rand_vec(cp_kvd * cph, 0.08), cp_kvd, cph);
        push_q8(&mut blobs, format!("{cp}.self_attn.v_proj.weight"), 2, &rand_vec(cp_kvd * cph, 0.08), cp_kvd, cph);
        push_q4(&mut blobs, format!("{cp}.self_attn.o_proj.weight"), 2, &rand_vec(cph * cp_qd, 0.08), cph, cp_qd);
        push_q4(&mut blobs, format!("{cp}.mlp.gate_proj.weight"), 2, &rand_vec(cpi * cph, 0.08), cpi, cph);
        push_q4(&mut blobs, format!("{cp}.mlp.up_proj.weight"), 2, &rand_vec(cpi * cph, 0.08), cpi, cph);
        push_q8(&mut blobs, format!("{cp}.mlp.down_proj.weight"), 2, &rand_vec(cph * cpi, 0.08), cph, cpi);
        push_f32(&mut blobs, "talker.code_predictor.model.norm.weight".into(), 2, vec![cph as u64], &vec![1.0; cph]);
        for i in 0..15 {
            push_q8(&mut blobs, format!("talker.code_predictor.lm_head.{i}.weight"), 2, &rand_vec(cp_vocab * cph, 0.08), cp_vocab, cph);
            push_q8(&mut blobs, format!("talker.code_predictor.model.codec_embedding.{i}.weight"), 2, &rand_vec(cp_vocab * th, 0.08), cp_vocab, th);
        }

        // --- Code2Wav weights ---
        let r = "speech_tokenizer.decoder";
        let cb_size = 32usize;
        let cb_dim = 8usize;
        let vq_out = 16usize;
        let lat = 32usize;
        let pt_h = 16usize;
        let pt_q = 32usize;
        let pt_i = 32usize;
        let usage = vec![1.0f32; cb_size];
        push_f32(&mut blobs, format!("{r}.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"), 3, vec![cb_size as u64], &usage);
        push_f16(&mut blobs, format!("{r}.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"), 3, vec![cb_size as u64, cb_dim as u64], &rand_vec(cb_size * cb_dim, 0.2));
        push_f16(&mut blobs, format!("{r}.quantizer.rvq_first.output_proj.weight"), 3, vec![vq_out as u64, cb_dim as u64, 1], &rand_vec(vq_out * cb_dim, 0.2));
        push_f16(&mut blobs, format!("{r}.quantizer.rvq_rest.output_proj.weight"), 3, vec![vq_out as u64, cb_dim as u64, 1], &rand_vec(vq_out * cb_dim, 0.2));
        for i in 0..15 {
            push_f32(&mut blobs, format!("{r}.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"), 3, vec![cb_size as u64], &usage);
            push_f16(&mut blobs, format!("{r}.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"), 3, vec![cb_size as u64, cb_dim as u64], &rand_vec(cb_size * cb_dim, 0.1));
        }
        push_f16(&mut blobs, format!("{r}.pre_conv.conv.weight"), 3, vec![lat as u64, vq_out as u64, 3], &rand_vec(lat * vq_out * 3, 0.1));
        push_f32(&mut blobs, format!("{r}.pre_conv.conv.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
        push_f16(&mut blobs, format!("{r}.pre_transformer.input_proj.weight"), 3, vec![pt_h as u64, lat as u64], &rand_vec(pt_h * lat, 0.1));
        push_f32(&mut blobs, format!("{r}.pre_transformer.input_proj.bias"), 3, vec![pt_h as u64], &vec![0.0; pt_h]);
        let lp = format!("{r}.pre_transformer.layers.0");
        push_f32(&mut blobs, format!("{lp}.input_layernorm.weight"), 3, vec![pt_h as u64], &vec![1.0; pt_h]);
        push_f32(&mut blobs, format!("{lp}.post_attention_layernorm.weight"), 3, vec![pt_h as u64], &vec![1.0; pt_h]);
        push_f32(&mut blobs, format!("{lp}.self_attn_layer_scale.scale"), 3, vec![pt_h as u64], &vec![0.1; pt_h]);
        push_f32(&mut blobs, format!("{lp}.mlp_layer_scale.scale"), 3, vec![pt_h as u64], &vec![0.1; pt_h]);
        for nm in ["q_proj", "k_proj", "v_proj"] {
            push_f16(&mut blobs, format!("{lp}.self_attn.{nm}.weight"), 3, vec![pt_q as u64, pt_h as u64], &rand_vec(pt_q * pt_h, 0.1));
        }
        push_f16(&mut blobs, format!("{lp}.self_attn.o_proj.weight"), 3, vec![pt_h as u64, pt_q as u64], &rand_vec(pt_h * pt_q, 0.1));
        for nm in ["gate_proj", "up_proj"] {
            push_f16(&mut blobs, format!("{lp}.mlp.{nm}.weight"), 3, vec![pt_i as u64, pt_h as u64], &rand_vec(pt_i * pt_h, 0.1));
        }
        push_f16(&mut blobs, format!("{lp}.mlp.down_proj.weight"), 3, vec![pt_h as u64, pt_i as u64], &rand_vec(pt_h * pt_i, 0.1));
        push_f32(&mut blobs, format!("{r}.pre_transformer.norm.weight"), 3, vec![pt_h as u64], &vec![1.0; pt_h]);
        push_f16(&mut blobs, format!("{r}.pre_transformer.output_proj.weight"), 3, vec![lat as u64, pt_h as u64], &rand_vec(lat * pt_h, 0.1));
        push_f32(&mut blobs, format!("{r}.pre_transformer.output_proj.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
        push_f16(&mut blobs, format!("{r}.upsample.0.0.conv.weight"), 3, vec![lat as u64, lat as u64, 2], &rand_vec(lat * lat * 2, 0.1));
        push_f32(&mut blobs, format!("{r}.upsample.0.0.conv.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
        push_f16(&mut blobs, format!("{r}.upsample.0.1.dwconv.conv.weight"), 3, vec![lat as u64, 1, 7], &rand_vec(lat * 7, 0.1));
        push_f32(&mut blobs, format!("{r}.upsample.0.1.dwconv.conv.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.norm.weight"), 3, vec![lat as u64], &vec![1.0; lat]);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.norm.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
        push_f16(&mut blobs, format!("{r}.upsample.0.1.pwconv1.weight"), 3, vec![(4 * lat) as u64, lat as u64], &rand_vec(4 * lat * lat, 0.05));
        push_f32(&mut blobs, format!("{r}.upsample.0.1.pwconv1.bias"), 3, vec![(4 * lat) as u64], &vec![0.0; 4 * lat]);
        push_f16(&mut blobs, format!("{r}.upsample.0.1.pwconv2.weight"), 3, vec![lat as u64, (4 * lat) as u64], &rand_vec(4 * lat * lat, 0.05));
        push_f32(&mut blobs, format!("{r}.upsample.0.1.pwconv2.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.gamma"), 3, vec![lat as u64], &vec![0.1; lat]);
        push_f16(&mut blobs, format!("{r}.decoder.0.conv.weight"), 3, vec![lat as u64, lat as u64, 7], &rand_vec(lat * lat * 7, 0.05));
        push_f32(&mut blobs, format!("{r}.decoder.0.conv.bias"), 3, vec![lat as u64], &vec![0.0; lat]);
        let bp = format!("{r}.decoder.1.block");
        push_f32(&mut blobs, format!("{bp}.0.alpha"), 3, vec![lat as u64], &vec![-0.2; lat]);
        push_f32(&mut blobs, format!("{bp}.0.beta"), 3, vec![lat as u64], &vec![0.2; lat]);
        push_f16(&mut blobs, format!("{bp}.1.conv.weight"), 3, vec![lat as u64, 8, 8], &rand_vec(lat * 8 * 8, 0.08));
        push_f32(&mut blobs, format!("{bp}.1.conv.bias"), 3, vec![8], &vec![0.0; 8]);
        for ru in 0..3 {
            let rp = format!("{bp}.{}", 2 + ru);
            push_f32(&mut blobs, format!("{rp}.act1.alpha"), 3, vec![8], &vec![-0.1; 8]);
            push_f32(&mut blobs, format!("{rp}.act1.beta"), 3, vec![8], &vec![0.1; 8]);
            push_f16(&mut blobs, format!("{rp}.conv1.conv.weight"), 3, vec![8, 8, 7], &rand_vec(8 * 8 * 7, 0.05));
            push_f32(&mut blobs, format!("{rp}.conv1.conv.bias"), 3, vec![8], &vec![0.0; 8]);
            push_f32(&mut blobs, format!("{rp}.act2.alpha"), 3, vec![8], &vec![-0.1; 8]);
            push_f32(&mut blobs, format!("{rp}.act2.beta"), 3, vec![8], &vec![0.1; 8]);
            push_f16(&mut blobs, format!("{rp}.conv2.conv.weight"), 3, vec![8, 8, 1], &rand_vec(8 * 8, 0.05));
            push_f32(&mut blobs, format!("{rp}.conv2.conv.bias"), 3, vec![8], &vec![0.0; 8]);
        }
        push_f32(&mut blobs, format!("{r}.decoder.2.alpha"), 3, vec![8], &vec![-0.2; 8]);
        push_f32(&mut blobs, format!("{r}.decoder.2.beta"), 3, vec![8], &vec![0.2; 8]);
        push_f16(&mut blobs, format!("{r}.decoder.3.conv.weight"), 3, vec![1, 8, 7], &rand_vec(8 * 7, 0.1));
        push_f32(&mut blobs, format!("{r}.decoder.3.conv.bias"), 3, vec![1], &[0.0]);

        // Serialize QTTS0001 with vocab section
        let meta = br#"{"model_id":"tiny-full","preset":"test","sample_rate":24000,"frame_rate_hz":12.5,"num_codebooks":16}"#;
        let meta_off = align_up(QTTS_HEADER_LEN, 64);
        let vocab_off = align_up(meta_off + meta.len(), 64);
        let vocab_len = 16 + remap.len() * 4 + tok_json.len();
        let idx_off = align_up(vocab_off + vocab_len, 64);
        let mut idx_size = 0usize;
        for b in &blobs {
            idx_size += 4 + b.name.len() + 56;
        }
        let mut cur = align_up(idx_off + idx_size, 64);
        let mut offsets = Vec::with_capacity(blobs.len());
        for b in &blobs {
            offsets.push(cur);
            cur = align_up(cur + b.data.len(), 64);
        }

        let mut file_buf = vec![0u8; cur];
        file_buf[0..8].copy_from_slice(QTTS_MAGIC);
        file_buf[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
        file_buf[16..32].copy_from_slice(&[7u8; 16]);
        file_buf[32..40].copy_from_slice(&(meta_off as u64).to_le_bytes());
        file_buf[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        file_buf[48..56].copy_from_slice(&(vocab_off as u64).to_le_bytes());
        file_buf[56..64].copy_from_slice(&(vocab_len as u64).to_le_bytes());
        file_buf[80..88].copy_from_slice(&(idx_off as u64).to_le_bytes());
        file_buf[88..96].copy_from_slice(&(idx_size as u64).to_le_bytes());
        file_buf[96..100].copy_from_slice(&(blobs.len() as u32).to_le_bytes());
        let crc = crc32_ieee(&file_buf[0..100]);
        file_buf[100..104].copy_from_slice(&crc.to_le_bytes());
        file_buf[meta_off..meta_off + meta.len()].copy_from_slice(meta);

        // Vocab section
        file_buf[vocab_off..vocab_off + 4].copy_from_slice(&(remap.len() as u32).to_le_bytes());
        file_buf[vocab_off + 4..vocab_off + 8].copy_from_slice(&151936u32.to_le_bytes());
        file_buf[vocab_off + 8..vocab_off + 12].copy_from_slice(&(tok_json.len() as u32).to_le_bytes());
        let mut vp = vocab_off + 16;
        for &id in &remap {
            file_buf[vp..vp + 4].copy_from_slice(&id.to_le_bytes());
            vp += 4;
        }
        file_buf[vp..vp + tok_json.len()].copy_from_slice(&tok_json);

        let mut idx_p = idx_off;
        for (b, &doff) in blobs.iter().zip(offsets.iter()) {
            let nb = b.name.as_bytes();
            file_buf[idx_p..idx_p + 4].copy_from_slice(&(nb.len() as u32).to_le_bytes());
            idx_p += 4;
            file_buf[idx_p..idx_p + nb.len()].copy_from_slice(nb);
            idx_p += nb.len();
            file_buf[idx_p..idx_p + 2].copy_from_slice(&b.module.to_le_bytes());
            file_buf[idx_p + 2..idx_p + 4].copy_from_slice(&(b.dtype as u16).to_le_bytes());
            file_buf[idx_p + 4..idx_p + 6].copy_from_slice(&b.gs.to_le_bytes());
            file_buf[idx_p + 6..idx_p + 8].copy_from_slice(&(b.shape.len() as u16).to_le_bytes());
            for (d, &dim) in b.shape.iter().enumerate() {
                file_buf[idx_p + 8 + d * 8..idx_p + 16 + d * 8].copy_from_slice(&dim.to_le_bytes());
            }
            file_buf[idx_p + 40..idx_p + 48].copy_from_slice(&(doff as u64).to_le_bytes());
            file_buf[idx_p + 48..idx_p + 56].copy_from_slice(&(b.data.len() as u64).to_le_bytes());
            idx_p += 56;
            file_buf[doff..doff + b.data.len()].copy_from_slice(&b.data);
        }
        std::fs::File::create(&qtts_path).unwrap().write_all(&file_buf).unwrap();

        let profile = DeviceProfile::probe();
        let pipeline = Qwen3TtsPipeline::load(
            &ModelSource::FilePath(qtts_path.to_string_lossy().into_owned()),
            &cache_dir,
            profile,
        )
        .expect("load Qwen3TtsPipeline");
        assert_eq!(pipeline.list_voices().len(), 4);

        // Stream with Sonic time-scaler (1.25x)
        let mut stream = pipeline
            .synthesize_stream(
                SynthesisRequest {
                    text: "你好".into(),
                    voice_id: "zh_narrator_calm".into(),
                    speech_rate: 1.25,
                },
                CancelToken::new(),
                ThermalLevel::None,
            )
            .expect("open stream");

        let mut buf = vec![0u8; 4096];
        let mut total_bytes = 0usize;
        while let Some(meta) = stream.read_pcm_into(&mut buf).expect("read ok") {
            total_bytes += meta.bytes_written as usize;
            if meta.is_final {
                break;
            }
        }
        assert!(total_bytes > 0, "expected non-zero PCM output");

        // Verify <20ms cancellation latency
        let cancel_tok = CancelToken::new();
        let mut stream2 = pipeline
            .synthesize_stream(
                SynthesisRequest {
                    text: "这是一段用于测试取消响应延迟的文本。".into(),
                    voice_id: "uncle_fu".into(),
                    speech_rate: 1.0,
                },
                cancel_tok.clone(),
                ThermalLevel::Moderate,
            )
            .expect("open stream 2");
        let t_cancel = Instant::now();
        cancel_tok.cancel();
        let err = stream2.read_pcm_into(&mut buf).unwrap_err();
        let cancel_ms = t_cancel.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(err, TtsError::Cancelled);
        assert!(
            cancel_ms < 20.0,
            "cancel latency exceeded 20ms SLA: {cancel_ms:.2}ms"
        );

        // Verify multi-sentence audiobook paragraph scheduler (S1 @ B=1 + S2..S5 @ Batch=4)
        let para_text = "夜色如墨，风穿过青石长街。远处的灯笼在雨雾里轻轻摇晃！他停下脚步，抬头望向黑沉沉的屋檐？片刻后，一阵急促的马蹄声从巷口传来。门扉吱呀一声被推开了。";
        let ar = Qwen3ArEngine::load(pipeline.container(), pipeline.repack_cache(), pipeline.profile().isa_tier)
            .expect("load AR");
        let c2w = Code2WavDecoder::load(pipeline.container()).expect("load C2W");
        let (para_pcm, stats) = synthesize_paragraph_f32(
            &ar,
            &c2w,
            pipeline.profile(),
            &ParagraphSynthOptions {
                text: para_text.into(),
                speaker: "uncle_fu".into(),
                language: "chinese".into(),
                max_frames_per_sentence: Some(5),
                batch_size_override: Some(4),
                do_sample: false,
                subtalker_do_sample: false,
                ..Default::default()
            },
            &CancelToken::new(),
        )
        .expect("paragraph synth ok");
        assert_eq!(stats.sentences, 5);
        assert_eq!(stats.batch_size, 4);
        assert!(stats.s1_frames > 0 && stats.s1_frames <= 5);
        assert!(stats.batch_frames > 0 && stats.batch_frames <= 20);
        assert_eq!(stats.per_sentence_frames.len(), 5);
        assert!(!para_pcm.is_empty());
        assert!(para_pcm.iter().all(|v| v.is_finite()));

        // Also stream the 5-sentence paragraph through VoicePipeline::synthesize_stream
        let mut para_stream = pipeline
            .synthesize_stream(
                SynthesisRequest {
                    text: para_text.into(),
                    voice_id: "zh_narrator_calm".into(),
                    speech_rate: 1.0,
                },
                CancelToken::new(),
                ThermalLevel::None,
            )
            .expect("open paragraph stream");
        let mut para_bytes = 0usize;
        while let Some(meta) = para_stream.read_pcm_into(&mut buf).expect("read para ok") {
            para_bytes += meta.bytes_written as usize;
            if meta.is_final {
                break;
            }
        }
        assert!(para_bytes > 0, "expected non-zero paragraph stream PCM");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
