//! Vox streaming orchestration. AR and AudioVAE own independent thread pools.
//! The bounded patch channel preserves ordering across sentence boundaries.
use std::path::PathBuf;

use super::audio_vae_encoder::AudioVaeEncoder;
use super::*;
use crate::ref_audio::preprocess_reference_pcm16;
use crate::runtime::subgraph::{
    parse_android_staged_manifest, resolve_voxcpm_accel_bundle, AccelBackendHealth,
    HtpOffloadConfig,
};
use crate::voice_store::{
    decode_bbvoice, default_preview_text_for_lang, delete_bbvoice, generate_custom_voice_id,
    is_valid_custom_voice_id, load_all_bbvoices, now_epoch_ms, sanitize_voice_display_name,
    save_bbvoice_atomic, StoredVoiceMeta, StoredVoiceRecord, MAX_CUSTOM_VOICES, VOICE_ARCH_VOXCPM2,
};

/// Load-time telemetry for `VoxCpm15Pipeline`.
#[derive(Debug, Clone)]
pub struct VoxCpmLoadStats {
    pub open_ms: f64,
    pub repack_ms: f64,
    pub repack_cache_hit: bool,
    pub dims: VoxCpm15Dims,
}

/// Maximum bounded Full-NPU session re-initializations for `npu_only` slim bundles
/// (which strip CPU fallback weights and therefore cannot degrade to `CpuOnly`).
const MAX_NPU_ONLY_REINITS: usize = 2;

// Keep validated views tied to the lifetime of both mappings plus the resident's
// matched accelerator health latch (atomically swapped together on recovery).
self_cell::self_cell! {
    struct PreparedVox {
        owner: (Arc<QttsContainer>, Arc<RepackCache>, Arc<AccelBackendHealth>),
        #[covariant]
        dependent: VoxCpm15Engine,
    }
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PreparedVox>();
};

/// Production `VoxCPM 1.5` pipeline implementing the unified `VoicePipeline` trait.
///
/// Serves the frozen `24 kHz` `voice-contract` C-ABI via stateful `44.1 kHz -> 24 kHz`
/// windowed-sinc resampling while running AR+LocDiT on Perf cores and causal AudioVAE on Prime cores.
pub struct VoxCpm15Pipeline {
    decoder_factory: Option<DecoderFactory<[f32]>>,
    prepared: Arc<std::sync::RwLock<Arc<PreparedVox>>>,
    npu_only: bool,
    cache_dir: PathBuf,
    htp_cfg: HtpOffloadConfig,
    staged_backends: Option<Vec<(String, PathBuf)>>,
    npu_reinit_attempts: Arc<std::sync::atomic::AtomicUsize>,
    htp_perf_hint: PerfHint,
    vocoder_precision: VocoderPrecision,
    thermal_status: Option<Arc<AtomicU8>>,
    shared: Arc<VoxCpmSharedCache>,
    profile: DeviceProfile,
    voices: Vec<VoiceInfo>,
    has_audio_encoder: bool,
    voices_dir: std::sync::RwLock<Option<PathBuf>>,
    custom_voices: std::sync::RwLock<Vec<StoredVoiceMeta>>,
    custom_voice_lock: std::sync::Mutex<()>,
    pub load_stats: VoxCpmLoadStats,
}

impl VoxCpm15Pipeline {
    /// Replace AudioVAE for new Rust streams. Input is time-major latent vectors.
    /// Return native-rate mono samples before resampling or time scaling.
    pub fn with_decoder_factory(mut self, factory: DecoderFactory<[f32]>) -> Self {
        self.decoder_factory = Some(factory);
        self
    }

    /// Subscribe service streams to thermal changes. Standalone callers retain their snapshot.
    pub fn with_thermal_status(mut self, status: Arc<AtomicU8>) -> Self {
        self.thermal_status = Some(status);
        self
    }

    pub fn load(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::load_with_config(source, cache_dir, profile, &ModelLoadConfig::default())
    }

    pub fn load_with_config(
        source: &ModelSource,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        let t_open = Instant::now();
        let container = Arc::new(QttsContainer::open(source)?);
        let open_ms = t_open.elapsed().as_secs_f64() * 1000.0;
        Self::from_container_with_open_ms(container, open_ms, cache_dir, profile, config)
    }

    pub fn from_container(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
    ) -> Result<Self, TtsError> {
        Self::from_container_with_config(container, cache_dir, profile, &ModelLoadConfig::default())
    }

    pub fn from_container_with_config(
        container: Arc<QttsContainer>,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        Self::from_container_with_open_ms(container, 0.0, cache_dir, profile, config)
    }

    fn from_container_with_open_ms(
        container: Arc<QttsContainer>,
        open_ms: f64,
        cache_dir: &Path,
        profile: DeviceProfile,
        config: &ModelLoadConfig,
    ) -> Result<Self, TtsError> {
        let t_repack = Instant::now();
        let repack = Arc::new(container.open_or_build_repack_cache(cache_dir, profile.isa_tier)?);
        let repack_ms = t_repack.elapsed().as_secs_f64() * 1000.0;
        let repack_cache_hit = repack.was_cache_hit();

        // Eagerly parse 73K-vocab tokenizer ONCE and validate all tensors so broken bundles fail fast.
        let shared = Arc::new(VoxCpmSharedCache::from_qtts(&container)?);

        // Opt-in accelerator plugin path:
        // - Explicit `config.htp.plugin_dir` (CLI / host tests) uses flat `cache_dir`.
        // - Android auto-discovery (`plugin_dir.is_none()`) is strictly gated on a committed
        //   `.accel_staged_manifest` inside `cache_dir`; if missing, incomplete, or in
        //   `cpu_fallback/`, zero `dlopen`/`probe` is executed (staying cleanly on `CpuOnly`).
        let dims_preview = VoxCpm15Dims::from_qtts(&container)?;
        let vocoder_precision = config.vocoder_precision.unwrap_or(VocoderPrecision::Auto);
        let mut htp_cfg = config.htp.clone();
        let mut staged_backends: Option<Vec<(String, std::path::PathBuf)>> = None;
        if htp_cfg.plugin_dir.is_none() {
            if let Some(backends) = parse_android_staged_manifest(cache_dir) {
                htp_cfg.plugin_dir = voice_hal::plugin_abi::discover_sibling_plugin_dir();
                staged_backends = Some(backends);
            }
        }
        // Declarative asset-driven Batch=4 activation (only when `enable_batch4` is `None`/Auto;
        // explicit `Some(false)` is never overridden).
        if htp_cfg.enable_batch4.is_none()
            && crate::runtime::subgraph::resolve_batch4_intent(
                htp_cfg.enable_batch4,
                cache_dir,
                dims_preview.is_v2,
            )
        {
            crate::diagnostics::log(|| {
                "[voice-hetero] Detected staged voxcpm2.locdit.b4 -> attempting Hybrid B=4 profile"
                    .into()
            });
        }
        let htp_perf_hint = htp_cfg.initial_perf_hint;
        let htp_bundle = if dims_preview.is_v2 {
            resolve_voxcpm_accel_bundle(
                &profile,
                cache_dir,
                container.model_fingerprint,
                true,
                dims_preview.dit_mean_mode,
                &htp_cfg,
                staged_backends.as_deref(),
            )
        } else {
            VoxCpmHtpBundle::cpu_only()
        };
        let npu_only = container
            .metadata
            .model_config
            .get("npu_only")
            .and_then(|v| v.as_bool())
            == Some(true);
        let htp_health = Arc::clone(&htp_bundle.health);
        let has_audio_encoder =
            dims_preview.is_v2 && AudioVaeEncoder::has_encoder_weights(&container);
        let mut voices = container.voices();
        let prepared = PreparedVox::try_new(
            (container, repack, htp_health),
            |(model, cache, _)| {
                VoxCpm15Engine::load_with_bundle_and_precision(
                    model,
                    cache,
                    profile.isa_tier,
                    &shared,
                    &htp_bundle,
                    vocoder_precision,
                )
            },
        )?;
        let dims = prepared.borrow_dependent().dims.clone();
        if voices.is_empty() {
            let display_name = if dims.is_v2 {
                "VoxCPM2 默认音色 (48kHz)"
            } else {
                "VoxCPM 1.5 默认音色 (44.1kHz)"
            };
            voices.push(VoiceInfo {
                voice_id: "voxcpm_default".into(),
                display_name: display_name.into(),
                language_tag: "zh-CN".into(),
                preview_text: "夜色如墨，风穿过青石长街，远处的灯笼在雨雾里轻轻摇晃。".into(),
            });
        }
        let load_stats = VoxCpmLoadStats {
            open_ms,
            repack_ms,
            repack_cache_hit,
            dims,
        };

        Ok(Self {
            decoder_factory: None,
            prepared: Arc::new(std::sync::RwLock::new(Arc::new(prepared))),
            npu_only,
            cache_dir: cache_dir.to_path_buf(),
            htp_cfg,
            staged_backends,
            npu_reinit_attempts: Arc::new(std::sync::atomic::AtomicUsize::new(0)),
            htp_perf_hint,
            vocoder_precision,
            thermal_status: None,
            shared,
            profile,
            voices,
            has_audio_encoder,
            voices_dir: std::sync::RwLock::new(None),
            custom_voices: std::sync::RwLock::new(Vec::new()),
            custom_voice_lock: std::sync::Mutex::new(()),
            load_stats,
        })
    }
}

fn has_ascii_word(lower: &str, word: &str) -> bool {
    lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'')
        .any(|tok| tok == word)
}

fn has_ascii_phrase(lower: &str, w1: &str, w2: &str) -> bool {
    let mut prev: Option<&str> = None;
    for tok in lower
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '\'')
        .filter(|t| !t.is_empty())
    {
        if prev == Some(w1) && tok == w2 {
            return true;
        }
        prev = Some(tok);
    }
    false
}

/// Compute the effective speed multiplier used to tighten inter-sentence pauses.
///
/// - Only infers pause tightening from `control_prompt` on VoxCPM2 when `speech_rate` is near
///   native `1.0x` (`(speech_rate - 1.0).abs() < 0.05`) so explicit slow (`0.8x`) or fast
///   (`1.5x`) rates are never overridden.
/// - Skips inference when negation or slow cues (`不快`, `不要加快`, `别加快`, `慢`, `缓`,
///   `not`, `don't`, `never`, `no`, `without`, `slow`, etc.) appear, checks mild/brisk cues
///   (`slightly faster`, `语速偏快`, `轻快`, `brisk`) BEFORE strong fast cues (`语速很快`,
///   `语速极快`, `紧凑`, `fast`), and matches ASCII words/phrases cleanly.
pub(crate) fn effective_pause_scale_rate(
    speech_rate: f32,
    is_v2: bool,
    control_prompt: Option<&str>,
) -> f32 {
    if !speech_rate.is_finite() || !is_v2 || (speech_rate - 1.0).abs() >= 0.05 {
        return speech_rate;
    }
    let Some(ctrl) = control_prompt.map(str::trim).filter(|s| !s.is_empty()) else {
        return speech_rate;
    };
    let lower = ctrl.to_ascii_lowercase();

    // Reject negation or slow/gentle cues first so negated or slow prompts never tighten pauses.
    if ctrl.contains("不快")
        || ctrl.contains("不要快")
        || ctrl.contains("别快")
        || ctrl.contains("不要加快")
        || ctrl.contains("别加快")
        || ctrl.contains("别太快")
        || ctrl.contains("不太快")
        || ctrl.contains("不要太快")
        || ctrl.contains("不急")
        || ctrl.contains("慢")
        || ctrl.contains("缓")
        || ctrl.contains("舒缓")
        || ctrl.contains("轻柔")
        || ctrl.contains("柔和")
        || has_ascii_word(&lower, "not")
        || has_ascii_word(&lower, "don't")
        || has_ascii_word(&lower, "dont")
        || has_ascii_word(&lower, "never")
        || has_ascii_word(&lower, "no")
        || has_ascii_word(&lower, "without")
        || has_ascii_word(&lower, "slow")
        || has_ascii_word(&lower, "slower")
        || has_ascii_word(&lower, "slowly")
    {
        return speech_rate;
    }

    // Check mild/brisk cues BEFORE fast cues (so `"slightly faster"` -> 1.15, not 1.30).
    if ctrl.contains("语速偏快")
        || ctrl.contains("略快")
        || ctrl.contains("轻快")
        || ctrl.contains("稍快")
        || ctrl.contains("加快")
        || has_ascii_phrase(&lower, "slightly", "faster")
        || has_ascii_phrase(&lower, "slightly", "fast")
        || has_ascii_word(&lower, "brisk")
        || has_ascii_word(&lower, "faster")
        || has_ascii_word(&lower, "quick")
    {
        return 1.15;
    }

    // Strong fast-pace cues (~1.30x pause tightening).
    if ctrl.contains("语速很快")
        || ctrl.contains("语速极快")
        || ctrl.contains("紧凑")
        || ctrl.contains("飞快")
        || has_ascii_word(&lower, "fast_crisp")
        || has_ascii_phrase(&lower, "very", "fast")
        || has_ascii_word(&lower, "fast")
    {
        return 1.30;
    }

    speech_rate
}

fn send_item_cancellable(tx: &StreamSender, item: StreamItem, cancel: &CancelToken) -> bool {
    tx.send(item, cancel).is_ok()
}

/// Synchronously validate `voice_id` and snapshot its current `VoxCpmVoicePrompt` while holding
/// `custom_voices` (preserving the `custom_voices -> shared.prompts` lock order).
///
/// If `voice_id` is a custom voice ID whose prompt is missing (e.g. concurrently deleted or
/// unloaded), returns `Err(TtsError::UnknownVoice)` instead of synthesizing a random speaker.
fn snapshot_voice_prompt(
    builtin_voices: &[VoiceInfo],
    custom_voices: &std::sync::RwLock<Vec<StoredVoiceMeta>>,
    shared: &VoxCpmSharedCache,
    voice_id: &str,
    explicit_style_control: Option<&str>,
) -> Result<(String, Option<(u64, VoxCpmVoicePrompt)>), TtsError> {
    let is_custom = is_valid_custom_voice_id(voice_id);
    let cache_key = prompt_cache_key(voice_id, is_custom, explicit_style_control);
    if !is_custom && builtin_voices.iter().any(|voice| voice.voice_id == voice_id) {
        let prompt = shared.get_prompt_snapshot(&cache_key);
        return Ok((cache_key, prompt));
    }
    let customs = custom_voices.read().unwrap_or_else(|e| e.into_inner());
    let exists = customs.iter().any(|voice| voice.voice_id == voice_id)
        || builtin_voices.iter().any(|voice| voice.voice_id == voice_id);
    if !exists {
        return Err(TtsError::UnknownVoice(voice_id.to_owned()));
    }
    let prompt = shared.get_prompt_snapshot(&cache_key);
    if is_custom && prompt.is_none() {
        return Err(TtsError::UnknownVoice(voice_id.to_owned()));
    }
    Ok((cache_key, prompt))
}

impl VoicePipeline for VoxCpm15Pipeline {
    fn pipeline_name(&self) -> &'static str {
        if self.load_stats.dims.is_v2 {
            "voxcpm2-48khz-kleidiai"
        } else {
            "voxcpm-1.5-44khz-kleidiai"
        }
    }

    fn list_voices(&self) -> Vec<VoiceInfo> {
        let mut out = self.voices.clone();
        let customs = self.custom_voices.read().unwrap_or_else(|e| e.into_inner());
        for meta in customs.iter() {
            out.push(VoiceInfo {
                voice_id: meta.voice_id.clone(),
                display_name: meta.display_name.clone(),
                language_tag: meta.language_tag.clone(),
                preview_text: meta.preview_text.clone(),
            });
        }
        out
    }

    fn supports_style_control(&self) -> bool {
        self.load_stats.dims.is_v2
    }

    fn supports_voice_cloning(&self) -> bool {
        self.has_audio_encoder
    }

    fn set_voices_dir(&self, dir: &Path) -> Result<(), TtsError> {
        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        std::fs::create_dir_all(dir)
            .map_err(|e| TtsError::Internal(format!("create voices dir failed: {e}")))?;
        *self.voices_dir.write().unwrap_or_else(|e| e.into_inner()) = Some(dir.to_path_buf());

        if !self.load_stats.dims.is_v2 {
            return Ok(());
        }
        let loaded = load_all_bbvoices(
            dir,
            VOICE_ARCH_VOXCPM2,
            self.load_stats.dims.patch_size,
            self.load_stats.dims.feat_dim,
        );
        let mut customs = self
            .custom_voices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        // Purge previously loaded custom voice prompts before replacing from the new directory.
        for old in customs.iter() {
            self.shared.remove_prompt(&old.voice_id);
        }
        customs.clear();
        for rec in loaded {
            if self.voices.iter().any(|v| v.voice_id == rec.meta.voice_id) {
                continue;
            }
            if customs.len() >= MAX_CUSTOM_VOICES {
                break;
            }
            self.shared.set_prompt(
                &rec.meta.voice_id,
                VoxCpmVoicePrompt {
                    prompt_text: String::new(),
                    prompt_patches: rec.prompt_patches,
                    cached_feat_embeds: None,
                },
            );
            customs.push(rec.meta);
        }
        Ok(())
    }

    fn list_custom_voices(&self) -> Vec<StoredVoiceMeta> {
        self.custom_voices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    fn create_voice_from_pcm(
        &self,
        display_name: &str,
        pcm_i16: &[i16],
        sample_rate: u32,
        language_tag: Option<&str>,
        cancel: &CancelToken,
    ) -> Result<StoredVoiceMeta, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !self.has_audio_encoder {
            return Err(TtsError::InvalidModel(
                "active VoxCPM model does not bundle AudioVAE encoder weights".into(),
            ));
        }
        let clean_name = sanitize_voice_display_name(display_name)
            .ok_or_else(|| TtsError::InvalidArgument("display_name must not be empty".into()))?;

        // Fail fast before heavy encoding if store is already at capacity.
        if self
            .custom_voices
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .len()
            >= MAX_CUSTOM_VOICES
        {
            return Err(TtsError::InvalidArgument(format!(
                "maximum custom voices ({MAX_CUSTOM_VOICES}) reached; delete one before creating another"
            )));
        }

        let dims = &self.load_stats.dims;
        let patch_samples = dims.patch_size * dims.encoder_hop_length;
        let (clean_pcm, ref_stats) = preprocess_reference_pcm16(
            pcm_i16,
            sample_rate,
            dims.encode_sample_rate,
            patch_samples,
            super::VOXCPM2_REF_PREFIX_MAX_PATCHES,
        )?;
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // Lazily bind AudioVAE V2 Encoder against the already-mmap'd `.qtts` container, encode on
        // Perf cores, and drop immediately afterward (0 residual RSS during steady-state playback).
        let container = {
            let cur = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            Arc::clone(&cur.borrow_owner().0)
        };
        let t_enc = Instant::now();
        let encoder = AudioVaeEncoder::load(&container, dims)?;
        let ar_threads = self
            .profile
            .cooperative_mask(true)
            .len()
            .clamp(1, 4);
        let pool = ClusterThreadPool::for_role(&self.profile, ClusterRole::PerfSteady, Some(ar_threads));
        let mut patches = encoder.encode_patches(&pool, &clean_pcm, dims.patch_size, cancel)?;
        drop(pool);
        drop(encoder);
        let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;
        if patches.len() < crate::ref_audio::MIN_REF_PATCHES {
            return Err(TtsError::InvalidArgument(
                "encoded reference audio produced too few acoustic patches".into(),
            ));
        }
        crate::voice_store::canonicalize_patches_f16(&mut patches);
        crate::diagnostics::log(|| {
            format!(
                "stage=voice_enroll patches={} in={:.2}s trimmed={:.2}s out={:.2}s gain={:.2} enc_ms={:.1}",
                patches.len(),
                ref_stats.input_secs,
                ref_stats.trimmed_secs,
                ref_stats.output_secs,
                ref_stats.gain_applied,
                enc_ms,
            )
        });

        let lang = language_tag
            .map(str::trim)
            .filter(|s| !s.is_empty() && s.len() <= 16 && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
            .unwrap_or("zh-CN")
            .to_owned();
        let preview_text = default_preview_text_for_lang(&lang);

        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let mut customs = self
            .custom_voices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        if customs.len() >= MAX_CUSTOM_VOICES {
            return Err(TtsError::InvalidArgument(format!(
                "maximum custom voices ({MAX_CUSTOM_VOICES}) reached"
            )));
        }
        let voices_dir_guard = self.voices_dir.read().unwrap_or_else(|e| e.into_inner());
        // Generate & deduplicate voice_id under custom_voice_lock so backward clock jumps
        // across restarts can never collide with an existing custom voice in RAM or on disk.
        let mut voice_id = generate_custom_voice_id();
        while customs.iter().any(|v| v.voice_id == voice_id)
            || self.voices.iter().any(|v| v.voice_id == voice_id)
            || voices_dir_guard
                .as_ref()
                .is_some_and(|dir| dir.join(format!("{voice_id}.bbvoice")).exists())
        {
            voice_id = generate_custom_voice_id();
        }
        let meta = StoredVoiceMeta {
            voice_id: voice_id.clone(),
            display_name: clean_name,
            language_tag: lang,
            preview_text,
            created_at_ms: now_epoch_ms(),
        };
        let record = StoredVoiceRecord {
            meta: meta.clone(),
            arch_tag: VOICE_ARCH_VOXCPM2,
            patch_size: dims.patch_size,
            feat_dim: dims.feat_dim,
            prompt_patches: patches.clone(),
        };
        if let Some(dir) = voices_dir_guard.as_ref() {
            save_bbvoice_atomic(dir, &record)?;
        }
        drop(voices_dir_guard);
        self.shared.set_prompt(
            &voice_id,
            VoxCpmVoicePrompt {
                prompt_text: String::new(),
                prompt_patches: patches,
                cached_feat_embeds: None,
            },
        );
        customs.push(meta.clone());
        Ok(meta)
    }

    fn delete_custom_voice(&self, voice_id: &str) -> Result<bool, TtsError> {
        if !is_valid_custom_voice_id(voice_id) {
            return Err(TtsError::InvalidArgument(format!(
                "cannot delete non-custom voice_id: {voice_id}"
            )));
        }
        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut customs = self
            .custom_voices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        // Delete on disk BEFORE mutating in-memory state so I/O failures never cause memory/disk divergence.
        let removed_disk = if let Some(dir) = self
            .voices_dir
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            delete_bbvoice(dir, voice_id)?
        } else {
            false
        };
        let before = customs.len();
        customs.retain(|v| v.voice_id != voice_id);
        let removed_mem = customs.len() != before;
        self.shared.remove_prompt(voice_id);
        Ok(removed_mem || removed_disk)
    }

    fn rename_custom_voice(
        &self,
        voice_id: &str,
        display_name: &str,
    ) -> Result<StoredVoiceMeta, TtsError> {
        if !is_valid_custom_voice_id(voice_id) {
            return Err(TtsError::InvalidArgument(format!(
                "cannot rename non-custom voice_id: {voice_id}"
            )));
        }
        let clean_name = sanitize_voice_display_name(display_name)
            .ok_or_else(|| TtsError::InvalidArgument("display_name must not be empty".into()))?;
        let _guard = self
            .custom_voice_lock
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut customs = self
            .custom_voices
            .write()
            .unwrap_or_else(|e| e.into_inner());
        let Some(entry) = customs.iter_mut().find(|v| v.voice_id == voice_id) else {
            return Err(TtsError::UnknownVoice(voice_id.to_owned()));
        };
        let mut updated_meta = entry.clone();
        updated_meta.display_name = clean_name;

        if let Some(dir) = self
            .voices_dir
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let path = dir.join(format!("{voice_id}.bbvoice"));
            let bytes = crate::voice_store::read_bbvoice_bounded(&path)?;
            let mut rec = decode_bbvoice(&bytes)?;
            rec.meta.display_name = updated_meta.display_name.clone();
            save_bbvoice_atomic(dir, &rec)?;
        }
        *entry = updated_meta.clone();
        Ok(updated_meta)
    }

    fn is_htp_active(&self) -> bool {
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        if guard.borrow_owner().2.is_poisoned() {
            return false;
        }
        guard
            .borrow_dependent()
            .execution_profile()
            .offloads_loc_dit()
    }

    fn supports_batch4(&self) -> bool {
        if !self.load_stats.dims.is_v2 {
            return false;
        }
        let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
        if guard.borrow_owner().2.is_poisoned() {
            return false;
        }
        let eng = guard.borrow_dependent();
        eng.has_loc_dit_b4() && !eng.execution_profile().offloads_lm()
    }

    fn synthesize_stream(
        &self,
        req: SynthesisRequest,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_control(req, None, cancel, thermal)
    }

    fn synthesize_stream_with_control(
        &self,
        req: SynthesisRequest,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        self.synthesize_stream_with_intent(
            req,
            ProsodyControlIntent::ManualOverride(control_prompt),
            None,
            cancel,
            thermal,
        )
    }

    fn synthesize_stream_with_intent(
        &self,
        req: SynthesisRequest,
        intent: ProsodyControlIntent,
        prosody: Option<Arc<dyn ProsodyResolver>>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn PcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let text = req.text.trim().to_owned();
        if text.is_empty() {
            return Err(TtsError::InvalidArgument("text must not be empty".into()));
        }

        let (fallback_control, active_prosody) = match intent {
            ProsodyControlIntent::ManualOverride(c) => (
                if self.load_stats.dims.is_v2 {
                    c.as_deref().and_then(crate::style::sanitize_control_prompt)
                } else {
                    None
                },
                None,
            ),
            ProsodyControlIntent::FollowSettings { fallback_control } => (
                if self.load_stats.dims.is_v2 {
                    fallback_control
                        .as_deref()
                        .and_then(crate::style::sanitize_control_prompt)
                } else {
                    None
                },
                if self.load_stats.dims.is_v2 {
                    prosody
                } else {
                    None
                },
            ),
        };
        static STREAM_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let stream_id = STREAM_SEQ.fetch_add(1, Ordering::Relaxed);
        let speech_rate = req.clamped_rate();
        let voice_id = req.voice_id;
        let is_custom_voice = is_valid_custom_voice_id(&voice_id);
        let (prompt_key, initial_prompt) = snapshot_voice_prompt(
            &self.voices,
            &self.custom_voices,
            &self.shared,
            &voice_id,
            fallback_control.as_deref(),
        )?;
        let decoder_factory = self.decoder_factory.clone();
        let prepared = Arc::clone(&self.prepared);
        let npu_only = self.npu_only;
        let cache_dir = self.cache_dir.clone();
        let htp_cfg = self.htp_cfg.clone();
        let staged_backends = self.staged_backends.clone();
        let npu_reinit_attempts = Arc::clone(&self.npu_reinit_attempts);
        let htp_perf_hint = self.htp_perf_hint;
        let vocoder_precision = self.vocoder_precision;
        let shared = Arc::clone(&self.shared);
        let profile = self.profile.clone();
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));
        let cancel_worker = cancel.clone();

        // Full-NPU LM handles own a single stateful KV cache; enforce exclusive admission
        // synchronously before spawning workers so contending streams fail fast instead of
        // blocking behind a slow consumer.
        let max_concurrent = {
            let guard = self.prepared.read().unwrap_or_else(|e| e.into_inner());
            let (_, _, health) = guard.borrow_owner();
            if guard.borrow_dependent().execution_profile().offloads_lm()
                && (!health.is_poisoned() || npu_only)
            {
                1
            } else {
                2
            }
        };
        let permit = WorkerPermit::acquire_with_cap(&status, max_concurrent)?;
        let (tx, rx) = mpsc::sync_channel::<StreamItem>(STREAM_CHANNEL_CAPACITY);
        let tx = StreamSender::new(tx);
        let budget = tx.budget();

        let worker = std::thread::Builder::new()
            .name("voxcpm15-synth".into())
            .spawn(move || {
                let _permit = permit;
                if cancel_worker.is_cancelled() {
                    return;
                }
                let bind_start = Instant::now();
                let (resident, reused) = match crate::runtime::subgraph::recover_resident_if_needed(
                    &prepared,
                    |cur| {
                        let (_, _, health) = cur.borrow_owner();
                        health.is_poisoned()
                            && (npu_only
                                || cur.borrow_dependent().execution_profile().offloads_loc_dit())
                    },
                    |cur| {
                        let (container, repack, _) = cur.borrow_owner();
                        if npu_only {
                            let attempt = npu_reinit_attempts.fetch_add(1, Ordering::AcqRel);
                            if attempt >= MAX_NPU_ONLY_REINITS {
                                return Err(TtsError::InvalidModel(format!(
                                    "NPU-only slim VoxCPM2 exceeded bounded NPU recovery attempts ({MAX_NPU_ONLY_REINITS})"
                                )));
                            }
                            crate::diagnostics::log(|| {
                                format!(
                                    "[voice-hetero] NPU-only slim bundle poisoned; attempting bounded Full-NPU re-init ({}/{MAX_NPU_ONLY_REINITS})",
                                    attempt + 1
                                )
                            });
                            let fresh_bundle = resolve_voxcpm_accel_bundle(
                                &profile,
                                &cache_dir,
                                container.model_fingerprint,
                                true,
                                cur.borrow_dependent().dims.dit_mean_mode,
                                &htp_cfg,
                                staged_backends.as_deref(),
                            );
                            let fresh_health = Arc::clone(&fresh_bundle.health);
                            PreparedVox::try_new(
                                (Arc::clone(container), Arc::clone(repack), fresh_health),
                                |(model, cache, _)| {
                                    VoxCpm15Engine::load_with_bundle_and_precision(
                                        model,
                                        cache,
                                        profile.isa_tier,
                                        &shared,
                                        &fresh_bundle,
                                        vocoder_precision,
                                    )
                                },
                            )
                        } else {
                            crate::diagnostics::log(|| {
                                "[voice-hetero] accelerator backend poisoned on prior request; recovering resident engine onto CpuOnly"
                                    .into()
                            });
                            let cpu_bundle = VoxCpmHtpBundle::cpu_only();
                            let cpu_health = Arc::clone(&cpu_bundle.health);
                            PreparedVox::try_new(
                                (Arc::clone(container), Arc::clone(repack), cpu_health),
                                |(model, cache, _)| {
                                    VoxCpm15Engine::load_with_bundle_and_precision(
                                        model,
                                        cache,
                                        profile.isa_tier,
                                        &shared,
                                        &cpu_bundle,
                                        vocoder_precision,
                                    )
                                },
                            )
                        }
                    },
                ) {
                    Ok(pair) => pair,
                    Err(e) => {
                        let _ = send_item_cancellable(
                            &tx,
                            StreamItem::Error(e),
                            &cancel_worker,
                        );
                        return;
                    }
                };
                let bind_us = bind_start.elapsed().as_micros();
                let eng = resident.borrow_dependent();
                let exec_profile = eng.execution_profile();
                let htp_offloaded = exec_profile.offloads_loc_dit();
                let lm_offloaded = exec_profile.offloads_lm();
                let level = || ThermalLevel::from(status.load(Ordering::Acquire));
                let select_ar = |lvl: ThermalLevel| {
                    if lm_offloaded {
                        // Full-NPU mode: base_lm + res_lm + LocDiT + LocEnc all execute on HTP;
                        // CPU only runs tiny scalar glue (FSQ/fusion/stop_head) -> 1 Perf thread,
                        // 0 worker threads, 0 spin barriers!
                        1
                    } else if htp_offloaded {
                        // With LocDiT/LocEnc offloaded to HTP NPU, CPU only runs memory-bound LM
                        // layers; cap to the HAL bandwidth sweet spot (<=4 Perf cores) for cool
                        // sustained audiobook playback.
                        crate::runtime::thermal::select_ar_threads_for_batch(&profile, lvl, 2)
                    } else {
                        crate::runtime::thermal::select_thermal_threads(&profile, lvl).0
                    }
                };
                let ar_threads = select_ar(level());
                let mut ar_pool = ClusterThreadPool::for_role(
                    &profile,
                    ClusterRole::PerfSteady,
                    Some(ar_threads),
                );
                // Pin caller thread (worker 0) to its exclusive slot `mask[0]` symmetrically with
                // workers `1..N-1` on `mask[1..N-1]`, preventing EAS from colliding worker 0 onto
                // a spinning worker core or migrating it onto high-watt Prime cores.
                let _ = ar_pool.pin_caller_slot();

                let mut voc_pool = if htp_offloaded {
                    // Keep AudioVAE on the sustained Perf cluster as well (single dedicated Perf
                    // core when available -> 0 worker threads, 0 spin barriers, 0 Prime core heat).
                    let perf_mask = profile.cooperative_mask(true);
                    let voc_cores = if perf_mask.len() > ar_pool.core_ids().len() {
                        vec![perf_mask[ar_pool.core_ids().len()]]
                    } else {
                        perf_mask.into_iter().take(1).collect()
                    };
                    ClusterThreadPool::with_cores(ClusterRole::PerfSteady, voc_cores)
                } else {
                    let (_, voc_threads) =
                        crate::runtime::thermal::select_thermal_threads(&profile, level());
                    ClusterThreadPool::for_role(
                        &profile,
                        ClusterRole::VocoderAsync,
                        Some(voc_threads),
                    )
                };

                let sentences =
                    StageTimer::new(Stage::Frontend, "cpu").measure(|| split_with_ranges(&text));
                crate::diagnostics::log(|| {
                    format!(
                        "stage=vox sentences={} reused={reused} bind_us={bind_us}",
                        sentences.len()
                    )
                });
                if sentences.is_empty() {
                    let _ = send_item_cancellable(&tx, StreamItem::Done, &cancel_worker);
                    return;
                }

                enum VocMsg {
                    SentenceStart { gain_db: f32 },
                    Patch(Vec<f32>),
                    SentenceBreak { pause_ms: u32, scale_rate: f32 },
                }

                let (patch_tx, patch_rx) =
                    mpsc::sync_channel::<VocMsg>(VOCODER_JOB_QUEUE_CAPACITY);
                let p_frames = eng.dims.patch_size;
                let native_sr = eng.dims.sample_rate;
                let failed = Arc::new(AtomicBool::new(false));
                let failed_voc = Arc::clone(&failed);
                let ar_done_flag = AtomicBool::new(false);

                let res = std::thread::scope(|s| {
                    let tx_voc = tx.clone();
                    let cancel_voc = cancel_worker.clone();
                    let audio_vae = &eng.audio_vae;
                    let factory = decoder_factory.as_ref();

                    let profile_ref = &profile;
                    let ar_done_ref = &ar_done_flag;
                    let voc_handle = s.spawn(move || -> Result<(), TtsError> {
                        let _ = voc_pool.pin_caller_slot();
                        let mut decoder = DecoderSession::new(
                            factory,
                            || Box::new(AudioVaeStage::new(audio_vae)),
                            audio_vae.hop_length,
                            Stage::AudioVae,
                        )?;
                        let mut resample = StageTimer::new(Stage::Resample, "cpu");
                        let mut sonic = StageTimer::new(Stage::Sonic, "cpu");
                        let mut send = StageTimer::new(Stage::PcmSend, "cpu");
                        let mut resampler =
                            StreamingResampler::new(native_sr, AUDIO_SAMPLE_RATE);
                        let mut trimmer = StreamingSilenceTrimmer::new(AUDIO_SAMPLE_RATE as usize);
                        let mut scaler = SonicStreamScaler::new(AUDIO_SAMPLE_RATE as usize);
                        let use_rate = (speech_rate - 1.0).abs() >= 1e-3;
                        let mut active_gain_db = 0.0f32;
                        let mut emitted_first = false;

                        let mut batch_buf: Vec<f32> = Vec::new();

                        let mut emit_24k = |samples_24k: &[f32], gain_db: f32| -> bool {
                            if samples_24k.is_empty() {
                                return true;
                            }
                            let mut bytes =
                                vec![0u8; samples_24k.len() * AUDIO_BYTES_PER_SAMPLE];
                            let n = f32_to_pcm16_le_with_gain_limit(samples_24k, gain_db, &mut bytes);
                            bytes.truncate(n);
                            send.measure(|| {
                                send_item_cancellable(
                                    &tx_voc,
                                    StreamItem::PcmBytes(bytes),
                                    &cancel_voc,
                                )
                            })
                        };

                        let flush_tail =
                            |resampler: &mut StreamingResampler,
                             resample: &mut StageTimer,
                             trimmer: &mut StreamingSilenceTrimmer,
                             scaler: &mut SonicStreamScaler,
                             sonic: &mut StageTimer,
                             gain_db: f32,
                             emit_24k: &mut dyn FnMut(&[f32], f32) -> bool|
                             -> bool {
                                let tail_24k = resample.measure(|| resampler.push(&[], true));
                                let mut trimmed_tail = trimmer.push(&tail_24k);
                                trimmed_tail.extend_from_slice(&trimmer.flush());
                                let out_tail = if use_rate {
                                    let mut s = sonic.measure(|| scaler.push(&trimmed_tail, speech_rate));
                                    s.extend_from_slice(&sonic.measure(|| scaler.flush(speech_rate)));
                                    s
                                } else {
                                    trimmed_tail
                                };
                                emit_24k(&out_tail, gain_db)
                            };

                        while let Ok(msg) = patch_rx.recv() {
                            if cancel_voc.is_cancelled() || failed_voc.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                            let mut break_pause: Option<(u32, f32)> = None;
                            let mut next_gain_db: Option<f32> = None;
                            match msg {
                                VocMsg::SentenceStart { gain_db } => {
                                    active_gain_db = gain_db;
                                    continue;
                                }
                                VocMsg::SentenceBreak {
                                    pause_ms,
                                    scale_rate,
                                } => {
                                    break_pause = Some((pause_ms, scale_rate));
                                }
                                VocMsg::Patch(patch) => {
                                    batch_buf.clear();
                                    batch_buf.extend_from_slice(&patch);
                                    let mut batched_patches = 1usize;
                                    if emitted_first {
                                        while batched_patches < 4 {
                                            match patch_rx.try_recv() {
                                                Ok(VocMsg::Patch(next_p)) => {
                                                    batch_buf.extend_from_slice(&next_p);
                                                    batched_patches += 1;
                                                }
                                                Ok(VocMsg::SentenceBreak {
                                                    pause_ms,
                                                    scale_rate,
                                                }) => {
                                                    break_pause = Some((pause_ms, scale_rate));
                                                    break;
                                                }
                                                Ok(VocMsg::SentenceStart { gain_db }) => {
                                                    next_gain_db = Some(gain_db);
                                                    break;
                                                }
                                                Err(_) => break,
                                            }
                                        }
                                    }
                                    if !htp_offloaded {
                                        crate::runtime::thermal::refresh_vocoder_pool(
                                            &mut voc_pool,
                                            profile_ref,
                                            level(),
                                            ar_done_ref.load(Ordering::Acquire),
                                            true,
                                            None,
                                        );
                                    }
                                    let pcm_44k = decoder.decode(
                                        &batch_buf,
                                        batched_patches * p_frames,
                                        &voc_pool,
                                        &cancel_voc,
                                    )?;
                                    let pcm_24k = resample.measure(|| resampler.push(&pcm_44k, false));
                                    let trimmed_24k = trimmer.push(&pcm_24k);
                                    let out_24k = if use_rate {
                                        sonic.measure(|| scaler.push(&trimmed_24k, speech_rate))
                                    } else {
                                        trimmed_24k
                                    };
                                    if !emit_24k(&out_24k, active_gain_db) {
                                        return Err(TtsError::Cancelled);
                                    }
                                    emitted_first = true;
                                }
                            }
                            if let Some((pause_ms, scale_rate)) = break_pause {
                                let clamped_ms = (pause_ms as usize).min(1500);
                                let scaled_ms = scale_pause_ms(clamped_ms, scale_rate);
                                let pause_samples = (AUDIO_SAMPLE_RATE as usize * scaled_ms) / 1000;
                                let silence = vec![0u8; pause_samples * AUDIO_BYTES_PER_SAMPLE];
                                if !flush_tail(
                                    &mut resampler,
                                    &mut resample,
                                    &mut trimmer,
                                    &mut scaler,
                                    &mut sonic,
                                    active_gain_db,
                                    &mut emit_24k,
                                ) || (!silence.is_empty()
                                    && !send_item_cancellable(
                                        &tx_voc,
                                        StreamItem::PcmBytes(silence),
                                        &cancel_voc,
                                    ))
                                {
                                    return Err(TtsError::Cancelled);
                                }
                                decoder.reset();
                                resampler = StreamingResampler::new(native_sr, AUDIO_SAMPLE_RATE);
                                trimmer.reset();
                                scaler.reset();
                                active_gain_db = 0.0;
                            }
                            if let Some(g) = next_gain_db {
                                active_gain_db = g;
                            }
                        }

                        let _ = flush_tail(
                            &mut resampler,
                            &mut resample,
                            &mut trimmer,
                            &mut scaler,
                            &mut sonic,
                            active_gain_db,
                            &mut emit_24k,
                        );
                        Ok(())
                    });

                    // Stream every sentence with persistent voice-locking prompt!
                    let mut ar_res: Result<(), TtsError> = Ok(());
                    let mut active_prompt = initial_prompt;
                    let mut prev_pause_ms = INTER_SENTENCE_PAUSE_MS as u32;
                    let mut prev_pause_scale_rate = speech_rate;

                    for (s_idx, sentence_obj) in sentences.iter().enumerate() {
                        if cancel_worker.is_cancelled() {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        if s_idx > 0
                            && patch_tx
                                .send(VocMsg::SentenceBreak {
                                    pause_ms: prev_pause_ms,
                                    scale_rate: prev_pause_scale_rate,
                                })
                                .is_err()
                        {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        let sentence = &sentence_obj.spoken;
                        let raw_slice = text.get(sentence_obj.source.clone()).unwrap_or(sentence);
                        let threads = select_ar(level());
                        if ar_pool.num_threads() != threads {
                            ar_pool = ClusterThreadPool::for_role(
                                &profile,
                                ClusterRole::PerfSteady,
                                Some(threads),
                            );
                            let _ = ar_pool.pin_caller_slot();
                        }
                        if active_prompt.is_none() && !is_custom_voice {
                            active_prompt = shared.get_prompt_snapshot(&prompt_key);
                        }
                        let perf_hint = if htp_offloaded && level() < ThermalLevel::Moderate {
                            htp_perf_hint
                        } else {
                            PerfHint::from_thermal(level())
                        };
                        // Lazily pre-encode `LocEnc` embeddings once for disk-loaded `.bbvoice`
                        // characters so all subsequent sentences skip `LocEnc` and hit KV cache.
                        if let Some((prompt_version, ref mut pr)) = active_prompt {
                            if pr.cached_feat_embeds.is_none() && !pr.prompt_patches.is_empty() {
                                match eng.preencode_prompt_patches(
                                    &ar_pool,
                                    &pr.prompt_patches,
                                    perf_hint,
                                    &cancel_worker,
                                ) {
                                    Ok(embeds) => {
                                        let _ = shared.set_prompt_embeds_if_present(
                                            &prompt_key,
                                            prompt_version,
                                            embeds.clone(),
                                        );
                                        pr.cached_feat_embeds = Some(embeds);
                                    }
                                    Err(err) => {
                                        ar_res = Err(err);
                                        break;
                                    }
                                }
                            }
                        }

                        // Resolve per-sentence prosody control:
                        // - With a locked voice anchor: AutoProsody (if active) or explicit fallback.
                        // - On cold start (no anchor yet): forward explicit user/role control for
                        //   VoxCPM2 Voice Design, while keeping AutoProsody gated on a locked anchor
                        //   so it never randomly skews the neutral base voice.
                        let (mut sent_control, sent_pause_ms, sent_gain_db, from_auto_prosody) =
                            if active_prompt.is_some() {
                                if let Some(resolver) = active_prosody.as_ref() {
                                    let req = ProsodyRequest {
                                        raw_text: raw_slice,
                                        spoken_text: sentence,
                                        stream_id,
                                        sentence_index: s_idx,
                                        thermal: level(),
                                        cancel: &cancel_worker,
                                        timeout_ms: 450,
                                    };
                                    if let Some(dec) = resolver.resolve(&req) {
                                        (
                                            dec.control_prompt
                                                .as_deref()
                                                .and_then(crate::style::sanitize_control_prompt),
                                            dec.pause_after_ms,
                                            dec.gain_db,
                                            true,
                                        )
                                    } else {
                                        (
                                            fallback_control.clone(),
                                            INTER_SENTENCE_PAUSE_MS as u32,
                                            0.0,
                                            false,
                                        )
                                    }
                                } else {
                                    (
                                        fallback_control.clone(),
                                        INTER_SENTENCE_PAUSE_MS as u32,
                                        0.0,
                                        false,
                                    )
                                }
                            } else {
                                (
                                    fallback_control.clone(),
                                    INTER_SENTENCE_PAUSE_MS as u32,
                                    0.0,
                                    false,
                                )
                            };

                        // Drop optional auto-prosody control tag when adding it would leave fewer
                        // than 64 HTP decode slots (never altering OFF or ManualOverride paths).
                        if from_auto_prosody && lm_offloaded {
                            const HTP_MAX_SEQ: usize = 256;
                            const MIN_HTP_DECODE_HEADROOM: usize = 64;
                            if let Some(ref ctrl) = sent_control {
                                let ref_patches = active_prompt
                                    .as_ref()
                                    .map_or(0, |(_, p)| p.prompt_patches.len());
                                let exact_prefill = eng.exact_controlled_prefill_len(
                                    ref_patches,
                                    sentence,
                                    ctrl,
                                );
                                if exact_prefill + MIN_HTP_DECODE_HEADROOM > HTP_MAX_SEQ {
                                    sent_control = None;
                                }
                            }
                        }
                        prev_pause_ms = sent_pause_ms;
                        prev_pause_scale_rate = effective_pause_scale_rate(
                            speech_rate,
                            eng.dims.is_v2,
                            sent_control.as_deref(),
                        );

                        // Intra-paragraph 1-sentence async lookahead while Full-NPU HTP synthesizes
                        // sentence `i`. Only prefetch when BOTH LocDiT and LM run on HTP so
                        // hybrid/CPU-fallback devices never contend with System 1 CPU threads.
                        if htp_offloaded && lm_offloaded {
                            if let (Some(resolver), Some(next_sent)) =
                                (active_prosody.as_ref(), sentences.get(s_idx + 1))
                            {
                                let next_raw = text
                                    .get(next_sent.source.clone())
                                    .unwrap_or(&next_sent.spoken);
                                let next_req = ProsodyRequest {
                                    raw_text: next_raw,
                                    spoken_text: &next_sent.spoken,
                                    stream_id,
                                    sentence_index: s_idx + 1,
                                    thermal: level(),
                                    cancel: &cancel_worker,
                                    timeout_ms: 450,
                                };
                                resolver.prefetch(&next_req);
                            }
                        }

                        if sent_gain_db.abs() >= 1e-3
                            && patch_tx
                                .send(VocMsg::SentenceStart {
                                    gain_db: sent_gain_db,
                                })
                                .is_err()
                        {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        let cfg = VoxCpmGenerateConfig {
                            text: sentence.clone(),
                            retry_badcase: false, // Streaming mode yields immediately
                            seed: 42u64.wrapping_add(s_idx as u64),
                            prompt: active_prompt.as_ref().map(|(_, p)| p.clone()),
                            perf_hint,
                            style_control: sent_control,
                            ..Default::default()
                        };
                        let mut captured_patches: Vec<Vec<f32>> = Vec::new();
                        let need_lock = active_prompt.is_none();
                        let step_res = eng.generate_latents_with_thermal(
                            &ar_pool,
                            &cfg,
                            &cancel_worker,
                            Some(&status),
                            |_idx, patch| {
                                if need_lock && captured_patches.len() <= 80 {
                                    captured_patches.push(patch.to_vec());
                                }
                                if patch_tx.send(VocMsg::Patch(patch.to_vec())).is_err() {
                                    return Err(TtsError::Cancelled);
                                }
                                Ok(())
                            },
                        );
                        match step_res {
                            Ok((_latents, stopped, _tok_n, _pre_ms, _ar_ms)) => {
                                // Lock the speaker timbre on the first cleanly finished sentence
                                // (6..=80 patches, ~1..12.8s) and pre-encode its `LocEnc` embeddings
                                // ONCE so ALL subsequent sentences & calls share 100% identical voice!
                                // VoxCPM2 slices `ref_patches` to `<= VOXCPM2_REF_PREFIX_MAX_PATCHES`,
                                // so long opening sentences still lock cleanly under HTP static KV.
                                let max_lock_patches = if lm_offloaded && !eng.dims.is_v2 { 36 } else { 80 };
                                if active_prompt.is_none()
                                    && !is_custom_voice
                                    && stopped
                                    && (6..=max_lock_patches).contains(&captured_patches.len())
                                {
                                    let preencode_perf_hint =
                                        if htp_offloaded && level() < ThermalLevel::Moderate {
                                            htp_perf_hint
                                        } else {
                                            PerfHint::from_thermal(level())
                                        };
                                    let ref_patches = if eng.dims.is_v2
                                        && captured_patches.len()
                                            > super::VOXCPM2_REF_PREFIX_MAX_PATCHES
                                    {
                                        captured_patches[..super::VOXCPM2_REF_PREFIX_MAX_PATCHES]
                                            .to_vec()
                                    } else {
                                        captured_patches
                                    };
                                    let cached_embeds = match eng.preencode_prompt_patches(
                                        &ar_pool,
                                        &ref_patches,
                                        preencode_perf_hint,
                                        &cancel_worker,
                                    ) {
                                        Ok(embeds) => Some(embeds),
                                        Err(err) => {
                                            ar_res = Err(err);
                                            break;
                                        }
                                    };
                                    let vp = VoxCpmVoicePrompt {
                                        // VoxCPM2 uses native `[103, ref_audio, 104]` reference-only
                                        // isolation and never needs to retain prior book text in RAM.
                                        prompt_text: if eng.dims.is_v2 {
                                            String::new()
                                        } else {
                                            sentence.clone()
                                        },
                                        prompt_patches: ref_patches,
                                        cached_feat_embeds: cached_embeds,
                                    };
                                    // Concurrent cold starts must adopt the same winning prompt.
                                    if let Some(published) = shared.publish_prompt(&prompt_key, vp)
                                    {
                                        active_prompt = Some(published);
                                    }
                                }
                            }
                            Err(e) => {
                                ar_res = Err(e);
                                break;
                            }
                        }
                    }
                    if ar_res.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    drop(ar_pool);
                    ar_done_ref.store(true, Ordering::Release);
                    drop(patch_tx);

                    let voc_res = voc_handle.join().unwrap_or_else(|_| {
                        Err(TtsError::Internal("AudioVAE thread panicked".into()))
                    });
                    match (ar_res, voc_res) {
                        (Err(TtsError::Cancelled), Err(err)) => Err(err),
                        (ar, voc) => ar.and(voc),
                    }
                });

                match res {
                    Ok(()) => {
                        let _ = send_item_cancellable(&tx, StreamItem::Done, &cancel_worker);
                    }
                    Err(e) => {
                        let _ = send_item_cancellable(&tx, StreamItem::Error(e), &cancel_worker);
                    }
                }
            })
            .map_err(|e| TtsError::Internal(format!("spawn voxcpm15 worker failed: {e}")))?;

        Ok(Box::new(
            WorkerPcmStream::new(rx, cancel, worker).with_budget(budget),
        ))
    }

    fn synthesize_batch_stream(
        &self,
        sentences: Vec<String>,
        voice_id: String,
        speech_rate: f32,
        control_prompt: Option<String>,
        cancel: CancelToken,
        thermal: ThermalLevel,
    ) -> Result<Box<dyn crate::BatchPcmStream>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !self.supports_batch4() {
            return Err(TtsError::InvalidArgument(
                "Hybrid B=4 not active on current VoxCPM2 profile".into(),
            ));
        }
        if !speech_rate.is_finite() {
            return Err(TtsError::InvalidArgument(
                "speech_rate must be finite".into(),
            ));
        }
        let speech_rate = speech_rate.clamp(0.5, 2.5);
        let style_control = control_prompt
            .as_deref()
            .and_then(crate::style::sanitize_control_prompt);
        let is_custom_voice = is_valid_custom_voice_id(&voice_id);
        let (prompt_key, initial_prompt) = snapshot_voice_prompt(
            &self.voices,
            &self.custom_voices,
            &self.shared,
            &voice_id,
            style_control.as_deref(),
        )?;
        let voice_preview_text = self
            .voices
            .iter()
            .find(|voice| voice.voice_id == voice_id)
            .map(|voice| voice.preview_text.clone())
            .unwrap_or_default();
        let prepared = Arc::clone(&self.prepared);
        let shared = Arc::clone(&self.shared);
        let profile = self.profile.clone();
        let decoder_factory = self.decoder_factory.clone();
        let htp_perf_hint = self.htp_perf_hint;
        let status = self
            .thermal_status
            .clone()
            .unwrap_or_else(|| Arc::new(AtomicU8::new(thermal as u8)));
        let permit = WorkerPermit::acquire_with_cap(&status, 1)?;
        let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(16);
        let cancel_worker = cancel.clone();

        let worker = std::thread::Builder::new()
            .name("voxcpm15-batch4".into())
            .spawn(move || {
                let _permit = permit;
                if cancel_worker.is_cancelled() {
                    let _ = send_batch_cancellable(
                        &tx,
                        BatchStreamItem::Error(TtsError::Cancelled),
                        &cancel_worker,
                    );
                    return;
                }
                if sentences.is_empty() {
                    let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    return;
                }

                // Preprocess & bound every input item through the shared text frontend so:
                // 1) empty/punctuation-only items emit 0 patches (never gibberish);
                // 2) oversized items are split into KV-safe segments mapped back to their caller index.
                let batch_plan = plan_batch_segments(&sentences);
                if batch_plan.segments.is_empty() {
                    for sentence_idx in 0..sentences.len() {
                        if !send_batch_cancellable(
                            &tx,
                            BatchStreamItem::Pcm {
                                sentence_idx: sentence_idx as u32,
                                bytes: Vec::new(),
                                sentence_done: true,
                            },
                            &cancel_worker,
                        ) {
                            return;
                        }
                    }
                    let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    return;
                }

                let resident = Arc::clone(&prepared.read().unwrap_or_else(|e| e.into_inner()));
                let eng = resident.borrow_dependent();
                let level = || ThermalLevel::from(status.load(Ordering::Acquire));

                let ar_threads =
                    crate::runtime::thermal::select_ar_threads_for_batch(&profile, level(), 4);
                let ar_pool =
                    ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(ar_threads));
                let _ = ar_pool.pin_caller_slot();

                let perf_mask = profile.cooperative_mask(true);
                let voc_cores = if perf_mask.len() > ar_pool.core_ids().len() {
                    vec![perf_mask[ar_pool.core_ids().len()]]
                } else {
                    perf_mask.into_iter().take(1).collect()
                };
                let voc_pool = ClusterThreadPool::with_cores(ClusterRole::PerfSteady, voc_cores);

                let mut active_prompt_snap = initial_prompt;
                if active_prompt_snap.is_none() && !is_custom_voice {
                    active_prompt_snap = shared.get_prompt_snapshot(&prompt_key);
                }
                if active_prompt_snap.is_none() && !is_custom_voice {
                    // Cold start: deterministically lock and publish a canonical voice prompt
                    // before multi-lane B=4 so all lanes share identical speaker timbre and
                    // honor `style_control` (including Voice Design cold start).
                    let ref_text = if voice_preview_text.chars().count() >= 12 {
                        voice_preview_text.clone()
                    } else {
                        batch_plan.segments[0].text.clone()
                    };
                    let lock_perf_hint = if level() < ThermalLevel::Moderate {
                        htp_perf_hint
                    } else {
                        PerfHint::from_thermal(level())
                    };
                    let lock_cfg = VoxCpmGenerateConfig {
                        text: ref_text,
                        retry_badcase: false,
                        seed: 42,
                        prompt: None,
                        perf_hint: lock_perf_hint,
                        style_control: style_control.clone(),
                        ..Default::default()
                    };
                    let mut captured_patches: Vec<Vec<f32>> = Vec::new();
                    match eng.generate_latents_with_thermal(
                        &ar_pool,
                        &lock_cfg,
                        &cancel_worker,
                        Some(&status),
                        |_idx, patch| {
                            if captured_patches.len() < super::VOXCPM2_REF_PREFIX_MAX_PATCHES {
                                captured_patches.push(patch.to_vec());
                            }
                            Ok(())
                        },
                    ) {
                        Ok(_) if !captured_patches.is_empty() => {
                            match eng.preencode_prompt_patches(
                                &ar_pool,
                                &captured_patches,
                                lock_perf_hint,
                                &cancel_worker,
                            ) {
                                Ok(embeds) => {
                                    let vp = VoxCpmVoicePrompt {
                                        prompt_text: String::new(),
                                        prompt_patches: captured_patches,
                                        cached_feat_embeds: Some(embeds),
                                    };
                                    active_prompt_snap = shared.publish_prompt(&prompt_key, vp);
                                }
                                Err(e) => {
                                    let _ = send_batch_cancellable(
                                        &tx,
                                        BatchStreamItem::Error(e),
                                        &cancel_worker,
                                    );
                                    return;
                                }
                            }
                        }
                        Ok(_) => {}
                        Err(e) => {
                            let _ = send_batch_cancellable(
                                &tx,
                                BatchStreamItem::Error(e),
                                &cancel_worker,
                            );
                            return;
                        }
                    }
                }

                let perf_hint = if level() < ThermalLevel::Moderate {
                    htp_perf_hint
                } else {
                    PerfHint::from_thermal(level())
                };
                // Lazily pre-encode `LocEnc` embeddings once for disk-loaded `.bbvoice` custom
                // voices (identical to streaming path) with version-checked cache writeback.
                if let Some((prompt_version, ref mut pr)) = active_prompt_snap {
                    if pr.cached_feat_embeds.is_none() && !pr.prompt_patches.is_empty() {
                        match eng.preencode_prompt_patches(
                            &ar_pool,
                            &pr.prompt_patches,
                            perf_hint,
                            &cancel_worker,
                        ) {
                            Ok(embeds) => {
                                let _ = shared.set_prompt_embeds_if_present(
                                    &prompt_key,
                                    prompt_version,
                                    embeds.clone(),
                                );
                                pr.cached_feat_embeds = Some(embeds);
                            }
                            Err(e) => {
                                let _ = send_batch_cancellable(
                                    &tx,
                                    BatchStreamItem::Error(e),
                                    &cancel_worker,
                                );
                                return;
                            }
                        }
                    }
                }
                let active_prompt = active_prompt_snap.map(|(_, p)| p);
                let cfg = VoxCpmGenerateConfig {
                    retry_badcase: false,
                    seed: 42,
                    prompt: active_prompt,
                    perf_hint,
                    style_control,
                    ..Default::default()
                };

                let (patch_tx, patch_rx) =
                    mpsc::sync_channel::<super::BatchPatchEvent>(VOCODER_JOB_QUEUE_CAPACITY * 2);
                let p_frames = eng.dims.patch_size;
                let native_sr = eng.dims.sample_rate;
                let failed = Arc::new(AtomicBool::new(false));
                let failed_voc = Arc::clone(&failed);

                let res = std::thread::scope(|s| {
                    let tx_voc = tx.clone();
                    let cancel_voc = cancel_worker.clone();
                    let audio_vae = &eng.audio_vae;
                    let factory = decoder_factory.as_ref();

                    let voc_handle = s.spawn(move || -> Result<(), TtsError> {
                        let _ = voc_pool.pin_caller_slot();
                        let mut decoder = DecoderSession::new(
                            factory,
                            || Box::new(AudioVaeStage::new(audio_vae)),
                            audio_vae.hop_length,
                            Stage::AudioVae,
                        )?;
                        let mut resampler =
                            StreamingResampler::new(native_sr, AUDIO_SAMPLE_RATE);
                        let mut trimmer = StreamingSilenceTrimmer::new(AUDIO_SAMPLE_RATE as usize);
                        let mut scaler = SonicStreamScaler::new(AUDIO_SAMPLE_RATE as usize);
                        let use_rate = (speech_rate - 1.0).abs() >= 1e-3;
                        let mut batch_buf: Vec<f32> = Vec::new();
                        let mut emitted_any = false;

                        let emit_bytes = |sentence_idx: usize,
                                          samples_24k: &[f32],
                                          sentence_done: bool|
                         -> bool {
                            if samples_24k.is_empty() && !sentence_done {
                                return true;
                            }
                            let mut bytes =
                                vec![0u8; samples_24k.len() * AUDIO_BYTES_PER_SAMPLE];
                            if !samples_24k.is_empty() {
                                let n = f32_to_pcm16_le_with_gain_limit(samples_24k, 0.0, &mut bytes);
                                bytes.truncate(n);
                            }
                            send_batch_cancellable(
                                &tx_voc,
                                BatchStreamItem::Pcm {
                                    sentence_idx: sentence_idx as u32,
                                    bytes,
                                    sentence_done,
                                },
                                &cancel_voc,
                            )
                        };

                        let flush_segment = |sentence_idx: usize,
                                             sentence_done: bool,
                                             decoder: &mut DecoderSession<'_, [f32]>,
                                             resampler: &mut StreamingResampler,
                                             trimmer: &mut StreamingSilenceTrimmer,
                                             scaler: &mut SonicStreamScaler|
                         -> Result<(), TtsError> {
                            let tail_24k = resampler.push(&[], true);
                            let mut trimmed_tail = trimmer.push(&tail_24k);
                            trimmed_tail.extend_from_slice(&trimmer.flush());
                            let out_tail = if use_rate {
                                let mut s = scaler.push(&trimmed_tail, speech_rate);
                                s.extend_from_slice(&scaler.flush(speech_rate));
                                s
                            } else {
                                trimmed_tail
                            };
                            if !emit_bytes(sentence_idx, &out_tail, sentence_done) {
                                return Err(TtsError::Cancelled);
                            }
                            decoder.reset();
                            *resampler = StreamingResampler::new(native_sr, AUDIO_SAMPLE_RATE);
                            trimmer.reset();
                            scaler.reset();
                            Ok(())
                        };

                        // Clean 1-slot peek loop guarantees decoder/resampler/trimmer/scaler are
                        // ALWAYS reset across every segment/sentence boundary.
                        let mut peeked: Option<super::BatchPatchEvent> = None;
                        loop {
                            let ev = match peeked.take() {
                                Some(ev) => ev,
                                None => match patch_rx.recv() {
                                    Ok(ev) => ev,
                                    Err(_) => break,
                                },
                            };
                            if cancel_voc.is_cancelled() || failed_voc.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                            match ev {
                                super::BatchPatchEvent::SegmentBreak { sentence_idx } => {
                                    flush_segment(
                                        sentence_idx,
                                        false,
                                        &mut decoder,
                                        &mut resampler,
                                        &mut trimmer,
                                        &mut scaler,
                                    )?;
                                }
                                super::BatchPatchEvent::SentenceEnd { sentence_idx } => {
                                    flush_segment(
                                        sentence_idx,
                                        true,
                                        &mut decoder,
                                        &mut resampler,
                                        &mut trimmer,
                                        &mut scaler,
                                    )?;
                                }
                                super::BatchPatchEvent::Patch {
                                    sentence_idx,
                                    patch,
                                } => {
                                    batch_buf.clear();
                                    batch_buf.extend_from_slice(&patch);
                                    let mut batched_patches = 1usize;

                                    if emitted_any {
                                        while batched_patches < 4 {
                                            match patch_rx.try_recv() {
                                                Ok(super::BatchPatchEvent::Patch {
                                                    sentence_idx: next_idx,
                                                    patch: next_p,
                                                }) if next_idx == sentence_idx => {
                                                    batch_buf.extend_from_slice(&next_p);
                                                    batched_patches += 1;
                                                }
                                                Ok(other) => {
                                                    peeked = Some(other);
                                                    break;
                                                }
                                                Err(_) => break,
                                            }
                                        }
                                    }

                                    let pcm_native = decoder.decode(
                                        &batch_buf,
                                        batched_patches * p_frames,
                                        &voc_pool,
                                        &cancel_voc,
                                    )?;
                                    let pcm_24k = resampler.push(&pcm_native, false);
                                    let trimmed_24k = trimmer.push(&pcm_24k);
                                    let out_24k = if use_rate {
                                        scaler.push(&trimmed_24k, speech_rate)
                                    } else {
                                        trimmed_24k
                                    };
                                    if !emit_bytes(sentence_idx, &out_24k, false) {
                                        return Err(TtsError::Cancelled);
                                    }
                                    emitted_any = true;
                                }
                            }
                        }
                        Ok(())
                    });

                    let seg_texts: Vec<String> =
                        batch_plan.segments.iter().map(|seg| seg.text.clone()).collect();
                    let mut next_owner_to_emit = 0usize;
                    let total_owners = sentences.len();

                    let ar_res = eng
                        .generate_latents_sentences_batch_with_thermal(
                            &ar_pool,
                            &seg_texts,
                            4,
                            &cfg,
                            &cancel_worker,
                            Some(&status),
                            |ev| match ev {
                                super::BatchPatchEvent::Patch {
                                    sentence_idx: seg_idx,
                                    patch,
                                } => {
                                    let owner = batch_plan.segments[seg_idx].owner_idx;
                                    while next_owner_to_emit < owner {
                                        patch_tx
                                            .send(super::BatchPatchEvent::SentenceEnd {
                                                sentence_idx: next_owner_to_emit,
                                            })
                                            .map_err(|_| TtsError::Cancelled)?;
                                        next_owner_to_emit += 1;
                                    }
                                    patch_tx
                                        .send(super::BatchPatchEvent::Patch {
                                            sentence_idx: owner,
                                            patch,
                                        })
                                        .map_err(|_| TtsError::Cancelled)
                                }
                                super::BatchPatchEvent::SentenceEnd {
                                    sentence_idx: seg_idx,
                                } => {
                                    let seg = &batch_plan.segments[seg_idx];
                                    let owner = seg.owner_idx;
                                    while next_owner_to_emit < owner {
                                        patch_tx
                                            .send(super::BatchPatchEvent::SentenceEnd {
                                                sentence_idx: next_owner_to_emit,
                                            })
                                            .map_err(|_| TtsError::Cancelled)?;
                                        next_owner_to_emit += 1;
                                    }
                                    if seg.is_last_for_owner {
                                        next_owner_to_emit = owner + 1;
                                        patch_tx
                                            .send(super::BatchPatchEvent::SentenceEnd {
                                                sentence_idx: owner,
                                            })
                                            .map_err(|_| TtsError::Cancelled)
                                    } else {
                                        patch_tx
                                            .send(super::BatchPatchEvent::SegmentBreak {
                                                sentence_idx: owner,
                                            })
                                            .map_err(|_| TtsError::Cancelled)
                                    }
                                }
                                super::BatchPatchEvent::SegmentBreak { .. } => Ok(()),
                            },
                        )
                        .and_then(|_| {
                            while next_owner_to_emit < total_owners {
                                patch_tx
                                    .send(super::BatchPatchEvent::SentenceEnd {
                                        sentence_idx: next_owner_to_emit,
                                    })
                                    .map_err(|_| TtsError::Cancelled)?;
                                next_owner_to_emit += 1;
                            }
                            Ok(())
                        });
                    if ar_res.is_err() {
                        failed.store(true, Ordering::Release);
                    }
                    drop(ar_pool);
                    drop(patch_tx);

                    let voc_res = voc_handle.join().unwrap_or_else(|_| {
                        Err(TtsError::Internal("AudioVAE B=4 thread panicked".into()))
                    });
                    match (ar_res, voc_res) {
                        (Err(TtsError::Cancelled), Err(err)) => Err(err),
                        (ar, voc) => ar.and(voc),
                    }
                });

                match res {
                    Ok(()) => {
                        let _ = send_batch_cancellable(&tx, BatchStreamItem::Done, &cancel_worker);
                    }
                    Err(e) => {
                        let _ =
                            send_batch_cancellable(&tx, BatchStreamItem::Error(e), &cancel_worker);
                    }
                }
            })
            .map_err(|e| TtsError::Internal(format!("spawn voxcpm15-batch4 failed: {e}")))?;

        Ok(Box::new(BatchChannelStream::new(rx, cancel, worker)))
    }
}

const MAX_BATCH_SEGMENT_CHARS: usize = 96;

struct PlannedBatchSegment {
    owner_idx: usize,
    text: String,
    is_last_for_owner: bool,
}

struct PlannedBatch {
    segments: Vec<PlannedBatchSegment>,
}

/// Preprocess caller batch sentences through `split_sentences` and cap each segment to
/// `MAX_BATCH_SEGMENT_CHARS` so empty/punctuation-only items emit 0 patches and oversized items
/// never overflow the B=4 KV cache.
fn plan_batch_segments(sentences: &[String]) -> PlannedBatch {
    let mut segments = Vec::new();
    for (owner_idx, raw) in sentences.iter().enumerate() {
        let mut owner_parts: Vec<String> = Vec::new();
        for piece in crate::text_frontend::split_sentences(raw) {
            let trimmed = piece.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.chars().count() <= MAX_BATCH_SEGMENT_CHARS {
                owner_parts.push(trimmed.to_owned());
            } else {
                // Hard char-boundary split for abnormally long unpunctuated runs.
                let mut start_byte = 0usize;
                let mut count = 0usize;
                for (byte_idx, _) in trimmed.char_indices() {
                    if count == MAX_BATCH_SEGMENT_CHARS {
                        let chunk = trimmed[start_byte..byte_idx].trim();
                        if !chunk.is_empty() {
                            owner_parts.push(chunk.to_owned());
                        }
                        start_byte = byte_idx;
                        count = 0;
                    }
                    count += 1;
                }
                let tail = trimmed[start_byte..].trim();
                if !tail.is_empty() {
                    owner_parts.push(tail.to_owned());
                }
            }
        }
        let n = owner_parts.len();
        for (i, text) in owner_parts.into_iter().enumerate() {
            segments.push(PlannedBatchSegment {
                owner_idx,
                text,
                is_last_for_owner: i + 1 == n,
            });
        }
    }
    PlannedBatch { segments }
}

pub(crate) enum BatchStreamItem {
    Pcm {
        sentence_idx: u32,
        bytes: Vec<u8>,
        sentence_done: bool,
    },
    Done,
    Error(TtsError),
}

fn send_batch_cancellable(
    tx: &mpsc::SyncSender<BatchStreamItem>,
    mut item: BatchStreamItem,
    cancel: &CancelToken,
) -> bool {
    loop {
        if cancel.is_cancelled() && !matches!(item, BatchStreamItem::Error(_)) {
            return false;
        }
        match tx.try_send(item) {
            Ok(()) => return true,
            Err(mpsc::TrySendError::Full(back)) => {
                if cancel.is_cancelled() {
                    return false;
                }
                item = back;
                std::thread::sleep(std::time::Duration::from_millis(8));
            }
            Err(mpsc::TrySendError::Disconnected(_)) => return false,
        }
    }
}

pub(crate) struct BatchChannelStream {
    rx: Option<mpsc::Receiver<BatchStreamItem>>,
    cancel: CancelToken,
    worker: Option<std::thread::JoinHandle<()>>,
    pending: Option<(u32, Vec<u8>, usize, bool)>,
    finished: bool,
}

impl BatchChannelStream {
    pub(crate) fn new(
        rx: mpsc::Receiver<BatchStreamItem>,
        cancel: CancelToken,
        worker: std::thread::JoinHandle<()>,
    ) -> Self {
        Self {
            rx: Some(rx),
            cancel,
            worker: Some(worker),
            pending: None,
            finished: false,
        }
    }
}

impl Drop for BatchChannelStream {
    fn drop(&mut self) {
        self.cancel.cancel();
        // Drop receiver first so a worker blocked on channel send wakes immediately on disconnect.
        drop(self.rx.take());
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
    }
}

impl crate::BatchPcmStream for BatchChannelStream {
    fn read_pcm_into(
        &mut self,
        out_buf: &mut [u8],
    ) -> Result<Option<crate::BatchChunkMeta>, TtsError> {
        if self.finished {
            return Ok(None);
        }
        if out_buf.len() < AUDIO_BYTES_PER_SAMPLE {
            return Err(TtsError::InvalidArgument(
                "output buffer smaller than one PCM16 sample".into(),
            ));
        }

        loop {
            if self.cancel.is_cancelled() {
                self.finished = true;
                self.pending = None;
                return Err(TtsError::Cancelled);
            }

            if let Some((sentence_idx, bytes, offset, item_done)) = self.pending.take() {
                let remaining = bytes.len().saturating_sub(offset);
                let max_even = out_buf.len() & !1;
                let take = remaining.min(max_even) & !1;
                if take > 0 {
                    out_buf[..take].copy_from_slice(&bytes[offset..offset + take]);
                }
                let next_offset = offset + take;
                let fully_drained = next_offset >= bytes.len();
                if !fully_drained {
                    self.pending = Some((sentence_idx, bytes, next_offset, item_done));
                }
                return Ok(Some(crate::BatchChunkMeta {
                    bytes_written: take as u32,
                    sentence_index: sentence_idx,
                    sentence_done: item_done && fully_drained,
                    is_final: false,
                }));
            }

            let Some(rx) = self.rx.as_ref() else {
                self.finished = true;
                return Err(TtsError::Internal(
                    "batch stream receiver already closed".into(),
                ));
            };

            match rx.recv_timeout(std::time::Duration::from_millis(20)) {
                Ok(BatchStreamItem::Pcm {
                    sentence_idx,
                    bytes,
                    sentence_done,
                }) => {
                    self.pending = Some((sentence_idx, bytes, 0, sentence_done));
                }
                Ok(BatchStreamItem::Done) => {
                    self.finished = true;
                    return Ok(Some(crate::BatchChunkMeta {
                        bytes_written: 0,
                        sentence_index: 0,
                        sentence_done: false,
                        is_final: true,
                    }));
                }
                Ok(BatchStreamItem::Error(e)) => {
                    self.finished = true;
                    return Err(e);
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    self.finished = true;
                    if self.cancel.is_cancelled() {
                        return Err(TtsError::Cancelled);
                    }
                    return Err(TtsError::Internal(
                        "batch worker exited unexpectedly".into(),
                    ));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BatchPcmStream;

    #[test]
    fn batch_channel_stream_propagates_cancel_error_and_panic() {
        // 1. External CancelToken -> MUST return Err(TtsError::Cancelled), never Ok(is_final=true).
        {
            let cancel = CancelToken::new();
            let (_tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
            let worker = std::thread::spawn(|| {});
            let mut stream = BatchChannelStream::new(rx, cancel.clone(), worker);
            cancel.cancel();
            let mut buf = [0u8; 64];
            assert_eq!(stream.read_pcm_into(&mut buf), Err(TtsError::Cancelled));
        }

        // 2. Worker sending BatchStreamItem::Error(Cancelled) -> MUST return Err(Cancelled).
        {
            let cancel = CancelToken::new();
            let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
            let worker = std::thread::spawn(move || {
                let _ = tx.send(BatchStreamItem::Error(TtsError::Cancelled));
            });
            let mut stream = BatchChannelStream::new(rx, cancel, worker);
            let mut buf = [0u8; 64];
            assert_eq!(stream.read_pcm_into(&mut buf), Err(TtsError::Cancelled));
        }

        // 3. Worker error -> propagates Err(Internal).
        {
            let cancel = CancelToken::new();
            let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
            let worker = std::thread::spawn(move || {
                let _ = tx.send(BatchStreamItem::Error(TtsError::Internal(
                    "decoder failed".into(),
                )));
            });
            let mut stream = BatchChannelStream::new(rx, cancel, worker);
            let mut buf = [0u8; 64];
            assert!(matches!(
                stream.read_pcm_into(&mut buf),
                Err(TtsError::Internal(msg)) if msg.contains("decoder failed")
            ));
        }

        // 4. Unexpected worker panic/disconnect without Done -> MUST return Err(Internal), never Ok(is_final=true).
        {
            let cancel = CancelToken::new();
            let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(4);
            let worker = std::thread::spawn(move || {
                let _tx = tx;
                panic!("simulated batch worker panic");
            });
            let mut stream = BatchChannelStream::new(rx, cancel, worker);
            let mut buf = [0u8; 64];
            assert!(matches!(
                stream.read_pcm_into(&mut buf),
                Err(TtsError::Internal(msg)) if msg.contains("exited unexpectedly")
            ));
        }

        // 5. Drop unblocks a worker stuck on a full SyncSender without deadlocking.
        {
            let cancel = CancelToken::new();
            let (tx, rx) = mpsc::sync_channel::<BatchStreamItem>(1);
            tx.send(BatchStreamItem::Pcm {
                sentence_idx: 0,
                bytes: vec![1, 2, 3, 4],
                sentence_done: false,
            })
            .unwrap();
            let worker = std::thread::spawn(move || {
                // Blocks until receiver is dropped in BatchChannelStream::drop!
                let _ = tx.send(BatchStreamItem::Pcm {
                    sentence_idx: 0,
                    bytes: vec![5, 6, 7, 8],
                    sentence_done: true,
                });
            });
            let stream = BatchChannelStream::new(rx, cancel, worker);
            drop(stream);
        }
    }

    #[test]
    fn empty_prompt_tokens_guard_catches_audio_start_only_tokens() {
        // encode_tts_prompt("") still appends VOXCPM15_AUDIO_START_TOKEN (101) with text_len=0.
        assert!(super::super::is_empty_prompt_tokens(&[101], 0));
        assert!(super::super::is_empty_prompt_tokens(&[], 0));
        assert!(!super::super::is_empty_prompt_tokens(&[42, 101], 1));
    }

    #[test]
    fn plan_batch_segments_skips_empty_punctuation_and_splits_oversized() {
        let oversized = "甲".repeat(250);
        let inputs = vec![
            "你好世界。".to_string(),
            "...".to_string(),
            "！？   ".to_string(),
            "".to_string(),
            oversized,
            "再见。".to_string(),
        ];
        let plan = plan_batch_segments(&inputs);

        // Indices 1, 2, 3 (punctuation/empty) must produce ZERO segments (no gibberish).
        assert!(plan.segments.iter().all(|s| !matches!(s.owner_idx, 1..=3)));
        assert_eq!(plan.segments[0].owner_idx, 0);
        assert!(plan.segments[0].is_last_for_owner);

        // Oversized index 4 must be split into multiple bounded segments, with only the last marked final.
        let owner4: Vec<&PlannedBatchSegment> =
            plan.segments.iter().filter(|s| s.owner_idx == 4).collect();
        assert!(owner4.len() >= 3);
        assert!(owner4
            .iter()
            .all(|s| s.text.chars().count() <= MAX_BATCH_SEGMENT_CHARS));
        for (i, seg) in owner4.iter().enumerate() {
            assert_eq!(seg.is_last_for_owner, i + 1 == owner4.len());
        }

        let last = plan.segments.last().unwrap();
        assert_eq!(last.owner_idx, 5);
        assert!(last.is_last_for_owner);
    }

    fn tiny_shared_cache() -> VoxCpmSharedCache {
        let json = r#"{
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
            "model": {"type": "BPE", "unk_token": "<unk>", "vocab": {"<unk>": 0, "a": 1}, "merges": []}
        }"#;
        let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tiny tokenizer");
        VoxCpmSharedCache::with_tokenizer(tok)
    }

    #[test]
    fn custom_voice_snapshot_rejects_missing_prompt_and_disallows_ghost_publish() {
        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
        }];
        let custom_id = "custom_0123456789abcdef";
        assert!(is_valid_custom_voice_id(custom_id));
        let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
            voice_id: custom_id.into(),
            display_name: "Test Custom".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
            created_at_ms: 1,
        }]);

        // 1. Built-in voice on cold start is allowed with None prompt and may publish cold-start lock.
        let (builtin_key, builtin_snap) =
            snapshot_voice_prompt(&builtin, &custom_voices, &shared, "voxcpm_default", None)
                .expect("built-in voice should resolve");
        assert_eq!(builtin_key, "voxcpm_default");
        assert!(builtin_snap.is_none());
        let candidate = VoxCpmVoicePrompt {
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.25f32; 8]],
            cached_feat_embeds: None,
        };
        assert!(shared
            .publish_prompt("voxcpm_default", candidate.clone())
            .is_some());
        assert!(shared.get_prompt("voxcpm_default").is_some());

        // 2. Custom voice listed in metadata but missing its enrolled prompt MUST fail with UnknownVoice
        //    rather than synthesizing a random speaker!
        let missing_err =
            snapshot_voice_prompt(&builtin, &custom_voices, &shared, custom_id, None)
                .expect_err("custom voice without prompt must fail");
        assert!(matches!(missing_err, TtsError::UnknownVoice(ref id) if id == custom_id));

        // 3. Cold-start publish_prompt MUST refuse custom voice IDs (both direct and style-scoped)
        //    so concurrent deletion cannot resurrect an orphaned ghost prompt.
        assert!(shared.publish_prompt(custom_id, candidate.clone()).is_none());
        let forged_style_key = format!("{custom_id}{STYLE_PROMPT_KEY_SEP}fast");
        assert!(shared
            .publish_prompt(&forged_style_key, candidate.clone())
            .is_none());
        assert!(shared.get_prompt(custom_id).is_none());
        assert!(shared.get_prompt(&forged_style_key).is_none());

        // 4. Enrolled custom voice snapshots its prompt synchronously; deleting it afterwards
        //    keeps the in-flight snapshot intact and never leaks a ghost prompt back into cache.
        shared.set_prompt(custom_id, candidate.clone());
        let (custom_key, custom_opt) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            Some("语速很快"),
        )
        .expect("enrolled custom voice should snapshot");
        assert_eq!(custom_key, custom_id);
        let (custom_ver, custom_snap) = custom_opt.expect("custom voice prompt must be Some");
        assert_eq!(custom_snap.prompt_patches, candidate.prompt_patches);

        // Simulate concurrent delete_custom_voice:
        custom_voices.write().unwrap().clear();
        shared.remove_prompt(custom_id);
        // Any subsequent request fails with UnknownVoice, and update/publish cannot resurrect it.
        assert!(matches!(
            snapshot_voice_prompt(&builtin, &custom_voices, &shared, custom_id, None),
            Err(TtsError::UnknownVoice(_))
        ));
        assert!(!shared.set_prompt_embeds_if_present(custom_id, custom_ver, vec![1.0; 4]));
        assert!(shared.publish_prompt(custom_id, candidate).is_none());
        assert!(shared.get_prompt(custom_id).is_none());
    }

    #[test]
    fn replacing_same_id_custom_voice_rejects_stale_prompt_embeds() {
        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
        }];
        let custom_id = "custom_abcdef0123456789";
        let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
            voice_id: custom_id.into(),
            display_name: "Voice A".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
            created_at_ms: 1,
        }]);

        let prompt_v1 = VoxCpmVoicePrompt {
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.1f32; 8]],
            cached_feat_embeds: None,
        };
        shared.set_prompt(custom_id, prompt_v1.clone());
        let (_, snap_opt1) =
            snapshot_voice_prompt(&builtin, &custom_voices, &shared, custom_id, None)
                .expect("v1 should snapshot");
        let (ver1, snap1) = snap_opt1.expect("v1 prompt present");
        assert_eq!(snap1.prompt_patches, prompt_v1.prompt_patches);

        // Simulate reloading another voice directory containing a different voice under the same ID.
        let prompt_v2 = VoxCpmVoicePrompt {
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.9f32; 8]],
            cached_feat_embeds: None,
        };
        shared.set_prompt(custom_id, prompt_v2.clone());

        // Stale in-flight embeddings from v1 MUST be rejected and MUST NOT poison v2!
        assert!(!shared.set_prompt_embeds_if_present(custom_id, ver1, vec![1.0f32; 4]));
        let after_stale = shared
            .get_prompt(custom_id)
            .expect("v2 prompt must still be present");
        assert_eq!(after_stale.prompt_patches, prompt_v2.prompt_patches);
        assert!(after_stale.cached_feat_embeds.is_none());

        // Fresh embeddings matching v2's version MUST be accepted.
        let (_, snap_opt2) =
            snapshot_voice_prompt(&builtin, &custom_voices, &shared, custom_id, None)
                .expect("v2 should snapshot");
        let (ver2, snap2) = snap_opt2.expect("v2 prompt present");
        assert!(ver2 > ver1);
        assert_eq!(snap2.prompt_patches, prompt_v2.prompt_patches);
        assert!(shared.set_prompt_embeds_if_present(custom_id, ver2, vec![2.0f32; 4]));
        let after_fresh = shared
            .get_prompt(custom_id)
            .expect("v2 prompt must still be present");
        assert_eq!(after_fresh.cached_feat_embeds, Some(vec![2.0f32; 4]));
    }

    #[test]
    fn cold_start_voice_design_encodes_control_without_inflating_target_text_len() {
        let json = r#"{
            "added_tokens": [{"id": 0, "content": "<unk>", "special": true}],
            "model": {
                "type": "BPE",
                "unk_token": "<unk>",
                "vocab": {
                    "<unk>": 0,
                    "▁": 2,
                    "(": 3,
                    ")": 4,
                    "甜": 5,
                    "美": 6,
                    "你": 7,
                    "好": 8,
                    "▁(": 9,
                    "▁你": 10
                },
                "merges": ["▁ (", "▁ 你"]
            }
        }"#;
        let tok = VoxCpmTokenizer::from_json_bytes(json.as_bytes()).expect("parse tokenizer");

        let control_tokens = tok.encode_control_tag("甜美");
        assert!(!control_tokens.is_empty());
        let (after_tokens, after_text_len) = tok.encode_tts_prompt_after_control("你好");
        assert_eq!(after_text_len, 2);
        assert_eq!(
            after_tokens.last().copied(),
            Some(super::super::VOXCPM15_AUDIO_START_TOKEN)
        );

        // VoxCPM2 cold start injects `[control_tokens..., target_tokens...]` while keeping
        // `target_text_len` equal to the spoken text length only.
        let (v2_tokens, v2_text_len) =
            super::super::encode_cold_start_prompt_tokens(&tok, true, "你好", Some("甜美"));
        assert_eq!(v2_text_len, after_text_len);
        assert_eq!(v2_tokens.len(), control_tokens.len() + after_tokens.len());
        assert_eq!(&v2_tokens[..control_tokens.len()], &control_tokens[..]);
        assert_eq!(&v2_tokens[control_tokens.len()..], &after_tokens[..]);

        // VoxCPM 1.5 MUST ignore style_control and match plain `encode_tts_prompt`.
        let plain = tok.encode_tts_prompt("你好");
        let v15 = super::super::encode_cold_start_prompt_tokens(&tok, false, "你好", Some("甜美"));
        assert_eq!(v15, plain);

        // Empty sentence with non-empty style_control still yields `target_text_len == 0`
        // so `is_empty_prompt_tokens` rejects it cleanly.
        let (empty_tokens, empty_len) =
            super::super::encode_cold_start_prompt_tokens(&tok, true, "", Some("甜美"));
        assert_eq!(empty_len, 0);
        assert!(super::super::is_empty_prompt_tokens(&empty_tokens, empty_len));

        // Punctuation-only control sanitizes to empty and falls back to plain prompt.
        let blank_ctrl =
            super::super::encode_cold_start_prompt_tokens(&tok, true, "你好", Some(" () "));
        assert_eq!(blank_ctrl, plain);
    }

    #[test]
    fn style_prompt_cache_keys_isolate_text_only_roles_and_evict_bounded() {
        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
        }];
        let custom_id = "custom_0011223344556677";
        let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
            voice_id: custom_id.into(),
            display_name: "Cloned".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
            created_at_ms: 1,
        }]);

        let make_prompt = |val: f32| VoxCpmVoicePrompt {
            prompt_text: String::new(),
            prompt_patches: vec![vec![val; 8]],
            cached_feat_embeds: None,
        };

        // Enroll custom voice and publish base neutral voice anchor.
        shared.set_prompt(custom_id, make_prompt(9.0));
        shared
            .publish_prompt("voxcpm_default", make_prompt(0.5))
            .expect("base voice publish");

        // Two distinct text-only Voice Design styles get distinct keys and never collide with
        // each other or pollute `"voxcpm_default"`.
        let (girl_key, girl_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            Some("年轻甜美少女，嗓音清脆软萌"),
        )
        .unwrap();
        let (uncle_key, uncle_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            Some("沉稳中年男声，低沉磁性"),
        )
        .unwrap();
        assert_ne!(girl_key, "voxcpm_default");
        assert_ne!(uncle_key, "voxcpm_default");
        assert_ne!(girl_key, uncle_key);
        assert!(girl_snap.is_none());
        assert!(uncle_snap.is_none());

        shared
            .publish_prompt(&girl_key, make_prompt(1.0))
            .expect("publish girl");
        shared
            .publish_prompt(&uncle_key, make_prompt(2.0))
            .expect("publish uncle");

        assert_eq!(
            shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
            0.5
        );
        assert_eq!(
            shared.get_prompt(&girl_key).unwrap().prompt_patches[0][0],
            1.0
        );
        assert_eq!(
            shared.get_prompt(&uncle_key).unwrap().prompt_patches[0][0],
            2.0
        );

        // Custom voice ignores explicit style_control for cache key derivation.
        assert_eq!(
            prompt_cache_key(custom_id, true, Some("年轻甜美少女")),
            custom_id
        );

        // Publish more than MAX_STYLE_PROMPT_CACHE_ENTRIES dynamic style keys; oldest style keys
        // are evicted, while newest stay and base + custom prompts are NEVER evicted.
        let mut keys = vec![girl_key.clone(), uncle_key.clone()];
        let extra = MAX_STYLE_PROMPT_CACHE_ENTRIES + 3;
        for i in 0..extra {
            let k = prompt_cache_key("voxcpm_default", false, Some(&format!("风格样本{i}")));
            shared
                .publish_prompt(&k, make_prompt(100.0 + i as f32))
                .expect("publish dynamic style");
            keys.push(k);
        }

        // Total inserted = 2 + (16 + 3) = 21 -> oldest 5 style keys must be evicted.
        let evicted = keys.len() - MAX_STYLE_PROMPT_CACHE_ENTRIES;
        for k in &keys[..evicted] {
            assert!(
                shared.get_prompt(k).is_none(),
                "expected oldest style key {k} to be evicted"
            );
        }
        for k in &keys[evicted..] {
            assert!(
                shared.get_prompt(k).is_some(),
                "expected recent style key {k} to remain cached"
            );
        }
        // Base built-in voice and custom voice MUST still be intact!
        assert_eq!(
            shared.get_prompt("voxcpm_default").unwrap().prompt_patches[0][0],
            0.5
        );
        assert_eq!(
            shared.get_prompt(custom_id).unwrap().prompt_patches[0][0],
            9.0
        );
    }

    #[test]
    fn prefill_bounds_guard_htp_and_cpu_max_seq_without_control_cap_inflation() {
        let cfg = VoxCpmGenerateConfig {
            min_len: 2,
            max_len: 2000,
            retry_badcase_ratio_threshold: 8.5,
            ..Default::default()
        };

        // Short spoken sentence (target_text_len=4) with 24 control tokens (prefill_len=29):
        // cap is computed strictly from target_text_len=4 => (4 * 8.5 + 10) = 44, NOT 29 * 8.5 + 10.
        let max_len_no_ctrl =
            super::super::compute_prefill_effective_max_len(5, 4, &cfg, 2048, Some(256)).unwrap();
        let max_len_with_ctrl =
            super::super::compute_prefill_effective_max_len(29, 4, &cfg, 2048, Some(256)).unwrap();
        assert_eq!(max_len_no_ctrl, 44);
        assert_eq!(max_len_with_ctrl, 44);

        // HTP static KV boundary: `prefill_len + 1 < max_seq` (254 + 1 < 256 OK; 255 + 1 >= 256 Err).
        let edge_ok =
            super::super::compute_prefill_effective_max_len(254, 4, &cfg, 2048, Some(256)).unwrap();
        assert_eq!(edge_ok, 2);
        let edge_err =
            super::super::compute_prefill_effective_max_len(255, 4, &cfg, 2048, Some(256))
                .expect_err("prefill_len=255 must fail when HTP max_seq=256");
        assert!(matches!(edge_err, TtsError::InvalidArgument(_)));

        // CPU RoPE boundary: `prefill_len + 1 < rope_max_seq`.
        let cpu_ok =
            super::super::compute_prefill_effective_max_len(126, 4, &cfg, 128, None).unwrap();
        assert_eq!(cpu_ok, 2);
        let cpu_err = super::super::compute_prefill_effective_max_len(127, 4, &cfg, 128, None)
            .expect_err("prefill_len=127 must fail when rope_max_seq=128");
        assert!(matches!(cpu_err, TtsError::InvalidArgument(_)));
    }

    #[test]
    fn effective_pause_scale_rate_detects_fast_and_brisk_controls_and_honors_speech_rate() {
        // Explicit speech_rate away from 1.0 (both slow 0.8x and fast 1.5x/2.0x) is NEVER overridden.
        assert!((effective_pause_scale_rate(0.8, true, Some("语速很快，紧凑利落")) - 0.8).abs() < 1e-6);
        assert!((effective_pause_scale_rate(0.8, true, Some("fast")) - 0.8).abs() < 1e-6);
        assert!((effective_pause_scale_rate(2.0, true, None) - 2.0).abs() < 1e-6);
        assert!((effective_pause_scale_rate(1.5, true, Some("温柔舒缓")) - 1.5).abs() < 1e-6);
        assert!((effective_pause_scale_rate(1.5, false, Some("语速很快")) - 1.5).abs() < 1e-6);

        // VoxCPM2 native 1.0x fast-pace control cues tighten inter-sentence pauses.
        assert!(
            (effective_pause_scale_rate(1.0, true, Some("语速很快，紧凑利落")) - 1.30).abs()
                < 1e-6
        );
        assert!((effective_pause_scale_rate(1.0, true, Some("fast_crisp")) - 1.30).abs() < 1e-6);
        assert!((effective_pause_scale_rate(1.0, true, Some("fast pace")) - 1.30).abs() < 1e-6);

        // Mild/brisk cues take precedence over substring matches (e.g. `"slightly faster"` -> 1.15).
        assert!(
            (effective_pause_scale_rate(1.0, true, Some("slightly faster")) - 1.15).abs() < 1e-6
        );
        assert!(
            (effective_pause_scale_rate(1.0, true, Some("语速偏快，自然流畅")) - 1.15).abs()
                < 1e-6
        );
        assert!((effective_pause_scale_rate(1.0, true, Some("brisk pace")) - 1.15).abs() < 1e-6);

        // Negation, slow cues, and non-word substrings (`breakfast`/`steadfast`) keep 1.0x pauses.
        for no_boost in [
            "语速不快，自然清晰",
            "不要快，慢慢讲",
            "不要加快",
            "别加快语速",
            "别太快",
            "不太快，平稳读",
            "不急不躁",
            "语速慢一些",
            "温柔舒缓，娓娓道来",
            "not fast, steady",
            "not too fast",
            "don't speak fast",
            "never rush",
            "no fast pace",
            "without fast reading",
            "slow and warm",
            "breakfast narration",
            "steadfast voice",
        ] {
            assert!(
                (effective_pause_scale_rate(1.0, true, Some(no_boost)) - 1.0).abs() < 1e-6,
                "prompt `{no_boost}` should NOT boost pause rate"
            );
        }

        // Neutral prompts and VoxCPM 1.5 keep 1.0x unscaled pauses.
        assert!((effective_pause_scale_rate(1.0, true, None) - 1.0).abs() < 1e-6);
        assert!(
            (effective_pause_scale_rate(1.0, false, Some("语速很快，紧凑利落")) - 1.0).abs()
                < 1e-6
        );

        // End-to-end pause scaling with fast-pace control tightens 180 ms below 140 ms.
        let fast_rate = effective_pause_scale_rate(1.0, true, Some("语速很快，紧凑利落"));
        let fast_pause = scale_pause_ms(180, fast_rate);
        assert!((100..140).contains(&fast_pause), "fast_pause={fast_pause}");
    }

    #[test]
    fn batch4_voice_snapshot_supports_custom_voices_concurrent_delete_and_same_id_reload() {
        let shared = tiny_shared_cache();
        let builtin = vec![VoiceInfo {
            voice_id: "voxcpm_default".into(),
            display_name: "Default".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
        }];
        let custom_id = "custom_fedcba9876543210";
        let custom_voices = std::sync::RwLock::new(vec![StoredVoiceMeta {
            voice_id: custom_id.into(),
            display_name: "Batch Custom".into(),
            language_tag: "zh-CN".into(),
            preview_text: "hello".into(),
            created_at_ms: 1,
        }]);

        // 1. Registered custom voice with enrolled prompt succeeds under B=4 snapshot helper
        //    and ignores control prompt for its cache key (never uses style-scoped key).
        let prompt_v1 = VoxCpmVoicePrompt {
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.42f32; 8]],
            cached_feat_embeds: None,
        };
        shared.set_prompt(custom_id, prompt_v1.clone());
        let (key_b4, snap_b4) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            custom_id,
            Some("语速很快，紧凑利落"),
        )
        .expect("enrolled custom voice must resolve for batch4");
        assert_eq!(key_b4, custom_id);
        let (ver1, pr1) = snap_b4.expect("enrolled custom voice must have Some prompt");
        assert_eq!(pr1.prompt_patches, prompt_v1.prompt_patches);

        // 2. Same-ID reload bumps version so stale lazy LocEnc writeback from B=4 worker is rejected.
        let prompt_v2 = VoxCpmVoicePrompt {
            prompt_text: String::new(),
            prompt_patches: vec![vec![0.84f32; 8]],
            cached_feat_embeds: None,
        };
        shared.set_prompt(custom_id, prompt_v2.clone());
        assert!(!shared.set_prompt_embeds_if_present(&key_b4, ver1, vec![1.0f32; 4]));
        assert!(shared.get_prompt(custom_id).unwrap().cached_feat_embeds.is_none());

        // 3. Concurrent delete removes custom voice -> subsequent B=4 snapshot returns UnknownVoice
        //    and cold-start publish_prompt refuses resurrection.
        custom_voices.write().unwrap().clear();
        shared.remove_prompt(custom_id);
        assert!(matches!(
            snapshot_voice_prompt(&builtin, &custom_voices, &shared, custom_id, Some("语速很快")),
            Err(TtsError::UnknownVoice(ref id)) if id == custom_id
        ));
        assert!(shared.publish_prompt(custom_id, prompt_v2).is_none());

        // 4. Built-in voice with style control gets isolated key without polluting base voice.
        let (style_key, style_snap) = snapshot_voice_prompt(
            &builtin,
            &custom_voices,
            &shared,
            "voxcpm_default",
            Some("沉稳中年男声"),
        )
        .expect("styled built-in voice resolves");
        assert_ne!(style_key, "voxcpm_default");
        assert!(style_snap.is_none());
        shared
            .publish_prompt(&style_key, prompt_v1)
            .expect("style key publish");
        assert!(shared.get_prompt("voxcpm_default").is_none());
    }
}
