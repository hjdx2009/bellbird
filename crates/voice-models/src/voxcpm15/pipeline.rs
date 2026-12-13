//! Vox streaming orchestration. AR and AudioVAE own independent thread pools.
//! The bounded patch channel preserves ordering across sentence boundaries.
use std::path::PathBuf;

use super::audio_vae_encoder::AudioVaeEncoder;
use super::*;
use crate::ref_audio::preprocess_reference_pcm16;
use crate::runtime::subgraph::{
    parse_android_staged_manifest, resolve_voxcpm_accel_bundle, AccelBackendHealth,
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

// Keep validated views tied to the lifetime of both mappings. Only the model
// structure lives here. Decoder state, scratch, cancellation and PCM are per job.
self_cell::self_cell! {
    struct PreparedVox {
        owner: (Arc<QttsContainer>, Arc<RepackCache>),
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
    htp_health: Arc<AccelBackendHealth>,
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
        let htp_health = Arc::clone(&htp_bundle.health);
        let has_audio_encoder =
            dims_preview.is_v2 && AudioVaeEncoder::has_encoder_weights(&container);
        let mut voices = container.voices();
        let prepared = PreparedVox::try_new((container, repack), |(model, cache)| {
            VoxCpm15Engine::load_with_bundle_and_precision(
                model,
                cache,
                profile.isa_tier,
                &shared,
                &htp_bundle,
                vocoder_precision,
            )
        })?;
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
            htp_health,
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

fn send_item_cancellable(tx: &StreamSender, item: StreamItem, cancel: &CancelToken) -> bool {
    tx.send(item, cancel).is_ok()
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
        let voice_exists = self.voices.iter().any(|voice| voice.voice_id == voice_id)
            || self
                .custom_voices
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .iter()
                .any(|voice| voice.voice_id == voice_id);
        if !voice_exists {
            return Err(TtsError::UnknownVoice(voice_id));
        }
        let decoder_factory = self.decoder_factory.clone();
        let prepared = Arc::clone(&self.prepared);
        let htp_health = Arc::clone(&self.htp_health);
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
        let max_concurrent = if self
            .prepared
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .borrow_dependent()
            .execution_profile()
            .offloads_lm()
            && !self.htp_health.is_poisoned()
        {
            1
        } else {
            2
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
                let (resident, reused) = match crate::runtime::subgraph::recover_resident_if_poisoned(
                    &prepared,
                    &htp_health,
                    |cur| cur.borrow_dependent().execution_profile().offloads_loc_dit(),
                    |cur| {
                        let (container, repack) = cur.borrow_owner();
                        PreparedVox::try_new(
                            (Arc::clone(container), Arc::clone(repack)),
                            |(model, cache)| {
                                VoxCpm15Engine::load_with_bundle_and_precision(
                                    model,
                                    cache,
                                    profile.isa_tier,
                                    &shared,
                                    &VoxCpmHtpBundle::cpu_only(),
                                    vocoder_precision,
                                )
                            },
                        )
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
                    SentenceBreak { pause_ms: u32 },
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
                             scaler: &mut SonicStreamScaler,
                             sonic: &mut StageTimer,
                             gain_db: f32,
                             emit_24k: &mut dyn FnMut(&[f32], f32) -> bool|
                             -> bool {
                                let tail_24k = resample.measure(|| resampler.push(&[], true));
                                let out_tail = if use_rate {
                                    let mut s = sonic.measure(|| scaler.push(&tail_24k, speech_rate));
                                    s.extend_from_slice(&sonic.measure(|| scaler.flush(speech_rate)));
                                    s
                                } else {
                                    tail_24k
                                };
                                emit_24k(&out_tail, gain_db)
                            };

                        while let Ok(msg) = patch_rx.recv() {
                            if cancel_voc.is_cancelled() || failed_voc.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                            let mut break_pause_ms: Option<u32> = None;
                            let mut next_gain_db: Option<f32> = None;
                            match msg {
                                VocMsg::SentenceStart { gain_db } => {
                                    active_gain_db = gain_db;
                                    continue;
                                }
                                VocMsg::SentenceBreak { pause_ms } => {
                                    break_pause_ms = Some(pause_ms);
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
                                                Ok(VocMsg::SentenceBreak { pause_ms }) => {
                                                    break_pause_ms = Some(pause_ms);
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
                                    let out_24k = if use_rate {
                                        sonic.measure(|| scaler.push(&pcm_24k, speech_rate))
                                    } else {
                                        pcm_24k
                                    };
                                    if !emit_24k(&out_24k, active_gain_db) {
                                        return Err(TtsError::Cancelled);
                                    }
                                    emitted_first = true;
                                }
                            }
                            if let Some(pause_ms) = break_pause_ms {
                                let clamped_ms = (pause_ms as usize).min(1500);
                                let pause_samples = (AUDIO_SAMPLE_RATE as usize * clamped_ms) / 1000;
                                let silence = vec![0u8; pause_samples * AUDIO_BYTES_PER_SAMPLE];
                                if !flush_tail(
                                    &mut resampler,
                                    &mut resample,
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
                                active_gain_db = 0.0;
                            }
                            if let Some(g) = next_gain_db {
                                active_gain_db = g;
                            }
                        }

                        let _ = flush_tail(
                            &mut resampler,
                            &mut resample,
                            &mut scaler,
                            &mut sonic,
                            active_gain_db,
                            &mut emit_24k,
                        );
                        Ok(())
                    });

                    // Stream every sentence with persistent voice-locking prompt!
                    let mut ar_res: Result<(), TtsError> = Ok(());
                    let mut active_prompt = None;
                    let mut prev_pause_ms = INTER_SENTENCE_PAUSE_MS as u32;

                    for (s_idx, sentence_obj) in sentences.iter().enumerate() {
                        if cancel_worker.is_cancelled() {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        if s_idx > 0
                            && patch_tx
                                .send(VocMsg::SentenceBreak {
                                    pause_ms: prev_pause_ms,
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
                        if active_prompt.is_none() {
                            active_prompt = shared
                                .prompts
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .get(&voice_id)
                                .cloned();
                        }
                        let perf_hint = if htp_offloaded && level() < ThermalLevel::Moderate {
                            htp_perf_hint
                        } else {
                            PerfHint::from_thermal(level())
                        };
                        // Lazily pre-encode `LocEnc` embeddings once for disk-loaded `.bbvoice`
                        // characters so all subsequent sentences skip `LocEnc` and hit KV cache.
                        if let Some(ref mut pr) = active_prompt {
                            if pr.cached_feat_embeds.is_none() && !pr.prompt_patches.is_empty() {
                                match eng.preencode_prompt_patches(
                                    &ar_pool,
                                    &pr.prompt_patches,
                                    perf_hint,
                                    &cancel_worker,
                                ) {
                                    Ok(embeds) => {
                                        shared.update_cached_feat_embeds(&voice_id, embeds.clone());
                                        pr.cached_feat_embeds = Some(embeds);
                                    }
                                    Err(err) => {
                                        ar_res = Err(err);
                                        break;
                                    }
                                }
                            }
                        }

                        // Resolve per-sentence prosody control when voice anchor is locked.
                        // Never distorts cold-start anchor sentence; bounded 450ms wait budget.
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
                                (None, INTER_SENTENCE_PAUSE_MS as u32, 0.0, false)
                            };

                        // Protect HTP 256-slot static KV budget on unusually long sentences ONLY
                        // for auto-generated prosody controls (never altering OFF or ManualOverride).
                        // Uses the exact `encode_control_tag` + `encode_tts_prompt_after_control`
                        // token count and leaves >= 64 decode slots (~10.2s) of headroom.
                        if from_auto_prosody && lm_offloaded {
                            const HTP_MAX_SEQ: usize = 256;
                            const MIN_HTP_DECODE_HEADROOM: usize = 64;
                            if let Some(ref ctrl) = sent_control {
                                let ref_patches = active_prompt
                                    .as_ref()
                                    .map_or(0, |p| p.prompt_patches.len());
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
                            prompt: active_prompt.clone(),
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
                                    active_prompt = Some(shared.publish_prompt(&voice_id, vp));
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
}
