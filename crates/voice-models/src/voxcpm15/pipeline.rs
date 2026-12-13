//! Vox streaming orchestration. AR and AudioVAE own independent thread pools.
//! The bounded patch channel preserves ordering across sentence boundaries.
use super::*;
use crate::runtime::subgraph::{resolve_voxcpm_htp_bundle, AccelBackendHealth};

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

        // Opt-in pure B=1 HTP plugin path: use explicit `config.htp.plugin_dir` when set, else
        // auto-discover a sibling `libvoice_plugin_qnn.so` on Android (`dladdr`).
        let dims_preview = VoxCpm15Dims::from_qtts(&container)?;
        let vocoder_precision = config.vocoder_precision.unwrap_or(VocoderPrecision::Auto);
        let mut htp_cfg = config.htp.clone();
        if htp_cfg.plugin_dir.is_none() {
            htp_cfg.plugin_dir = voice_hal::plugin_abi::discover_sibling_plugin_dir();
        }
        let htp_perf_hint = htp_cfg.initial_perf_hint;
        let htp_bundle = if dims_preview.is_v2 {
            resolve_voxcpm_htp_bundle(
                &profile,
                cache_dir,
                container.model_fingerprint,
                true,
                &htp_cfg,
            )
        } else {
            VoxCpmHtpBundle::cpu_only()
        };
        let htp_health = Arc::clone(&htp_bundle.health);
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
        self.voices.clone()
    }

    fn supports_style_control(&self) -> bool {
        self.load_stats.dims.is_v2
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
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let text = req.text.trim().to_owned();
        if text.is_empty() {
            return Err(TtsError::InvalidArgument("text must not be empty".into()));
        }

        let style_control = if self.load_stats.dims.is_v2 {
            control_prompt
                .as_deref()
                .and_then(crate::style::sanitize_control_prompt)
        } else {
            None
        };
        let speech_rate = req.clamped_rate();
        let voice_id = req.voice_id;
        if !self.voices.iter().any(|voice| voice.voice_id == voice_id) {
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
                let mut reused = true;
                let resident = {
                    let current = Arc::clone(&prepared.read().unwrap_or_else(|e| e.into_inner()));
                    if htp_health.is_poisoned()
                        && current
                            .borrow_dependent()
                            .execution_profile()
                            .offloads_loc_dit()
                    {
                        let mut slot = prepared.write().unwrap_or_else(|e| e.into_inner());
                        if slot.borrow_dependent().execution_profile().offloads_loc_dit() {
                            crate::diagnostics::log(|| {
                                "[voice-hetero] HTP backend poisoned on prior request; recovering resident engine onto CpuOnly"
                                    .into()
                            });
                            let (container, repack) = slot.borrow_owner();
                            match PreparedVox::try_new(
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
                            ) {
                                Ok(cpu_resident) => {
                                    *slot = Arc::new(cpu_resident);
                                    reused = false;
                                }
                                Err(e) => {
                                    let _ = send_item_cancellable(
                                        &tx,
                                        StreamItem::Error(e),
                                        &cancel_worker,
                                    );
                                    return;
                                }
                            }
                        }
                        Arc::clone(&slot)
                    } else {
                        current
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
                    StageTimer::new(Stage::Frontend, "cpu").measure(|| split_sentences(&text));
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
                    Patch(Vec<f32>),
                    SentenceBreak,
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
                        let pause_samples =
                            (AUDIO_SAMPLE_RATE as usize * INTER_SENTENCE_PAUSE_MS) / 1000;
                        let silence_bytes = vec![0u8; pause_samples * AUDIO_BYTES_PER_SAMPLE];
                        let mut emitted_first = false;

                        let mut batch_buf: Vec<f32> = Vec::new();

                        let mut emit_24k = |samples_24k: &[f32]| -> bool {
                            if samples_24k.is_empty() {
                                return true;
                            }
                            let mut bytes =
                                vec![0u8; samples_24k.len() * AUDIO_BYTES_PER_SAMPLE];
                            let n = f32_to_pcm16_le(samples_24k, &mut bytes);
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
                             emit_24k: &mut dyn FnMut(&[f32]) -> bool|
                             -> bool {
                                let tail_24k = resample.measure(|| resampler.push(&[], true));
                                let out_tail = if use_rate {
                                    let mut s = sonic.measure(|| scaler.push(&tail_24k, speech_rate));
                                    s.extend_from_slice(&sonic.measure(|| scaler.flush(speech_rate)));
                                    s
                                } else {
                                    tail_24k
                                };
                                emit_24k(&out_tail)
                            };

                        while let Ok(msg) = patch_rx.recv() {
                            if cancel_voc.is_cancelled() || failed_voc.load(Ordering::Acquire) {
                                return Err(TtsError::Cancelled);
                            }
                            let mut hit_break = matches!(msg, VocMsg::SentenceBreak);
                            if let VocMsg::Patch(patch) = msg {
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
                                            Ok(VocMsg::SentenceBreak) => {
                                                hit_break = true;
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
                                if !emit_24k(&out_24k) {
                                    return Err(TtsError::Cancelled);
                                }
                                emitted_first = true;
                            }
                            if hit_break {
                                if !flush_tail(
                                    &mut resampler,
                                    &mut resample,
                                    &mut scaler,
                                    &mut sonic,
                                    &mut emit_24k,
                                ) || (!silence_bytes.is_empty()
                                    && !send_item_cancellable(
                                        &tx_voc,
                                        StreamItem::PcmBytes(silence_bytes.clone()),
                                        &cancel_voc,
                                    ))
                                {
                                    return Err(TtsError::Cancelled);
                                }
                                decoder.reset();
                                resampler = StreamingResampler::new(native_sr, AUDIO_SAMPLE_RATE);
                            }
                        }

                        let _ = flush_tail(
                            &mut resampler,
                            &mut resample,
                            &mut scaler,
                            &mut sonic,
                            &mut emit_24k,
                        );
                        Ok(())
                    });

                    // Stream every sentence with persistent voice-locking prompt!
                    let mut ar_res: Result<(), TtsError> = Ok(());
                    let mut active_prompt = None;

                    for (s_idx, sentence) in sentences.iter().enumerate() {
                        if cancel_worker.is_cancelled() {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
                        if s_idx > 0 && patch_tx.send(VocMsg::SentenceBreak).is_err() {
                            ar_res = Err(TtsError::Cancelled);
                            break;
                        }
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
                        let cfg = VoxCpmGenerateConfig {
                            text: sentence.clone(),
                            retry_badcase: false, // Streaming mode yields immediately
                            seed: 42u64.wrapping_add(s_idx as u64),
                            prompt: active_prompt.clone(),
                            perf_hint,
                            // Apply style control only once the voice anchor is locked so switching
                            // presets modulates pace/tone on the same speaker instead of drawing a
                            // different random cold-start speaker.
                            style_control: if active_prompt.is_some() {
                                style_control.clone()
                            } else {
                                None
                            },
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
