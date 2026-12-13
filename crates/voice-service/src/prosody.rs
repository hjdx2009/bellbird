//! Decoupled lifecycle, epoch-guarded hot-swap, and bounded async scheduling for optional
//! System 1 prosody direction (`GLOBAL_PROSODY`).
//!
//! Guarantees:
//! - Short-lock snapshots only: model loading, inference, `Drop` (unmap + pool join), and JNI
//!   callbacks NEVER execute while holding the state mutex.
//! - Monotonic `epoch` prevents slow background loads from resurrecting after a newer `OFF`
//!   toggle or model switch.
//! - Unloads the previous model BEFORE mapping the next model (no dual-residency OOM on 8 GB).
//! - Separates read-only TTS `CancelToken` from independent classifier `task_cancel: AtomicBool`
//!   so `OFF`, model switch, or timeout NEVER cancels the active TTS audio stream.
//! - Never logs raw book text.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use voice_contract::{
    CancelToken, ModelSource, ProsodyDecision, ProsodyDecisionSource, ProsodyIntensity,
    ProsodyMode, ProsodyModelSummary, ProsodyRequest, ProsodyResolver, ProsodyState, ThermalLevel,
    TtsError,
};
use voice_hal::DeviceProfile;
use voice_prosody::{
    inspect_prosody_qtts, validate_prosody_qtts_streaming, ProsodyDirector, QttsProsodyDirector,
    RulesOnlyDirector,
};

/// Status snapshot exported to Settings UI via `bellbird_prosody_status_json`.
#[derive(Debug, Clone)]
pub struct ProsodyStatusSnapshot {
    pub mode: ProsodyMode,
    pub intensity: ProsodyIntensity,
    pub state: ProsodyState,
    pub epoch: u64,
    pub active_path: Option<String>,
    pub model: Option<ProsodyModelSummary>,
    pub last_error: Option<String>,
    pub auto_hits: u64,
    pub rules_hits: u64,
    pub fallbacks: u64,
    pub timeouts: u64,
}

struct PendingJob {
    stream_id: u64,
    sentence_index: usize,
    epoch: u64,
    task_cancel: Arc<AtomicBool>,
    done: Arc<(Mutex<Option<Option<ProsodyDecision>>>, Condvar)>,
}

struct ProsodySlot {
    epoch: u64,
    mode: ProsodyMode,
    intensity: ProsodyIntensity,
    state: ProsodyState,
    active_path: Option<String>,
    active_summary: Option<ProsodyModelSummary>,
    last_error: Option<String>,
    director: Option<Arc<dyn ProsodyDirector>>,
    epoch_cancel: Arc<AtomicBool>,
    prefetch: Option<PendingJob>,
    auto_hits: u64,
    rules_hits: u64,
    fallbacks: u64,
    timeouts: u64,
}

impl Default for ProsodySlot {
    fn default() -> Self {
        Self {
            epoch: 0,
            mode: ProsodyMode::Off,
            intensity: ProsodyIntensity::Standard,
            state: ProsodyState::Off,
            active_path: None,
            active_summary: None,
            last_error: None,
            director: None,
            epoch_cancel: Arc::new(AtomicBool::new(false)),
            prefetch: None,
            auto_hits: 0,
            rules_hits: 0,
            fallbacks: 0,
            timeouts: 0,
        }
    }
}

pub struct ProsodyManager {
    slot: Mutex<ProsodySlot>,
    rules_director: RulesOnlyDirector,
    stream_seq: AtomicU64,
    active_workers: Arc<(Mutex<usize>, Condvar)>,
}

impl Default for ProsodyManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ProsodyManager {
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(ProsodySlot::default()),
            rules_director: RulesOnlyDirector::new(),
            stream_seq: AtomicU64::new(1),
            active_workers: Arc::new((Mutex::new(0), Condvar::new())),
        }
    }

    fn wait_workers_drained(&self, max_wait_ms: u64) {
        let (lock, cv) = &*self.active_workers;
        let deadline = Instant::now() + Duration::from_millis(max_wait_ms);
        let mut count = lock.lock().unwrap_or_else(|e| e.into_inner());
        while *count > 0 {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let (g, _) = cv
                .wait_timeout(count, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            count = g;
        }
    }

    pub fn next_stream_id(&self) -> u64 {
        self.stream_seq.fetch_add(1, Ordering::Relaxed)
    }

    /// Update mode and intensity. Setting `ProsodyMode::Off` immediately bumps `epoch`, cancels
    /// any in-flight load/classification, and drops the loaded director OUTSIDE the lock.
    pub fn set_config(&self, mode: ProsodyMode, intensity: ProsodyIntensity) {
        let (old_director, old_prefetch_cancel) = {
            let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            let mode_changed = s.mode != mode;
            s.intensity = intensity;
            if !mode_changed {
                return;
            }
            s.mode = mode;
            s.epoch = s.epoch.wrapping_add(1);
            let prev_cancel = std::mem::replace(&mut s.epoch_cancel, Arc::new(AtomicBool::new(false)));
            prev_cancel.store(true, Ordering::Release);
            let old_pf = s.prefetch.take().map(|p| p.task_cancel);
            let old_dir = if mode == ProsodyMode::Off {
                s.active_path = None;
                s.active_summary = None;
                s.last_error = None;
                s.state = if s.director.is_some() {
                    ProsodyState::Unloading
                } else {
                    ProsodyState::Off
                };
                s.director.take()
            } else if mode == ProsodyMode::RulesOnly {
                s.active_path = None;
                s.active_summary = None;
                s.last_error = None;
                s.state = ProsodyState::Ready;
                s.director.take()
            } else {
                // AutoModel
                s.state = if s.director.is_some() {
                    ProsodyState::Ready
                } else {
                    ProsodyState::Unloaded
                };
                None
            };
            (old_dir, old_pf)
        };
        if let Some(pf) = old_prefetch_cancel {
            pf.store(true, Ordering::Release);
        }
        // Drop director (munmap + pool join) strictly OUTSIDE lock!
        drop(old_director);
        if mode == ProsodyMode::Off {
            self.wait_workers_drained(200);
            let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            if s.mode == ProsodyMode::Off && s.director.is_none() {
                s.state = ProsodyState::Off;
            }
        }
    }

    /// Explicitly unload any resident model (e.g., idle eviction or explicit settings toggle).
    pub fn unload(&self) {
        let (my_epoch, old_dir, old_pf) = {
            let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            s.epoch = s.epoch.wrapping_add(1);
            let prev_cancel = std::mem::replace(&mut s.epoch_cancel, Arc::new(AtomicBool::new(false)));
            prev_cancel.store(true, Ordering::Release);
            let old_pf = s.prefetch.take().map(|p| p.task_cancel);
            let old_dir = s.director.take();
            s.active_path = None;
            s.active_summary = None;
            s.last_error = None;
            s.state = if old_dir.is_some() {
                ProsodyState::Unloading
            } else if s.mode == ProsodyMode::Off {
                ProsodyState::Off
            } else {
                ProsodyState::Unloaded
            };
            (s.epoch, old_dir, old_pf)
        };
        if let Some(pf) = old_pf {
            pf.store(true, Ordering::Release);
        }
        drop(old_dir);
        self.wait_workers_drained(200);
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.epoch == my_epoch && s.director.is_none() {
            s.state = if s.mode == ProsodyMode::Off {
                ProsodyState::Off
            } else {
                ProsodyState::Unloaded
            };
        }
    }

    /// Load or atomically hot-swap a System 1 director using a custom loader closure
    /// (enables deterministic unit testing with fake directors as well as real `.qtts` loading).
    ///
    /// Unloads any existing director BEFORE invoking `loader` to prevent dual-residency OOM
    /// spikes on 8 GB devices, and checks `epoch` before committing so slow loads never
    /// resurrect after a newer `OFF` or switch.
    pub fn load_with<F>(&self, path_label: Option<String>, loader: F) -> Result<ProsodyModelSummary, TtsError>
    where
        F: FnOnce(&AtomicBool) -> Result<Arc<dyn ProsodyDirector>, TtsError>,
    {
        let (my_epoch, load_cancel, old_dir, old_pf) = {
            let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
            // Fast path: already loaded from the exact same path
            if path_label.is_some()
                && s.active_path == path_label
                && s.director.is_some()
                && s.state == ProsodyState::Ready
            {
                if let Some(sum) = s.active_summary.clone() {
                    return Ok(sum);
                }
            }
            s.epoch = s.epoch.wrapping_add(1);
            let my_epoch = s.epoch;
            let new_cancel = Arc::new(AtomicBool::new(false));
            let prev_cancel = std::mem::replace(&mut s.epoch_cancel, Arc::clone(&new_cancel));
            prev_cancel.store(true, Ordering::Release);
            let old_pf = s.prefetch.take().map(|p| p.task_cancel);
            // Unload previous model BEFORE loading next (prevents 2x520MB peak on 8GB phones)
            let old_dir = s.director.take();
            s.active_path = None;
            s.active_summary = None;
            s.last_error = None;
            s.state = ProsodyState::Loading;
            (my_epoch, new_cancel, old_dir, old_pf)
        };

        if let Some(pf) = old_pf {
            pf.store(true, Ordering::Release);
        }
        drop(old_dir);
        // Wait for any cancelled prior classifier worker to drop its Arc<dyn ProsodyDirector>
        // before loading the new model so we never hold two models simultaneously in RAM.
        self.wait_workers_drained(250);

        // Execute heavy disk/mmap/KV-build strictly OUTSIDE lock
        let loaded = loader(&load_cancel);

        match loaded {
            Ok(new_dir) => {
                let summary = new_dir.summary().clone();
                let mut discard: Option<Arc<dyn ProsodyDirector>> = None;
                let commit_ok = {
                    let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                    if s.epoch != my_epoch || s.mode == ProsodyMode::Off {
                        discard = Some(new_dir);
                        false
                    } else {
                        s.director = Some(new_dir);
                        s.active_path = path_label;
                        s.active_summary = Some(summary.clone());
                        s.last_error = None;
                        s.state = ProsodyState::Ready;
                        true
                    }
                };
                // Drop stale director OUTSIDE lock if superseded while loading
                drop(discard);
                if commit_ok {
                    Ok(summary)
                } else {
                    Err(TtsError::Cancelled)
                }
            }
            Err(err) => {
                let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
                if s.epoch == my_epoch {
                    if matches!(err, TtsError::Cancelled) {
                        s.state = if s.mode == ProsodyMode::Off {
                            ProsodyState::Off
                        } else {
                            ProsodyState::Unloaded
                        };
                    } else {
                        s.state = ProsodyState::Error;
                        s.last_error = Some(err.to_string());
                    }
                }
                Err(err)
            }
        }
    }

    pub fn load_from_source(
        &self,
        source: ModelSource,
        path_label: Option<String>,
        device: DeviceProfile,
    ) -> Result<ProsodyModelSummary, TtsError> {
        self.load_with(path_label, move |cancel| {
            let dir = QttsProsodyDirector::open(&source, &device, cancel)?;
            Ok(Arc::new(dir) as Arc<dyn ProsodyDirector>)
        })
    }

    pub fn status(&self) -> ProsodyStatusSnapshot {
        let s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        ProsodyStatusSnapshot {
            mode: s.mode,
            intensity: s.intensity,
            state: s.state,
            epoch: s.epoch,
            active_path: s.active_path.clone(),
            model: s.active_summary.clone(),
            last_error: s.last_error.clone(),
            auto_hits: s.auto_hits,
            rules_hits: s.rules_hits,
            fallbacks: s.fallbacks,
            timeouts: s.timeouts,
        }
    }

    /// Returns `true` only when prosody is enabled (`RulesOnly` or `AutoModel`).
    /// When `Off`, TTS pipelines receive `None` and run 100% on the untouched manual baseline path.
    pub fn is_enabled(&self) -> bool {
        let s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        s.mode != ProsodyMode::Off
    }

    fn record_outcome(&self, source: Option<ProsodyDecisionSource>, timed_out: bool) {
        let mut s = self.slot.lock().unwrap_or_else(|e| e.into_inner());
        if timed_out {
            s.timeouts += 1;
            s.fallbacks += 1;
            return;
        }
        match source {
            Some(ProsodyDecisionSource::AutoModel) => s.auto_hits += 1,
            Some(ProsodyDecisionSource::Rules) => s.rules_hits += 1,
            _ => s.fallbacks += 1,
        }
    }

    fn spawn_classify_job(
        &self,
        director: Arc<dyn ProsodyDirector>,
        raw_text: String,
        intensity: ProsodyIntensity,
        stream_cancel: CancelToken,
        task_cancel: Arc<AtomicBool>,
        epoch_cancel: Arc<AtomicBool>,
    ) -> Arc<(Mutex<Option<Option<ProsodyDecision>>>, Condvar)> {
        let done = Arc::new((Mutex::new(None), Condvar::new()));
        let done_bg = Arc::clone(&done);
        let active_workers = Arc::clone(&self.active_workers);
        {
            let mut cnt = active_workers.0.lock().unwrap_or_else(|e| e.into_inner());
            *cnt += 1;
        }
        let spawned = std::thread::Builder::new()
            .name("prosody-sys1".into())
            .spawn(move || {
                struct WorkerGuard(Arc<(Mutex<usize>, Condvar)>);
                impl Drop for WorkerGuard {
                    fn drop(&mut self) {
                        let mut cnt = self.0 .0.lock().unwrap_or_else(|e| e.into_inner());
                        *cnt = cnt.saturating_sub(1);
                        if *cnt == 0 {
                            self.0 .1.notify_all();
                        }
                    }
                }
                let _guard = WorkerGuard(active_workers);
                let res = if task_cancel.load(Ordering::Acquire)
                    || epoch_cancel.load(Ordering::Acquire)
                {
                    None
                } else {
                    director
                        .direct_sentence(&raw_text, intensity, &stream_cancel, &task_cancel)
                        .ok()
                        .flatten()
                };
                // Drop director BEFORE notifying worker drain so `active_workers == 0` guarantees
                // the previous model's Arc refcount has already decremented!
                drop(director);
                let (lock, cv) = &*done_bg;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                *guard = Some(res);
                cv.notify_all();
            });
        if spawned.is_err() {
            let mut cnt = self.active_workers.0.lock().unwrap_or_else(|e| e.into_inner());
            *cnt = cnt.saturating_sub(1);
            if *cnt == 0 {
                self.active_workers.1.notify_all();
            }
        }
        done
    }

    fn wait_for_job(
        done: &Arc<(Mutex<Option<Option<ProsodyDecision>>>, Condvar)>,
        stream_cancel: &CancelToken,
        task_cancel: &AtomicBool,
        epoch_cancel: &AtomicBool,
        timeout_ms: u64,
    ) -> (Option<ProsodyDecision>, bool) {
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
        let (lock, cv) = &**done;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if let Some(res) = guard.take() {
                if epoch_cancel.load(Ordering::Acquire) || stream_cancel.is_cancelled() {
                    return (None, false);
                }
                return (res, false);
            }
            if stream_cancel.is_cancelled() || epoch_cancel.load(Ordering::Acquire) {
                task_cancel.store(true, Ordering::Release);
                return (None, false);
            }
            let now = Instant::now();
            if now >= deadline {
                // Timeout: cancel ONLY the classifier job, NEVER the TTS stream CancelToken!
                task_cancel.store(true, Ordering::Release);
                return (None, true);
            }
            // Wake every <= 15ms to observe external CancelToken / epoch_cancel promptly
            let step = (deadline - now).min(Duration::from_millis(15));
            let (g, _) = cv
                .wait_timeout(guard, step)
                .unwrap_or_else(|e| e.into_inner());
            guard = g;
        }
    }
}

/// Lightweight `ProsodyResolver` handle passed into `VoicePipeline` (holds NO model `Arc`).
pub struct ServiceProsodyResolver {
    mgr: &'static ProsodyManager,
}

impl ServiceProsodyResolver {
    pub fn new(mgr: &'static ProsodyManager) -> Self {
        Self { mgr }
    }
}

impl ProsodyResolver for ServiceProsodyResolver {
    fn resolve(&self, req: &ProsodyRequest<'_>) -> Option<ProsodyDecision> {
        if req.cancel.is_cancelled() {
            return None;
        }

        let (epoch, mode, intensity, director, epoch_cancel, matched_prefetch) = {
            let mut s = self.mgr.slot.lock().unwrap_or_else(|e| e.into_inner());
            if s.mode == ProsodyMode::Off {
                return None;
            }
            let matched = if let Some(pf) = s.prefetch.as_ref() {
                if pf.stream_id == req.stream_id
                    && pf.sentence_index == req.sentence_index
                    && pf.epoch == s.epoch
                {
                    s.prefetch.take()
                } else {
                    None
                }
            } else {
                None
            };
            (
                s.epoch,
                s.mode,
                s.intensity,
                s.director.clone(),
                Arc::clone(&s.epoch_cancel),
                matched,
            )
        };

        // Thermal protection: degrade neural inference to RulesOnly under Moderate+ thermal pressure
        if mode == ProsodyMode::RulesOnly
            || (mode == ProsodyMode::AutoModel && req.thermal >= ThermalLevel::Moderate)
        {
            if let Some(pf) = matched_prefetch {
                pf.task_cancel.store(true, Ordering::Release);
            }
            let dummy_cancel = AtomicBool::new(false);
            let res = self
                .mgr
                .rules_director
                .direct_sentence(req.raw_text, intensity, req.cancel, &dummy_cancel)
                .ok()
                .flatten();
            self.mgr.record_outcome(res.as_ref().map(|d| d.source), false);
            return res;
        }

        // AutoModel path
        if let Some(pf) = matched_prefetch {
            let (res, timed_out) = ProsodyManager::wait_for_job(
                &pf.done,
                req.cancel,
                &pf.task_cancel,
                &epoch_cancel,
                req.timeout_ms,
            );
            // Re-check epoch before accepting result
            let epoch_ok = self.mgr.slot.lock().unwrap_or_else(|e| e.into_inner()).epoch == epoch;
            let final_res = if epoch_ok { res } else { None };
            self.mgr
                .record_outcome(final_res.as_ref().map(|d| d.source), timed_out);
            return final_res;
        }

        let Some(dir) = director else {
            self.mgr.record_outcome(None, false);
            return None;
        };

        let task_cancel = Arc::new(AtomicBool::new(false));
        let done = self.mgr.spawn_classify_job(
            dir,
            req.raw_text.to_owned(),
            intensity,
            req.cancel.clone(),
            Arc::clone(&task_cancel),
            Arc::clone(&epoch_cancel),
        );
        let (res, timed_out) = ProsodyManager::wait_for_job(
            &done,
            req.cancel,
            &task_cancel,
            &epoch_cancel,
            req.timeout_ms,
        );
        let epoch_ok = self.mgr.slot.lock().unwrap_or_else(|e| e.into_inner()).epoch == epoch;
        let final_res = if epoch_ok { res } else { None };
        self.mgr
            .record_outcome(final_res.as_ref().map(|d| d.source), timed_out);
        final_res
    }

    fn prefetch(&self, req: &ProsodyRequest<'_>) {
        if req.cancel.is_cancelled() || req.thermal >= ThermalLevel::Moderate {
            return;
        }
        let (epoch, intensity, director, epoch_cancel, old_pf) = {
            let mut s = self.mgr.slot.lock().unwrap_or_else(|e| e.into_inner());
            if s.mode != ProsodyMode::AutoModel {
                return;
            }
            let Some(dir) = s.director.clone() else {
                return;
            };
            // Cancel any stale prior prefetch job
            let old = s.prefetch.take().map(|p| p.task_cancel);
            (s.epoch, s.intensity, dir, Arc::clone(&s.epoch_cancel), old)
        };
        if let Some(old_c) = old_pf {
            old_c.store(true, Ordering::Release);
        }

        let task_cancel = Arc::new(AtomicBool::new(false));
        let done = self.mgr.spawn_classify_job(
            director,
            req.raw_text.to_owned(),
            intensity,
            req.cancel.clone(),
            Arc::clone(&task_cancel),
            Arc::clone(&epoch_cancel),
        );

        let mut s = self.mgr.slot.lock().unwrap_or_else(|e| e.into_inner());
        if s.epoch == epoch && s.mode == ProsodyMode::AutoModel {
            s.prefetch = Some(PendingJob {
                stream_id: req.stream_id,
                sentence_index: req.sentence_index,
                epoch,
                task_cancel,
                done,
            });
        } else {
            task_cancel.store(true, Ordering::Release);
        }
    }
}

static GLOBAL_PROSODY: OnceLock<ProsodyManager> = OnceLock::new();

pub fn global_prosody() -> &'static ProsodyManager {
    GLOBAL_PROSODY.get_or_init(ProsodyManager::new)
}

pub fn active_resolver_if_enabled() -> Option<Arc<dyn ProsodyResolver>> {
    let mgr = global_prosody();
    if mgr.is_enabled() {
        Some(Arc::new(ServiceProsodyResolver::new(mgr)))
    } else {
        None
    }
}

pub fn inspect_model_file(path: &Path) -> Result<ProsodyModelSummary, TtsError> {
    inspect_prosody_qtts(path)
}

pub fn validate_model_file_streaming(path: &Path) -> Result<(ProsodyModelSummary, [u8; 16]), TtsError> {
    validate_prosody_qtts_streaming(path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    struct FakeDirector {
        summary: ProsodyModelSummary,
        delay_ms: u64,
        control: Option<String>,
        dropped: Arc<AtomicUsize>,
    }

    impl Drop for FakeDirector {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl ProsodyDirector for FakeDirector {
        fn summary(&self) -> &ProsodyModelSummary {
            &self.summary
        }

        fn direct_sentence(
            &self,
            _raw: &str,
            _intensity: ProsodyIntensity,
            stream_cancel: &CancelToken,
            task_cancel: &AtomicBool,
        ) -> Result<Option<ProsodyDecision>, TtsError> {
            let start = Instant::now();
            while start.elapsed() < Duration::from_millis(self.delay_ms) {
                if stream_cancel.is_cancelled() || task_cancel.load(Ordering::Acquire) {
                    return Ok(None);
                }
                std::thread::sleep(Duration::from_millis(2));
            }
            Ok(Some(ProsodyDecision {
                control_prompt: self.control.clone(),
                pause_after_ms: 260,
                gain_db: 0.0,
                source: ProsodyDecisionSource::AutoModel,
            }))
        }
    }

    fn fake_summary(id: &str) -> ProsodyModelSummary {
        ProsodyModelSummary {
            model_id: id.into(),
            display_name: id.into(),
            backbone: "qwen3".into(),
            quant: "q8_0_g32".into(),
            schema_version: 1,
            file_size_bytes: 1024,
            label_count: 6,
        }
    }

    #[test]
    fn slow_load_cannot_resurrect_after_off() {
        let mgr = Arc::new(ProsodyManager::new());
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let dropped = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(AtomicBool::new(false));

        let mgr_bg = Arc::clone(&mgr);
        let dropped_bg = Arc::clone(&dropped);
        let entered_bg = Arc::clone(&entered);
        let h = std::thread::spawn(move || {
            mgr_bg.load_with(Some("slow.qtts".into()), move |cancel| {
                entered_bg.store(true, Ordering::Release);
                while !cancel.load(Ordering::Acquire) {
                    std::thread::sleep(Duration::from_millis(5));
                }
                // Simulate loader finishing anyway right as cancel arrived
                Ok(Arc::new(FakeDirector {
                    summary: fake_summary("slow"),
                    delay_ms: 5,
                    control: Some("愤怒".into()),
                    dropped: dropped_bg,
                }) as Arc<dyn ProsodyDirector>)
            })
        });

        while !entered.load(Ordering::Acquire) {
            std::thread::sleep(Duration::from_millis(2));
        }
        mgr.set_config(ProsodyMode::Off, ProsodyIntensity::Standard);
        let res = h.join().unwrap();
        assert!(matches!(res, Err(TtsError::Cancelled)));
        assert_eq!(mgr.status().state, ProsodyState::Off);
        assert!(mgr.status().model.is_none());
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn hot_swap_unloads_old_before_loading_new_and_timeout_does_not_cancel_stream() {
        let mgr: &'static ProsodyManager = Box::leak(Box::new(ProsodyManager::new()));
        mgr.set_config(ProsodyMode::AutoModel, ProsodyIntensity::Standard);
        let dropped_a = Arc::new(AtomicUsize::new(0));
        let dropped_b = Arc::new(AtomicUsize::new(0));

        mgr.load_with(Some("a.qtts".into()), |_| {
            Ok(Arc::new(FakeDirector {
                summary: fake_summary("A"),
                delay_ms: 200,
                control: Some("温柔".into()),
                dropped: Arc::clone(&dropped_a),
            }))
        })
        .unwrap();

        // Timeout on slow director MUST NOT cancel the TTS CancelToken!
        let resolver = ServiceProsodyResolver::new(mgr);
        let stream_cancel = CancelToken::new();
        let req = ProsodyRequest {
            raw_text: "测试",
            spoken_text: "测试",
            stream_id: 1,
            sentence_index: 0,
            thermal: ThermalLevel::None,
            cancel: &stream_cancel,
            timeout_ms: 25,
        };
        assert!(resolver.resolve(&req).is_none());
        assert!(!stream_cancel.is_cancelled(), "timeout must never mutate TTS CancelToken");
        assert_eq!(mgr.status().timeouts, 1);

        // Hot-swap A -> B must drop A BEFORE loader B runs (prevents dual-residency OOM)
        let da_check = Arc::clone(&dropped_a);
        let db_move = Arc::clone(&dropped_b);
        mgr.load_with(Some("b.qtts".into()), move |_| {
            assert_eq!(da_check.load(Ordering::SeqCst), 1, "model A must be dropped before loading B");
            Ok(Arc::new(FakeDirector {
                summary: fake_summary("B"),
                delay_ms: 5,
                control: Some("开心".into()),
                dropped: db_move,
            }))
        })
        .unwrap();
        assert_eq!(mgr.status().model.unwrap().model_id, "B");

        let req2 = ProsodyRequest {
            raw_text: "测试2",
            spoken_text: "测试2",
            stream_id: 2,
            sentence_index: 0,
            thermal: ThermalLevel::None,
            cancel: &stream_cancel,
            timeout_ms: 200,
        };
        let dec = resolver.resolve(&req2).expect("B resolves within budget");
        assert_eq!(dec.control_prompt.as_deref(), Some("开心"));

        mgr.unload();
        assert_eq!(dropped_b.load(Ordering::SeqCst), 1);
        assert_eq!(mgr.status().state, ProsodyState::Unloaded);
    }
}
