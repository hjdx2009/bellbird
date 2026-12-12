//! Shared thermal thread limits. The model owns its current per-request KV state.
use std::sync::atomic::{AtomicU8, Ordering};
use voice_contract::ThermalLevel;
use voice_hal::{pin_current_thread_to_mask, ClusterRole, ClusterThreadPool, DeviceProfile};

/// Maximum worker threads permitted for a thermal state (and optional ADPF hot headroom signal).
pub(crate) fn thermal_max_threads(level: ThermalLevel, hot: bool) -> usize {
    if hot || level >= ThermalLevel::Severe {
        2
    } else if level == ThermalLevel::Moderate {
        4
    } else {
        8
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
    let batch_cap = if batch_size >= 2 { 4 } else { 6 };
    avail.clamp(1, batch_cap.min(thermal_max_threads(thermal, false)))
}

/// Select thermal-adaptive thread counts `(ar_threads, vocoder_threads)` for the current device.
pub fn select_thermal_threads(profile: &DeviceProfile, thermal: ThermalLevel) -> (usize, usize) {
    let ar = select_ar_threads_for_batch(profile, thermal, 1);
    let voc_avail = profile.vocoder_worker_cores().len().max(1);
    let voc_cap = match thermal {
        ThermalLevel::None | ThermalLevel::Light => 4,
        ThermalLevel::Moderate => 2,
        ThermalLevel::Severe | ThermalLevel::Critical => 1,
    };
    (ar, voc_avail.clamp(1, voc_cap))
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
    let level = ThermalLevel::from(status.load(Ordering::Acquire));
    if level < ThermalLevel::Moderate {
        return original;
    }
    let limit = thermal_max_threads(level, false);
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
