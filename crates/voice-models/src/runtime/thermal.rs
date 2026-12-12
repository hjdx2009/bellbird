//! Shared thermal limits. The model owns its current per-request KV state.
use std::sync::atomic::{AtomicU8, Ordering};
use voice_contract::ThermalLevel;
use voice_hal::{pin_current_thread_to_mask, ClusterRole, ClusterThreadPool, DeviceProfile};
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
