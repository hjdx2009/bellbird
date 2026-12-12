//! Qwen wave and chunk decisions. No threads, wall clock reads or model weights.
use super::{FIRST_CHUNK_FRAMES, STREAM_CHUNK_FRAMES};
use std::time::Duration;
use voice_contract::{ThermalLevel, AUDIO_SAMPLE_RATE};

/// Estimate production headroom assuming uninterrupted playback. Low headroom
/// normally favors B1. Slow B1 can still trigger a throughput rescue batch.
#[derive(Debug, Clone)]
pub(super) struct WatermarkController {
    ema_b1_ms_per_frame: f64,
    ema_b4_lane_ms_per_frame: f64,
    ema_c2w_ms_per_frame: f64,
    observed_b1_waves: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct WaveDecision {
    pub(super) batch_size: usize,
    pub(super) eco_perf_only: bool,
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

    pub(super) fn observe_b1(&mut self, frames: usize, ar_ms: f64) {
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

    pub(super) fn observe_b4_lane(&mut self, front_lane_frames: usize, batch_ar_ms: f64) {
        if front_lane_frames >= 4 && batch_ar_ms > 0.0 {
            Self::update_ema(
                &mut self.ema_b4_lane_ms_per_frame,
                batch_ar_ms / front_lane_frames as f64,
            );
        }
    }

    pub(super) fn observe_c2w(&mut self, frames: usize, c2w_ms: f64) {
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
    pub(super) fn decide_wave(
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
pub(super) fn stream_chunk_threshold(
    emitted: usize,
    is_first_sentence: bool,
    is_batch_lane: bool,
    rate: f32,
) -> usize {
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
pub(super) fn estimated_lead_sec(samples: u64, first_ms_plus_one: u64, now_ms: u64) -> Option<f64> {
    let first_ms = first_ms_plus_one.checked_sub(1)?;
    let elapsed_ms = now_ms.checked_sub(first_ms)?;
    let produced = samples as f64 / AUDIO_SAMPLE_RATE as f64;
    Some((produced - elapsed_ms as f64 / 1000.0).max(0.0))
}

/// Opt-in S1 second dispatch only. Keep the cold first chunk, then try 8..11
/// frames (10..11 at higher rates) before resuming the usual 12. Never wait
/// for feedback. A missing first delivery, high heat or >1.5x keeps baseline.
pub(super) fn early_second_chunk(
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

#[cfg(test)]
mod tests {
    use super::*;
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
        for (rate, first, earliest) in [(1.0, 12, 8), (1.25, 14, 10), (1.5, 16, 10), (2.0, 16, 12)]
        {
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
}
