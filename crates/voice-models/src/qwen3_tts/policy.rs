//! Qwen wave and chunk decisions. No threads, wall clock reads or model weights.
use super::{FIRST_CHUNK_FRAMES, STREAM_CHUNK_FRAMES};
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
    ///
    /// If the front batch lane produces `r = r_b4_lane / r_play` seconds of audio per wall second
    /// (`r < 1`), generating a `D`-second sentence takes `D / r` wall seconds, during which the
    /// buffer drains by `D * (1/r - 1) = D * (r_play / r_b4_lane - 1)`.
    fn batch_ready_sec(&self, next_sentence_chars: usize, rate: f32) -> f64 {
        let rate_f = (rate as f64).clamp(0.5, 2.5);
        let r_play = 12.5 * rate_f;
        let step_ms = (self.ema_b4_lane_ms_per_frame + self.ema_c2w_ms_per_frame).max(1.0);
        let r_b4_lane = 1000.0 / step_ms;
        let drain_ratio = (r_play / r_b4_lane - 1.0).clamp(0.0, 4.0);
        let est_frames = (next_sentence_chars.clamp(6, 80) * 4 + 12) as f64;
        let next_est_sec = (est_frames / 12.5) / rate_f;
        (next_est_sec * drain_ratio + 2.5).clamp(4.5, 10.0)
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
    fn stream_chunk_threshold_preserves_rate_dependent_first_and_batch_sizes() {
        for (rate, first) in [(1.0, 12), (1.25, 14), (1.5, 16), (2.0, 16)] {
            assert_eq!(stream_chunk_threshold(0, true, false, rate), first);
            assert_eq!(stream_chunk_threshold(first, true, false, rate), 12);
            assert_eq!(stream_chunk_threshold(0, false, true, rate), 6);
            assert_eq!(stream_chunk_threshold(6, false, true, rate), 12);
        }
    }

    #[test]
    fn watermark_controller_blocks_premature_batch4_and_enables_eco_cruise_with_slack() {
        let mut ctrl = WatermarkController::default();
        // Simulate Xiaomi 15 daily 2.65/2.74 GHz measurements: B1 ~42ms/f, B4 lane ~140ms/f, C2W ~16ms/f
        // Total B1 pace = 58ms/f < 64ms/f @ 1.25x -> B=1 CAN build slack!
        ctrl.observe_b1(40, 40.0 * 42.0);
        ctrl.observe_b4_lane(40, 40.0 * 140.0);
        ctrl.observe_c2w(24, 24.0 * 16.0);

        // With thin lead (e.g. 1.5s, 3.8s under PcmBudget=3s + AudioTrack 0.8s, or 7.5s < ~8.49s
        // required by true buffer-drain physics), MUST stay in B=1 on Full Big!
        let low = ctrl.decide_wave(Some(1.5), 14, 1.25, 4, 5, ThermalLevel::None, false, false);
        assert_eq!(low.batch_size, 1);
        assert!(!low.eco_perf_only);
        let cap3s = ctrl.decide_wave(Some(3.8), 14, 1.25, 4, 5, ThermalLevel::None, false, false);
        assert_eq!(cap3s.batch_size, 1);
        assert!(!cap3s.eco_perf_only);
        let below_drain = ctrl.decide_wave(Some(7.5), 14, 1.25, 4, 5, ThermalLevel::None, false, false);
        assert_eq!(below_drain.batch_size, 1);
        assert!(!below_drain.eco_perf_only);

        // Once total lead (client-accepted + Rust unread) reaches safe cushion (e.g. 9.0s),
        // enter Perf-Only Eco Batch=4!
        let cruise = ctrl.decide_wave(Some(9.0), 14, 1.25, 4, 5, ThermalLevel::None, false, false);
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
    fn batch_ready_sec_matches_true_buffer_drain_physics() {
        // r = r_b4_lane / r_play = 0.5 at 1.0x (r_play=12.5 f/s, step_ms=160ms -> r_b4_lane=6.25 f/s):
        // drain_ratio = 1/0.5 - 1 = 1.0. For 16 chars -> est_frames=76 -> D = 6.08s -> 6.08*1.0 + 2.5 = 8.58s.
        let half_speed = WatermarkController {
            ema_b1_ms_per_frame: 40.0,
            ema_b4_lane_ms_per_frame: 140.0,
            ema_c2w_ms_per_frame: 20.0,
            observed_b1_waves: 1,
        };
        let ready_half = half_speed.batch_ready_sec(16, 1.0);
        assert!(
            (ready_half - 8.58).abs() < 1e-6,
            "expected D*(1/r-1)+2.5 = 8.58s for r=0.5, got {ready_half}"
        );

        // r >= 1.0 (front batch lane at or faster than real-time): drain_ratio clamps to 0.0 -> 4.5s floor.
        let fast_batch = WatermarkController {
            ema_b1_ms_per_frame: 30.0,
            ema_b4_lane_ms_per_frame: 50.0,
            ema_c2w_ms_per_frame: 20.0,
            observed_b1_waves: 1,
        };
        assert_eq!(fast_batch.batch_ready_sec(20, 1.0), 4.5);

        // Very slow batch lane (r << 0.2): drain_ratio clamps to 4.0 and total threshold clamps to 10.0s.
        let very_slow = WatermarkController {
            ema_b1_ms_per_frame: 40.0,
            ema_b4_lane_ms_per_frame: 800.0,
            ema_c2w_ms_per_frame: 100.0,
            observed_b1_waves: 1,
        };
        assert_eq!(very_slow.batch_ready_sec(6, 1.0), 10.0);
        assert_eq!(very_slow.batch_ready_sec(80, 2.5), 10.0);
    }
}
