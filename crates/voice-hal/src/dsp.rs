//! Audio DSP primitives (`voice-hal`): pitch-preserving WSOLA/Sonic time-scale modification
//! (`0.5x .. 2.5x` audiobook speed without chipmunk distortion) and PCM16 LE encoding.

use voice_contract::AUDIO_SAMPLE_RATE;

/// Lightweight pitch-preserving WSOLA time-scaler modeled after Sonic for 24kHz mono speech.
pub struct SonicTimeScaler {
    sample_rate: usize,
    window_len: usize,
    overlap_len: usize,
    search_len: usize,
}

impl Default for SonicTimeScaler {
    fn default() -> Self {
        Self::new(AUDIO_SAMPLE_RATE as usize)
    }
}

impl SonicTimeScaler {
    pub fn new(sample_rate: usize) -> Self {
        // ~20ms analysis window, 5ms crossfade overlap, 5ms correlation search
        let window_len = (sample_rate / 50).max(64);
        let overlap_len = (window_len / 4).max(16);
        let search_len = (window_len / 4).max(16);
        Self {
            sample_rate,
            window_len,
            overlap_len,
            search_len,
        }
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Time-scale mono `f32` audio by `speed` (`0.5..=2.5`, where `2.0` = 2× faster / half duration)
    /// while preserving vocal pitch.
    pub fn process(&self, input: &[f32], speed: f32) -> Vec<f32> {
        let speed = speed.clamp(0.5, 2.5);
        if (speed - 1.0).abs() < 1e-3 || input.len() < self.window_len * 2 {
            return input.to_vec();
        }

        let syn_hop = self.window_len - self.overlap_len;
        let ana_hop_f = syn_hop as f64 * speed as f64;
        let est_out = ((input.len() as f64) / speed as f64).ceil() as usize + self.window_len;
        let mut out = Vec::with_capacity(est_out);

        // Copy initial window
        out.extend_from_slice(&input[..self.window_len]);
        let mut ana_pos_f = ana_hop_f;

        while (ana_pos_f as usize) + self.window_len + self.search_len <= input.len() {
            let nominal = ana_pos_f.round() as usize;
            let search_start = nominal.saturating_sub(self.search_len / 2);
            let search_end = (nominal + self.search_len / 2)
                .min(input.len() - self.window_len);

            // Reference overlap tail currently at end of `out`
            let ref_start = out.len() - self.overlap_len;
            let ref_tail = &out[ref_start..];

            let mut best_off = nominal.clamp(search_start, search_end);
            let mut best_corr = f32::NEG_INFINITY;
            for cand in search_start..=search_end {
                let mut corr = 0.0f32;
                let cand_slice = &input[cand..cand + self.overlap_len];
                for i in 0..self.overlap_len {
                    corr += ref_tail[i] * cand_slice[i];
                }
                if corr > best_corr {
                    best_corr = corr;
                    best_off = cand;
                }
            }

            // Linear Hann-like crossfade over `overlap_len`
            for i in 0..self.overlap_len {
                let alpha = (i as f32) / (self.overlap_len as f32);
                out[ref_start + i] = out[ref_start + i] * (1.0 - alpha) + input[best_off + i] * alpha;
            }
            // Append non-overlapping body
            out.extend_from_slice(&input[best_off + self.overlap_len..best_off + self.window_len]);
            ana_pos_f += ana_hop_f;
        }

        out
    }
}

/// Convert mono `f32` samples in `[-1.0, 1.0]` to 16-bit Signed Little-Endian PCM bytes.
pub fn f32_to_pcm16_le(samples: &[f32], out_bytes: &mut [u8]) -> usize {
    let count = samples.len().min(out_bytes.len() / 2);
    for i in 0..count {
        let clamped = samples[i].clamp(-1.0, 1.0);
        let q = (clamped * i16::MAX as f32).round() as i16;
        let le = q.to_le_bytes();
        out_bytes[i * 2] = le[0];
        out_bytes[i * 2 + 1] = le[1];
    }
    count * 2
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    #[test]
    fn sonic_time_scaler_adjusts_duration_without_clipping() {
        let sr = 24_000usize;
        let input: Vec<f32> = (0..sr)
            .map(|i| 0.5 * (TAU * 220.0 * i as f32 / sr as f32).sin())
            .collect();
        let scaler = SonicTimeScaler::new(sr);

        let fast = scaler.process(&input, 2.0);
        assert!(
            (fast.len() as f32 / input.len() as f32 - 0.5).abs() < 0.08,
            "2x speed length ratio off: {}",
            fast.len() as f32 / input.len() as f32
        );

        let slow = scaler.process(&input, 0.5);
        assert!(
            (slow.len() as f32 / input.len() as f32 - 2.0).abs() < 0.12,
            "0.5x speed length ratio off: {}",
            slow.len() as f32 / input.len() as f32
        );
    }
}
