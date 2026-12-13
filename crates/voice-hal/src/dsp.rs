//! Audio DSP primitives (`voice-hal`): pitch-synchronous WSOLA/Sonic streaming time-scale
//! modification (`0.5x .. 2.5x` audiobook speed with zero swallowed syllables) and PCM16 LE encoding.

use std::f32::consts::PI;

use voice_contract::AUDIO_SAMPLE_RATE;

/// Streaming stateful pitch-synchronous WSOLA time-scaler (`0.5x .. 2.5x`) for 24 kHz mono speech.
///
/// Key broadcast-grade properties:
/// - **50% Hann overlap (`window_len = 30 ms`, `overlap_len = 15 ms`)**: exact Constant-Overlap-Add
///   (COLA) unity gain with zero amplitude tremolo or splice clicks.
/// - **Full pitch-period search (`search_len = 15 ms`, `±7.5 ms`)**: covers deep male voices down
///   to ~65 Hz as well as bright female voices without out-of-phase cancellation.
/// - **Normalized Cross-Correlation (NCC)** with 2× coarse + fine refinement: amplitude-invariant
///   pitch locking so rising consonants/vowels never get skipped or chewed up.
/// - **Stateful chunk carry-over (`push` + `flush`)**: **ZERO samples dropped** across streaming
///   chunk boundaries or sentence tails!
pub struct SonicStreamScaler {
    sample_rate: usize,
    window_len: usize,
    overlap_len: usize,
    syn_hop: usize,
    half_search: usize,
    hann_fade_in: Vec<f32>,
    pending_in: Vec<f32>,
    /// Trailing `overlap_len` samples of the last placed analysis frame, waiting to be crossfaded
    /// with the next frame (or emitted directly on `flush()`).
    tail_overlap: Vec<f32>,
    /// Next nominal analysis position inside `pending_in` (fractional for exact long-term rate).
    ana_pos: f64,
    initialized: bool,
}

impl SonicStreamScaler {
    pub fn new(sample_rate: usize) -> Self {
        // 30 ms analysis window, 15 ms (50%) Hann overlap, ±7.5 ms correlation search
        let overlap_len = ((sample_rate * 15) / 1000).max(32);
        let window_len = overlap_len * 2;
        let syn_hop = overlap_len; // Exact 50% overlap (COLA)
        let half_search = ((sample_rate * 15) / 2000).max(24);
        let hann_fade_in: Vec<f32> = (0..overlap_len)
            .map(|i| 0.5 * (1.0 - (PI * (i as f32) / (overlap_len as f32)).cos()))
            .collect();
        Self {
            sample_rate,
            window_len,
            overlap_len,
            syn_hop,
            half_search,
            hann_fade_in,
            pending_in: Vec::new(),
            tail_overlap: Vec::new(),
            ana_pos: 0.0,
            initialized: false,
        }
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub fn reset(&mut self) {
        self.pending_in.clear();
        self.tail_overlap.clear();
        self.ana_pos = 0.0;
        self.initialized = false;
    }

    /// Push a streaming PCM chunk and return time-scaled samples without losing boundary audio.
    pub fn push(&mut self, input: &[f32], speed: f32) -> Vec<f32> {
        let speed = speed.clamp(0.5, 2.5);
        if (speed - 1.0).abs() < 1e-3 && self.pending_in.is_empty() && self.tail_overlap.is_empty()
        {
            return input.to_vec();
        }
        if !input.is_empty() {
            self.pending_in.extend_from_slice(input);
        }

        let ana_hop = (self.syn_hop as f64) * (speed as f64);
        let mut out = Vec::new();

        if !self.initialized {
            if self.pending_in.len() < self.window_len {
                return out;
            }
            // Emit the leading `syn_hop` directly and retain the trailing `overlap_len` for
            // seamless Hann crossfading into frame 1.
            out.extend_from_slice(&self.pending_in[..self.syn_hop]);
            self.tail_overlap.clear();
            self.tail_overlap
                .extend_from_slice(&self.pending_in[self.syn_hop..self.window_len]);
            self.ana_pos = ana_hop;
            self.initialized = true;
        }

        loop {
            let nominal = self.ana_pos.round() as usize;
            let needed_end = nominal + self.half_search + self.window_len;
            if needed_end > self.pending_in.len() {
                break;
            }

            let search_start = nominal.saturating_sub(self.half_search);
            let search_end = (nominal + self.half_search).min(self.pending_in.len() - self.window_len);
            let best_off = self.find_best_match(search_start, search_end, nominal);

            // Crossfade `self.tail_overlap` (1 -> 0) with `pending_in[best_off..best_off+overlap]` (0 -> 1)
            out.reserve(self.overlap_len);
            for i in 0..self.overlap_len {
                let w = self.hann_fade_in[i];
                let s = self.tail_overlap[i] * (1.0 - w) + self.pending_in[best_off + i] * w;
                out.push(s);
            }
            // Save the second half of this placed window as the next `tail_overlap`
            self.tail_overlap
                .copy_from_slice(&self.pending_in[best_off + self.overlap_len..best_off + self.window_len]);

            self.ana_pos += ana_hop;
        }

        // Trim consumed prefix from `pending_in`, keeping `half_search` lookbehind margin
        let keep_from = (self.ana_pos.floor() as usize).saturating_sub(self.half_search + 4);
        if keep_from > 0 && keep_from < self.pending_in.len() {
            self.pending_in.drain(0..keep_from);
            self.ana_pos -= keep_from as f64;
        }

        out
    }

    /// Flush all remaining buffered tail audio at sentence end (zero swallowed final syllables!)
    /// and reset internal state cleanly for the next sentence.
    pub fn flush(&mut self, speed: f32) -> Vec<f32> {
        let speed = speed.clamp(0.5, 2.5);
        let mut out = Vec::new();

        if !self.initialized {
            // Very short input (< 30 ms): emit untouched so nothing is lost.
            out.extend_from_slice(&self.pending_in);
            self.reset();
            return out;
        }

        // Process any final hop(s) that still fit with clamped search window
        let ana_hop = (self.syn_hop as f64) * (speed as f64);
        while (self.ana_pos.round() as usize) + self.window_len <= self.pending_in.len() {
            let nominal = self.ana_pos.round() as usize;
            let search_start = nominal.saturating_sub(self.half_search);
            let search_end = (nominal + self.half_search).min(self.pending_in.len() - self.window_len);
            let best_off = self.find_best_match(search_start, search_end, nominal);

            for i in 0..self.overlap_len {
                let w = self.hann_fade_in[i];
                out.push(self.tail_overlap[i] * (1.0 - w) + self.pending_in[best_off + i] * w);
            }
            self.tail_overlap
                .copy_from_slice(&self.pending_in[best_off + self.overlap_len..best_off + self.window_len]);
            self.ana_pos += ana_hop;
        }

        // Emit the final `tail_overlap` + any remaining unread tail samples past `ana_pos`
        let tail_start = (self.ana_pos.round() as usize).min(self.pending_in.len());
        let rem = &self.pending_in[tail_start..];
        if rem.len() > self.overlap_len {
            // Crossfade `tail_overlap` into the start of `rem`, then emit the rest of `rem`
            for i in 0..self.overlap_len {
                let w = self.hann_fade_in[i];
                out.push(self.tail_overlap[i] * (1.0 - w) + rem[i] * w);
            }
            out.extend_from_slice(&rem[self.overlap_len..]);
        } else if !self.tail_overlap.is_empty() {
            // Preserve the unblended prefix of `tail_overlap` before smoothly blending the short final tail
            // (eliminates the length discontinuity when `rem.len()` crosses 16 samples).
            let blend_n = rem.len();
            if blend_n >= 16 {
                let prefix_len = self.overlap_len - blend_n;
                if prefix_len > 0 {
                    out.extend_from_slice(&self.tail_overlap[..prefix_len]);
                }
                for i in 0..blend_n {
                    let w = 0.5 * (1.0 - (PI * (i as f32) / (blend_n as f32)).cos());
                    let base = self.tail_overlap[prefix_len + i];
                    out.push(base * (1.0 - w) + rem[i] * w);
                }
            } else {
                out.extend_from_slice(&self.tail_overlap);
            }
        }

        self.reset();
        out
    }

    #[inline]
    fn ncc_score(&self, cand: usize, ref_energy: f32, stride: usize) -> f32 {
        let mut dot = 0.0f32;
        let mut cand_energy = 0.0f32;
        let ref_s = &self.tail_overlap;
        let cand_s = &self.pending_in[cand..cand + self.overlap_len];
        let mut i = 0usize;
        while i < self.overlap_len {
            let r = ref_s[i];
            let c = cand_s[i];
            dot += r * c;
            cand_energy += c * c;
            i += stride;
        }
        let denom = (ref_energy * cand_energy).sqrt() + 1e-8;
        dot / denom
    }

    fn find_best_match(&self, search_start: usize, search_end: usize, nominal: usize) -> usize {
        if search_start >= search_end {
            return nominal.clamp(search_start, search_end);
        }

        // Compute decimated reference energy; if near-silence, keep nominal offset cleanly.
        let mut ref_e2 = 0.0f32;
        let mut i = 0usize;
        while i < self.overlap_len {
            let r = self.tail_overlap[i];
            ref_e2 += r * r;
            i += 2;
        }
        if ref_e2 < 1e-6 {
            return nominal.clamp(search_start, search_end);
        }

        // Coarse search (stride 2 in both lag & samples)
        let mut best_off = nominal.clamp(search_start, search_end);
        let mut best_score = f32::NEG_INFINITY;
        let mut cand = search_start;
        while cand <= search_end {
            let sc = self.ncc_score(cand, ref_e2, 2);
            if sc > best_score {
                best_score = sc;
                best_off = cand;
            }
            cand += 2;
        }

        // Full-resolution ±2 sample refinement around coarse peak
        let ref_e1: f32 = self.tail_overlap.iter().map(|&r| r * r).sum();
        let fine_start = best_off.saturating_sub(2).max(search_start);
        let fine_end = (best_off + 2).min(search_end);
        let mut fine_best = best_off;
        let mut fine_score = f32::NEG_INFINITY;
        for c in fine_start..=fine_end {
            let sc = self.ncc_score(c, ref_e1, 1);
            if sc > fine_score {
                fine_score = sc;
                fine_best = c;
            }
        }
        fine_best
    }
}

/// Stateless one-shot pitch-preserving WSOLA time-scaler backed by [`SonicStreamScaler`].
pub struct SonicTimeScaler {
    sample_rate: usize,
}

impl Default for SonicTimeScaler {
    fn default() -> Self {
        Self::new(AUDIO_SAMPLE_RATE as usize)
    }
}

impl SonicTimeScaler {
    pub fn new(sample_rate: usize) -> Self {
        Self { sample_rate }
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    /// Time-scale mono `f32` audio by `speed` (`0.5..=2.5`, where `2.0` = 2× faster / half duration)
    /// while preserving vocal pitch and the full sentence tail.
    pub fn process(&self, input: &[f32], speed: f32) -> Vec<f32> {
        let speed = speed.clamp(0.5, 2.5);
        if (speed - 1.0).abs() < 1e-3 {
            return input.to_vec();
        }
        let mut st = SonicStreamScaler::new(self.sample_rate);
        let mut out = st.push(input, speed);
        out.extend_from_slice(&st.flush(speed));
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

/// Apply a bounded per-sentence gain (in dB, clamped to `[-6.0, +6.0]`) followed by a C1-smooth
/// soft peak limiter (linear below `0.88`, `tanh` soft ceiling approaching `0.985`) before
/// converting directly to 16-bit Signed Little-Endian PCM bytes.
///
/// When `gain_db.abs() < 1e-3`, delegates directly to [`f32_to_pcm16_le`] (bit-exact bypass).
pub fn f32_to_pcm16_le_with_gain_limit(
    samples: &[f32],
    gain_db: f32,
    out_bytes: &mut [u8],
) -> usize {
    if !gain_db.is_finite() || gain_db.abs() < 1e-3 {
        return f32_to_pcm16_le(samples, out_bytes);
    }
    const KNEE: f32 = 0.88;
    const HEADROOM: f32 = 0.105; // KNEE + HEADROOM = 0.985 ceiling
    let linear_gain = 10.0f32.powf(gain_db.clamp(-6.0, 6.0) / 20.0);
    let count = samples.len().min(out_bytes.len() / 2);
    for i in 0..count {
        let mut x = samples[i] * linear_gain;
        let ax = x.abs();
        if ax > KNEE {
            let excess = (ax - KNEE) / HEADROOM;
            x = x.signum() * (KNEE + HEADROOM * excess.tanh());
        }
        let q = (x.clamp(-1.0, 1.0) * i16::MAX as f32).round() as i16;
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
        assert!(fast.iter().all(|&x| x.is_finite() && x.abs() <= 0.55));

        let slow = scaler.process(&input, 0.5);
        assert!(
            (slow.len() as f32 / input.len() as f32 - 2.0).abs() < 0.12,
            "0.5x speed length ratio off: {}",
            slow.len() as f32 / input.len() as f32
        );

        // Verify streaming push()+flush() matches one-shot process() within tiny boundary tolerance
        let mut st = SonicStreamScaler::new(sr);
        let mut streamed = Vec::new();
        for ch in input.chunks(4096) {
            streamed.extend_from_slice(&st.push(ch, 1.25));
        }
        streamed.extend_from_slice(&st.flush(1.25));
        let oneshot = scaler.process(&input, 1.25);
        assert!(
            (streamed.len() as isize - oneshot.len() as isize).abs() <= 32,
            "streamed len {} vs oneshot len {}",
            streamed.len(),
            oneshot.len()
        );
        let ratio = streamed.len() as f32 / input.len() as f32;
        assert!((ratio - 0.80).abs() < 0.04, "1.25x ratio off: {ratio}");

        // Regression test (GPT-6.3-Astra P1 #2): no length cliff when `rem.len()` crosses 16 samples
        let out_735 = scaler.process(&input[..735], 2.0);
        let out_736 = scaler.process(&input[..736], 2.0);
        assert!(
            (out_735.len() as isize - out_736.len() as isize).abs() <= 4,
            "unexpected flush length cliff: len(735)={} vs len(736)={}",
            out_735.len(),
            out_736.len()
        );
    }
}
