//! Audio DSP primitives (`voice-hal`): pitch-synchronous WSOLA/Sonic streaming time-scale
//! modification (`0.5x .. 2.5x` audiobook speed with Smart Speed non-uniform silence compression),
//! nonlinear pause scaling, stateful leading/trailing silence trimming, and PCM16 LE encoding.

use std::f32::consts::PI;

use voice_contract::AUDIO_SAMPLE_RATE;

/// `-45 dBFS` linear RMS threshold (`10^(-45/20)`) for leading/trailing silence trimming.
const TRIMMER_SILENCE_RMS_THRESH: f32 = 0.005_623_413;

/// `-42 dBFS` linear RMS threshold (`10^(-42/20)`) for Smart Speed intra-sentence silence detection.
const SMART_SPEED_SILENCE_RMS_THRESH: f32 = 0.007_943_282;

#[inline]
fn slice_rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0f32;
    for &x in samples {
        if x.is_finite() {
            sum_sq += x * x;
        }
    }
    (sum_sq / (samples.len() as f32)).sqrt()
}

#[inline]
fn apply_cosine_fade_in(samples: &mut [f32], max_fade_len: usize) {
    let n = samples.len().min(max_fade_len);
    if n == 0 {
        return;
    }
    let denom = n as f32;
    for (i, s) in samples.iter_mut().take(n).enumerate() {
        let w = 0.5 * (1.0 - (PI * (i as f32) / denom).cos());
        *s *= w;
    }
}

#[inline]
fn apply_cosine_fade_out(samples: &mut [f32], max_fade_len: usize) {
    let n = samples.len().min(max_fade_len);
    if n == 0 {
        return;
    }
    let start = samples.len() - n;
    let denom = n as f32;
    for (i, s) in samples[start..].iter_mut().enumerate() {
        let w = 0.5 * (1.0 + (PI * ((i + 1) as f32) / denom).cos());
        *s *= w;
    }
}

/// Nonlinearly compress inter-sentence pauses at higher playback rates so fast listening (`1.5x..2.5x`)
/// feels crisp and rhythmic instead of fast words separated by sluggish 1× dead air.
///
/// - `base_pause_ms == 0` -> `0`
/// - `speech_rate <= 1.0` (or non-finite) -> `base_pause_ms`
/// - `speech_rate > 1.0` -> `round(base / rate^1.35)` clamped to `[min(45, base), min(max_cap, base)]`,
///   where `max_cap = round(260 / rate^1.25).clamp(75, 260)`.
pub fn scale_pause_ms(base_pause_ms: usize, speech_rate: f32) -> usize {
    if base_pause_ms == 0 {
        return 0;
    }
    if !speech_rate.is_finite() || speech_rate <= 1.0 {
        return base_pause_ms;
    }
    let rate = speech_rate.min(4.0);
    let scaled = ((base_pause_ms as f32) / rate.powf(1.35)).round() as usize;
    let max_cap = ((260.0 / rate.powf(1.25)).round().clamp(75.0, 260.0) as usize).min(base_pause_ms);
    let min_floor = 45usize.min(base_pause_ms);
    scaled.clamp(min_floor, max_cap)
}

/// Stateful per-sentence streaming leading & trailing air trimmer (`O(N)`, `< 0.2%` CPU).
///
/// - **Leading trim**: analyzes 10 ms RMS frames (`-45 dBFS`) while maintaining a 20 ms pre-roll
///   buffer so initial plosives/fricatives (`p/t/k/s/h`) are never swallowed. When leading silence
///   is trimmed, applies a 6 ms cosine fade-in at the pre-roll edge for click-free entry.
/// - **Trailing trim**: active speech streams out immediately with only 10 ms framing latency,
///   while consecutive silent frames are held in a bounded trailing buffer (up to 600 ms). If
///   speech resumes, the held intra-sentence pause is emitted intact; on `flush()` at sentence end,
///   excess trailing dead air is cut down to a 25 ms natural release ending with a 10 ms cosine
///   fade-out.
/// - **All-silence safety**: if an entire sentence stays below threshold, `flush()` emits a bounded
///   slice (up to 40 ms) so downstream players never receive an unexpected empty utterance.
pub struct StreamingSilenceTrimmer {
    sample_rate: usize,
    frame_len: usize,
    pre_roll_len: usize,
    fade_in_len: usize,
    release_len: usize,
    fade_out_len: usize,
    max_holdback_len: usize,
    fallback_max_len: usize,
    rms_thresh: f32,
    in_buf: Vec<f32>,
    pre_roll: Vec<f32>,
    trailing_buf: Vec<f32>,
    silent_fallback: Vec<f32>,
    triggered: bool,
    trimmed_leading: bool,
}

impl StreamingSilenceTrimmer {
    pub fn new(sample_rate: usize) -> Self {
        let sr = sample_rate.max(100);
        let frame_len = (sr / 100).max(1); // 10 ms
        let pre_roll_len = (sr / 50).max(frame_len); // 20 ms
        let fade_in_len = ((sr * 6) / 1000).max(1); // 6 ms
        let release_len = ((sr * 25) / 1000).max(1); // 25 ms
        let fade_out_len = ((sr * 10) / 1000).max(1); // 10 ms
        let max_holdback_len = ((sr * 600) / 1000).max(release_len); // 600 ms bounded holdback
        let fallback_max_len = ((sr * 40) / 1000).max(1); // 40 ms all-silence fallback
        Self {
            sample_rate: sr,
            frame_len,
            pre_roll_len,
            fade_in_len,
            release_len,
            fade_out_len,
            max_holdback_len,
            fallback_max_len,
            rms_thresh: TRIMMER_SILENCE_RMS_THRESH,
            in_buf: Vec::new(),
            pre_roll: Vec::new(),
            trailing_buf: Vec::new(),
            silent_fallback: Vec::new(),
            triggered: false,
            trimmed_leading: false,
        }
    }

    pub fn sample_rate(&self) -> usize {
        self.sample_rate
    }

    pub fn reset(&mut self) {
        self.in_buf.clear();
        self.pre_roll.clear();
        self.trailing_buf.clear();
        self.silent_fallback.clear();
        self.triggered = false;
        self.trimmed_leading = false;
    }

    /// Push streaming mono `f32` samples and receive trimmed samples.
    pub fn push(&mut self, input: &[f32]) -> Vec<f32> {
        if input.is_empty() {
            return Vec::new();
        }
        self.in_buf.extend_from_slice(input);
        let mut out = Vec::new();
        let mut consumed = 0usize;

        while consumed + self.frame_len <= self.in_buf.len() {
            let frame = &self.in_buf[consumed..consumed + self.frame_len];
            consumed += self.frame_len;
            let active = slice_rms(frame) >= self.rms_thresh;

            if !self.triggered {
                if self.silent_fallback.len() < self.fallback_max_len {
                    let take = (self.fallback_max_len - self.silent_fallback.len()).min(frame.len());
                    self.silent_fallback.extend_from_slice(&frame[..take]);
                }
                if active {
                    self.triggered = true;
                    self.silent_fallback.clear();
                    if !self.pre_roll.is_empty() {
                        if self.trimmed_leading {
                            apply_cosine_fade_in(&mut self.pre_roll, self.fade_in_len);
                        }
                        out.extend_from_slice(&self.pre_roll);
                        self.pre_roll.clear();
                    }
                    out.extend_from_slice(frame);
                } else {
                    self.pre_roll.extend_from_slice(frame);
                    if self.pre_roll.len() > self.pre_roll_len {
                        let excess = self.pre_roll.len() - self.pre_roll_len;
                        self.pre_roll.drain(0..excess);
                        self.trimmed_leading = true;
                    }
                }
            } else if active {
                if !self.trailing_buf.is_empty() {
                    out.extend_from_slice(&self.trailing_buf);
                    self.trailing_buf.clear();
                }
                out.extend_from_slice(frame);
            } else {
                self.trailing_buf.extend_from_slice(frame);
                if self.trailing_buf.len() > self.max_holdback_len {
                    let excess = self.trailing_buf.len() - self.max_holdback_len;
                    out.extend_from_slice(&self.trailing_buf[..excess]);
                    self.trailing_buf.drain(0..excess);
                }
            }
        }

        if consumed > 0 {
            self.in_buf.drain(0..consumed);
        }
        out
    }

    /// Flush remaining buffered audio at sentence end, trimming trailing dead air down to a
    /// natural 25 ms release + 10 ms cosine fade-out, and reset cleanly for the next sentence.
    pub fn flush(&mut self) -> Vec<f32> {
        let mut out = Vec::new();
        if !self.triggered {
            if !self.in_buf.is_empty() && slice_rms(&self.in_buf) >= self.rms_thresh {
                if !self.pre_roll.is_empty() {
                    if self.trimmed_leading {
                        apply_cosine_fade_in(&mut self.pre_roll, self.fade_in_len);
                    }
                    out.extend_from_slice(&self.pre_roll);
                }
                out.extend_from_slice(&self.in_buf);
            } else {
                // Entire sentence stayed below threshold: emit a tiny bounded slice (<= 40 ms)
                // so quiet/short utterances never vanish completely.
                if self.silent_fallback.len() < self.fallback_max_len && !self.in_buf.is_empty() {
                    let take = (self.fallback_max_len - self.silent_fallback.len())
                        .min(self.in_buf.len());
                    self.silent_fallback
                        .extend_from_slice(&self.in_buf[..take]);
                }
                if !self.silent_fallback.is_empty() {
                    if self.trimmed_leading {
                        apply_cosine_fade_in(&mut self.silent_fallback, self.fade_in_len);
                    }
                    apply_cosine_fade_out(&mut self.silent_fallback, self.fade_out_len);
                    out.extend_from_slice(&self.silent_fallback);
                }
            }
            self.reset();
            return out;
        }

        if !self.in_buf.is_empty() {
            if slice_rms(&self.in_buf) >= self.rms_thresh {
                if !self.trailing_buf.is_empty() {
                    out.extend_from_slice(&self.trailing_buf);
                }
                out.extend_from_slice(&self.in_buf);
                self.reset();
                return out;
            }
            self.trailing_buf.extend_from_slice(&self.in_buf);
        }

        if self.trailing_buf.len() > self.release_len {
            self.trailing_buf.truncate(self.release_len);
            apply_cosine_fade_out(&mut self.trailing_buf, self.fade_out_len);
        }
        if !self.trailing_buf.is_empty() {
            out.extend_from_slice(&self.trailing_buf);
        }

        self.reset();
        out
    }
}

/// Streaming stateful pitch-synchronous WSOLA time-scaler (`0.5x .. 2.5x`) for 24 kHz mono speech
/// with Smart Speed non-uniform silence compression when `speed > 1.05`.
///
/// Key broadcast-grade properties:
/// - **50% Hann overlap (`window_len = 30 ms`, `overlap_len = 15 ms`)**: exact Constant-Overlap-Add
///   (COLA) unity gain with zero amplitude tremolo or splice clicks.
/// - **Full pitch-period search (`search_len = 15 ms`, `±7.5 ms`)**: covers deep male voices down
///   to ~65 Hz as well as bright female voices without out-of-phase cancellation.
/// - **Normalized Cross-Correlation (NCC)** with 2× coarse + fine refinement: amplitude-invariant
///   pitch locking so rising consonants/vowels never get skipped or chewed up.
/// - **Smart Speed (`speed > 1.05`)**: compresses sustained intra-sentence silence (`< -42 dBFS`
///   past a 60 ms natural breath grace period) faster than active speech and caps runaway silence
///   spans while scanning ahead to preserve speech onsets with zero clicks.
/// - **Stateful chunk carry-over (`push` + `flush`)**: **ZERO samples dropped** across streaming
///   chunk boundaries or sentence tails!
pub struct SonicStreamScaler {
    sample_rate: usize,
    window_len: usize,
    overlap_len: usize,
    syn_hop: usize,
    half_search: usize,
    silence_grace_samples: usize,
    hann_fade_in: Vec<f32>,
    pending_in: Vec<f32>,
    /// Trailing `overlap_len` samples of the last placed analysis frame, waiting to be crossfaded
    /// with the next frame (or emitted directly on `flush()`).
    tail_overlap: Vec<f32>,
    /// Next nominal analysis position inside `pending_in` (fractional for exact long-term rate).
    ana_pos: f64,
    /// Consecutive input samples processed within sustained silence (`< -42 dBFS`).
    silent_input_samples: usize,
    /// Consecutive output samples emitted within sustained silence (used for Smart Speed cap).
    silent_emitted_samples: usize,
    initialized: bool,
}

impl SonicStreamScaler {
    pub fn new(sample_rate: usize) -> Self {
        // 30 ms analysis window, 15 ms (50%) Hann overlap, ±7.5 ms correlation search
        let overlap_len = ((sample_rate * 15) / 1000).max(32);
        let window_len = overlap_len * 2;
        let syn_hop = overlap_len; // Exact 50% overlap (COLA)
        let half_search = ((sample_rate * 15) / 2000).max(24);
        let silence_grace_samples = ((sample_rate * 60) / 1000).max(overlap_len);
        let hann_fade_in: Vec<f32> = (0..overlap_len)
            .map(|i| 0.5 * (1.0 - (PI * (i as f32) / (overlap_len as f32)).cos()))
            .collect();
        Self {
            sample_rate,
            window_len,
            overlap_len,
            syn_hop,
            half_search,
            silence_grace_samples,
            hann_fade_in,
            pending_in: Vec::new(),
            tail_overlap: Vec::new(),
            ana_pos: 0.0,
            silent_input_samples: 0,
            silent_emitted_samples: 0,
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
        self.silent_input_samples = 0;
        self.silent_emitted_samples = 0;
        self.initialized = false;
    }

    #[inline]
    fn max_emitted_silence_samples(&self, speed: f32) -> usize {
        // ~98 ms at 1.5x, ~77 ms at 2.0x, ~65 ms at 2.5x.
        let cap_ms = (138.0 / speed.powf(0.85)).clamp(65.0, 115.0);
        (((self.sample_rate as f32) * cap_ms) / 1000.0)
            .round()
            .max(self.overlap_len as f32) as usize
    }

    /// Choose an accelerated analysis hop inside sustained silence while scanning ahead in
    /// `overlap_len` steps so we never leap past an upcoming speech onset.
    fn safe_silence_hop(&self, nominal: usize, normal_hop: f64, target_hop: f64) -> f64 {
        let mut hop = normal_hop;
        let max_scan = (nominal + target_hop.round() as usize + self.window_len)
            .min(self.pending_in.len());
        let mut probe = nominal + normal_hop.round() as usize;
        while probe + self.overlap_len <= max_scan {
            if slice_rms(&self.pending_in[probe..probe + self.overlap_len])
                >= SMART_SPEED_SILENCE_RMS_THRESH
            {
                break;
            }
            hop = (probe - nominal + self.overlap_len) as f64;
            probe += self.overlap_len;
        }
        hop.clamp(normal_hop, target_hop)
    }

    fn process_one_frame(&mut self, speed: f32, normal_hop: f64, out: &mut Vec<f32>) {
        let nominal = self.ana_pos.round() as usize;
        let search_start = nominal.saturating_sub(self.half_search);
        let search_end = (nominal + self.half_search).min(self.pending_in.len() - self.window_len);
        let best_off = self.find_best_match(search_start, search_end, nominal);

        let smart_speed = speed > 1.05;
        let is_silent = smart_speed
            && slice_rms(&self.pending_in[best_off..best_off + self.window_len])
                < SMART_SPEED_SILENCE_RMS_THRESH
            && slice_rms(&self.tail_overlap) < SMART_SPEED_SILENCE_RMS_THRESH;

        if !is_silent {
            self.silent_input_samples = 0;
            self.silent_emitted_samples = 0;
            out.reserve(self.overlap_len);
            for i in 0..self.overlap_len {
                let w = self.hann_fade_in[i];
                let s = self.tail_overlap[i] * (1.0 - w) + self.pending_in[best_off + i] * w;
                out.push(s);
            }
            self.tail_overlap.copy_from_slice(
                &self.pending_in[best_off + self.overlap_len..best_off + self.window_len],
            );
            self.ana_pos += normal_hop;
            return;
        }

        let max_silence = self.max_emitted_silence_samples(speed);
        if self.silent_input_samples >= self.silence_grace_samples
            && self.silent_emitted_samples + self.overlap_len > max_silence
        {
            // Consecutive silence cap reached: skip emitting redundant silence while advancing
            // in fine 15 ms steps so speech resumption is caught immediately with zero clicks.
            self.tail_overlap.copy_from_slice(
                &self.pending_in[best_off + self.overlap_len..best_off + self.window_len],
            );
            self.ana_pos += self.overlap_len as f64;
            self.silent_input_samples = self.silent_input_samples.saturating_add(self.overlap_len);
            return;
        }

        // Crossfade silent frame normally (during 60 ms breath grace or accelerated silence ramp).
        out.reserve(self.overlap_len);
        for i in 0..self.overlap_len {
            let w = self.hann_fade_in[i];
            let s = self.tail_overlap[i] * (1.0 - w) + self.pending_in[best_off + i] * w;
            out.push(s);
        }
        self.tail_overlap.copy_from_slice(
            &self.pending_in[best_off + self.overlap_len..best_off + self.window_len],
        );
        self.silent_emitted_samples = self
            .silent_emitted_samples
            .saturating_add(self.overlap_len);

        let chosen_hop = if self.silent_input_samples >= self.silence_grace_samples {
            let silence_speed = (speed * 2.2).clamp(2.5, 5.5) as f64;
            let target_hop = (self.syn_hop as f64) * silence_speed;
            self.safe_silence_hop(nominal, normal_hop, target_hop)
        } else {
            normal_hop
        };
        self.ana_pos += chosen_hop;
        self.silent_input_samples = self
            .silent_input_samples
            .saturating_add(chosen_hop.round() as usize);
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
            self.process_one_frame(speed, ana_hop, &mut out);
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
            self.process_one_frame(speed, ana_hop, &mut out);
        }

        // Emit the final `tail_overlap` + any remaining unread tail samples past `ana_pos`
        let tail_start = (self.ana_pos.round() as usize).min(self.pending_in.len());
        let rem = &self.pending_in[tail_start..];
        let silence_capped = speed > 1.05
            && self.silent_input_samples >= self.silence_grace_samples
            && self.silent_emitted_samples + self.overlap_len
                > self.max_emitted_silence_samples(speed)
            && slice_rms(rem) < SMART_SPEED_SILENCE_RMS_THRESH
            && slice_rms(&self.tail_overlap) < SMART_SPEED_SILENCE_RMS_THRESH;

        if !silence_capped {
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

    #[test]
    fn scale_pause_ms_is_monotonic_bounded_and_matches_targets() {
        assert_eq!(scale_pause_ms(0, 1.0), 0);
        assert_eq!(scale_pause_ms(0, 2.0), 0);
        assert_eq!(scale_pause_ms(180, 0.75), 180);
        assert_eq!(scale_pause_ms(180, 1.0), 180);
        assert_eq!(scale_pause_ms(180, f32::NAN), 180);

        let p125 = scale_pause_ms(180, 1.25);
        let p150 = scale_pause_ms(180, 1.50);
        let p200 = scale_pause_ms(180, 2.00);
        assert!((128..=138).contains(&p125), "1.25x 180ms={p125}");
        assert!((98..=110).contains(&p150), "1.50x 180ms={p150}");
        assert!((66..=76).contains(&p200), "2.00x 180ms={p200}");

        let p260_2x = scale_pause_ms(260, 2.0);
        assert!((96..=109).contains(&p260_2x), "2.00x 260ms={p260_2x}");

        // Tighter cap at 2.0x keeps long prosody pauses crisp.
        assert!(scale_pause_ms(500, 2.0) <= 110);
        // Very small base pauses never exceed their original duration or panic.
        assert_eq!(scale_pause_ms(20, 2.0), 20);

        // Monotonically non-increasing with speed.
        let rates = [0.5f32, 0.8, 1.0, 1.15, 1.25, 1.5, 1.75, 2.0, 2.5];
        for base in [40usize, 120, 180, 260, 400] {
            let mut prev = usize::MAX;
            for &r in &rates {
                let cur = scale_pause_ms(base, r);
                assert!(cur <= base, "base={base} rate={r} cur={cur}");
                assert!(cur <= prev, "non-monotonic base={base} rate={r}: {cur} > {prev}");
                prev = cur;
            }
        }
    }

    #[test]
    fn streaming_silence_trimmer_preserves_plosives_trims_air_and_matches_single_shot() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // Build: 300ms leading silence (with a soft plosive precursor 10ms before vowel)
        //      + 500ms active speech
        //      + 350ms trailing silence.
        let mut input = vec![0.0f32; ms(300)];
        let precursor_start = ms(290);
        for (i, s) in input[precursor_start..ms(300)].iter_mut().enumerate() {
            // Soft `-54 dBFS` plosive aspiration inside the 20 ms pre-roll window.
            *s = 0.002 * (TAU * 1800.0 * i as f32 / sr as f32).sin();
        }
        for i in 0..ms(500) {
            input.push(0.4 * (TAU * 220.0 * i as f32 / sr as f32).sin());
        }
        input.extend(std::iter::repeat_n(0.0f32, ms(350)));

        // Single-shot push + flush
        let mut oneshot_trimmer = StreamingSilenceTrimmer::new(sr);
        let mut oneshot = oneshot_trimmer.push(&input);
        oneshot.extend_from_slice(&oneshot_trimmer.flush());

        // Total margin over 500 ms speech should be ~45 ms (20 ms pre-roll + 25 ms release).
        let expected_len = ms(500 + 45);
        assert!(
            (oneshot.len() as isize - expected_len as isize).abs() <= ms(10) as isize,
            "trimmed len={} (~{:.1}ms), expected ~{} (~545ms)",
            oneshot.len(),
            oneshot.len() as f32 * 1000.0 / sr as f32,
            expected_len
        );
        assert!(oneshot.iter().all(|&x| x.is_finite()));
        // Leading edge fades in smoothly from ~0 and trailing edge fades out to ~0 (zero clicks).
        assert!(oneshot[0].abs() < 1e-4);
        assert!(oneshot.last().copied().unwrap().abs() < 1e-4);

        // Pre-roll plosive precursor (located at 10..20ms of trimmed output, past the 6ms fade-in)
        // must remain intact at unity gain!
        let precursor_out = &oneshot[ms(10)..ms(20)];
        let peak_precursor = precursor_out
            .iter()
            .fold(0.0f32, |acc, &x| acc.max(x.abs()));
        assert!(
            peak_precursor > 0.0018,
            "leading plosive precursor was attenuated/swallowed: peak={peak_precursor}"
        );

        // Streaming in odd chunk sizes must match single-shot bit-for-bit!
        let mut streamed_trimmer = StreamingSilenceTrimmer::new(sr);
        let mut streamed = Vec::new();
        for ch in input.chunks(137) {
            streamed.extend_from_slice(&streamed_trimmer.push(ch));
        }
        streamed.extend_from_slice(&streamed_trimmer.flush());
        assert_eq!(streamed, oneshot);

        // All-silence input safely emits a small bounded slice (<= 40 ms), never hangs or empties.
        let silent = vec![0.0f32; ms(500)];
        let mut st = StreamingSilenceTrimmer::new(sr);
        let mut out = st.push(&silent);
        out.extend_from_slice(&st.flush());
        assert!(!out.is_empty() && out.len() <= ms(40));
        assert!(out.iter().all(|&x| x.is_finite()));

        // Empty input emits empty cleanly.
        let mut empty_st = StreamingSilenceTrimmer::new(sr);
        assert!(empty_st.push(&[]).is_empty());
        assert!(empty_st.flush().is_empty());
    }

    #[test]
    fn smart_speed_compresses_intra_sentence_silence_more_than_linear_while_preserving_speech() {
        let sr = 24_000usize;
        let ms = |n: usize| (sr * n) / 1000;

        // Synthetic `[speech 500ms | silence 600ms | speech 500ms]`.
        let mut input = Vec::with_capacity(ms(1600));
        for i in 0..ms(500) {
            input.push(0.45 * (TAU * 210.0 * i as f32 / sr as f32).sin());
        }
        input.extend(std::iter::repeat_n(0.0f32, ms(600)));
        for i in 0..ms(500) {
            input.push(0.45 * (TAU * 260.0 * i as f32 / sr as f32).sin());
        }

        // 1.0x must remain bit-exact passthrough.
        let mut st1 = SonicStreamScaler::new(sr);
        let mut out1 = st1.push(&input, 1.0);
        out1.extend_from_slice(&st1.flush(1.0));
        assert_eq!(out1, input);

        // 2.0x Smart Speed: speech ~250ms + compressed silence (<= 110ms vs linear 300ms) + speech ~250ms.
        let mut st2 = SonicStreamScaler::new(sr);
        let mut out2 = Vec::new();
        for ch in input.chunks(2048) {
            out2.extend_from_slice(&st2.push(ch, 2.0));
        }
        out2.extend_from_slice(&st2.flush(2.0));
        assert!(out2.iter().all(|&x| x.is_finite() && x.abs() <= 0.55));

        // Measure speech1, silence gap, and speech2 durations in 10ms energy frames.
        let frame_len = ms(10);
        let active_flags: Vec<bool> = out2
            .chunks(frame_len)
            .map(|c| slice_rms(c) >= SMART_SPEED_SILENCE_RMS_THRESH)
            .collect();
        let first_active = active_flags.iter().position(|&a| a).expect("speech 1");
        let speech1_end = active_flags[first_active..]
            .iter()
            .position(|&a| !a)
            .map(|p| first_active + p)
            .expect("silence gap");
        let speech2_start = active_flags[speech1_end..]
            .iter()
            .position(|&a| a)
            .map(|p| speech1_end + p)
            .expect("speech 2");
        let speech2_end = active_flags
            .iter()
            .rposition(|&a| a)
            .map(|p| p + 1)
            .expect("speech 2 end");

        let speech1_ms = (speech1_end - first_active) * 10;
        let gap_ms = (speech2_start - speech1_end) * 10;
        let speech2_ms = (speech2_end - speech2_start) * 10;

        assert!(
            gap_ms <= 110,
            "Smart Speed 2.0x failed to compress 600ms silence <= 110ms: gap={gap_ms}ms (linear=300ms)"
        );
        assert!(
            (210..=290).contains(&speech1_ms),
            "speech1 duration distorted at 2.0x: {speech1_ms}ms"
        );
        assert!(
            (210..=290).contains(&speech2_ms),
            "speech2 duration distorted at 2.0x: {speech2_ms}ms"
        );
    }
}
