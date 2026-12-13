//! Causal `AudioVAE` V1/V2 decoder (44.1/48 kHz FP16 & INT8 SMMLA) and windowed-sinc resampler.

use voice_contract::{CancelToken, TtsError};
use voice_hal::ops::{
    has_arm_i8mm_w8a8, pack_b_w8_smmla, quantize_rows_i8, sgemm_nt_f32_f16, sgemm_nt_f32_f32,
    sgemm_nt_w8a8, snake_beta_inplace_time_major, snake_beta_time_major,
};
use voice_hal::quant::f16_to_f32;
use voice_hal::ClusterThreadPool;

use crate::nn::{extract_trans_conv1d_tap_f16, FloatWeightView};
use crate::qtts_format::QttsContainer;
use crate::runtime::VocoderPrecision;

use super::{VoxCpm15Dims, RESUNIT_DILATIONS, SNAKE1D_EPS};

// ============================================================================
// 6. 44.1 kHz Causal `AudioVAE` Decoder (NEON FP16 GEMM + Snake1d + Stateful)
// ============================================================================

/// Precomputed `Snake1d` parameters (`y = x + (1 / (alpha + 1e-9)) * sin^2(alpha * x)`),
/// directly reusing `voice_hal::ops::snake_beta_time_major` NEON kernel!
#[derive(Debug, Clone)]
pub struct Snake1dParams {
    pub alpha: Vec<f32>,
    pub inv_alpha: Vec<f32>,
}

impl Snake1dParams {
    pub fn from_alpha(alpha: Vec<f32>) -> Self {
        let inv_alpha = alpha.iter().map(|&a| 1.0f32 / (a + SNAKE1D_EPS)).collect();
        Self { alpha, inv_alpha }
    }

    pub(super) fn load(container: &QttsContainer, name: &str) -> Result<Self, TtsError> {
        let alpha = container.tensor_f32_vec(name)?;
        Ok(Self::from_alpha(alpha))
    }

    #[inline]
    pub fn apply_inplace(&self, pool: &ClusterThreadPool, data: &mut [f32], frames: usize) {
        snake_beta_inplace_time_major(pool, data, frames, &self.alpha, &self.inv_alpha);
    }

    #[inline]
    pub fn apply_into(
        &self,
        pool: &ClusterThreadPool,
        src: &[f32],
        dst: &mut [f32],
        frames: usize,
    ) {
        snake_beta_time_major(pool, src, dst, frames, &self.alpha, &self.inv_alpha);
    }
}

/// Depthwise Causal Conv1d (`groups == C`, unpacked `[kernel, C]` for contiguous SIMD).
pub(super) struct DepthwiseConv1d {
    pub(super) weight_kc: Vec<f32>, // [kernel, C]
    pub(super) bias: Vec<f32>,      // [C]
    pub(super) channels: usize,
    pub(super) kernel: usize,
    pub(super) dilation: usize,
}

impl DepthwiseConv1d {
    pub(super) fn load(
        container: &QttsContainer,
        prefix: &str,
        dilation: usize,
    ) -> Result<Self, TtsError> {
        let w = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if w.ndim != 3 || w.shape[1] != 1 || w.shape[0] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid depthwise conv at {prefix}: shape={:?} bias={}",
                w.shape,
                bias.len()
            )));
        }
        let channels = w.shape[0];
        let kernel = w.shape[2];
        let mut weight_kc = vec![0.0f32; kernel * channels];
        for c in 0..channels {
            for k in 0..kernel {
                weight_kc[k * channels + c] = w.get_f32(c * kernel + k);
            }
        }
        Ok(Self {
            weight_kc,
            bias,
            channels,
            kernel,
            dilation,
        })
    }

    pub(super) fn left_pad(&self) -> usize {
        (self.kernel - 1) * self.dilation
    }

    /// Stateful depthwise causal conv1d in time-major `[T, C]` layout.
    /// `hist` has shape `[left_pad, C]` holding the last `left_pad` input frames (zero-initialized).
    pub(super) fn forward_stateful(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        hist: &mut [f32],
        out: &mut [f32],
    ) {
        let c = self.channels;
        let k_size = self.kernel;
        let dil = self.dilation;
        let pad = self.left_pad();
        debug_assert_eq!(input.len(), t_len * c);
        debug_assert_eq!(out.len(), t_len * c);
        debug_assert_eq!(hist.len(), pad * c);
        if t_len == 0 || c == 0 {
            return;
        }

        let hist_ref: &[f32] = hist;
        let w_kc = &self.weight_kc;
        let bias = &self.bias;
        let grain = (4096 / c.max(1)).clamp(4, 256);
        pool.parallel_chunks_mut(out, grain * c, |chunk_idx, out_chunk| {
            let t_start = chunk_idx * grain;
            for (dt, dst) in out_chunk.chunks_exact_mut(c).enumerate() {
                let t = t_start + dt;
                dst.copy_from_slice(bias);
                for k in 0..k_size {
                    let tap = (k_size - 1 - k) * dil;
                    let src_row = if t >= tap {
                        &input[(t - tap) * c..(t - tap + 1) * c]
                    } else {
                        let h_idx = pad - (tap - t);
                        &hist_ref[h_idx * c..(h_idx + 1) * c]
                    };
                    let w_row = &w_kc[k * c..(k + 1) * c];
                    for ch in 0..c {
                        dst[ch] += src_row[ch] * w_row[ch];
                    }
                }
            }
        });

        // Update causal left history with last `pad` frames of `(old_hist ++ input)`
        if pad > 0 {
            if t_len >= pad {
                hist.copy_from_slice(&input[(t_len - pad) * c..t_len * c]);
            } else {
                let keep = pad - t_len;
                hist.copy_within(t_len * c..pad * c, 0);
                hist[keep * c..pad * c].copy_from_slice(input);
            }
        }
    }
}

pub(super) fn pack_f16_matrix_to_i8_smmla(w_f16: &[u16], n: usize, k: usize) -> (Vec<i8>, Vec<f32>) {
    let mut b_i8 = vec![0i8; n * k];
    let mut b_sc = vec![0.0f32; n];
    for oc in 0..n {
        let src = &w_f16[oc * k..(oc + 1) * k];
        let mut max_abs = 0.0f32;
        for &bits in src {
            let a = f16_to_f32(bits).abs();
            if a > max_abs {
                max_abs = a;
            }
        }
        let dst = &mut b_i8[oc * k..(oc + 1) * k];
        if max_abs > 1e-12 && max_abs.is_finite() {
            b_sc[oc] = max_abs / 127.0;
            let inv = 127.0 / max_abs;
            for (d, &bits) in dst.iter_mut().zip(src.iter()) {
                *d = (f16_to_f32(bits) * inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    let mut packed = vec![0i8; n * k];
    pack_b_w8_smmla(n, k, &b_i8, &mut packed);
    (packed, b_sc)
}

/// Pointwise 1×1 Conv1d (`[C_out, C_in, 1]` FP16 zero-copy -> W8A8 i8mm SMMLA or FP16 NEON).
pub(super) struct PointwiseConv1d<'a> {
    pub(super) weight: FloatWeightView<'a>,
    pub(super) packed_i8: Option<(Vec<i8>, Vec<f32>)>,
    pub(super) bias: Vec<f32>,
    pub(super) c_out: usize,
    pub(super) c_in: usize,
}

impl<'a> PointwiseConv1d<'a> {
    pub(super) fn load(container: &'a QttsContainer, prefix: &str, use_int8: bool) -> Result<Self, TtsError> {
        let weight = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if weight.ndim != 3 || weight.shape[2] != 1 || weight.shape[0] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid pointwise conv at {prefix}: shape={:?} bias={}",
                weight.shape,
                bias.len()
            )));
        }
        let c_out = weight.shape[0];
        let c_in = weight.shape[1];
        let packed_i8 = if use_int8 && c_out >= 32 && c_out % 8 == 0 && c_in % 16 == 0 {
            weight
                .as_f16_slice()
                .map(|w_f16| pack_f16_matrix_to_i8_smmla(w_f16, c_out, c_in))
        } else {
            None
        };
        Ok(Self {
            c_out,
            c_in,
            weight,
            packed_i8,
            bias,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        w_scratch: &mut Vec<f32>,
        a_q8_buf: &mut Vec<i8>,
        a_sc_buf: &mut Vec<f32>,
        out: &mut [f32],
        add_to_out: bool,
    ) {
        if t_len == 0 {
            return;
        }
        let beta = if add_to_out { 1.0f32 } else { 0.0f32 };
        if let Some((b_i8, b_sc)) = self.packed_i8.as_ref() {
            a_q8_buf.resize(t_len * self.c_in, 0);
            a_sc_buf.resize(t_len, 0.0);
            quantize_rows_i8(pool, t_len, self.c_in, input, a_q8_buf, a_sc_buf);
            sgemm_nt_w8a8(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                a_q8_buf,
                a_sc_buf,
                b_i8,
                b_sc,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
            return;
        }
        if let Some(w_f16) = self.weight.as_f16_slice() {
            sgemm_nt_f32_f16(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_f16,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        } else if let Some(w_f32) = self.weight.as_f32_slice() {
            sgemm_nt_f32_f32(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_f32,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        } else {
            self.weight.decode_all_into(w_scratch);
            sgemm_nt_f32_f32(
                pool,
                t_len,
                self.c_out,
                self.c_in,
                input,
                self.c_in,
                w_scratch,
                self.c_in,
                Some(&self.bias),
                out,
                self.c_out,
                beta,
            );
        }
    }
}

/// Polyphase Causal Transposed 1D Convolution (`k = 2 * stride`, W8A8 i8mm SMMLA or FP16).
pub(super) struct CausalTransConv1d<'a> {
    pub(super) weight: Option<FloatWeightView<'a>>, // legacy [C_in, C_out, 2*stride]
    /// Zero-copy `mmap` view of offline pre-transposed `[2*stride, C_out, C_in]` FP16 taps
    /// (preferred: 0 ms bind time, 0 extra heap RAM!).
    pub(super) taps_mmap_f16: Option<&'a [u16]>,
    /// Fallback heap pre-transposed taps when loading older `.qtts` without `.weight_taps`.
    pub(super) taps_f16: Option<Vec<u16>>,
    /// Pre-packed W8A8 SMMLA INT8 taps (`[kernel, C_out * C_in]`) + per-channel scales (`[kernel, C_out]`).
    pub(super) taps_i8: Option<(Vec<i8>, Vec<f32>)>,
    pub(super) bias: Vec<f32>, // [C_out]
    pub(super) c_in: usize,
    pub(super) c_out: usize,
    pub(super) kernel: usize,
    pub(super) stride: usize,
}

impl<'a> CausalTransConv1d<'a> {
    pub(super) fn pack_taps_i8_if_enabled(
        taps_f16: &[u16],
        kernel: usize,
        c_out: usize,
        c_in: usize,
        use_int8: bool,
    ) -> Option<(Vec<i8>, Vec<f32>)> {
        if !use_int8 || c_out < 32 || !c_out.is_multiple_of(8) || !c_in.is_multiple_of(16) {
            return None;
        }
        let tap_elems = c_out * c_in;
        let mut all_b = Vec::with_capacity(kernel * tap_elems);
        let mut all_sc = Vec::with_capacity(kernel * c_out);
        for k in 0..kernel {
            let (b_p, sc) = pack_f16_matrix_to_i8_smmla(
                &taps_f16[k * tap_elems..(k + 1) * tap_elems],
                c_out,
                c_in,
            );
            all_b.extend_from_slice(&b_p);
            all_sc.extend_from_slice(&sc);
        }
        Some((all_b, all_sc))
    }

    pub(super) fn load(
        container: &'a QttsContainer,
        prefix: &str,
        stride: usize,
        use_int8: bool,
    ) -> Result<Self, TtsError> {
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        let taps_name = format!("{prefix}.weight_taps");
        if container.tensor_bytes(&taps_name).is_some() {
            let taps_view = FloatWeightView::from_qtts(container, &taps_name)?;
            if taps_view.ndim != 3
                || taps_view.shape[0] != 2 * stride
                || taps_view.shape[1] != bias.len()
            {
                return Err(TtsError::InvalidModel(format!(
                    "invalid pre-transposed CausalTransConv1d at {taps_name}: shape={:?} stride={stride} bias={}",
                    taps_view.shape,
                    bias.len()
                )));
            }
            let kernel = taps_view.shape[0];
            let c_out = taps_view.shape[1];
            let c_in = taps_view.shape[2];
            let Some(mmap_f16) = taps_view.as_f16_slice() else {
                return Err(TtsError::InvalidModel(format!(
                    "expected F16 dtype for pre-transposed {taps_name}, got {:?}",
                    taps_view.dtype
                )));
            };
            let taps_i8 = Self::pack_taps_i8_if_enabled(mmap_f16, kernel, c_out, c_in, use_int8);
            return Ok(Self {
                weight: None,
                taps_mmap_f16: Some(mmap_f16),
                taps_f16: None,
                taps_i8,
                bias,
                c_in,
                c_out,
                kernel,
                stride,
            });
        }

        let weight = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        if weight.ndim != 3 || weight.shape[1] != bias.len() || weight.shape[2] != 2 * stride {
            return Err(TtsError::InvalidModel(format!(
                "invalid CausalTransConv1d at {prefix}: shape={:?} stride={stride} bias={}",
                weight.shape,
                bias.len()
            )));
        }
        let c_in = weight.shape[0];
        let c_out = weight.shape[1];
        let kernel = weight.shape[2];
        let taps_f16 = weight.as_f16_slice().map(|w_all| {
            let mut taps = vec![0u16; kernel * c_out * c_in];
            for ic in 0..c_in {
                for oc in 0..c_out {
                    let src_base = (ic * c_out + oc) * kernel;
                    for k in 0..kernel {
                        taps[(k * c_out + oc) * c_in + ic] = w_all[src_base + k];
                    }
                }
            }
            taps
        });
        let taps_i8 = taps_f16
            .as_deref()
            .and_then(|t| Self::pack_taps_i8_if_enabled(t, kernel, c_out, c_in, use_int8));
        Ok(Self {
            c_in,
            c_out,
            kernel,
            stride,
            weight: Some(weight),
            taps_mmap_f16: None,
            taps_f16,
            taps_i8,
            bias,
        })
    }

    /// Stateful polyphase causal transposed conv (`[T_in, C_in] -> [T_in * stride, C_out]`).
    /// `prev_frame` holds the single previous input frame `[C_in]` (zero-initialized on chunk 0,
    /// matching unpadded `ConvTranspose1d` trimmed by `stride` on the right).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_stateful(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_in: usize,
        prev_frame: &mut [f32],
        has_prev: &mut bool,
        w_f16_buf: &mut Vec<u16>,
        w_f32_buf: &mut Vec<f32>,
        a_q8_buf: &mut Vec<i8>,
        a_sc_buf: &mut Vec<f32>,
        out: &mut [f32],
    ) {
        let c_in = self.c_in;
        let c_out = self.c_out;
        let k_size = self.kernel;
        let stride = self.stride;
        let ldc = stride * c_out;
        debug_assert_eq!(input.len(), t_in * c_in);
        debug_assert_eq!(out.len(), t_in * stride * c_out);
        debug_assert_eq!(prev_frame.len(), c_in);
        if t_in == 0 {
            return;
        }

        if let Some((taps_b, taps_sc)) = self.taps_i8.as_ref() {
            // Quantize `prev_frame` (if any) + `input` ONCE and reuse across all 2*stride taps!
            let total_rows = t_in + usize::from(*has_prev);
            a_q8_buf.resize(total_rows * c_in, 0);
            a_sc_buf.resize(total_rows, 0.0);
            if *has_prev {
                quantize_rows_i8(
                    pool,
                    1,
                    c_in,
                    prev_frame,
                    &mut a_q8_buf[..c_in],
                    &mut a_sc_buf[..1],
                );
                quantize_rows_i8(
                    pool,
                    t_in,
                    c_in,
                    input,
                    &mut a_q8_buf[c_in..],
                    &mut a_sc_buf[1..],
                );
            } else {
                quantize_rows_i8(pool, t_in, c_in, input, a_q8_buf, a_sc_buf);
            }
            let in_off = usize::from(*has_prev);
            let tap_elems = c_out * c_in;
            for phase in 0..stride {
                sgemm_nt_w8a8(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    &a_q8_buf[in_off * c_in..(in_off + t_in) * c_in],
                    &a_sc_buf[in_off..in_off + t_in],
                    &taps_b[phase * tap_elems..(phase + 1) * tap_elems],
                    &taps_sc[phase * c_out..(phase + 1) * c_out],
                    Some(&self.bias),
                    &mut out[phase * c_out..],
                    ldc,
                    0.0,
                );
                let k_lag = stride + phase;
                if *has_prev {
                    sgemm_nt_w8a8(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        &a_q8_buf[..t_in * c_in],
                        &a_sc_buf[..t_in],
                        &taps_b[k_lag * tap_elems..(k_lag + 1) * tap_elems],
                        &taps_sc[k_lag * c_out..(k_lag + 1) * c_out],
                        None,
                        &mut out[phase * c_out..],
                        ldc,
                        1.0,
                    );
                } else if t_in > 1 {
                    let m = t_in - 1;
                    sgemm_nt_w8a8(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &a_q8_buf[..m * c_in],
                        &a_sc_buf[..m],
                        &taps_b[k_lag * tap_elems..(k_lag + 1) * tap_elems],
                        &taps_sc[k_lag * c_out..(k_lag + 1) * c_out],
                        None,
                        &mut out[(stride + phase) * c_out..],
                        ldc,
                        1.0,
                    );
                }
            }
            prev_frame.copy_from_slice(&input[(t_in - 1) * c_in..t_in * c_in]);
            *has_prev = true;
            return;
        }

        if let Some(taps_f16) = self.taps_mmap_f16.or(self.taps_f16.as_deref()) {
            let tap_elems = c_out * c_in;
            for phase in 0..stride {
                // lag = 0 (tap k = phase): out[t*stride + phase] = input[t] @ W[phase]^T + bias
                let w_tap0 = &taps_f16[phase * tap_elems..(phase + 1) * tap_elems];
                sgemm_nt_f32_f16(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    input,
                    c_in,
                    w_tap0,
                    c_in,
                    Some(&self.bias),
                    &mut out[phase * c_out..],
                    ldc,
                    0.0,
                );

                // lag = 1 (tap k = stride + phase)
                let k_lag = stride + phase;
                let w_tap1 = &taps_f16[k_lag * tap_elems..(k_lag + 1) * tap_elems];
                // Contribution from previous chunk's last frame into t = 0
                if *has_prev {
                    sgemm_nt_f32_f16(
                        pool,
                        1,
                        c_out,
                        c_in,
                        prev_frame,
                        c_in,
                        w_tap1,
                        c_in,
                        None,
                        &mut out[phase * c_out..],
                        ldc,
                        1.0,
                    );
                }
                // Contribution from input[0..t_in-1] into t = 1..t_in
                if t_in > 1 {
                    let m = t_in - 1;
                    sgemm_nt_f32_f16(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &input[..m * c_in],
                        c_in,
                        w_tap1,
                        c_in,
                        None,
                        &mut out[(stride + phase) * c_out..],
                        ldc,
                        1.0,
                    );
                }
            }
        } else if let Some(weight) = self.weight.as_ref() {
            if let Some(w_all_f16) = weight.as_f16_slice() {
                w_f16_buf.resize(c_out * c_in, 0);
                for phase in 0..stride {
                    extract_trans_conv1d_tap_f16(pool, w_all_f16, c_in, c_out, k_size, phase, w_f16_buf);
                    sgemm_nt_f32_f16(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        input,
                        c_in,
                        w_f16_buf,
                        c_in,
                        Some(&self.bias),
                        &mut out[phase * c_out..],
                        ldc,
                        0.0,
                    );

                    let k_lag = stride + phase;
                    extract_trans_conv1d_tap_f16(pool, w_all_f16, c_in, c_out, k_size, k_lag, w_f16_buf);
                    if *has_prev {
                        sgemm_nt_f32_f16(
                            pool,
                            1,
                            c_out,
                            c_in,
                            prev_frame,
                            c_in,
                            w_f16_buf,
                            c_in,
                            None,
                            &mut out[phase * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                    if t_in > 1 {
                        let m = t_in - 1;
                        sgemm_nt_f32_f16(
                            pool,
                            m,
                            c_out,
                            c_in,
                            &input[..m * c_in],
                            c_in,
                            w_f16_buf,
                            c_in,
                            None,
                            &mut out[(stride + phase) * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                }
            } else {
                w_f32_buf.resize(c_out * c_in, 0.0);
                for phase in 0..stride {
                    for oc in 0..c_out {
                        let row = &mut w_f32_buf[oc * c_in..(oc + 1) * c_in];
                        for (ic, slot) in row.iter_mut().enumerate() {
                            *slot = weight.get_f32((ic * c_out + oc) * k_size + phase);
                        }
                    }
                    sgemm_nt_f32_f32(
                        pool,
                        t_in,
                        c_out,
                        c_in,
                        input,
                        c_in,
                        w_f32_buf,
                        c_in,
                        Some(&self.bias),
                        &mut out[phase * c_out..],
                        ldc,
                        0.0,
                    );

                    let k_lag = stride + phase;
                    for oc in 0..c_out {
                        let row = &mut w_f32_buf[oc * c_in..(oc + 1) * c_in];
                        for (ic, slot) in row.iter_mut().enumerate() {
                            *slot = weight.get_f32((ic * c_out + oc) * k_size + k_lag);
                        }
                    }
                    if *has_prev {
                        sgemm_nt_f32_f32(
                            pool,
                            1,
                            c_out,
                            c_in,
                            prev_frame,
                            c_in,
                            w_f32_buf,
                            c_in,
                            None,
                            &mut out[phase * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                    if t_in > 1 {
                        let m = t_in - 1;
                        sgemm_nt_f32_f32(
                            pool,
                            m,
                            c_out,
                            c_in,
                            &input[..m * c_in],
                            c_in,
                            w_f32_buf,
                            c_in,
                            None,
                            &mut out[(stride + phase) * c_out..],
                            ldc,
                            1.0,
                        );
                    }
                }
            }
        }

        prev_frame.copy_from_slice(&input[(t_in - 1) * c_in..t_in * c_in]);
        *has_prev = true;
    }
}

/// Final `CausalConv1d(64 -> 1, k=7, d=1)` unpacked as `[7, 64]` for direct dot product.
pub(super) struct FinalAudioConv1d {
    pub(super) weight_kc: Vec<f32>, // [7, 64]
    pub(super) bias: f32,
    pub(super) c_in: usize,
    pub(super) kernel: usize,
}

impl FinalAudioConv1d {
    pub(super) fn load(container: &QttsContainer, prefix: &str) -> Result<Self, TtsError> {
        let w = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if w.ndim != 3 || w.shape[0] != 1 || bias.len() != 1 {
            return Err(TtsError::InvalidModel(format!(
                "invalid final conv at {prefix}: shape={:?} bias={}",
                w.shape,
                bias.len()
            )));
        }
        let c_in = w.shape[1];
        let kernel = w.shape[2];
        let mut weight_kc = vec![0.0f32; kernel * c_in];
        for ic in 0..c_in {
            for k in 0..kernel {
                weight_kc[k * c_in + ic] = w.get_f32(ic * kernel + k);
            }
        }
        Ok(Self {
            weight_kc,
            bias: bias[0],
            c_in,
            kernel,
        })
    }

    pub(super) fn left_pad(&self) -> usize {
        self.kernel - 1
    }

    pub(super) fn forward_stateful_tanh(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        hist: &mut [f32],
        out: &mut [f32],
    ) {
        let c = self.c_in;
        let k_size = self.kernel;
        let pad = self.left_pad();
        debug_assert_eq!(input.len(), t_len * c);
        debug_assert_eq!(out.len(), t_len);
        debug_assert_eq!(hist.len(), pad * c);
        if t_len == 0 {
            return;
        }

        let hist_ref: &[f32] = hist;
        let w_kc = &self.weight_kc;
        let bias = self.bias;

        const GRAIN: usize = 256;
        pool.parallel_chunks_mut(out, GRAIN, |chunk_idx, dst| {
            let t_start = chunk_idx * GRAIN;
            for (dt, out_sample) in dst.iter_mut().enumerate() {
                let t = t_start + dt;
                let mut acc = bias;
                for k in 0..k_size {
                    let tap = k_size - 1 - k;
                    let src_row = if t >= tap {
                        &input[(t - tap) * c..(t - tap + 1) * c]
                    } else {
                        let h_idx = pad - (tap - t);
                        &hist_ref[h_idx * c..(h_idx + 1) * c]
                    };
                    let w_row = &w_kc[k * c..(k + 1) * c];
                    for ic in 0..c {
                        acc += src_row[ic] * w_row[ic];
                    }
                }
                *out_sample = acc.tanh();
            }
        });

        if pad > 0 {
            if t_len >= pad {
                hist.copy_from_slice(&input[(t_len - pad) * c..t_len * c]);
            } else {
                let keep = pad - t_len;
                hist.copy_within(t_len * c..pad * c, 0);
                hist[keep * c..pad * c].copy_from_slice(input);
            }
        }
    }
}

pub(super) struct VaeResidualUnit<'a> {
    pub(super) act1: Snake1dParams,
    pub(super) dw_conv: DepthwiseConv1d,
    pub(super) act2: Snake1dParams,
    pub(super) pw_conv: PointwiseConv1d<'a>,
}

pub(super) struct VaeDecoderBlock<'a> {
    pub(super) sr_cond: Option<(Vec<f32>, Vec<f32>)>, // optional VoxCPM2 (scale[in_ch], bias[in_ch])
    pub(super) act: Snake1dParams,
    pub(super) transconv: CausalTransConv1d<'a>,
    pub(super) res_units: Vec<VaeResidualUnit<'a>>,
}

/// Stateful causal ring-buffer state for exact, zero-overlap-waste streaming `AudioVAE` decoding.
pub struct AudioVaeStreamState {
    pub(super) init_dw_hist: Vec<f32>,
    pub(super) block_prev_frames: Vec<(Vec<f32>, bool)>,
    pub(super) res_dw_hists: Vec<Vec<Vec<f32>>>,
    pub(super) final_conv_hist: Vec<f32>,
    // Reusable activation scratch buffers
    pub(super) buf_x: Vec<f32>,
    pub(super) buf_y: Vec<f32>,
    pub(super) buf_tmp1: Vec<f32>,
    pub(super) buf_tmp2: Vec<f32>,
    pub(super) w_f16_buf: Vec<u16>,
    pub(super) w_f32_buf: Vec<f32>,
    pub(super) a_q8_buf: Vec<i8>,
    pub(super) a_sc_buf: Vec<f32>,
}

/// Zero-copy `VoxCPM 1.5` 44.1 kHz Causal `AudioVAE` Decoder (`[7, 7, 6, 3, 2]` = `1764×`).
pub struct AudioVaeDecoder<'a> {
    pub sample_rate: u32,
    pub latent_dim: usize,
    pub hop_length: usize,
    pub decoder_rates: Vec<usize>,
    pub(super) init_dw: DepthwiseConv1d,
    pub(super) init_pw: PointwiseConv1d<'a>,
    pub(super) blocks: Vec<VaeDecoderBlock<'a>>,
    pub(super) final_act: Snake1dParams,
    pub(super) final_conv: FinalAudioConv1d,
}

impl<'a> AudioVaeDecoder<'a> {
    pub fn load(container: &'a QttsContainer, dims: &VoxCpm15Dims) -> Result<Self, TtsError> {
        Self::load_with_precision(container, dims, VocoderPrecision::Auto)
    }

    pub fn load_with_precision(
        container: &'a QttsContainer,
        dims: &VoxCpm15Dims,
        precision: VocoderPrecision,
    ) -> Result<Self, TtsError> {
        let use_int8 = precision.use_int8(has_arm_i8mm_w8a8());
        let root = "audio_vae.decoder.model";
        let init_dw = DepthwiseConv1d::load(container, &format!("{root}.0"), 1)?;
        let init_pw = PointwiseConv1d::load(container, &format!("{root}.1"), use_int8)?;

        if init_dw.channels != dims.feat_dim
            || init_pw.c_in != init_dw.channels
            || init_pw.c_out != dims.decoder_dim
        {
            return Err(TtsError::InvalidModel(
                "AudioVAE input channel mismatch".into(),
            ));
        }
        let mut channels = init_pw.c_out;
        let sr_bucket = dims
            .sr_bin_boundaries
            .iter()
            .filter(|&&b| dims.sample_rate > b)
            .count();
        let mut blocks = Vec::with_capacity(dims.decoder_rates.len());
        for (i, &stride) in dims.decoder_rates.iter().enumerate() {
            let block_idx = 2 + i;
            let bp = format!("{root}.{block_idx}.block");
            let sr_scale_name =
                format!("audio_vae.decoder.sr_cond_model.{block_idx}.scale_embed.weight");
            let sr_bias_name =
                format!("audio_vae.decoder.sr_cond_model.{block_idx}.bias_embed.weight");
            let sr_cond = if container.tensor_bytes(&sr_scale_name).is_some()
                && container.tensor_bytes(&sr_bias_name).is_some()
            {
                let sc_all = container.tensor_f32_vec(&sr_scale_name)?;
                let bi_all = container.tensor_f32_vec(&sr_bias_name)?;
                let buckets = sc_all.len() / channels.max(1);
                if buckets == 0
                    || sc_all.len() != buckets * channels
                    || bi_all.len() != buckets * channels
                {
                    return Err(TtsError::InvalidModel(format!(
                        "invalid AudioVAE sr_cond_model.{block_idx} shape"
                    )));
                }
                let idx = sr_bucket.min(buckets - 1);
                Some((
                    sc_all[idx * channels..(idx + 1) * channels].to_vec(),
                    bi_all[idx * channels..(idx + 1) * channels].to_vec(),
                ))
            } else {
                None
            };
            let act = Snake1dParams::load(container, &format!("{bp}.0.alpha"))?;
            let transconv =
                CausalTransConv1d::load(container, &format!("{bp}.1"), stride, use_int8)?;
            let mut res_units = Vec::with_capacity(RESUNIT_DILATIONS.len());
            for (r_idx, &dil) in RESUNIT_DILATIONS.iter().enumerate() {
                let rp = format!("{bp}.{}.block", 2 + r_idx);
                res_units.push(VaeResidualUnit {
                    act1: Snake1dParams::load(container, &format!("{rp}.0.alpha"))?,
                    dw_conv: DepthwiseConv1d::load(container, &format!("{rp}.1"), dil)?,
                    act2: Snake1dParams::load(container, &format!("{rp}.2.alpha"))?,
                    pw_conv: PointwiseConv1d::load(container, &format!("{rp}.3"), use_int8)?,
                });
            }
            let out = transconv.c_out;
            if act.alpha.len() != channels
                || transconv.c_in != channels
                || res_units.iter().any(|r| {
                    r.act1.alpha.len() != out
                        || r.act2.alpha.len() != out
                        || r.dw_conv.channels != out
                        || r.pw_conv.c_in != out
                        || r.pw_conv.c_out != out
                })
            {
                return Err(TtsError::InvalidModel(format!(
                    "inconsistent AudioVAE block {bp}"
                )));
            }
            channels = out;
            blocks.push(VaeDecoderBlock {
                sr_cond,
                act,
                transconv,
                res_units,
            });
        }

        let final_idx = 2 + dims.decoder_rates.len();
        let final_act = Snake1dParams::load(container, &format!("{root}.{final_idx}.alpha"))?;
        let final_conv = FinalAudioConv1d::load(container, &format!("{root}.{}", final_idx + 1))?;

        if final_act.alpha.len() != channels || final_conv.c_in != channels {
            return Err(TtsError::InvalidModel(
                "AudioVAE output channel mismatch".into(),
            ));
        }
        Ok(Self {
            sample_rate: dims.sample_rate,
            latent_dim: init_dw.channels,
            hop_length: dims.hop_length,
            decoder_rates: dims.decoder_rates.clone(),
            init_dw,
            init_pw,
            blocks,
            final_act,
            final_conv,
        })
    }

    pub fn new_stream_state(&self) -> AudioVaeStreamState {
        let init_dw_hist = vec![0.0f32; self.init_dw.left_pad() * self.init_dw.channels];
        let mut block_prev_frames = Vec::with_capacity(self.blocks.len());
        let mut res_dw_hists = Vec::with_capacity(self.blocks.len());
        for blk in &self.blocks {
            block_prev_frames.push((vec![0.0f32; blk.transconv.c_in], false));
            let mut u_hists = Vec::with_capacity(blk.res_units.len());
            for ru in &blk.res_units {
                u_hists.push(vec![0.0f32; ru.dw_conv.left_pad() * ru.dw_conv.channels]);
            }
            res_dw_hists.push(u_hists);
        }
        let final_conv_hist = vec![0.0f32; self.final_conv.left_pad() * self.final_conv.c_in];
        AudioVaeStreamState {
            init_dw_hist,
            block_prev_frames,
            res_dw_hists,
            final_conv_hist,
            buf_x: Vec::new(),
            buf_y: Vec::new(),
            buf_tmp1: Vec::new(),
            buf_tmp2: Vec::new(),
            w_f16_buf: Vec::new(),
            w_f32_buf: Vec::new(),
            a_q8_buf: Vec::new(),
            a_sc_buf: Vec::new(),
        }
    }

    /// Decode `t_frames` time-major latents (`[t_frames, 64]`) into `t_frames * hop_length`
    /// `44.1 kHz` mono `f32` samples using stateful causal buffers (mathematically identical
    /// to full-sequence `decode_full` when called chunk-by-chunk!).
    pub fn decode_chunk_stateful(
        &self,
        pool: &ClusterThreadPool,
        state: &mut AudioVaeStreamState,
        latents_tm: &[f32],
        t_frames: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        // Release-mode runtime bounds & state layout validation (closes P0-3):
        // Never allow mismatched slices or foreign AudioVaeStreamState to enter unsafe kernels.
        let expected_latents = t_frames
            .checked_mul(self.latent_dim)
            .ok_or_else(|| TtsError::InvalidArgument("AudioVAE latent size overflow".into()))?;
        if latents_tm.len() != expected_latents {
            return Err(TtsError::InvalidArgument(format!(
                "AudioVAE latents length mismatch: got {}, expected {} ({}x{})",
                latents_tm.len(),
                expected_latents,
                t_frames,
                self.latent_dim
            )));
        }
        let expected_init_hist = self
            .init_dw
            .left_pad()
            .checked_mul(self.init_dw.channels)
            .ok_or_else(|| TtsError::InvalidModel("AudioVAE init_dw history overflow".into()))?;
        if state.init_dw_hist.len() != expected_init_hist
            || state.block_prev_frames.len() != self.blocks.len()
            || state.res_dw_hists.len() != self.blocks.len()
            || state.final_conv_hist.len()
                != self
                    .final_conv
                    .left_pad()
                    .saturating_mul(self.final_conv.c_in)
        {
            return Err(TtsError::InvalidArgument(
                "AudioVAE stream state layout does not match decoder".into(),
            ));
        }
        for (bi, blk) in self.blocks.iter().enumerate() {
            if state.block_prev_frames[bi].0.len() != blk.transconv.c_in
                || state.res_dw_hists[bi].len() != blk.res_units.len()
            {
                return Err(TtsError::InvalidArgument(format!(
                    "AudioVAE stream state block {bi} layout mismatch"
                )));
            }
            for (ui, ru) in blk.res_units.iter().enumerate() {
                let exp_ru = ru
                    .dw_conv
                    .left_pad()
                    .saturating_mul(ru.dw_conv.channels);
                if state.res_dw_hists[bi][ui].len() != exp_ru {
                    return Err(TtsError::InvalidArgument(format!(
                        "AudioVAE stream state block {bi} res_unit {ui} history mismatch"
                    )));
                }
            }
        }
        if t_frames == 0 {
            return Ok(Vec::new());
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // Verify total upsampled frame count won't overflow intermediate buffers
        let mut check_t = t_frames;
        for blk in &self.blocks {
            check_t = check_t
                .checked_mul(blk.transconv.stride)
                .ok_or_else(|| TtsError::InvalidArgument("AudioVAE upsampled length overflow".into()))?;
            if check_t
                .checked_mul(blk.transconv.c_out)
                .is_none_or(|elems| elems > isize::MAX as usize / std::mem::size_of::<f32>())
            {
                return Err(TtsError::InvalidArgument(
                    "AudioVAE activation buffer size overflow".into(),
                ));
            }
        }

        // model.0: depthwise CausalConv1d(64 -> 64, k=7)
        let init_tmp_len = t_frames
            .checked_mul(self.init_dw.channels)
            .ok_or_else(|| TtsError::InvalidArgument("AudioVAE init_dw buffer overflow".into()))?;
        state.buf_tmp1.resize(init_tmp_len, 0.0);
        self.init_dw.forward_stateful(
            pool,
            latents_tm,
            t_frames,
            &mut state.init_dw_hist,
            &mut state.buf_tmp1,
        );

        // model.1: pointwise CausalConv1d(64 -> decoder_dim, k=1)
        let mut cur_t = t_frames;
        let mut cur_c = self.init_pw.c_out;
        state.buf_x.resize(cur_t * cur_c, 0.0);
        self.init_pw.forward(
            pool,
            &state.buf_tmp1,
            cur_t,
            &mut state.w_f32_buf,
            &mut state.a_q8_buf,
            &mut state.a_sc_buf,
            &mut state.buf_x,
            false,
        );

        // model.2..: 5 (v1.5) or 6 (v2) CausalDecoderBlocks
        for (bi, blk) in self.blocks.iter().enumerate() {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            // Optional VoxCPM2 SampleRateConditionLayer: x = x * scale + bias
            if let Some((sr_scale, sr_bias)) = blk.sr_cond.as_ref() {
                for t in 0..cur_t {
                    let row = &mut state.buf_x[t * cur_c..(t + 1) * cur_c];
                    for c in 0..cur_c {
                        row[c] = row[c] * sr_scale[c] + sr_bias[c];
                    }
                }
            }
            // block.0: Snake1d(in_ch) in-place on buf_x
            blk.act.apply_inplace(pool, &mut state.buf_x, cur_t);

            // block.1: polyphase CausalTransposeConv1d(in_ch -> out_ch, stride=s)
            let next_t = cur_t * blk.transconv.stride;
            let next_c = blk.transconv.c_out;
            state.buf_y.resize(next_t * next_c, 0.0);
            let (prev_frame, has_prev) = &mut state.block_prev_frames[bi];
            blk.transconv.forward_stateful(
                pool,
                &state.buf_x,
                cur_t,
                prev_frame,
                has_prev,
                &mut state.w_f16_buf,
                &mut state.w_f32_buf,
                &mut state.a_q8_buf,
                &mut state.a_sc_buf,
                &mut state.buf_y,
            );
            std::mem::swap(&mut state.buf_x, &mut state.buf_y);
            cur_t = next_t;
            cur_c = next_c;

            // block.2..4: 3 CausalResidualUnits (d = 1, 3, 9)
            state.buf_tmp1.resize(cur_t * cur_c, 0.0);
            state.buf_tmp2.resize(cur_t * cur_c, 0.0);
            for (ri, ru) in blk.res_units.iter().enumerate() {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                // Snake1d out-of-place: buf_x -> buf_tmp1 (preserving residual in buf_x)
                ru.act1
                    .apply_into(pool, &state.buf_x, &mut state.buf_tmp1, cur_t);
                // Depthwise CausalConv1d: buf_tmp1 -> buf_tmp2
                ru.dw_conv.forward_stateful(
                    pool,
                    &state.buf_tmp1,
                    cur_t,
                    &mut state.res_dw_hists[bi][ri],
                    &mut state.buf_tmp2,
                );
                // Snake1d in-place on buf_tmp2
                ru.act2.apply_inplace(pool, &mut state.buf_tmp2, cur_t);
                // Pointwise 1×1 Conv1d fused with residual add directly into buf_x!
                ru.pw_conv.forward(
                    pool,
                    &state.buf_tmp2,
                    cur_t,
                    &mut state.w_f32_buf,
                    &mut state.a_q8_buf,
                    &mut state.a_sc_buf,
                    &mut state.buf_x,
                    true,
                );
            }
        }

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        // model.7: Snake1d(64)
        self.final_act.apply_inplace(pool, &mut state.buf_x, cur_t);

        // model.8 + model.9: CausalConv1d(64 -> 1, k=7) + tanh
        let mut audio = vec![0.0f32; cur_t];
        self.final_conv.forward_stateful_tanh(
            pool,
            &state.buf_x,
            cur_t,
            &mut state.final_conv_hist,
            &mut audio,
        );
        Ok(audio)
    }

    /// Decode an entire sequence of time-major latents (`[t_frames, 64]`) at once.
    pub fn decode_full(
        &self,
        pool: &ClusterThreadPool,
        latents_tm: &[f32],
        t_frames: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<f32>, TtsError> {
        let mut state = self.new_stream_state();
        self.decode_chunk_stateful(pool, &mut state, latents_tm, t_frames, cancel)
    }
}

// ============================================================================
// 7. Stateful Windowed-Sinc 44.1 kHz -> 24 kHz Resampler (for frozen C-ABI)
// ============================================================================

/// High-quality, click-free stateful streaming resampler from `44,100 Hz` -> `24,000 Hz`
/// (ratio `147 / 80 = 1.8375`) using a 17-tap Hann-windowed low-pass sinc kernel.
pub struct StreamingResampler {
    pub(super) in_rate: f64,
    pub(super) out_rate: f64,
    pub(super) step: f64,
    pub(super) cutoff: f64,
    pub(super) half_taps: usize,
    pub(super) pos: f64,
    pub(super) history: Vec<f32>,
}

impl StreamingResampler {
    pub fn new(in_rate: u32, out_rate: u32) -> Self {
        let in_f = in_rate as f64;
        let out_f = out_rate as f64;
        let step = in_f / out_f;
        // Cutoff slightly below Nyquist of output rate to suppress aliasing
        let cutoff = if out_f < in_f {
            0.46 * (out_f / in_f)
        } else {
            0.46
        };
        Self {
            in_rate: in_f,
            out_rate: out_f,
            step,
            cutoff,
            half_taps: 8,
            pos: 0.0,
            history: Vec::new(),
        }
    }

    /// Push a chunk of input samples and emit resampled output samples.
    pub fn push(&mut self, input: &[f32], is_final: bool) -> Vec<f32> {
        if (self.in_rate - self.out_rate).abs() < 1e-6 {
            return input.to_vec();
        }
        self.history.extend_from_slice(input);
        let len = self.history.len();
        if len == 0 {
            return Vec::new();
        }

        let safe_end = if is_final {
            len as f64
        } else {
            len.saturating_sub(self.half_taps + 2) as f64
        };
        if safe_end <= self.pos {
            return Vec::new();
        }

        let est = ((safe_end - self.pos) / self.step).ceil() as usize + 1;
        let mut out = Vec::with_capacity(est);
        let ht = self.half_taps as isize;
        let win_radius = (self.half_taps as f64) + 1.0;

        while self.pos < safe_end {
            let center = self.pos.floor() as isize;
            let mut acc = 0.0f64;
            let mut w_sum = 0.0f64;
            for k in -ht..=ht {
                let idx = center + k;
                let sample = if idx < 0 {
                    0.0
                } else if (idx as usize) < len {
                    self.history[idx as usize] as f64
                } else {
                    0.0
                };
                let dx = (idx as f64) - self.pos;
                if dx.abs() < win_radius {
                    let sinc = if dx.abs() < 1e-9 {
                        2.0 * self.cutoff
                    } else {
                        let a = 2.0 * std::f64::consts::PI * self.cutoff * dx;
                        a.sin() / (std::f64::consts::PI * dx)
                    };
                    let w_hann = 0.5
                        * (1.0 + (std::f64::consts::PI * dx / win_radius).cos());
                    let w = sinc * w_hann;
                    acc += sample * w;
                    w_sum += w;
                }
            }
            let val = if w_sum.abs() > 1e-9 {
                (acc / w_sum) as f32
            } else {
                0.0
            };
            out.push(val.clamp(-1.0, 1.0));
            self.pos += self.step;
        }

        // Trim consumed prefix while keeping `half_taps + 1` left context
        let drop_n = (self.pos.floor() as usize).saturating_sub(self.half_taps + 1);
        if drop_n > 0 && drop_n <= self.history.len() {
            self.history.drain(0..drop_n);
            self.pos -= drop_n as f64;
        }
        if is_final {
            self.history.clear();
            self.pos = 0.0;
        }
        out
    }
}

