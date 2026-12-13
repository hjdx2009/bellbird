//! On-demand Causal `AudioVAE` V2 Encoder (`16 kHz mono -> 6.25 Hz [4, 64]` latent patches).
//!
//! Loaded lazily directly from the already-`mmap`'d `.qtts` container ONLY when creating/enrolling
//! a voice from reference audio, and dropped immediately afterward so steady-state TTS playback
//! incurs **0 MB** additional RAM and **0%** runtime overhead.

use voice_contract::{CancelToken, TtsError};
use voice_hal::ops::{sgemm_nt_f32_f16, sgemm_nt_f32_f32};
use voice_hal::ClusterThreadPool;

use crate::nn::FloatWeightView;
use crate::qtts_format::QttsContainer;

use super::audio_vae::{DepthwiseConv1d, PointwiseConv1d, Snake1dParams};
use super::{VoxCpm15Dims, RESUNIT_DILATIONS};

/// Causal strided Conv1d (`left_pad = kernel - stride`, `T_out = T_in / stride`), matching
/// official `VoxCPM2` `WNCausalConv1d` with offline-folded `weight_norm`.
struct StridedCausalConv1d<'a> {
    weight: FloatWeightView<'a>, // [c_out, c_in, kernel]
    bias: Vec<f32>,              // [c_out]
    c_out: usize,
    c_in: usize,
    kernel: usize,
    stride: usize,
}

impl<'a> StridedCausalConv1d<'a> {
    fn load(container: &'a QttsContainer, prefix: &str, stride: usize) -> Result<Self, TtsError> {
        let weight = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.bias"))?;
        if weight.ndim != 3 || weight.shape[0] != bias.len() || weight.shape[2] < stride || stride == 0 {
            return Err(TtsError::InvalidModel(format!(
                "invalid encoder conv at {prefix}: shape={:?} bias={} stride={stride}",
                weight.shape,
                bias.len()
            )));
        }
        Ok(Self {
            c_out: weight.shape[0],
            c_in: weight.shape[1],
            kernel: weight.shape[2],
            stride,
            weight,
            bias,
        })
    }

    /// Forward pass in time-major `[T_in, c_in] -> [T_out, c_out]` layout (`T_in % stride == 0`).
    fn forward(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_in: usize,
        out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let t_out = t_in / self.stride;
        debug_assert_eq!(t_in % self.stride, 0);
        debug_assert_eq!(input.len(), t_in * self.c_in);
        debug_assert_eq!(out.len(), t_out * self.c_out);
        if t_out == 0 {
            return Ok(());
        }

        let left_pad = self.kernel - self.stride;
        // Initialize every output frame with bias.
        for frame in out.chunks_exact_mut(self.c_out) {
            frame.copy_from_slice(&self.bias);
        }

        // Fast scalar/direct path for the tiny 1-channel input stem (`c_in == 1`).
        if self.c_in == 1 {
            let mut w_ko = vec![0.0f32; self.kernel * self.c_out];
            for oc in 0..self.c_out {
                for ki in 0..self.kernel {
                    w_ko[ki * self.c_out + oc] = self.weight.get_f32(oc * self.kernel + ki);
                }
            }
            let c_out = self.c_out;
            let k_len = self.kernel;
            let stride = self.stride;
            let grain = (4096 / c_out.max(1)).clamp(16, 512);
            pool.parallel_chunks_mut(out, grain * c_out, |chunk_idx, out_chunk| {
                let t0 = chunk_idx * grain;
                for (dt, dst) in out_chunk.chunks_exact_mut(c_out).enumerate() {
                    let t = t0 + dt;
                    for ki in 0..k_len {
                        let pos = (t * stride + ki) as isize - left_pad as isize;
                        if pos >= 0 && (pos as usize) < t_in {
                            let x = input[pos as usize];
                            let w_row = &w_ko[ki * c_out..(ki + 1) * c_out];
                            for oc in 0..c_out {
                                dst[oc] += x * w_row[oc];
                            }
                        }
                    }
                }
            });
            return Ok(());
        }

        // General GEMM path: extract each kernel tap `[c_out, c_in]` and gather strided inputs
        // `[t_out, c_in]`, then accumulate `out += gathered @ w_tap^T` via NEON FP16 / FP32 GEMM.
        let mut gathered = vec![0.0f32; t_out * self.c_in];
        let mut tap_f16 = if self.weight.as_f16_slice().is_some() {
            vec![0u16; self.c_out * self.c_in]
        } else {
            Vec::new()
        };
        let mut tap_f32 = if self.weight.as_f16_slice().is_none() {
            vec![0.0f32; self.c_out * self.c_in]
        } else {
            Vec::new()
        };

        for ki in 0..self.kernel {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            // Gather `[t_out, c_in]` for this kernel tap with causal left zero-padding.
            let mut valid_start = t_out;
            for t in 0..t_out {
                let pos = (t * self.stride + ki) as isize - left_pad as isize;
                let dst = &mut gathered[t * self.c_in..(t + 1) * self.c_in];
                if pos >= 0 && (pos as usize) < t_in {
                    if valid_start == t_out {
                        valid_start = t;
                    }
                    let src_idx = pos as usize;
                    dst.copy_from_slice(&input[src_idx * self.c_in..(src_idx + 1) * self.c_in]);
                } else {
                    dst.fill(0.0);
                }
            }
            if valid_start >= t_out {
                continue;
            }
            let m = t_out - valid_start;
            let a_slice = &gathered[valid_start * self.c_in..t_out * self.c_in];
            let c_slice = &mut out[valid_start * self.c_out..t_out * self.c_out];

            if let Some(src_f16) = self.weight.as_f16_slice() {
                let stride_oc = self.c_in * self.kernel;
                for oc in 0..self.c_out {
                    let row_base = oc * stride_oc;
                    let dst_row = &mut tap_f16[oc * self.c_in..(oc + 1) * self.c_in];
                    for ic in 0..self.c_in {
                        dst_row[ic] = src_f16[row_base + ic * self.kernel + ki];
                    }
                }
                sgemm_nt_f32_f16(
                    pool,
                    m,
                    self.c_out,
                    self.c_in,
                    a_slice,
                    self.c_in,
                    &tap_f16,
                    self.c_in,
                    None,
                    c_slice,
                    self.c_out,
                    1.0,
                );
            } else {
                let stride_oc = self.c_in * self.kernel;
                for oc in 0..self.c_out {
                    let row_base = oc * stride_oc;
                    let dst_row = &mut tap_f32[oc * self.c_in..(oc + 1) * self.c_in];
                    for (ic, dst) in dst_row.iter_mut().enumerate() {
                        *dst = self.weight.get_f32(row_base + ic * self.kernel + ki);
                    }
                }
                sgemm_nt_f32_f32(
                    pool,
                    m,
                    self.c_out,
                    self.c_in,
                    a_slice,
                    self.c_in,
                    &tap_f32,
                    self.c_in,
                    None,
                    c_slice,
                    self.c_out,
                    1.0,
                );
            }
        }
        Ok(())
    }
}

/// Depthwise Causal Residual Unit for `AudioVAE V2` Encoder.
struct EncoderResUnit<'a> {
    snake1: Snake1dParams,
    conv1_dw: DepthwiseConv1d,
    snake2: Snake1dParams,
    conv2_pw: PointwiseConv1d<'a>,
}

impl<'a> EncoderResUnit<'a> {
    fn load(container: &'a QttsContainer, prefix: &str, dilation: usize) -> Result<Self, TtsError> {
        let snake1 = Snake1dParams::load(container, &format!("{prefix}.block.0.alpha"))?;
        let conv1_dw = DepthwiseConv1d::load(container, &format!("{prefix}.block.1"), dilation)?;
        let snake2 = Snake1dParams::load(container, &format!("{prefix}.block.2.alpha"))?;
        let conv2_pw = PointwiseConv1d::load(container, &format!("{prefix}.block.3"), false)?;
        Ok(Self {
            snake1,
            conv1_dw,
            snake2,
            conv2_pw,
        })
    }

    fn forward_inplace(
        &self,
        pool: &ClusterThreadPool,
        x: &mut [f32],
        t_len: usize,
        scratch_a: &mut [f32],
        scratch_b: &mut [f32],
    ) {
        let c = self.conv1_dw.channels;
        let len = t_len * c;
        let sa = &mut scratch_a[..len];
        let sb = &mut scratch_b[..len];
        self.snake1.apply_into(pool, x, sa, t_len);
        let mut hist = vec![0.0f32; self.conv1_dw.left_pad() * c];
        self.conv1_dw.forward_stateful(pool, sa, t_len, &mut hist, sb);
        self.snake2.apply_inplace(pool, sb, t_len);
        let mut w_scratch = Vec::new();
        let mut a_q8 = Vec::new();
        let mut a_sc = Vec::new();
        // `add_to_out = true` fuses the residual addition `x += conv2_pw(sb)` directly in-place.
        self.conv2_pw
            .forward(pool, sb, t_len, &mut w_scratch, &mut a_q8, &mut a_sc, x, true);
    }
}

struct EncoderStage<'a> {
    res_units: [EncoderResUnit<'a>; 3],
    snake_down: Snake1dParams,
    down_conv: StridedCausalConv1d<'a>,
}

/// On-demand Causal `AudioVAE V2` Encoder (`16 kHz mono -> [num_patches][patch_size * latent_dim]`).
pub struct AudioVaeEncoder<'a> {
    conv_in: StridedCausalConv1d<'a>,
    stages: Vec<EncoderStage<'a>>,
    fc_mu: StridedCausalConv1d<'a>,
    pub encode_sample_rate: u32,
    pub hop_length: usize,
    pub latent_dim: usize,
}

impl<'a> AudioVaeEncoder<'a> {
    /// O(1) check whether `container` includes folded `audio_vae.encoder.*` weights.
    pub fn has_encoder_weights(container: &QttsContainer) -> bool {
        container.tensor_bytes("audio_vae.encoder.block.0.weight").is_some()
            && container.tensor_bytes("audio_vae.encoder.fc_mu.weight").is_some()
    }

    /// Lazily bind `AudioVAE V2` encoder views directly against the `mmap`'d `.qtts` container.
    pub fn load(container: &'a QttsContainer, dims: &VoxCpm15Dims) -> Result<Self, TtsError> {
        if !Self::has_encoder_weights(container) {
            return Err(TtsError::InvalidModel(
                "model .qtts was packed without AudioVAE encoder weights (re-pack with --keep-encoder)"
                    .into(),
            ));
        }
        let conv_in = StridedCausalConv1d::load(container, "audio_vae.encoder.block.0", 1)?;
        let mut stages = Vec::with_capacity(dims.encoder_rates.len());
        for (idx, &stride) in dims.encoder_rates.iter().enumerate() {
            let stage_prefix = format!("audio_vae.encoder.block.{}", idx + 1);
            let res0 = EncoderResUnit::load(
                container,
                &format!("{stage_prefix}.block.0"),
                RESUNIT_DILATIONS[0],
            )?;
            let res1 = EncoderResUnit::load(
                container,
                &format!("{stage_prefix}.block.1"),
                RESUNIT_DILATIONS[1],
            )?;
            let res2 = EncoderResUnit::load(
                container,
                &format!("{stage_prefix}.block.2"),
                RESUNIT_DILATIONS[2],
            )?;
            let snake_down = Snake1dParams::load(container, &format!("{stage_prefix}.block.3.alpha"))?;
            let down_conv = StridedCausalConv1d::load(
                container,
                &format!("{stage_prefix}.block.4"),
                stride,
            )?;
            stages.push(EncoderStage {
                res_units: [res0, res1, res2],
                snake_down,
                down_conv,
            });
        }
        let fc_mu = StridedCausalConv1d::load(container, "audio_vae.encoder.fc_mu", 1)?;
        if fc_mu.c_out != dims.feat_dim {
            return Err(TtsError::InvalidModel(format!(
                "AudioVAE encoder fc_mu c_out={} != feat_dim={}",
                fc_mu.c_out, dims.feat_dim
            )));
        }

        Ok(Self {
            conv_in,
            stages,
            fc_mu,
            encode_sample_rate: dims.encode_sample_rate,
            hop_length: dims.encoder_hop_length,
            latent_dim: dims.feat_dim,
        })
    }

    /// Encode `encode_sample_rate` (16 kHz) mono float audio into VoxCPM2 latent patches
    /// `[num_patches][patch_size * latent_dim]`, matching official `voxcpm2.py::_encode_wav`
    /// (`padding_mode="right"`).
    pub fn encode_patches(
        &self,
        pool: &ClusterThreadPool,
        pcm_mono: &[f32],
        patch_size: usize,
        cancel: &CancelToken,
    ) -> Result<Vec<Vec<f32>>, TtsError> {
        if pcm_mono.is_empty() || patch_size == 0 || self.hop_length == 0 {
            return Err(TtsError::InvalidArgument(
                "reference audio must be non-empty".into(),
            ));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }

        let patch_samples = patch_size * self.hop_length;
        let rem = pcm_mono.len() % patch_samples;
        let padded_len = if rem == 0 {
            pcm_mono.len()
        } else {
            pcm_mono.len() + (patch_samples - rem)
        };
        let mut padded = vec![0.0f32; padded_len];
        padded[..pcm_mono.len()].copy_from_slice(pcm_mono);

        // Stem: [padded_len, 1] -> [padded_len, encoder_dim]
        let mut cur_t = padded_len;
        let mut cur_c = self.conv_in.c_out;
        let mut cur = vec![0.0f32; cur_t * cur_c];
        self.conv_in.forward(pool, &padded, cur_t, &mut cur, cancel)?;
        drop(padded);

        let mut scratch_a = Vec::new();
        let mut scratch_b = Vec::new();

        for stage in &self.stages {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let cur_len = cur_t * cur_c;
            if scratch_a.len() < cur_len {
                scratch_a.resize(cur_len, 0.0);
                scratch_b.resize(cur_len, 0.0);
            }
            for unit in &stage.res_units {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                unit.forward_inplace(pool, &mut cur, cur_t, &mut scratch_a, &mut scratch_b);
            }
            stage.snake_down.apply_inplace(pool, &mut cur, cur_t);
            let next_t = cur_t / stage.down_conv.stride;
            let next_c = stage.down_conv.c_out;
            let mut next = vec![0.0f32; next_t * next_c];
            stage.down_conv.forward(pool, &cur, cur_t, &mut next, cancel)?;
            cur = next;
            cur_t = next_t;
            cur_c = next_c;
        }

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        // Final projection `fc_mu`: [cur_t, cur_c] -> [cur_t, latent_dim]
        let mut mu = vec![0.0f32; cur_t * self.latent_dim];
        self.fc_mu.forward(pool, &cur, cur_t, &mut mu, cancel)?;

        let pd = patch_size * self.latent_dim;
        debug_assert_eq!(mu.len() % pd, 0);
        let patches: Vec<Vec<f32>> = mu.chunks_exact(pd).map(|c| c.to_vec()).collect();
        Ok(patches)
    }
}
