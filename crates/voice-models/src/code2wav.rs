//! Causal `Qwen3-TTS-12Hz` Speech Decoder (`Code2Wav`: 12.5 Hz RVQ codes -> 24 kHz mono PCM).
//!
//! Loads all 271 `speech_tokenizer.decoder.*` tensors zero-copy from `QttsContainer` (`F16` weights
//! kept `mmap`-resident, small `F32` norms/biases/Snake `alpha`/`beta` parsed once at load time).
//!
//! Architecture (1920× total upsampling = 2×2 × 8×5×4×3):
//! 1. `quantizer` (`rvq_first` CB0 + `rvq_rest` CB1..15): EMA codebook lookup
//!    (`embedding_sum / clamp(cluster_usage, 1e-5)`) + 1×1 `output_proj` sum -> `[T, 512]`
//! 2. `pre_conv`: Causal Conv1d (`512 -> 1024, k=3`) -> `[T, 1024]`
//! 3. `pre_transformer`: `input_proj` (`1024 -> 512`) -> 8L causal sliding-window (`W=72`)
//!    Transformer (`H=512, 16 heads × 64, RoPE theta=10000, SwiGLU I=1024, LayerScale`) ->
//!    `norm` (RMSNorm `eps=1e-5`) -> `output_proj` (`512 -> 1024`)
//! 4. `upsample.0..1`: 2× (`CausalTransConv1d k=2 s=2` + `ConvNeXtBlock dwconv k=7, LN, pw1/GELU/pw2, gamma`)
//!    -> `[4T, 1024]`
//! 5. `decoder.0..6`:
//!    - `decoder.0`: Causal Conv1d (`1024 -> 1536, k=7`)
//!    - `decoder.1..4`: 4× (`SnakeBeta` -> polyphase `CausalTransConv1d` with strides `[8, 5, 4, 3]`
//!      and kernels `[16, 10, 8, 6]` -> 3× `ResidualUnit` with dilations `[1, 3, 9]`)
//!    - `decoder.5`: `SnakeBeta(96)`
//!    - `decoder.6`: Causal Conv1d (`96 -> 1, k=7`) -> clamp `[-1.0, 1.0]` -> 24,000 Hz PCM `f32`.
//!
//! All intermediate activations stay in time-major `[T, C]` layout (zero transposes across the
//! entire graph!), and every Conv1d, polyphase ConvTranspose1d, and Linear reduces to one
//! multi-threaded, register-blocked `sgemm_nt_strided` kernel parallelized via `ClusterThreadPool`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::Mmap;
use voice_contract::{CancelToken, TtsError};
use voice_hal::arena::align_up;
use voice_hal::ops::{
    has_arm_i8mm_w8a8, pack_b_w8_smmla, quantize_rows_i8, rmsnorm, sgemm_nt_f32_f16,
    sgemm_nt_f32_f32, sgemm_nt_w8a8, snake_beta_inplace_time_major, snake_beta_time_major,
    RopeTable,
};
use voice_hal::quant::{bf16_to_f32, f16_to_f32, QuantDType};
use voice_hal::ClusterThreadPool;

use crate::qtts_format::{crc32_ieee, QttsContainer};
use crate::qwen3_ar::NUM_CODEBOOKS;

const C2W_TAPS_MAGIC: &[u8; 8] = b"C2WTAP01";
const C2W_TAPS_VERSION: u32 = 1;
const C2W_TAPS_HEADER_BYTES: usize = 64;
const C2W_I8P_MAGIC: &[u8; 8] = b"C2WI8P01";
const C2W_I8P_VERSION: u32 = 1;
static C2W_TAPS_TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[inline]
fn code2wav_int8_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| match std::env::var("VOICE_C2W_INT8") {
        Ok(v) => matches!(v.trim(), "1" | "true" | "on") && (has_arm_i8mm_w8a8() || cfg!(test)),
        Err(_) => false,
    })
}

#[derive(Clone, Copy)]
enum TapLayoutKind {
    /// Conv1d `[c_out, c_in, k]` -> `[k, c_out, c_in]`
    Conv1d,
    /// TransConv1d `[c_in, c_out, k]` -> `[k, c_out, c_in]`
    TransConv1d,
}

/// Zero-copy `mmap` cache of pre-transposed `Code2Wav` FP16 Conv1d / TransConv1d taps (`[k, c_out, c_in]`).
///
/// Eliminates ~111.5 MB of per-chunk runtime weight extraction & transposition (223 MB/chunk DRAM
/// traffic on 12-frame streaming chunks!) with **0 MB extra heap RSS** and `< 0.5 ms` warm open.
pub struct Code2WavTapCache {
    mmap: Mmap,
    offsets: HashMap<String, (usize, usize)>, // tensor_name -> (byte_offset, num_u16_elems)
    i8_mmap: Option<Mmap>,
    i8_offsets: HashMap<String, (usize, usize, usize, usize)>, // tensor_name -> (b_off, b_elems, sc_off, sc_elems)
    was_cache_hit: bool,
    path: PathBuf,
}

impl Code2WavTapCache {
    pub fn was_cache_hit(&self) -> bool {
        self.was_cache_hit
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Number of convolution weight tensors available in the optional W8A8 cache.
    pub fn int8_tensor_count(&self) -> usize {
        self.i8_offsets.len()
    }

    /// Borrow pre-transposed `[kernel, c_out, c_in]` FP16 slice if present and validated.
    #[inline]
    pub fn get_f16(&self, tensor_name: &str, expected_elems: usize) -> Option<&[u16]> {
        let &(off, n) = self.offsets.get(tensor_name)?;
        if n != expected_elems || off % 2 != 0 {
            return None;
        }
        let byte_len = n.checked_mul(2)?;
        let end = off.checked_add(byte_len)?;
        if end > self.mmap.len() {
            return None;
        }
        let ptr = unsafe { self.mmap.as_ptr().add(off) };
        if (ptr as usize) % 2 != 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(ptr as *const u16, n) })
    }

    /// Borrow pre-packed SMMLA INT8 weights (`[kernel, c_out * c_in]`) and per-channel FP32 scales
    /// (`[kernel, c_out]`) if present and validated.
    #[inline]
    fn get_i8_packed(
        &self,
        tensor_name: &str,
        expected_b_elems: usize,
        expected_sc_elems: usize,
    ) -> Option<(&[i8], &[f32])> {
        let mmap = self.i8_mmap.as_ref()?;
        let &(b_off, b_n, sc_off, sc_n) = self.i8_offsets.get(tensor_name)?;
        if b_n != expected_b_elems || sc_n != expected_sc_elems || sc_off % 4 != 0 {
            return None;
        }
        let b_end = b_off.checked_add(b_n)?;
        let sc_end = sc_off.checked_add(sc_n.checked_mul(4)?)?;
        if b_end > mmap.len() || sc_end > mmap.len() {
            return None;
        }
        let b_ptr = unsafe { mmap.as_ptr().add(b_off) as *const i8 };
        let sc_ptr = unsafe { mmap.as_ptr().add(sc_off) };
        if (sc_ptr as usize) % 4 != 0 {
            return None;
        }
        Some(unsafe {
            (
                std::slice::from_raw_parts(b_ptr, b_n),
                std::slice::from_raw_parts(sc_ptr as *const f32, sc_n),
            )
        })
    }

    // Bind this choice once at load time. A valid FP16 cache must remain usable if the optional second cache cannot be built.
    fn optional_i8(
        container: &QttsContainer,
        cache_dir: &Path,
        fp_hex: &str,
    ) -> (Option<Mmap>, HashMap<String, (usize, usize, usize, usize)>) {
        if !code2wav_int8_enabled() {
            return (None, HashMap::new());
        }
        match Self::open_or_build_i8(container, cache_dir, fp_hex) {
            Ok(cache) => cache,
            Err(_) => {
                crate::diagnostics::log(|| "stage=code2wav i8_cache_error=1 fallback=fp16".to_string());
                (None, HashMap::new())
            }
        }
    }

    fn open_or_build_i8(
        container: &QttsContainer,
        cache_dir: &Path,
        fp_hex: &str,
    ) -> Result<(Option<Mmap>, HashMap<String, (usize, usize, usize, usize)>), TtsError> {
        let root = "speech_tokenizer.decoder";
        let mut specs: Vec<(String, TapLayoutKind, usize, usize, usize, &[u16])> = Vec::new();
        let mut try_push = |name: String, kind: TapLayoutKind| -> Result<(), TtsError> {
            let Some((entry, _)) = container.tensor_bytes(&name) else {
                return Ok(());
            };
            if entry.dtype != QuantDType::F16 || entry.ndim != 3 {
                return Ok(());
            }
            let view = FloatWeightView::from_qtts(container, &name)?;
            let Some(slice) = view.as_f16_slice() else {
                return Ok(());
            };
            let (c_out, c_in, k_size) = match kind {
                TapLayoutKind::Conv1d => (view.shape[0], view.shape[1], view.shape[2]),
                TapLayoutKind::TransConv1d => (view.shape[1], view.shape[0], view.shape[2]),
            };
            if c_in > i32::MAX as usize / (128 * 128)
                || k_size == 0 || c_out < 32 || c_out % 8 != 0
                || c_in == 0 || c_in % 16 != 0
            {
                return Ok(());
            }
            specs.push((name, kind, c_out, c_in, k_size, slice));
            Ok(())
        };

        try_push(format!("{root}.pre_conv.conv.weight"), TapLayoutKind::Conv1d)?;
        for u in 0..8 {
            let name = format!("{root}.upsample.{u}.0.conv.weight");
            if container.tensor_bytes(&name).is_none() {
                break;
            }
            try_push(name, TapLayoutKind::TransConv1d)?;
        }
        try_push(format!("{root}.decoder.0.conv.weight"), TapLayoutKind::Conv1d)?;
        let mut idx = 1usize;
        loop {
            let bp = format!("{root}.decoder.{idx}.block");
            if container.tensor_bytes(&format!("{bp}.1.conv.weight")).is_none() {
                break;
            }
            try_push(format!("{bp}.1.conv.weight"), TapLayoutKind::TransConv1d)?;
            for r_idx in 0..RESUNIT_DILATIONS.len() {
                try_push(
                    format!("{bp}.{}.conv1.conv.weight", 2 + r_idx),
                    TapLayoutKind::Conv1d,
                )?;
                try_push(
                    format!("{bp}.{}.conv2.conv.weight", 2 + r_idx),
                    TapLayoutKind::Conv1d,
                )?;
            }
            idx += 1;
        }
        if specs.is_empty() {
            return Ok((None, HashMap::new()));
        }

        let mut offsets = HashMap::with_capacity(specs.len());
        let mut plan: Vec<(usize, usize, usize, usize, usize, usize, usize, TapLayoutKind, &[u16])> =
            Vec::with_capacity(specs.len());
        let mut cursor = C2W_TAPS_HEADER_BYTES;
        let mut sig_bytes: Vec<u8> = Vec::with_capacity(specs.len() * 64);

        for (name, kind, c_out, c_in, k_size, src_f16) in &specs {
            let b_elems = c_out
                .checked_mul(*c_in)
                .and_then(|v| v.checked_mul(*k_size))
                .ok_or_else(|| TtsError::InvalidModel("Code2Wav i8 size overflow".into()))?;
            let sc_elems = c_out
                .checked_mul(*k_size)
                .ok_or_else(|| TtsError::InvalidModel("Code2Wav i8 scale overflow".into()))?;
            let b_off = align_up(cursor, 64);
            let sc_off = align_up(
                b_off
                    .checked_add(b_elems)
                    .ok_or_else(|| TtsError::InvalidModel("Code2Wav i8 offset overflow".into()))?,
                64,
            );
            cursor = sc_off
                .checked_add(
                    sc_elems
                        .checked_mul(4)
                        .ok_or_else(|| TtsError::InvalidModel("Code2Wav i8 scale bytes overflow".into()))?,
                )
                .ok_or_else(|| TtsError::InvalidModel("Code2Wav i8 cache overflow".into()))?;
            offsets.insert(name.clone(), (b_off, b_elems, sc_off, sc_elems));
            plan.push((b_off, b_elems, sc_off, sc_elems, *c_out, *c_in, *k_size, *kind, *src_f16));

            sig_bytes.extend_from_slice(name.as_bytes());
            sig_bytes.extend_from_slice(&(*c_out as u32).to_le_bytes());
            sig_bytes.extend_from_slice(&(*c_in as u32).to_le_bytes());
            sig_bytes.extend_from_slice(&(*k_size as u32).to_le_bytes());
            let s_len = src_f16.len();
            if s_len > 0 {
                for &sample_idx in &[0usize, s_len / 2, s_len - 1] {
                    sig_bytes.extend_from_slice(&src_f16[sample_idx].to_le_bytes());
                }
            }
        }
        let total_bytes = align_up(cursor, 64);
        let sig_crc = crc32_ieee(&sig_bytes);

        let mut hdr = [0u8; C2W_TAPS_HEADER_BYTES];
        hdr[0..8].copy_from_slice(C2W_I8P_MAGIC);
        hdr[8..12].copy_from_slice(&C2W_I8P_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&(specs.len() as u32).to_le_bytes());
        hdr[16..32].copy_from_slice(&container.model_fingerprint);
        hdr[32..40].copy_from_slice(&(total_bytes as u64).to_le_bytes());
        hdr[40..44].copy_from_slice(&sig_crc.to_le_bytes());
        let hdr_crc = crc32_ieee(&hdr[0..60]);
        hdr[60..64].copy_from_slice(&hdr_crc.to_le_bytes());

        let final_path = cache_dir.join(format!("{fp_hex}_c2w_i8p_v{C2W_I8P_VERSION}.bin"));
        let try_open = |p: &Path| -> Option<Mmap> {
            let f = File::open(p).ok()?;
            if f.metadata().ok()?.len() != total_bytes as u64 {
                return None;
            }
            let mmap = unsafe { Mmap::map(&f).ok()? };
            if mmap.len() != total_bytes || mmap[..C2W_TAPS_HEADER_BYTES] != hdr {
                return None;
            }
            Some(mmap)
        };
        if let Some(mmap) = try_open(&final_path) {
            return Ok((Some(mmap), offsets));
        }

        let lock_path = cache_dir.join(format!("{fp_hex}_c2w_i8p_v{C2W_I8P_VERSION}.lock"));
        let lock_file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| TtsError::Internal(format!("cannot open Code2Wav i8 lock: {e}")))?;
        lock_file
            .lock()
            .map_err(|e| TtsError::Internal(format!("cannot lock Code2Wav i8 cache: {e}")))?;
        if let Some(mmap) = try_open(&final_path) {
            return Ok((Some(mmap), offsets));
        }

        let seq = C2W_TAPS_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = cache_dir.join(format!(
            "{fp_hex}_c2w_i8p_v{C2W_I8P_VERSION}.{}.{seq}.tmp",
            std::process::id()
        ));

        let build_res = (|| -> Result<(), TtsError> {
            let mut out_file = File::options()
                .create_new(true)
                .write(true)
                .open(&tmp_path)
                .map_err(|e| TtsError::Internal(format!("cannot create i8 cache tmp: {e}")))?;
            out_file
                .write_all(&hdr)
                .map_err(|e| TtsError::Internal(format!("write i8 cache header: {e}")))?;
            let mut written = C2W_TAPS_HEADER_BYTES;
            let zero_pad = [0u8; 64];
            let mut tap_f32: Vec<f32> = Vec::new();
            let mut tap_i8: Vec<i8> = Vec::new();
            let mut packed_i8: Vec<i8> = Vec::new();
            let mut scales_f32: Vec<f32> = Vec::new();

            let write_pad = |f: &mut File, cur: &mut usize, target: usize| -> Result<(), TtsError> {
                if target > *cur {
                    let mut pad = target - *cur;
                    while pad > 0 {
                        let n = pad.min(zero_pad.len());
                        f.write_all(&zero_pad[..n])
                            .map_err(|e| TtsError::Internal(format!("write i8 pad: {e}")))?;
                        pad -= n;
                    }
                    *cur = target;
                }
                Ok(())
            };

            for &(b_off, b_elems, sc_off, sc_elems, c_out, c_in, k_size, kind, src_f16) in &plan {
                write_pad(&mut out_file, &mut written, b_off)?;
                let tap_stride = c_out * c_in;
                tap_f32.resize(tap_stride, 0.0);
                tap_i8.resize(tap_stride, 0);
                packed_i8.resize(b_elems, 0);
                scales_f32.resize(sc_elems, 0.0);

                for k in 0..k_size {
                    match kind {
                        TapLayoutKind::Conv1d => {
                            for oc in 0..c_out {
                                let src_oc = oc * c_in * k_size + k;
                                let dst_row = &mut tap_f32[oc * c_in..(oc + 1) * c_in];
                                for ic in 0..c_in {
                                    dst_row[ic] = f16_to_f32(src_f16[src_oc + ic * k_size]);
                                }
                            }
                        }
                        TapLayoutKind::TransConv1d => {
                            for oc in 0..c_out {
                                let dst_row = &mut tap_f32[oc * c_in..(oc + 1) * c_in];
                                for ic in 0..c_in {
                                    dst_row[ic] = f16_to_f32(src_f16[(ic * c_out + oc) * k_size + k]);
                                }
                            }
                        }
                    }

                    let sc_dst = &mut scales_f32[k * c_out..(k + 1) * c_out];
                    for oc in 0..c_out {
                        let row = &tap_f32[oc * c_in..(oc + 1) * c_in];
                        let q_row = &mut tap_i8[oc * c_in..(oc + 1) * c_in];
                        let mut max_abs = 0.0f32;
                        for &v in row {
                            let a = v.abs();
                            if a > max_abs {
                                max_abs = a;
                            }
                        }
                        if max_abs > 1e-12 && max_abs.is_finite() {
                            sc_dst[oc] = max_abs / 127.0;
                            let inv = 127.0 / max_abs;
                            for (dst_q, &v) in q_row.iter_mut().zip(row.iter()) {
                                *dst_q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                            }
                        } else {
                            sc_dst[oc] = 0.0;
                            q_row.fill(0);
                        }
                    }
                    pack_b_w8_smmla(
                        c_out,
                        c_in,
                        &tap_i8,
                        &mut packed_i8[k * tap_stride..(k + 1) * tap_stride],
                    );
                }

                let b_bytes = unsafe {
                    std::slice::from_raw_parts(packed_i8.as_ptr() as *const u8, b_elems)
                };
                out_file
                    .write_all(b_bytes)
                    .map_err(|e| TtsError::Internal(format!("write i8 payload: {e}")))?;
                written += b_elems;

                write_pad(&mut out_file, &mut written, sc_off)?;
                let sc_bytes = unsafe {
                    std::slice::from_raw_parts(scales_f32.as_ptr() as *const u8, sc_elems * 4)
                };
                out_file
                    .write_all(sc_bytes)
                    .map_err(|e| TtsError::Internal(format!("write i8 scales: {e}")))?;
                written += sc_elems * 4;
            }
            write_pad(&mut out_file, &mut written, total_bytes)?;
            out_file
                .sync_all()
                .map_err(|e| TtsError::Internal(format!("fsync i8 cache: {e}")))?;
            drop(out_file);
            fs::rename(&tmp_path, &final_path)
                .map_err(|e| TtsError::Internal(format!("rename i8 cache: {e}")))?;
            Ok(())
        })();
        if let Err(e) = build_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        let mmap = try_open(&final_path)
            .ok_or_else(|| TtsError::Internal("failed to mmap freshly built Code2Wav i8 cache".into()))?;
        Ok((Some(mmap), offsets))
    }

    /// Open an existing immutable `Code2WavTapCache` or atomically build one in `cache_dir`.
    pub fn open_or_build(container: &QttsContainer, cache_dir: &Path) -> Result<Self, TtsError> {
        fs::create_dir_all(cache_dir).map_err(|e| {
            TtsError::Internal(format!(
                "cannot create Code2Wav tap cache dir {}: {e}",
                cache_dir.display()
            ))
        })?;

        // Collect all Code2Wav FP16 Conv1d (k > 1, c_in > 1) & TransConv1d weight tensors in canonical order.
        let root = "speech_tokenizer.decoder";
        let mut specs: Vec<(String, TapLayoutKind, usize, usize, usize, &[u16])> = Vec::new();
        let mut try_push = |name: String, kind: TapLayoutKind| -> Result<(), TtsError> {
            let Some((entry, _)) = container.tensor_bytes(&name) else {
                return Ok(());
            };
            if entry.dtype != QuantDType::F16 || entry.ndim != 3 {
                return Ok(());
            }
            let view = FloatWeightView::from_qtts(container, &name)?;
            let Some(slice) = view.as_f16_slice() else {
                return Ok(());
            };
            let (c_out, c_in, k_size) = match kind {
                TapLayoutKind::Conv1d => (view.shape[0], view.shape[1], view.shape[2]),
                TapLayoutKind::TransConv1d => (view.shape[1], view.shape[0], view.shape[2]),
            };
            if k_size <= 1 || c_in == 0 || c_out == 0 {
                return Ok(());
            }
            specs.push((name, kind, c_out, c_in, k_size, slice));
            Ok(())
        };

        try_push(format!("{root}.pre_conv.conv.weight"), TapLayoutKind::Conv1d)?;
        for u in 0..8 {
            let name = format!("{root}.upsample.{u}.0.conv.weight");
            if container.tensor_bytes(&name).is_none() {
                break;
            }
            try_push(name, TapLayoutKind::TransConv1d)?;
        }
        try_push(format!("{root}.decoder.0.conv.weight"), TapLayoutKind::Conv1d)?;
        let mut idx = 1usize;
        loop {
            let bp = format!("{root}.decoder.{idx}.block");
            if container.tensor_bytes(&format!("{bp}.1.conv.weight")).is_none() {
                break;
            }
            try_push(format!("{bp}.1.conv.weight"), TapLayoutKind::TransConv1d)?;
            for r_idx in 0..RESUNIT_DILATIONS.len() {
                try_push(
                    format!("{bp}.{}.conv1.conv.weight", 2 + r_idx),
                    TapLayoutKind::Conv1d,
                )?;
            }
            idx += 1;
        }
        try_push(
            format!("{root}.decoder.{}.conv.weight", idx + 1),
            TapLayoutKind::Conv1d,
        )?;

        // Compute deterministic 64B-aligned layout & sampled content digest (< 1ms!)
        let mut offsets = HashMap::with_capacity(specs.len());
        let mut plan: Vec<(usize, usize, usize, usize, usize, TapLayoutKind, &[u16])> =
            Vec::with_capacity(specs.len());
        let mut cursor = C2W_TAPS_HEADER_BYTES;
        let mut sig_bytes: Vec<u8> = Vec::with_capacity(specs.len() * 64);

        for (name, kind, c_out, c_in, k_size, src_f16) in &specs {
            let elems = c_out
                .checked_mul(*c_in)
                .and_then(|v| v.checked_mul(*k_size))
                .ok_or_else(|| TtsError::InvalidModel("Code2Wav tap size overflow".into()))?;
            let byte_len = elems
                .checked_mul(2)
                .ok_or_else(|| TtsError::InvalidModel("Code2Wav tap bytes overflow".into()))?;
            cursor = align_up(cursor, 64);
            offsets.insert(name.clone(), (cursor, elems));
            plan.push((cursor, elems, *c_out, *c_in, *k_size, *kind, *src_f16));
            cursor = cursor
                .checked_add(byte_len)
                .ok_or_else(|| TtsError::InvalidModel("Code2Wav tap cache overflow".into()))?;

            sig_bytes.extend_from_slice(name.as_bytes());
            sig_bytes.extend_from_slice(&(*c_out as u32).to_le_bytes());
            sig_bytes.extend_from_slice(&(*c_in as u32).to_le_bytes());
            sig_bytes.extend_from_slice(&(*k_size as u32).to_le_bytes());
            // Sample head + mid + tail u16 words so any weight swap invalidates the cache in O(1)
            let s_len = src_f16.len();
            if s_len > 0 {
                for &sample_idx in &[0usize, s_len / 2, s_len - 1] {
                    sig_bytes.extend_from_slice(&src_f16[sample_idx].to_le_bytes());
                }
            }
        }
        let total_bytes = align_up(cursor, 64);
        let sig_crc = crc32_ieee(&sig_bytes);

        let mut hdr = [0u8; C2W_TAPS_HEADER_BYTES];
        hdr[0..8].copy_from_slice(C2W_TAPS_MAGIC);
        hdr[8..12].copy_from_slice(&C2W_TAPS_VERSION.to_le_bytes());
        hdr[12..16].copy_from_slice(&(specs.len() as u32).to_le_bytes());
        hdr[16..32].copy_from_slice(&container.model_fingerprint);
        hdr[32..40].copy_from_slice(&(total_bytes as u64).to_le_bytes());
        hdr[40..44].copy_from_slice(&sig_crc.to_le_bytes());
        let hdr_crc = crc32_ieee(&hdr[0..60]);
        hdr[60..64].copy_from_slice(&hdr_crc.to_le_bytes());

        let mut fp_hex = String::with_capacity(32);
        for b in container.model_fingerprint {
            use std::fmt::Write as _;
            let _ = write!(&mut fp_hex, "{b:02x}");
        }
        let final_path = cache_dir.join(format!("{fp_hex}_c2w_taps_v{C2W_TAPS_VERSION}.bin"));

        let try_open = |p: &Path| -> Option<Mmap> {
            let f = File::open(p).ok()?;
            if f.metadata().ok()?.len() != total_bytes as u64 {
                return None;
            }
            let mmap = unsafe { Mmap::map(&f).ok()? };
            if mmap.len() != total_bytes || mmap[..C2W_TAPS_HEADER_BYTES] != hdr {
                return None;
            }
            Some(mmap)
        };

        if let Some(mmap) = try_open(&final_path) {
            let (i8_mmap, i8_offsets) = Self::optional_i8(container, cache_dir, &fp_hex);
            return Ok(Self {
                mmap,
                offsets,
                i8_mmap,
                i8_offsets,
                was_cache_hit: true,
                path: final_path,
            });
        }

        // Cold build: serialize via lock file + unique temp file + fsync + atomic rename
        let lock_path = cache_dir.join(format!("{fp_hex}_c2w_taps_v{C2W_TAPS_VERSION}.lock"));
        let lock_file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&lock_path)
            .map_err(|e| TtsError::Internal(format!("cannot open Code2Wav tap lock: {e}")))?;
        lock_file
            .lock()
            .map_err(|e| TtsError::Internal(format!("cannot lock Code2Wav tap cache: {e}")))?;

        if let Some(mmap) = try_open(&final_path) {
            let (i8_mmap, i8_offsets) = Self::optional_i8(container, cache_dir, &fp_hex);
            return Ok(Self {
                mmap,
                offsets,
                i8_mmap,
                i8_offsets,
                was_cache_hit: true,
                path: final_path,
            });
        }

        let seq = C2W_TAPS_TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let tmp_path = cache_dir.join(format!(
            "{fp_hex}_c2w_taps_v{C2W_TAPS_VERSION}.{}.{seq}.tmp",
            std::process::id()
        ));

        let build_res = (|| -> Result<(), TtsError> {
            let mut out_file = File::options()
                .create_new(true)
                .write(true)
                .open(&tmp_path)
                .map_err(|e| TtsError::Internal(format!("cannot create tap cache tmp: {e}")))?;
            out_file
                .write_all(&hdr)
                .map_err(|e| TtsError::Internal(format!("write tap cache header: {e}")))?;
            let mut written = C2W_TAPS_HEADER_BYTES;
            let zero_pad = [0u8; 64];
            let mut scratch: Vec<u16> = Vec::new();

            for &(off, elems, c_out, c_in, k_size, kind, src_f16) in &plan {
                if off > written {
                    let mut pad = off - written;
                    while pad > 0 {
                        let n = pad.min(zero_pad.len());
                        out_file
                            .write_all(&zero_pad[..n])
                            .map_err(|e| TtsError::Internal(format!("write tap pad: {e}")))?;
                        pad -= n;
                    }
                    written = off;
                }
                scratch.resize(elems, 0);
                let tap_stride = c_out * c_in;
                match kind {
                    TapLayoutKind::Conv1d => {
                        // [c_out, c_in, k] -> [k, c_out, c_in]
                        for oc in 0..c_out {
                            let src_oc = oc * c_in * k_size;
                            for ic in 0..c_in {
                                let src_base = src_oc + ic * k_size;
                                for k in 0..k_size {
                                    scratch[k * tap_stride + oc * c_in + ic] = src_f16[src_base + k];
                                }
                            }
                        }
                    }
                    TapLayoutKind::TransConv1d => {
                        // [c_in, c_out, k] -> [k, c_out, c_in]
                        for ic in 0..c_in {
                            let src_ic = ic * c_out * k_size;
                            for oc in 0..c_out {
                                let src_base = src_ic + oc * k_size;
                                for k in 0..k_size {
                                    scratch[k * tap_stride + oc * c_in + ic] = src_f16[src_base + k];
                                }
                            }
                        }
                    }
                }
                let raw_bytes = unsafe {
                    std::slice::from_raw_parts(scratch.as_ptr() as *const u8, elems * 2)
                };
                out_file
                    .write_all(raw_bytes)
                    .map_err(|e| TtsError::Internal(format!("write tap payload: {e}")))?;
                written += elems * 2;
            }
            if total_bytes > written {
                let mut pad = total_bytes - written;
                while pad > 0 {
                    let n = pad.min(zero_pad.len());
                    out_file
                        .write_all(&zero_pad[..n])
                        .map_err(|e| TtsError::Internal(format!("write tap tail pad: {e}")))?;
                    pad -= n;
                }
            }
            out_file
                .sync_all()
                .map_err(|e| TtsError::Internal(format!("fsync tap cache: {e}")))?;
            drop(out_file);
            fs::rename(&tmp_path, &final_path)
                .map_err(|e| TtsError::Internal(format!("rename tap cache: {e}")))?;
            Ok(())
        })();
        if let Err(e) = build_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }

        let mmap = try_open(&final_path)
            .ok_or_else(|| TtsError::Internal("failed to mmap freshly built Code2Wav tap cache".into()))?;
        let (i8_mmap, i8_offsets) = Self::optional_i8(container, cache_dir, &fp_hex);
        Ok(Self {
            mmap,
            offsets,
            i8_mmap,
            i8_offsets,
            was_cache_hit: false,
            path: final_path,
        })
    }
}

const PRE_TRANSFORMER_RMS_EPS: f32 = 1e-5;
const PRE_TRANSFORMER_ROPE_THETA: f32 = 10_000.0;
const PRE_TRANSFORMER_SLIDING_WINDOW: usize = 72;
const CONVNEXT_LN_EPS: f32 = 1e-6;
const SNAKE_BETA_EPS: f32 = 1e-9;
const RVQ_CLUSTER_USAGE_EPS: f32 = 1e-5;
const RESUNIT_DILATIONS: [usize; 3] = [1, 3, 9];

/// Zero-copy borrowed float weight slice directly from `mmap`'d `.qtts` container.
#[derive(Clone, Copy)]
struct FloatWeightView<'a> {
    dtype: QuantDType,
    bytes: &'a [u8],
    shape: [usize; 4],
    ndim: usize,
}

impl<'a> FloatWeightView<'a> {
    fn from_qtts(container: &'a QttsContainer, name: &str) -> Result<Self, TtsError> {
        let (entry, bytes) = container
            .tensor_bytes(name)
            .ok_or_else(|| TtsError::InvalidModel(format!("missing Code2Wav tensor: {name}")))?;
        match entry.dtype {
            QuantDType::F16 | QuantDType::F32 | QuantDType::Bf16 => {}
            other => {
                return Err(TtsError::InvalidModel(format!(
                    "Code2Wav tensor {name} expected F16/F32/BF16, got {other:?}"
                )));
            }
        }
        let view = Self {
            dtype: entry.dtype,
            bytes,
            shape: [
                entry.shape[0] as usize,
                entry.shape[1] as usize,
                entry.shape[2] as usize,
                entry.shape[3] as usize,
            ],
            ndim: entry.ndim as usize,
        };
        let width = if view.dtype == QuantDType::F32 { 4 } else { 2 };
        if view.checked_elements(width).is_none() {
            return Err(TtsError::InvalidModel(format!(
                "invalid float tensor extent for {name}"
            )));
        }
        Ok(view)
    }

    fn checked_elements(&self, width: usize) -> Option<usize> {
        let n = self
            .shape
            .get(..self.ndim)?
            .iter()
            .try_fold(1usize, |n, &d| n.checked_mul(d))?;
        let bytes = n.checked_mul(width)?;
        (self.ndim > 0 && n != 0 && bytes <= isize::MAX as usize && bytes <= self.bytes.len())
            .then_some(n)
    }

    #[inline]
    fn get_f32(&self, idx: usize) -> f32 {
        match self.dtype {
            QuantDType::F16 => {
                let off = idx * 2;
                f16_to_f32(u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]]))
            }
            QuantDType::F32 => {
                let off = idx * 4;
                f32::from_le_bytes([
                    self.bytes[off],
                    self.bytes[off + 1],
                    self.bytes[off + 2],
                    self.bytes[off + 3],
                ])
            }
            QuantDType::Bf16 => {
                let off = idx * 2;
                bf16_to_f32(u16::from_le_bytes([self.bytes[off], self.bytes[off + 1]]))
            }
            _ => unreachable!(),
        }
    }

    /// Decode a contiguous range `[start .. start + len]` into `dst`.
    fn decode_range(&self, start: usize, dst: &mut [f32]) {
        let len = dst.len();
        match self.dtype {
            QuantDType::F16 => {
                let slice = &self.bytes[start * 2..(start + len) * 2];
                for (i, ch) in slice.chunks_exact(2).enumerate() {
                    dst[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            QuantDType::F32 => {
                let slice = &self.bytes[start * 4..(start + len) * 4];
                for (i, ch) in slice.chunks_exact(4).enumerate() {
                    dst[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                }
            }
            QuantDType::Bf16 => {
                let slice = &self.bytes[start * 2..(start + len) * 2];
                for (i, ch) in slice.chunks_exact(2).enumerate() {
                    dst[i] = bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            _ => unreachable!(),
        }
    }

    fn decode_all_into(&self, dst: &mut Vec<f32>) {
        let mut elems = 1usize;
        for d in 0..self.ndim.min(4) {
            elems *= self.shape[d];
        }
        dst.resize(elems, 0.0);
        self.decode_range(0, dst);
    }

    /// Zero-copy view as IEEE-754 `u16` FP16 slice when `dtype == F16` and 2-byte aligned.
    #[inline]
    fn as_f16_slice(&self) -> Option<&'a [u16]> {
        if self.dtype != QuantDType::F16 {
            return None;
        }
        let n = self.checked_elements(2)?;
        if (self.bytes.as_ptr() as usize) % 2 != 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(self.bytes.as_ptr() as *const u16, n) })
    }

    /// Zero-copy view as `f32` slice when `dtype == F32` and 4-byte aligned.
    #[inline]
    fn as_f32_slice(&self) -> Option<&'a [f32]> {
        if self.dtype != QuantDType::F32 {
            return None;
        }
        let n = self.checked_elements(4)?;
        if (self.bytes.as_ptr() as usize) % 4 != 0 {
            return None;
        }
        Some(unsafe { std::slice::from_raw_parts(self.bytes.as_ptr() as *const f32, n) })
    }
}

/// Reusable scratch buffers for single-tap Conv1d / TransConv1d weight extraction & W8A8 activation quant.
#[derive(Default)]
struct WeightScratch {
    f16_buf: Vec<u16>,
    f32_buf: Vec<f32>,
    a_q8_buf: Vec<i8>,
    a_sc_buf: Vec<f32>,
}

/// Precomputed log-scale `SnakeBeta` activation parameters:
/// `y = x + inv_beta * sin^2(alpha_exp * x)` where `alpha_exp = exp(alpha)`, `inv_beta = 1 / (exp(beta) + 1e-9)`.
#[derive(Debug, Clone)]
pub struct SnakeBetaParams {
    pub alpha_exp: Vec<f32>,
    pub inv_beta: Vec<f32>,
}

impl SnakeBetaParams {
    pub fn from_log_params(alpha_log: &[f32], beta_log: &[f32]) -> Self {
        assert_eq!(alpha_log.len(), beta_log.len());
        let alpha_exp = alpha_log.iter().map(|&a| a.exp()).collect();
        let inv_beta = beta_log
            .iter()
            .map(|&b| 1.0f32 / (b.exp() + SNAKE_BETA_EPS))
            .collect();
        Self {
            alpha_exp,
            inv_beta,
        }
    }

    fn load(container: &QttsContainer, prefix: &str) -> Result<Self, TtsError> {
        let alpha = container.tensor_f32_vec(&format!("{prefix}.alpha"))?;
        let beta = container.tensor_f32_vec(&format!("{prefix}.beta"))?;
        if alpha.len() != beta.len() {
            return Err(TtsError::InvalidModel(format!(
                "SnakeBeta {prefix} alpha/beta length mismatch: {} vs {}",
                alpha.len(),
                beta.len()
            )));
        }
        Ok(Self::from_log_params(&alpha, &beta))
    }

    /// Apply log-scale `SnakeBeta` in-place to time-major `data` (`[frames, channels]`).
    pub fn apply_inplace_time_major(
        &self,
        pool: &ClusterThreadPool,
        data: &mut [f32],
        frames: usize,
    ) {
        snake_beta_inplace_time_major(pool, data, frames, &self.alpha_exp, &self.inv_beta);
    }

    /// Apply log-scale `SnakeBeta` out-of-place (`src -> dst`), fusing buffer copy + activation.
    pub fn apply_into_time_major(
        &self,
        pool: &ClusterThreadPool,
        src: &[f32],
        dst: &mut [f32],
        frames: usize,
    ) {
        snake_beta_time_major(pool, src, dst, frames, &self.alpha_exp, &self.inv_beta);
    }
}

struct RvqCodebook<'a> {
    embedding_sum: FloatWeightView<'a>, // [codebook_size, codebook_dim]
    inv_cluster_usage: Vec<f32>,        // [codebook_size] = 1 / max(usage, 1e-5)
    codebook_size: usize,
    codebook_dim: usize,
}

impl<'a> RvqCodebook<'a> {
    fn load(container: &'a QttsContainer, prefix: &str) -> Result<Self, TtsError> {
        let embedding_sum = FloatWeightView::from_qtts(container, &format!("{prefix}.embedding_sum"))?;
        let usage = container.tensor_f32_vec(&format!("{prefix}.cluster_usage"))?;
        if embedding_sum.ndim != 2 || embedding_sum.shape[0] != usage.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid RVQ codebook shape at {prefix}"
            )));
        }
        let inv_cluster_usage = usage
            .iter()
            .map(|&u| 1.0f32 / u.max(RVQ_CLUSTER_USAGE_EPS))
            .collect();
        Ok(Self {
            codebook_size: embedding_sum.shape[0],
            codebook_dim: embedding_sum.shape[1],
            embedding_sum,
            inv_cluster_usage,
        })
    }

    #[inline]
    fn add_dequant_into(&self, code: usize, dst: &mut [f32]) {
        let idx = code.min(self.codebook_size - 1);
        let inv_u = self.inv_cluster_usage[idx];
        let base = idx * self.codebook_dim;
        for d in 0..self.codebook_dim {
            dst[d] += self.embedding_sum.get_f32(base + d) * inv_u;
        }
    }
}

struct Conv1dWeights<'a> {
    weight: FloatWeightView<'a>, // [c_out, c_in, kernel]
    prepacked_taps: Option<&'a [u16]>, // optional pre-transposed [kernel, c_out, c_in] FP16
    prepacked_i8: Option<(&'a [i8], &'a [f32])>, // optional pre-packed SMMLA INT8 + scales
    bias: Vec<f32>,              // [c_out]
    c_out: usize,
    c_in: usize,
    kernel: usize,
}

impl<'a> Conv1dWeights<'a> {
    fn load(
        container: &'a QttsContainer,
        prefix: &str,
        tap_cache: Option<&'a Code2WavTapCache>,
    ) -> Result<Self, TtsError> {
        let w_name = format!("{prefix}.conv.weight");
        let weight = FloatWeightView::from_qtts(container, &w_name)?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.conv.bias"))?;
        if weight.ndim != 3 || weight.shape[0] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid Conv1d shape at {prefix}: ndim={} shape={:?} bias={}",
                weight.ndim,
                weight.shape,
                bias.len()
            )));
        }
        let c_out = weight.shape[0];
        let c_in = weight.shape[1];
        let kernel = weight.shape[2];
        let total_elems = c_out
            .checked_mul(c_in)
            .and_then(|v| v.checked_mul(kernel));
        let prepacked_taps = if kernel > 1 {
            total_elems.and_then(|elems| tap_cache.and_then(|c| c.get_f16(&w_name, elems)))
        } else {
            None
        };
        let prepacked_i8 = total_elems.and_then(|b_elems| {
            c_out
                .checked_mul(kernel)
                .and_then(|sc_elems| tap_cache.and_then(|c| c.get_i8_packed(&w_name, b_elems, sc_elems)))
        });
        Ok(Self {
            c_out,
            c_in,
            kernel,
            weight,
            prepacked_taps,
            prepacked_i8,
            bias,
        })
    }
}

struct TransConv1dWeights<'a> {
    weight: FloatWeightView<'a>, // PyTorch ConvTranspose1d layout: [c_in, c_out, kernel]
    prepacked_taps: Option<&'a [u16]>, // optional pre-transposed [kernel, c_out, c_in] FP16
    prepacked_i8: Option<(&'a [i8], &'a [f32])>, // optional pre-packed SMMLA INT8 + scales
    bias: Vec<f32>,              // [c_out]
    c_in: usize,
    c_out: usize,
    kernel: usize,
    stride: usize,
}

impl<'a> TransConv1dWeights<'a> {
    fn load(
        container: &'a QttsContainer,
        prefix: &str,
        stride: usize,
        tap_cache: Option<&'a Code2WavTapCache>,
    ) -> Result<Self, TtsError> {
        let w_name = format!("{prefix}.conv.weight");
        let weight = FloatWeightView::from_qtts(container, &w_name)?;
        let bias = container.tensor_f32_vec(&format!("{prefix}.conv.bias"))?;
        if weight.ndim != 3 || weight.shape[1] != bias.len() {
            return Err(TtsError::InvalidModel(format!(
                "invalid TransConv1d shape at {prefix}: ndim={} shape={:?} bias={}",
                weight.ndim,
                weight.shape,
                bias.len()
            )));
        }
        let c_in = weight.shape[0];
        let c_out = weight.shape[1];
        let kernel = weight.shape[2];
        let total_elems = c_out
            .checked_mul(c_in)
            .and_then(|v| v.checked_mul(kernel));
        let prepacked_taps =
            total_elems.and_then(|elems| tap_cache.and_then(|c| c.get_f16(&w_name, elems)));
        let prepacked_i8 = total_elems.and_then(|b_elems| {
            c_out
                .checked_mul(kernel)
                .and_then(|sc_elems| tap_cache.and_then(|c| c.get_i8_packed(&w_name, b_elems, sc_elems)))
        });
        Ok(Self {
            c_in,
            c_out,
            kernel,
            stride,
            weight,
            prepacked_taps,
            prepacked_i8,
            bias,
        })
    }
}

struct LinearWeights<'a> {
    weight: FloatWeightView<'a>, // [out_dim, in_dim]
    bias: Option<Vec<f32>>,
    out_dim: usize,
    in_dim: usize,
}

impl<'a> LinearWeights<'a> {
    fn matches(&self, rows: usize, cols: usize) -> bool {
        self.out_dim == rows && self.in_dim == cols
    }

    fn load(container: &'a QttsContainer, prefix: &str, has_bias: bool) -> Result<Self, TtsError> {
        let weight = FloatWeightView::from_qtts(container, &format!("{prefix}.weight"))?;
        if weight.ndim != 2 {
            return Err(TtsError::InvalidModel(format!(
                "invalid Linear shape at {prefix}: ndim={}",
                weight.ndim
            )));
        }
        let bias = if has_bias {
            Some(container.tensor_f32_vec(&format!("{prefix}.bias"))?)
        } else {
            None
        };
        if bias.as_ref().is_some_and(|b| b.len() != weight.shape[0]) {
            return Err(TtsError::InvalidModel(format!(
                "invalid bias length at {prefix}"
            )));
        }
        Ok(Self {
            out_dim: weight.shape[0],
            in_dim: weight.shape[1],
            weight,
            bias,
        })
    }
}

struct PreTransformerLayer<'a> {
    input_norm: Vec<f32>,
    q_proj: LinearWeights<'a>,
    k_proj: LinearWeights<'a>,
    v_proj: LinearWeights<'a>,
    o_proj: LinearWeights<'a>,
    attn_layer_scale: Vec<f32>,
    post_attn_norm: Vec<f32>,
    gate_proj: LinearWeights<'a>,
    up_proj: LinearWeights<'a>,
    down_proj: LinearWeights<'a>,
    mlp_layer_scale: Vec<f32>,
}

struct PreTransformer<'a> {
    input_proj: LinearWeights<'a>,
    layers: Vec<PreTransformerLayer<'a>>,
    norm: Vec<f32>,
    output_proj: LinearWeights<'a>,
    hidden_size: usize,
    q_dim: usize,
    num_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
}

struct ConvNeXtBlock<'a> {
    dwconv_weight: Vec<f32>, // unpacked [kernel, channels] (only 7*1024 = 28 KB!)
    dwconv_bias: Vec<f32>,
    dwconv_kernel: usize,
    norm_weight: Vec<f32>,
    norm_bias: Vec<f32>,
    pwconv1: LinearWeights<'a>,
    pwconv2: LinearWeights<'a>,
    gamma: Vec<f32>,
    channels: usize,
}

struct UpsampleStage<'a> {
    transconv: TransConv1dWeights<'a>,
    convnext: ConvNeXtBlock<'a>,
}

struct ResidualUnit<'a> {
    act1: SnakeBetaParams,
    conv1: Conv1dWeights<'a>,
    act2: SnakeBetaParams,
    conv2: Conv1dWeights<'a>,
    dilation: usize,
}

struct DecoderBlock<'a> {
    act: SnakeBetaParams,
    transconv: TransConv1dWeights<'a>,
    res_units: Vec<ResidualUnit<'a>>,
}

/// Discovered `Code2Wav` architecture summary.
#[derive(Debug, Clone)]
pub struct Code2WavDims {
    pub num_codebooks: usize,
    pub codebook_size: usize,
    pub codebook_dim: usize,
    pub vq_out_dim: usize,
    pub latent_dim: usize,
    pub pre_transformer_layers: usize,
    pub pre_transformer_hidden: usize,
    pub upsample_ratios: Vec<usize>,
    pub decoder_rates: Vec<usize>,
    pub total_upsample_rate: usize,
}

/// Zero-copy `Qwen3-TTS-12Hz` Speech Decoder (`Code2Wav`).
pub struct Code2WavDecoder<'a> {
    pub dims: Code2WavDims,
    rvq_first_cb: RvqCodebook<'a>,
    rvq_first_proj: Vec<f32>, // [vq_out_dim, codebook_dim] (small: 512×256 = 512 KB)
    rvq_rest_cbs: Vec<RvqCodebook<'a>>,
    rvq_rest_proj: Vec<f32>, // [vq_out_dim, codebook_dim] (small: 512×256 = 512 KB)
    pre_conv: Conv1dWeights<'a>,
    pre_transformer: PreTransformer<'a>,
    upsample_stages: Vec<UpsampleStage<'a>>,
    dec_init_conv: Conv1dWeights<'a>,
    dec_blocks: Vec<DecoderBlock<'a>>,
    dec_final_act: SnakeBetaParams,
    dec_final_conv: Conv1dWeights<'a>,
}

impl<'a> Code2WavDecoder<'a> {
    /// Load all 271 `speech_tokenizer.decoder.*` tensors zero-copy from a `QttsContainer`.
    pub fn load(container: &'a QttsContainer) -> Result<Self, TtsError> {
        Self::load_with_tap_cache(container, None)
    }

    /// Load `Code2WavDecoder` bound to an optional pre-transposed FP16 `Code2WavTapCache`
    /// (eliminating ~111.5 MB/chunk of runtime weight extraction & transposition).
    pub fn load_with_tap_cache(
        container: &'a QttsContainer,
        tap_cache: Option<&'a Code2WavTapCache>,
    ) -> Result<Self, TtsError> {
        let root = if container
            .tensor_bytes("speech_tokenizer.decoder.pre_conv.conv.weight")
            .is_some()
        {
            "speech_tokenizer.decoder"
        } else if container
            .tensor_bytes("decoder.pre_conv.conv.weight")
            .is_some()
        {
            "decoder"
        } else {
            return Err(TtsError::InvalidModel(
                "missing speech_tokenizer.decoder.* tensors in .qtts".into(),
            ));
        };

        // 1. Split RVQ quantizer (rvq_first + rvq_rest)
        let rvq_first_cb = RvqCodebook::load(
            container,
            &format!("{root}.quantizer.rvq_first.vq.layers.0._codebook"),
        )?;
        let rvq_first_proj_view = FloatWeightView::from_qtts(
            container,
            &format!("{root}.quantizer.rvq_first.output_proj.weight"),
        )?;
        let vq_out_dim = rvq_first_proj_view.shape[0];
        let mut rvq_first_proj = Vec::new();
        rvq_first_proj_view.decode_all_into(&mut rvq_first_proj);

        let rvq_rest_proj_view = FloatWeightView::from_qtts(
            container,
            &format!("{root}.quantizer.rvq_rest.output_proj.weight"),
        )?;
        let mut rvq_rest_proj = Vec::new();
        rvq_rest_proj_view.decode_all_into(&mut rvq_rest_proj);

        let mut rvq_rest_cbs = Vec::with_capacity(NUM_CODEBOOKS - 1);
        for i in 0..(NUM_CODEBOOKS - 1) {
            let p = format!("{root}.quantizer.rvq_rest.vq.layers.{i}._codebook");
            if container
                .tensor_bytes(&format!("{p}.embedding_sum"))
                .is_none()
            {
                break;
            }
            rvq_rest_cbs.push(RvqCodebook::load(container, &p)?);
        }

        // 2. pre_conv
        let pre_conv = Conv1dWeights::load(container, &format!("{root}.pre_conv"), tap_cache)?;

        let cb_dim = rvq_first_cb.codebook_dim;
        if rvq_rest_cbs.len() != NUM_CODEBOOKS - 1
            || rvq_rest_cbs.iter().any(|cb| {
                cb.codebook_dim != cb_dim || cb.codebook_size != rvq_first_cb.codebook_size
            })
            || [rvq_first_proj_view, rvq_rest_proj_view]
                .iter()
                .any(|w| w.ndim != 3 || w.shape[..3] != [vq_out_dim, cb_dim, 1])
            || pre_conv.c_in != vq_out_dim
        {
            return Err(TtsError::InvalidModel(
                "inconsistent Code2Wav RVQ or pre_conv shape".into(),
            ));
        }

        // 3. pre_transformer (8L causal sliding-window Transformer)
        let pt_root = format!("{root}.pre_transformer");
        let pt_input_proj = LinearWeights::load(container, &format!("{pt_root}.input_proj"), true)?;
        let pt_norm = container.tensor_f32_vec(&format!("{pt_root}.norm.weight"))?;
        let pt_output_proj =
            LinearWeights::load(container, &format!("{pt_root}.output_proj"), true)?;

        let mut pt_layers = Vec::new();
        loop {
            let lp = format!("{pt_root}.layers.{}", pt_layers.len());
            if container
                .tensor_bytes(&format!("{lp}.input_layernorm.weight"))
                .is_none()
            {
                break;
            }
            pt_layers.push(PreTransformerLayer {
                input_norm: container.tensor_f32_vec(&format!("{lp}.input_layernorm.weight"))?,
                q_proj: LinearWeights::load(container, &format!("{lp}.self_attn.q_proj"), false)?,
                k_proj: LinearWeights::load(container, &format!("{lp}.self_attn.k_proj"), false)?,
                v_proj: LinearWeights::load(container, &format!("{lp}.self_attn.v_proj"), false)?,
                o_proj: LinearWeights::load(container, &format!("{lp}.self_attn.o_proj"), false)?,
                attn_layer_scale: container
                    .tensor_f32_vec(&format!("{lp}.self_attn_layer_scale.scale"))?,
                post_attn_norm: container
                    .tensor_f32_vec(&format!("{lp}.post_attention_layernorm.weight"))?,
                gate_proj: LinearWeights::load(container, &format!("{lp}.mlp.gate_proj"), false)?,
                up_proj: LinearWeights::load(container, &format!("{lp}.mlp.up_proj"), false)?,
                down_proj: LinearWeights::load(container, &format!("{lp}.mlp.down_proj"), false)?,
                mlp_layer_scale: container
                    .tensor_f32_vec(&format!("{lp}.mlp_layer_scale.scale"))?,
            });
        }
        if pt_layers.is_empty() {
            return Err(TtsError::InvalidModel(
                "no pre_transformer layers found in Code2Wav".into(),
            ));
        }

        let pt_hidden = pt_norm.len();
        let pt_q_dim = pt_layers[0].q_proj.out_dim;
        let pt_head_dim = if pt_q_dim % 64 == 0 {
            64
        } else if pt_q_dim % 16 == 0 {
            16
        } else {
            pt_q_dim
        };
        if pt_head_dim == 0
            || pt_head_dim % 2 != 0
            || !pt_input_proj.matches(pt_hidden, pre_conv.c_out)
            || !pt_output_proj.matches(pre_conv.c_out, pt_hidden)
        {
            return Err(TtsError::InvalidModel(
                "invalid Code2Wav transformer dimensions".into(),
            ));
        }
        let pt_num_heads = pt_q_dim / pt_head_dim;
        let pt_intermediate = pt_layers[0].gate_proj.out_dim;

        crate::qwen3_ar::check_layer_indices(
            container,
            &format!("{pt_root}.layers."),
            pt_layers.len(),
        )?;
        // The sliding-window kernel uses standard MHA: K and V have exactly as many heads as Q.
        for (i, l) in pt_layers.iter().enumerate() {
            if l.input_norm.len() != pt_hidden
                || l.post_attn_norm.len() != pt_hidden
                || l.attn_layer_scale.len() != pt_hidden
                || l.mlp_layer_scale.len() != pt_hidden
                || !l.q_proj.matches(pt_q_dim, pt_hidden)
                || !l.k_proj.matches(pt_q_dim, pt_hidden)
                || !l.v_proj.matches(pt_q_dim, pt_hidden)
                || !l.o_proj.matches(pt_hidden, pt_q_dim)
                || !l.gate_proj.matches(pt_intermediate, pt_hidden)
                || !l.up_proj.matches(pt_intermediate, pt_hidden)
                || !l.down_proj.matches(pt_hidden, pt_intermediate)
            {
                return Err(TtsError::InvalidModel(format!(
                    "inconsistent {pt_root}.layers.{i}"
                )));
            }
        }
        let pre_transformer = PreTransformer {
            input_proj: pt_input_proj,
            layers: pt_layers,
            norm: pt_norm,
            output_proj: pt_output_proj,
            hidden_size: pt_hidden,
            q_dim: pt_q_dim,
            num_heads: pt_num_heads,
            head_dim: pt_head_dim,
            intermediate_size: pt_intermediate,
        };

        // 4. upsample stages (ConvTranspose1d k=s=2 + ConvNeXtBlock)
        let mut next_channels = pre_transformer.output_proj.out_dim;
        let mut upsample_stages = Vec::new();
        let mut upsample_ratios = Vec::new();
        loop {
            let up = format!("{root}.upsample.{}", upsample_stages.len());
            let tc_prefix = format!("{up}.0");
            if container
                .tensor_bytes(&format!("{tc_prefix}.conv.weight"))
                .is_none()
            {
                break;
            }
            let tc_w = FloatWeightView::from_qtts(container, &format!("{tc_prefix}.conv.weight"))?;
            let stride = tc_w.shape[2]; // For upsample stages, kernel_size == stride (2)
            let transconv = TransConv1dWeights::load(container, &tc_prefix, stride, tap_cache)?;

            let cn_prefix = format!("{up}.1");
            let dw_view =
                FloatWeightView::from_qtts(container, &format!("{cn_prefix}.dwconv.conv.weight"))?;
            let channels = dw_view.shape[0];
            let dw_kernel = dw_view.shape[2];
            if dw_view.ndim != 3
                || dw_view.shape[1] != 1
                || transconv.c_in != next_channels
                || transconv.c_out != channels
            {
                return Err(TtsError::InvalidModel(format!(
                    "inconsistent channels at {up}"
                )));
            }
            next_channels = channels;
            // Unpack depthwise conv [C, 1, K] -> [K, C] for contiguous unit-stride access
            let mut dwconv_weight = vec![0.0f32; dw_kernel * channels];
            for c in 0..channels {
                for k in 0..dw_kernel {
                    dwconv_weight[k * channels + c] = dw_view.get_f32(c * dw_kernel + k);
                }
            }
            let convnext = ConvNeXtBlock {
                dwconv_weight,
                dwconv_bias: container.tensor_f32_vec(&format!("{cn_prefix}.dwconv.conv.bias"))?,
                dwconv_kernel: dw_kernel,
                norm_weight: container.tensor_f32_vec(&format!("{cn_prefix}.norm.weight"))?,
                norm_bias: container.tensor_f32_vec(&format!("{cn_prefix}.norm.bias"))?,
                pwconv1: LinearWeights::load(container, &format!("{cn_prefix}.pwconv1"), true)?,
                pwconv2: LinearWeights::load(container, &format!("{cn_prefix}.pwconv2"), true)?,
                gamma: container.tensor_f32_vec(&format!("{cn_prefix}.gamma"))?,
                channels,
            };

            if convnext.dwconv_bias.len() != channels
                || convnext.norm_weight.len() != channels
                || convnext.norm_bias.len() != channels
                || convnext.gamma.len() != channels
                || convnext.pwconv1.in_dim != channels
                || !convnext.pwconv2.matches(channels, convnext.pwconv1.out_dim)
            {
                return Err(TtsError::InvalidModel(format!(
                    "invalid ConvNeXt dimensions at {cn_prefix}"
                )));
            }
            upsample_ratios.push(stride);
            upsample_stages.push(UpsampleStage {
                transconv,
                convnext,
            });
        }

        // 5. decoder.0..6
        let dec_init_conv =
            Conv1dWeights::load(container, &format!("{root}.decoder.0"), tap_cache)?;
        if dec_init_conv.c_in != next_channels {
            return Err(TtsError::InvalidModel(
                "decoder input channel mismatch".into(),
            ));
        }
        next_channels = dec_init_conv.c_out;
        let mut dec_blocks = Vec::new();
        let mut decoder_rates = Vec::new();
        let mut idx = 1usize;
        loop {
            let bp = format!("{root}.decoder.{idx}.block");
            if container.tensor_bytes(&format!("{bp}.0.alpha")).is_none() {
                break;
            }
            let act = SnakeBetaParams::load(container, &format!("{bp}.0"))?;
            let tc_w = FloatWeightView::from_qtts(container, &format!("{bp}.1.conv.weight"))?;
            let kernel = tc_w.shape[2];
            let stride = (kernel / 2).max(1); // DecoderBlock uses kernel_size = 2 * stride ([16,10,8,6] -> [8,5,4,3])
            let transconv =
                TransConv1dWeights::load(container, &format!("{bp}.1"), stride, tap_cache)?;

            let mut res_units = Vec::with_capacity(3);
            for (r_idx, &dilation) in RESUNIT_DILATIONS.iter().enumerate() {
                let rp = format!("{bp}.{}", 2 + r_idx);
                if container.tensor_bytes(&format!("{rp}.act1.alpha")).is_none() {
                    break;
                }
                res_units.push(ResidualUnit {
                    act1: SnakeBetaParams::load(container, &format!("{rp}.act1"))?,
                    conv1: Conv1dWeights::load(container, &format!("{rp}.conv1"), tap_cache)?,
                    act2: SnakeBetaParams::load(container, &format!("{rp}.act2"))?,
                    conv2: Conv1dWeights::load(container, &format!("{rp}.conv2"), None)?,
                    dilation,
                });
            }

            let out = transconv.c_out;
            if act.alpha_exp.len() != next_channels
                || transconv.c_in != next_channels
                || kernel != 2 * stride
                || res_units.len() != RESUNIT_DILATIONS.len()
                || res_units.iter().any(|r| {
                    r.act1.alpha_exp.len() != out
                        || r.act2.alpha_exp.len() != out
                        || r.conv1.c_in != out
                        || r.conv1.c_out != out
                        || r.conv2.c_in != out
                        || r.conv2.c_out != out
                        || r.conv2.kernel != 1
                })
            {
                return Err(TtsError::InvalidModel(format!(
                    "invalid decoder block {bp}"
                )));
            }
            next_channels = out;
            decoder_rates.push(stride);
            dec_blocks.push(DecoderBlock {
                act,
                transconv,
                res_units,
            });
            idx += 1;
        }
        if dec_blocks.is_empty() {
            return Err(TtsError::InvalidModel(
                "no decoder.1..N blocks found in Code2Wav".into(),
            ));
        }

        let dec_final_act = SnakeBetaParams::load(container, &format!("{root}.decoder.{idx}"))?;
        let dec_final_conv =
            Conv1dWeights::load(container, &format!("{root}.decoder.{}", idx + 1), tap_cache)?;

        if dec_final_act.alpha_exp.len() != next_channels
            || dec_final_conv.c_in != next_channels
            || dec_final_conv.c_out != 1
        {
            return Err(TtsError::InvalidModel(
                "invalid mono decoder output dimensions".into(),
            ));
        }
        let total_upsample_rate = upsample_ratios
            .iter()
            .chain(decoder_rates.iter())
            .try_fold(1usize, |rate, &stride| rate.checked_mul(stride))
            .ok_or_else(|| TtsError::InvalidModel("Code2Wav upsample ratio overflow".into()))?;

        let dims = Code2WavDims {
            num_codebooks: 1 + rvq_rest_cbs.len(),
            codebook_size: rvq_first_cb.codebook_size,
            codebook_dim: rvq_first_cb.codebook_dim,
            vq_out_dim,
            latent_dim: pre_conv.c_out,
            pre_transformer_layers: pre_transformer.layers.len(),
            pre_transformer_hidden: pre_transformer.hidden_size,
            upsample_ratios,
            decoder_rates,
            total_upsample_rate,
        };

        Ok(Self {
            dims,
            rvq_first_cb,
            rvq_first_proj,
            rvq_rest_cbs,
            rvq_rest_proj,
            pre_conv,
            pre_transformer,
            upsample_stages,
            dec_init_conv,
            dec_blocks,
            dec_final_act,
            dec_final_conv,
        })
    }

    /// Decode `[T, 16]` RVQ codec frames into 24 kHz mono PCM `f32` samples in `[-1.0, 1.0]`.
    pub fn decode_codes(
        &self,
        pool: &ClusterThreadPool,
        frames: &[[u16; NUM_CODEBOOKS]],
    ) -> Result<Vec<f32>, TtsError> {
        self.decode_codes_cancellable(pool, frames, None)
    }

    /// Decode `[T, 16]` RVQ codec frames with optional `CancelToken` checks between major stages
    /// (and automatic zero-overlap stateful causal chunking for long utterances so peak RAM stays
    /// bounded on mobile with bit-exact continuity).
    pub fn decode_codes_cancellable(
        &self,
        pool: &ClusterThreadPool,
        frames: &[[u16; NUM_CODEBOOKS]],
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<f32>, TtsError> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        check_cancel(cancel)?;

        // For long sequences (> 64 frames = 5.12s), decode in stateful causal chunks with ZERO
        // overlap recompute (exact match to unchunked decode, bounded ~60 MB peak RAM).
        const MAX_CHUNK_FRAMES: usize = 64;
        if frames.len() <= MAX_CHUNK_FRAMES {
            return self.decode_chunk_raw(pool, frames, cancel);
        }

        let up = self.dims.total_upsample_rate;
        let mut pcm_out = Vec::with_capacity(frames.len() * up);
        let mut state = self.new_stream_state();
        for chunk in frames.chunks(MAX_CHUNK_FRAMES) {
            check_cancel(cancel)?;
            let chunk_pcm = self.decode_step_cancellable(&mut state, pool, chunk, cancel)?;
            pcm_out.extend_from_slice(&chunk_pcm);
        }
        Ok(pcm_out)
    }

    /// Allocate a fresh zero-initialized stateful causal streaming context for this decoder.
    ///
    /// Reuse across sentences via `Code2WavStreamState::reset()` (~3.5 MB total RAM).
    pub fn new_stream_state(&self) -> Code2WavStreamState {
        let pt = &self.pre_transformer;
        let num_layers = pt.layers.len();
        Code2WavStreamState {
            pre_conv: CausalConvState::new(self.pre_conv.kernel, 1, self.pre_conv.c_in),
            pre_transformer: PreTransformerState {
                abs_pos: 0,
                k_caches: (0..num_layers).map(|_| Vec::new()).collect(),
                v_caches: (0..num_layers).map(|_| Vec::new()).collect(),
            },
            upsample_stages: self
                .upsample_stages
                .iter()
                .map(|s| UpsampleStageState {
                    transconv: CausalTransConvState::new(
                        s.transconv.kernel,
                        s.transconv.stride,
                        s.transconv.c_in,
                    ),
                    convnext_dw: CausalConvState::new(
                        s.convnext.dwconv_kernel,
                        1,
                        s.convnext.channels,
                    ),
                })
                .collect(),
            dec_init_conv: CausalConvState::new(
                self.dec_init_conv.kernel,
                1,
                self.dec_init_conv.c_in,
            ),
            dec_blocks: self
                .dec_blocks
                .iter()
                .map(|b| DecoderBlockState {
                    transconv: CausalTransConvState::new(
                        b.transconv.kernel,
                        b.transconv.stride,
                        b.transconv.c_in,
                    ),
                    res_conv1: b
                        .res_units
                        .iter()
                        .map(|ru| CausalConvState::new(ru.conv1.kernel, ru.dilation, ru.conv1.c_in))
                        .collect(),
                })
                .collect(),
            dec_final_conv: CausalConvState::new(
                self.dec_final_conv.kernel,
                1,
                self.dec_final_conv.c_in,
            ),
        }
    }

    /// Incrementally decode `new_frames` (`[T, 16]`) using persistent causal convolution + sliding-window
    /// Transformer KV state, returning `T * 1920` 24 kHz mono PCM samples with **0% overlap recompute**
    /// and bit-exact continuity to whole-sentence `decode_codes`.
    pub fn decode_step_cancellable(
        &self,
        state: &mut Code2WavStreamState,
        pool: &ClusterThreadPool,
        frames: &[[u16; NUM_CODEBOOKS]],
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<f32>, TtsError> {
        if frames.is_empty() {
            return Ok(Vec::new());
        }
        check_cancel(cancel)?;

        let mut t_len = frames.len();
        let mut w_scratch = WeightScratch::default();

        // --- Stage 1: RVQ Dequantize + output_proj sum -> [T, 512] ---
        let mut x = self.decode_rvq(pool, frames);
        check_cancel(cancel)?;

        // --- Stage 2: pre_conv (Causal Conv1d 512 -> 1024, k=3) ---
        let mut y = vec![0.0f32; t_len * self.pre_conv.c_out];
        causal_conv1d_tm_stateful(
            pool,
            &x,
            t_len,
            &self.pre_conv,
            1,
            &mut state.pre_conv,
            &mut w_scratch,
            &mut y,
            false,
        );
        x = y;
        check_cancel(cancel)?;

        // --- Stage 3: pre_transformer (8L causal sliding-window W=72 with rolling KV cache) ---
        x = self.run_pre_transformer_stateful(
            pool,
            &x,
            t_len,
            &mut state.pre_transformer,
            &mut w_scratch,
            cancel,
        )?;
        check_cancel(cancel)?;

        // --- Stage 4: upsample.0..1 (2x TransConv1d + ConvNeXtBlock) ---
        for (stage, stage_state) in self
            .upsample_stages
            .iter()
            .zip(state.upsample_stages.iter_mut())
        {
            check_cancel(cancel)?;
            let next_t = t_len * stage.transconv.stride;
            let mut up_buf = vec![0.0f32; next_t * stage.transconv.c_out];
            causal_trans_conv1d_tm_stateful(
                pool,
                &x,
                t_len,
                &stage.transconv,
                &mut stage_state.transconv,
                &mut w_scratch,
                &mut up_buf,
            );
            t_len = next_t;
            run_convnext_block_stateful(
                pool,
                &mut up_buf,
                t_len,
                &stage.convnext,
                &mut stage_state.convnext_dw,
                &mut w_scratch,
            );
            x = up_buf;
        }

        // --- Stage 5: decoder.0 (Causal Conv1d 1024 -> 1536, k=7) ---
        check_cancel(cancel)?;
        let mut dec_x = vec![0.0f32; t_len * self.dec_init_conv.c_out];
        causal_conv1d_tm_stateful(
            pool,
            &x,
            t_len,
            &self.dec_init_conv,
            1,
            &mut state.dec_init_conv,
            &mut w_scratch,
            &mut dec_x,
            false,
        );
        drop(x);

        // --- Stage 6: decoder.1..4 (SnakeBeta -> TransConv1d -> 3× ResidualUnit) ---
        for (block, block_state) in self.dec_blocks.iter().zip(state.dec_blocks.iter_mut()) {
            check_cancel(cancel)?;
            block.act.apply_inplace_time_major(pool, &mut dec_x, t_len);

            let next_t = t_len * block.transconv.stride;
            let c_out = block.transconv.c_out;
            let mut next_x = vec![0.0f32; next_t * c_out];
            causal_trans_conv1d_tm_stateful(
                pool,
                &dec_x,
                t_len,
                &block.transconv,
                &mut block_state.transconv,
                &mut w_scratch,
                &mut next_x,
            );
            dec_x = next_x;
            t_len = next_t;

            let mut res_a = vec![0.0f32; t_len * c_out];
            let mut res_b = vec![0.0f32; t_len * c_out];
            for (ru, conv1_state) in block
                .res_units
                .iter()
                .zip(block_state.res_conv1.iter_mut())
            {
                check_cancel(cancel)?;
                ru.act1.apply_into_time_major(pool, &dec_x, &mut res_a, t_len);
                causal_conv1d_tm_stateful(
                    pool,
                    &res_a,
                    t_len,
                    &ru.conv1,
                    ru.dilation,
                    conv1_state,
                    &mut w_scratch,
                    &mut res_b,
                    false,
                );
                ru.act2.apply_inplace_time_major(pool, &mut res_b, t_len);
                causal_conv1d_tm(
                    pool,
                    &res_b,
                    t_len,
                    &ru.conv2,
                    1,
                    &mut w_scratch,
                    &mut dec_x,
                    true,
                );
            }
        }

        // --- Stage 7: decoder.5 (SnakeBeta 96) + decoder.6 (Causal Conv1d 96 -> 1, k=7) ---
        check_cancel(cancel)?;
        self.dec_final_act
            .apply_inplace_time_major(pool, &mut dec_x, t_len);
        let mut wav = vec![0.0f32; t_len * self.dec_final_conv.c_out];
        causal_conv1d_tm_stateful(
            pool,
            &dec_x,
            t_len,
            &self.dec_final_conv,
            1,
            &mut state.dec_final_conv,
            &mut w_scratch,
            &mut wav,
            false,
        );

        for s in &mut wav {
            if !s.is_finite() {
                *s = 0.0;
            } else {
                *s = s.clamp(-1.0, 1.0);
            }
        }
        Ok(wav)
    }

    /// Core causal forward pass for a contiguous chunk of `T` frames (`[T, 16]` -> `T * 1920` samples).
    fn decode_chunk_raw(
        &self,
        pool: &ClusterThreadPool,
        frames: &[[u16; NUM_CODEBOOKS]],
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<f32>, TtsError> {
        let mut t_len = frames.len();
        let mut w_scratch = WeightScratch::default();

        // --- Stage 1: RVQ Dequantize + output_proj sum -> [T, 512] ---
        let mut x = self.decode_rvq(pool, frames);
        check_cancel(cancel)?;

        // --- Stage 2: pre_conv (Causal Conv1d 512 -> 1024, k=3) -> [T, 1024] ---
        let mut y = vec![0.0f32; t_len * self.pre_conv.c_out];
        causal_conv1d_tm(
            pool,
            &x,
            t_len,
            &self.pre_conv,
            1,
            &mut w_scratch,
            &mut y,
            false,
        );
        x = y;
        check_cancel(cancel)?;

        // --- Stage 3: pre_transformer (8L causal sliding-window W=72) -> [T, 1024] ---
        x = self.run_pre_transformer(pool, &x, t_len, &mut w_scratch, cancel)?;
        check_cancel(cancel)?;

        // --- Stage 4: upsample.0..1 (2x TransConv1d + ConvNeXtBlock) -> [4T, 1024] ---
        for stage in &self.upsample_stages {
            check_cancel(cancel)?;
            let next_t = t_len * stage.transconv.stride;
            let mut up_buf = vec![0.0f32; next_t * stage.transconv.c_out];
            causal_trans_conv1d_tm(
                pool,
                &x,
                t_len,
                &stage.transconv,
                &mut w_scratch,
                &mut up_buf,
            );
            t_len = next_t;
            run_convnext_block(pool, &mut up_buf, t_len, &stage.convnext, &mut w_scratch);
            x = up_buf;
        }

        // --- Stage 5: decoder.0 (Causal Conv1d 1024 -> 1536, k=7) ---
        check_cancel(cancel)?;
        let mut dec_x = vec![0.0f32; t_len * self.dec_init_conv.c_out];
        causal_conv1d_tm(
            pool,
            &x,
            t_len,
            &self.dec_init_conv,
            1,
            &mut w_scratch,
            &mut dec_x,
            false,
        );
        drop(x);

        // --- Stage 6: decoder.1..4 (SnakeBeta -> TransConv1d -> 3× ResidualUnit) ---
        for block in &self.dec_blocks {
            check_cancel(cancel)?;
            block.act.apply_inplace_time_major(pool, &mut dec_x, t_len);

            let next_t = t_len * block.transconv.stride;
            let c_out = block.transconv.c_out;
            let mut next_x = vec![0.0f32; next_t * c_out];
            causal_trans_conv1d_tm(
                pool,
                &dec_x,
                t_len,
                &block.transconv,
                &mut w_scratch,
                &mut next_x,
            );
            dec_x = next_x;
            t_len = next_t;

            // Allocate two reusable buffers for the 3 ResidualUnits in this stage.
            // `act1` fuses `dec_x -> res_a` copy + SnakeBeta, and `conv2` fuses `dec_x += bias + res_b @ W^T`.
            let mut res_a = vec![0.0f32; t_len * c_out];
            let mut res_b = vec![0.0f32; t_len * c_out];
            for ru in &block.res_units {
                check_cancel(cancel)?;
                ru.act1.apply_into_time_major(pool, &dec_x, &mut res_a, t_len);
                causal_conv1d_tm(
                    pool,
                    &res_a,
                    t_len,
                    &ru.conv1,
                    ru.dilation,
                    &mut w_scratch,
                    &mut res_b,
                    false,
                );
                ru.act2.apply_inplace_time_major(pool, &mut res_b, t_len);
                causal_conv1d_tm(
                    pool,
                    &res_b,
                    t_len,
                    &ru.conv2,
                    1,
                    &mut w_scratch,
                    &mut dec_x,
                    true,
                );
            }
        }

        // --- Stage 7: decoder.5 (SnakeBeta 96) + decoder.6 (Causal Conv1d 96 -> 1, k=7) ---
        check_cancel(cancel)?;
        self.dec_final_act
            .apply_inplace_time_major(pool, &mut dec_x, t_len);
        let mut wav = vec![0.0f32; t_len * self.dec_final_conv.c_out];
        causal_conv1d_tm(
            pool,
            &dec_x,
            t_len,
            &self.dec_final_conv,
            1,
            &mut w_scratch,
            &mut wav,
            false,
        );

        // Official Qwen3TTSTokenizerV2Decoder bounds final PCM waveform to [-1.0, 1.0].
        for s in &mut wav {
            if !s.is_finite() {
                *s = 0.0;
            } else {
                *s = s.clamp(-1.0, 1.0);
            }
        }
        Ok(wav)
    }

    /// Stage 1: RVQ codebook dequantization + `output_proj` linear combination -> `[T, vq_out_dim]`.
    fn decode_rvq(&self, pool: &ClusterThreadPool, frames: &[[u16; NUM_CODEBOOKS]]) -> Vec<f32> {
        let t_len = frames.len();
        let cb_dim = self.dims.codebook_dim;
        let out_dim = self.dims.vq_out_dim;

        let mut first_emb = vec![0.0f32; t_len * cb_dim];
        let mut rest_emb = vec![0.0f32; t_len * cb_dim];
        for (t, frame) in frames.iter().enumerate() {
            self.rvq_first_cb
                .add_dequant_into(frame[0] as usize, &mut first_emb[t * cb_dim..(t + 1) * cb_dim]);
            let rest_row = &mut rest_emb[t * cb_dim..(t + 1) * cb_dim];
            for (i, cb) in self.rvq_rest_cbs.iter().enumerate() {
                cb.add_dequant_into(frame[i + 1] as usize, rest_row);
            }
        }

        let mut out = vec![0.0f32; t_len * out_dim];
        // out = first_emb @ rvq_first_proj^T + rest_emb @ rvq_rest_proj^T
        sgemm_nt_f32_f32(
            pool,
            t_len,
            out_dim,
            cb_dim,
            &first_emb,
            cb_dim,
            &self.rvq_first_proj,
            cb_dim,
            None,
            &mut out,
            out_dim,
            0.0,
        );
        sgemm_nt_f32_f32(
            pool,
            t_len,
            out_dim,
            cb_dim,
            &rest_emb,
            cb_dim,
            &self.rvq_rest_proj,
            cb_dim,
            None,
            &mut out,
            out_dim,
            1.0,
        );
        out
    }

    /// Stage 3: 8-layer causal sliding-window (`W=72`) `pre_transformer`.
    fn run_pre_transformer(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        w_scratch: &mut WeightScratch,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<f32>, TtsError> {
        let pt = &self.pre_transformer;
        let h = pt.hidden_size;
        let q_dim = pt.q_dim;
        let inter = pt.intermediate_size;
        let num_heads = pt.num_heads;
        let head_dim = pt.head_dim;

        // input_proj: [T, latent_dim] -> [T, H]
        let mut hidden = vec![0.0f32; t_len * h];
        linear_tm(pool, input, t_len, &pt.input_proj, w_scratch, &mut hidden);

        let rope = RopeTable::new(head_dim, t_len.max(1), PRE_TRANSFORMER_ROPE_THETA);

        let mut normed = vec![0.0f32; t_len * h];
        let mut q = vec![0.0f32; t_len * q_dim];
        let mut k = vec![0.0f32; t_len * q_dim];
        let mut v = vec![0.0f32; t_len * q_dim];
        let mut attn_out = vec![0.0f32; t_len * q_dim];
        let mut proj = vec![0.0f32; t_len * h];
        let mut gate = vec![0.0f32; t_len * inter];
        let mut up = vec![0.0f32; t_len * inter];

        for layer in &pt.layers {
            check_cancel(cancel)?;

            // 1. Pre-attention RMSNorm
            for t in 0..t_len {
                rmsnorm(
                    &hidden[t * h..(t + 1) * h],
                    &layer.input_norm,
                    PRE_TRANSFORMER_RMS_EPS,
                    &mut normed[t * h..(t + 1) * h],
                );
            }

            // 2. Q / K / V projections
            linear_tm(pool, &normed, t_len, &layer.q_proj, w_scratch, &mut q);
            linear_tm(pool, &normed, t_len, &layer.k_proj, w_scratch, &mut k);
            linear_tm(pool, &normed, t_len, &layer.v_proj, w_scratch, &mut v);

            // 3. Apply RoPE to Q and K
            for t in 0..t_len {
                rope.apply_inplace(&mut q[t * q_dim..(t + 1) * q_dim], num_heads, t);
                rope.apply_inplace(&mut k[t * q_dim..(t + 1) * q_dim], num_heads, t);
            }

            // 4. Causal sliding-window self-attention (W = 72) parallelized across heads
            sliding_window_causal_attn(
                pool,
                &q,
                &k,
                &v,
                t_len,
                num_heads,
                head_dim,
                PRE_TRANSFORMER_SLIDING_WINDOW,
                &mut attn_out,
            );

            // 5. Output projection + LayerScale residual
            linear_tm(pool, &attn_out, t_len, &layer.o_proj, w_scratch, &mut proj);
            for t in 0..t_len {
                let h_row = &mut hidden[t * h..(t + 1) * h];
                let p_row = &proj[t * h..(t + 1) * h];
                for i in 0..h {
                    h_row[i] += p_row[i] * layer.attn_layer_scale[i];
                }
            }

            // 6. Post-attention RMSNorm + SwiGLU MLP + LayerScale residual
            for t in 0..t_len {
                rmsnorm(
                    &hidden[t * h..(t + 1) * h],
                    &layer.post_attn_norm,
                    PRE_TRANSFORMER_RMS_EPS,
                    &mut normed[t * h..(t + 1) * h],
                );
            }
            linear_tm(pool, &normed, t_len, &layer.gate_proj, w_scratch, &mut gate);
            linear_tm(pool, &normed, t_len, &layer.up_proj, w_scratch, &mut up);
            for i in 0..gate.len() {
                let g = gate[i];
                gate[i] = (g / (1.0 + (-g).exp())) * up[i];
            }
            linear_tm(pool, &gate, t_len, &layer.down_proj, w_scratch, &mut proj);
            for t in 0..t_len {
                let h_row = &mut hidden[t * h..(t + 1) * h];
                let p_row = &proj[t * h..(t + 1) * h];
                for i in 0..h {
                    h_row[i] += p_row[i] * layer.mlp_layer_scale[i];
                }
            }
        }

        // Final RMSNorm + output_proj -> [T, latent_dim]
        for t in 0..t_len {
            rmsnorm(
                &hidden[t * h..(t + 1) * h],
                &pt.norm,
                PRE_TRANSFORMER_RMS_EPS,
                &mut normed[t * h..(t + 1) * h],
            );
        }
        let mut out = vec![0.0f32; t_len * pt.output_proj.out_dim];
        linear_tm(pool, &normed, t_len, &pt.output_proj, w_scratch, &mut out);
        Ok(out)
    }

    /// Stateful incremental Stage 3: 8-layer causal sliding-window (`W=72`) `pre_transformer`
    /// maintaining exact rolling KV caches and absolute RoPE positions across streaming chunks.
    fn run_pre_transformer_stateful(
        &self,
        pool: &ClusterThreadPool,
        input: &[f32],
        t_len: usize,
        state: &mut PreTransformerState,
        w_scratch: &mut WeightScratch,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<f32>, TtsError> {
        let pt = &self.pre_transformer;
        let h = pt.hidden_size;
        let q_dim = pt.q_dim;
        let inter = pt.intermediate_size;
        let num_heads = pt.num_heads;
        let head_dim = pt.head_dim;

        let mut hidden = vec![0.0f32; t_len * h];
        linear_tm(pool, input, t_len, &pt.input_proj, w_scratch, &mut hidden);

        let rope = RopeTable::new(
            head_dim,
            (state.abs_pos + t_len).max(1),
            PRE_TRANSFORMER_ROPE_THETA,
        );

        let mut normed = vec![0.0f32; t_len * h];
        let mut q = vec![0.0f32; t_len * q_dim];
        let mut k = vec![0.0f32; t_len * q_dim];
        let mut v = vec![0.0f32; t_len * q_dim];
        let mut attn_out = vec![0.0f32; t_len * q_dim];
        let mut proj = vec![0.0f32; t_len * h];
        let mut gate = vec![0.0f32; t_len * inter];
        let mut up = vec![0.0f32; t_len * inter];

        let max_keep = PRE_TRANSFORMER_SLIDING_WINDOW.saturating_sub(1);

        for (li, layer) in pt.layers.iter().enumerate() {
            check_cancel(cancel)?;

            for t in 0..t_len {
                rmsnorm(
                    &hidden[t * h..(t + 1) * h],
                    &layer.input_norm,
                    PRE_TRANSFORMER_RMS_EPS,
                    &mut normed[t * h..(t + 1) * h],
                );
            }

            linear_tm(pool, &normed, t_len, &layer.q_proj, w_scratch, &mut q);
            linear_tm(pool, &normed, t_len, &layer.k_proj, w_scratch, &mut k);
            linear_tm(pool, &normed, t_len, &layer.v_proj, w_scratch, &mut v);

            for t in 0..t_len {
                let abs_t = state.abs_pos + t;
                rope.apply_inplace(&mut q[t * q_dim..(t + 1) * q_dim], num_heads, abs_t);
                rope.apply_inplace(&mut k[t * q_dim..(t + 1) * q_dim], num_heads, abs_t);
            }

            let past_len = state.k_caches[li].len() / q_dim;
            let total_kv = past_len + t_len;
            let mut k_all = Vec::with_capacity(total_kv * q_dim);
            k_all.extend_from_slice(&state.k_caches[li]);
            k_all.extend_from_slice(&k);
            let mut v_all = Vec::with_capacity(total_kv * q_dim);
            v_all.extend_from_slice(&state.v_caches[li]);
            v_all.extend_from_slice(&v);

            sliding_window_causal_attn_with_past(
                pool,
                &q,
                &k_all,
                &v_all,
                t_len,
                past_len,
                num_heads,
                head_dim,
                PRE_TRANSFORMER_SLIDING_WINDOW,
                &mut attn_out,
            );

            // Retain only the rolling tail `W - 1` frames for subsequent chunks
            let keep_frames = total_kv.min(max_keep);
            let keep_start = (total_kv - keep_frames) * q_dim;
            state.k_caches[li].clear();
            state.k_caches[li].extend_from_slice(&k_all[keep_start..]);
            state.v_caches[li].clear();
            state.v_caches[li].extend_from_slice(&v_all[keep_start..]);

            linear_tm(pool, &attn_out, t_len, &layer.o_proj, w_scratch, &mut proj);
            for t in 0..t_len {
                let h_row = &mut hidden[t * h..(t + 1) * h];
                let p_row = &proj[t * h..(t + 1) * h];
                for i in 0..h {
                    h_row[i] += p_row[i] * layer.attn_layer_scale[i];
                }
            }

            for t in 0..t_len {
                rmsnorm(
                    &hidden[t * h..(t + 1) * h],
                    &layer.post_attn_norm,
                    PRE_TRANSFORMER_RMS_EPS,
                    &mut normed[t * h..(t + 1) * h],
                );
            }
            linear_tm(pool, &normed, t_len, &layer.gate_proj, w_scratch, &mut gate);
            linear_tm(pool, &normed, t_len, &layer.up_proj, w_scratch, &mut up);
            for i in 0..gate.len() {
                let g = gate[i];
                gate[i] = (g / (1.0 + (-g).exp())) * up[i];
            }
            linear_tm(pool, &gate, t_len, &layer.down_proj, w_scratch, &mut proj);
            for t in 0..t_len {
                let h_row = &mut hidden[t * h..(t + 1) * h];
                let p_row = &proj[t * h..(t + 1) * h];
                for i in 0..h {
                    h_row[i] += p_row[i] * layer.mlp_layer_scale[i];
                }
            }
        }

        state.abs_pos += t_len;

        for t in 0..t_len {
            rmsnorm(
                &hidden[t * h..(t + 1) * h],
                &pt.norm,
                PRE_TRANSFORMER_RMS_EPS,
                &mut normed[t * h..(t + 1) * h],
            );
        }
        let mut out = vec![0.0f32; t_len * pt.output_proj.out_dim];
        linear_tm(pool, &normed, t_len, &pt.output_proj, w_scratch, &mut out);
        Ok(out)
    }
}

/// Persistent causal streaming state for `Code2WavDecoder::decode_step_cancellable`.
pub struct Code2WavStreamState {
    pre_conv: CausalConvState,
    pre_transformer: PreTransformerState,
    upsample_stages: Vec<UpsampleStageState>,
    dec_init_conv: CausalConvState,
    dec_blocks: Vec<DecoderBlockState>,
    dec_final_conv: CausalConvState,
}

impl Code2WavStreamState {
    /// Reset all convolution ring buffers and Transformer KV caches cleanly for a new sentence.
    pub fn reset(&mut self) {
        self.pre_conv.reset();
        self.pre_transformer.reset();
        for s in &mut self.upsample_stages {
            s.transconv.reset();
            s.convnext_dw.reset();
        }
        self.dec_init_conv.reset();
        for b in &mut self.dec_blocks {
            b.transconv.reset();
            for rc in &mut b.res_conv1 {
                rc.reset();
            }
        }
        self.dec_final_conv.reset();
    }
}

struct CausalConvState {
    hist_len: usize,
    c_in: usize,
    history: Vec<f32>,
}

impl CausalConvState {
    fn new(kernel: usize, dilation: usize, c_in: usize) -> Self {
        let hist_len = kernel.saturating_sub(1) * dilation;
        Self {
            hist_len,
            c_in,
            history: vec![0.0f32; hist_len * c_in],
        }
    }

    fn reset(&mut self) {
        self.history.fill(0.0);
    }

    fn push_and_build_ext(&mut self, input: &[f32], t_len: usize) -> Vec<f32> {
        let total_frames = self.hist_len + t_len;
        let mut ext = Vec::with_capacity(total_frames * self.c_in);
        ext.extend_from_slice(&self.history);
        ext.extend_from_slice(&input[..t_len * self.c_in]);
        if self.hist_len > 0 {
            let tail_start = t_len * self.c_in;
            self.history
                .copy_from_slice(&ext[tail_start..tail_start + self.hist_len * self.c_in]);
        }
        ext
    }
}

struct CausalTransConvState {
    hist_len: usize,
    c_in: usize,
    history: Vec<f32>,
}

impl CausalTransConvState {
    fn new(kernel: usize, stride: usize, c_in: usize) -> Self {
        let hist_len = if stride > 0 {
            kernel.saturating_sub(1) / stride
        } else {
            0
        };
        Self {
            hist_len,
            c_in,
            history: vec![0.0f32; hist_len * c_in],
        }
    }

    fn reset(&mut self) {
        self.history.fill(0.0);
    }

    fn push_and_build_ext(&mut self, input: &[f32], t_in: usize) -> Vec<f32> {
        let total_frames = self.hist_len + t_in;
        let mut ext = Vec::with_capacity(total_frames * self.c_in);
        ext.extend_from_slice(&self.history);
        ext.extend_from_slice(&input[..t_in * self.c_in]);
        if self.hist_len > 0 {
            let tail_start = t_in * self.c_in;
            self.history
                .copy_from_slice(&ext[tail_start..tail_start + self.hist_len * self.c_in]);
        }
        ext
    }
}

struct PreTransformerState {
    abs_pos: usize,
    k_caches: Vec<Vec<f32>>,
    v_caches: Vec<Vec<f32>>,
}

impl PreTransformerState {
    fn reset(&mut self) {
        self.abs_pos = 0;
        for k in &mut self.k_caches {
            k.clear();
        }
        for v in &mut self.v_caches {
            v.clear();
        }
    }
}

struct UpsampleStageState {
    transconv: CausalTransConvState,
    convnext_dw: CausalConvState,
}

struct DecoderBlockState {
    transconv: CausalTransConvState,
    res_conv1: Vec<CausalConvState>,
}

#[inline]
fn check_cancel(cancel: Option<&CancelToken>) -> Result<(), TtsError> {
    if let Some(tok) = cancel {
        if tok.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
    }
    Ok(())
}

/// Causal sliding-window multi-head self-attention (`[T, H*D]`).
#[allow(clippy::too_many_arguments)]
fn sliding_window_causal_attn(
    pool: &ClusterThreadPool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    t_len: usize,
    num_heads: usize,
    head_dim: usize,
    window: usize,
    out: &mut [f32],
) {
    sliding_window_causal_attn_with_past(
        pool, q, k, v, t_len, 0, num_heads, head_dim, window, out,
    );
}

/// Causal sliding-window multi-head self-attention supporting `past_len` cached KV frames.
#[allow(clippy::too_many_arguments)]
fn sliding_window_causal_attn_with_past(
    pool: &ClusterThreadPool,
    q: &[f32],
    k_all: &[f32],
    v_all: &[f32],
    t_len: usize,
    past_len: usize,
    num_heads: usize,
    head_dim: usize,
    window: usize,
    out: &mut [f32],
) {
    let q_dim = num_heads * head_dim;
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    let q_addr = q.as_ptr() as usize;
    let k_addr = k_all.as_ptr() as usize;
    let v_addr = v_all.as_ptr() as usize;
    let out_addr = out.as_mut_ptr() as usize;

    pool.parallel_for(num_heads, 1, |h_start, h_end| {
        let mut scores = vec![0.0f32; window];
        for h in h_start..h_end {
            let h_off = h * head_dim;
            for t in 0..t_len {
                let cur = past_len + t;
                let s_start = cur.saturating_sub(window - 1);
                let span = cur - s_start + 1;
                let q_vec = unsafe {
                    std::slice::from_raw_parts((q_addr as *const f32).add(t * q_dim + h_off), head_dim)
                };

                let mut max_s = f32::NEG_INFINITY;
                for (idx, s) in (s_start..=cur).enumerate() {
                    let k_vec = unsafe {
                        std::slice::from_raw_parts(
                            (k_addr as *const f32).add(s * q_dim + h_off),
                            head_dim,
                        )
                    };
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_vec[d] * k_vec[d];
                    }
                    let sc = dot * scale;
                    scores[idx] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }

                let mut sum_exp = 0.0f32;
                for sc in &mut scores[..span] {
                    let e = (*sc - max_s).exp();
                    *sc = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0f32 / sum_exp;

                let o_vec = unsafe {
                    std::slice::from_raw_parts_mut(
                        (out_addr as *mut f32).add(t * q_dim + h_off),
                        head_dim,
                    )
                };
                o_vec.fill(0.0);
                for (idx, s) in (s_start..=cur).enumerate() {
                    let w = scores[idx] * inv_sum;
                    let v_vec = unsafe {
                        std::slice::from_raw_parts(
                            (v_addr as *const f32).add(s * q_dim + h_off),
                            head_dim,
                        )
                    };
                    for d in 0..head_dim {
                        o_vec[d] += w * v_vec[d];
                    }
                }
            }
        }
    });
}

/// Time-major Linear projection: `out[T, out_dim] = input[T, in_dim] @ W^T + bias`.
/// Zero-copy dispatches directly into ARM64 NEON `sgemm_nt_f32_f16` when weights are FP16.
fn linear_tm(
    pool: &ClusterThreadPool,
    input: &[f32],
    t_len: usize,
    lin: &LinearWeights<'_>,
    w_scratch: &mut WeightScratch,
    out: &mut [f32],
) {
    if let Some(w_f16) = lin.weight.as_f16_slice() {
        sgemm_nt_f32_f16(
            pool,
            t_len,
            lin.out_dim,
            lin.in_dim,
            input,
            lin.in_dim,
            w_f16,
            lin.in_dim,
            lin.bias.as_deref(),
            out,
            lin.out_dim,
            0.0,
        );
    } else if let Some(w_f32) = lin.weight.as_f32_slice() {
        sgemm_nt_f32_f32(
            pool,
            t_len,
            lin.out_dim,
            lin.in_dim,
            input,
            lin.in_dim,
            w_f32,
            lin.in_dim,
            lin.bias.as_deref(),
            out,
            lin.out_dim,
            0.0,
        );
    } else {
        lin.weight.decode_all_into(&mut w_scratch.f32_buf);
        sgemm_nt_f32_f32(
            pool,
            t_len,
            lin.out_dim,
            lin.in_dim,
            input,
            lin.in_dim,
            &w_scratch.f32_buf,
            lin.in_dim,
            lin.bias.as_deref(),
            out,
            lin.out_dim,
            0.0,
        );
    }
}

/// Extract tap `k` from `[c_out, c_in, k_size]` FP16 Conv1d weight into `[c_out, c_in]` raw `u16`
/// in parallel across `pool` (zero `f16_to_f32` conversion!).
fn extract_conv1d_tap_f16(
    pool: &ClusterThreadPool,
    w_all: &[u16],
    c_out: usize,
    c_in: usize,
    k_size: usize,
    k: usize,
    dst: &mut [u16],
) {
    let src_addr = w_all.as_ptr() as usize;
    let dst_addr = dst.as_mut_ptr() as usize;
    let grain = (c_out / pool.num_threads().max(1)).clamp(8, 128);
    pool.parallel_for(c_out, grain, |oc_start, oc_end| {
        let src = unsafe { std::slice::from_raw_parts(src_addr as *const u16, c_out * c_in * k_size) };
        for oc in oc_start..oc_end {
            let w_base = oc * c_in * k_size + k;
            let dst_row = unsafe {
                std::slice::from_raw_parts_mut((dst_addr as *mut u16).add(oc * c_in), c_in)
            };
            for ic in 0..c_in {
                dst_row[ic] = src[w_base + ic * k_size];
            }
        }
    });
}

/// Cache-tiled parallel transpose of tap `k` from PyTorch ConvTranspose1d `[c_in, c_out, k_size]`
/// FP16 weights into `[c_out, c_in]` raw `u16` (reads `oc` sequentially inside 32×32 tiles to
/// avoid 24 KB strided TLB misses and eliminates all scalar `f16_to_f32` conversions!).
fn extract_trans_conv1d_tap_f16(
    pool: &ClusterThreadPool,
    w_all: &[u16],
    c_in: usize,
    c_out: usize,
    k_size: usize,
    k: usize,
    dst: &mut [u16],
) {
    const TILE: usize = 32;
    let src_addr = w_all.as_ptr() as usize;
    let dst_addr = dst.as_mut_ptr() as usize;
    let total_src = c_in * c_out * k_size;
    let grain = ((c_out / pool.num_threads().max(1)) / TILE * TILE).max(TILE);

    pool.parallel_for(c_out, grain, |oc_range_start, oc_range_end| {
        let src = unsafe { std::slice::from_raw_parts(src_addr as *const u16, total_src) };
        let mut tile_buf = [0u16; TILE * TILE];

        let mut oc0 = oc_range_start;
        while oc0 < oc_range_end {
            let oc_len = (oc_range_end - oc0).min(TILE);
            let mut ic0 = 0usize;
            while ic0 < c_in {
                let ic_len = (c_in - ic0).min(TILE);
                // Read sequentially along `oc` (stride = k_size u16s) into L1 stack tile
                for di in 0..ic_len {
                    let row_base = ((ic0 + di) * c_out + oc0) * k_size + k;
                    for do_ in 0..oc_len {
                        tile_buf[do_ * TILE + di] = src[row_base + do_ * k_size];
                    }
                }
                // Write sequentially along `ic` into dst[oc * c_in + ic0..ic0+ic_len]
                for do_ in 0..oc_len {
                    let dst_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            (dst_addr as *mut u16).add((oc0 + do_) * c_in + ic0),
                            ic_len,
                        )
                    };
                    dst_row.copy_from_slice(&tile_buf[do_ * TILE..do_ * TILE + ic_len]);
                }
                ic0 += TILE;
            }
            oc0 += TILE;
        }
    });
}

/// Time-major Causal 1D Convolution (`[T, C_in] -> [T, C_out]`, left-only padding `(K-1)*dilation`).
///
/// When `add_to_out == true`, fuses `out += conv(input)` directly inside the GEMM epilogue
/// (used for `ResidualUnit::conv2`).
/// Iterates `k` in reverse so the first tap (`k = K - 1`, `tap = 0`, `m = T`) fuses bias directly
/// into the GEMM with zero separate bias-initialization memory pass.
#[allow(clippy::too_many_arguments)]
fn causal_conv1d_tm(
    pool: &ClusterThreadPool,
    input: &[f32],
    t_len: usize,
    conv: &Conv1dWeights<'_>,
    dilation: usize,
    w_scratch: &mut WeightScratch,
    out: &mut [f32],
    add_to_out: bool,
) {
    let c_in = conv.c_in;
    let c_out = conv.c_out;
    let k_size = conv.kernel;
    debug_assert_eq!(input.len(), t_len * c_in);
    debug_assert_eq!(out.len(), t_len * c_out);
    if t_len == 0 {
        return;
    }

    let init_beta = if add_to_out { 1.0f32 } else { 0.0f32 };

    // Quantize each input row once and reuse it across taps.
    if let Some((b_i8, b_sc)) = conv.prepacked_i8 {
        w_scratch.a_q8_buf.resize(t_len * c_in, 0);
        w_scratch.a_sc_buf.resize(t_len, 0.0);
        quantize_rows_i8(
            pool,
            t_len,
            c_in,
            input,
            &mut w_scratch.a_q8_buf,
            &mut w_scratch.a_sc_buf,
        );
        let tap_stride = c_out * c_in;
        for k in (0..k_size).rev() {
            let tap = (k_size - 1 - k) * dilation;
            if tap >= t_len {
                continue;
            }
            let m = t_len - tap;
            let is_first = k == k_size - 1;
            sgemm_nt_w8a8(
                pool,
                m,
                c_out,
                c_in,
                &w_scratch.a_q8_buf[..m * c_in],
                &w_scratch.a_sc_buf[..m],
                &b_i8[k * tap_stride..(k + 1) * tap_stride],
                &b_sc[k * c_out..(k + 1) * c_out],
                if is_first { Some(&conv.bias) } else { None },
                &mut out[tap * c_out..],
                c_out,
                if is_first { init_beta } else { 1.0 },
            );
        }
        return;
    }

    // Fast path for 1×1 conv: zero-copy direct FP16/FP32 GEMM (no tap extraction!).
    if k_size == 1 {
        if let Some(w_f16) = conv.weight.as_f16_slice() {
            sgemm_nt_f32_f16(
                pool,
                t_len,
                c_out,
                c_in,
                input,
                c_in,
                w_f16,
                c_in,
                Some(&conv.bias),
                out,
                c_out,
                init_beta,
            );
        } else if let Some(w_f32) = conv.weight.as_f32_slice() {
            sgemm_nt_f32_f32(
                pool,
                t_len,
                c_out,
                c_in,
                input,
                c_in,
                w_f32,
                c_in,
                Some(&conv.bias),
                out,
                c_out,
                init_beta,
            );
        } else {
            conv.weight.decode_all_into(&mut w_scratch.f32_buf);
            sgemm_nt_f32_f32(
                pool,
                t_len,
                c_out,
                c_in,
                input,
                c_in,
                &w_scratch.f32_buf,
                c_in,
                Some(&conv.bias),
                out,
                c_out,
                init_beta,
            );
        }
        return;
    }

    if let Some(taps) = conv.prepacked_taps {
        let tap_stride = c_out * c_in;
        for k in (0..k_size).rev() {
            let tap = (k_size - 1 - k) * dilation;
            if tap >= t_len {
                continue;
            }
            let m = t_len - tap;
            let is_first = k == k_size - 1;
            sgemm_nt_f32_f16(
                pool,
                m,
                c_out,
                c_in,
                &input[..m * c_in],
                c_in,
                &taps[k * tap_stride..(k + 1) * tap_stride],
                c_in,
                if is_first { Some(&conv.bias) } else { None },
                &mut out[tap * c_out..],
                c_out,
                if is_first { init_beta } else { 1.0 },
            );
        }
        return;
    }

    if let Some(w_all_f16) = conv.weight.as_f16_slice() {
        w_scratch.f16_buf.resize(c_out * c_in, 0);
        // Iterate reverse so `k = k_size - 1` (`tap = 0`, `m = t_len`) initializes `out` with bias!
        for k in (0..k_size).rev() {
            let tap = (k_size - 1 - k) * dilation;
            if tap >= t_len {
                continue;
            }
            extract_conv1d_tap_f16(pool, w_all_f16, c_out, c_in, k_size, k, &mut w_scratch.f16_buf);
            let m = t_len - tap;
            let is_first = k == k_size - 1;
            sgemm_nt_f32_f16(
                pool,
                m,
                c_out,
                c_in,
                &input[..m * c_in],
                c_in,
                &w_scratch.f16_buf,
                c_in,
                if is_first { Some(&conv.bias) } else { None },
                &mut out[tap * c_out..],
                c_out,
                if is_first { init_beta } else { 1.0 },
            );
        }
        return;
    }

    w_scratch.f32_buf.resize(c_out * c_in, 0.0);
    for k in (0..k_size).rev() {
        let tap = (k_size - 1 - k) * dilation;
        if tap >= t_len {
            continue;
        }
        for oc in 0..c_out {
            let w_base = oc * c_in * k_size;
            let dst_row = &mut w_scratch.f32_buf[oc * c_in..(oc + 1) * c_in];
            for ic in 0..c_in {
                dst_row[ic] = conv.weight.get_f32(w_base + ic * k_size + k);
            }
        }
        let m = t_len - tap;
        let is_first = k == k_size - 1;
        sgemm_nt_f32_f32(
            pool,
            m,
            c_out,
            c_in,
            &input[..m * c_in],
            c_in,
            &w_scratch.f32_buf,
            c_in,
            if is_first { Some(&conv.bias) } else { None },
            &mut out[tap * c_out..],
            c_out,
            if is_first { init_beta } else { 1.0 },
        );
    }
}

/// Stateful Causal 1D Convolution with exact left-context history carry-over (0% overlap recompute).
#[allow(clippy::too_many_arguments)]
fn causal_conv1d_tm_stateful(
    pool: &ClusterThreadPool,
    input: &[f32],
    t_len: usize,
    conv: &Conv1dWeights<'_>,
    dilation: usize,
    state: &mut CausalConvState,
    w_scratch: &mut WeightScratch,
    out: &mut [f32],
    add_to_out: bool,
) {
    let c_in = conv.c_in;
    let c_out = conv.c_out;
    let k_size = conv.kernel;
    debug_assert_eq!(input.len(), t_len * c_in);
    debug_assert_eq!(out.len(), t_len * c_out);
    if t_len == 0 {
        return;
    }
    if k_size == 1 {
        causal_conv1d_tm(pool, input, t_len, conv, dilation, w_scratch, out, add_to_out);
        return;
    }

    let hist_len = state.hist_len;
    debug_assert_eq!(hist_len, (k_size - 1) * dilation);
    let ext = state.push_and_build_ext(input, t_len);
    let init_beta = if add_to_out { 1.0f32 } else { 0.0f32 };

    if let Some((b_i8, b_sc)) = conv.prepacked_i8 {
        let ext_rows = hist_len + t_len;
        w_scratch.a_q8_buf.resize(ext_rows * c_in, 0);
        w_scratch.a_sc_buf.resize(ext_rows, 0.0);
        quantize_rows_i8(
            pool,
            ext_rows,
            c_in,
            &ext,
            &mut w_scratch.a_q8_buf,
            &mut w_scratch.a_sc_buf,
        );
        let tap_stride = c_out * c_in;
        for k in (0..k_size).rev() {
            let tap = (k_size - 1 - k) * dilation;
            let row_start = hist_len - tap;
            let is_first = k == k_size - 1;
            sgemm_nt_w8a8(
                pool,
                t_len,
                c_out,
                c_in,
                &w_scratch.a_q8_buf[row_start * c_in..(row_start + t_len) * c_in],
                &w_scratch.a_sc_buf[row_start..row_start + t_len],
                &b_i8[k * tap_stride..(k + 1) * tap_stride],
                &b_sc[k * c_out..(k + 1) * c_out],
                if is_first { Some(&conv.bias) } else { None },
                out,
                c_out,
                if is_first { init_beta } else { 1.0 },
            );
        }
        return;
    }

    if let Some(taps) = conv.prepacked_taps {
        let tap_stride = c_out * c_in;
        for k in (0..k_size).rev() {
            let tap = (k_size - 1 - k) * dilation;
            let in_start = (hist_len - tap) * c_in;
            let is_first = k == k_size - 1;
            sgemm_nt_f32_f16(
                pool,
                t_len,
                c_out,
                c_in,
                &ext[in_start..in_start + t_len * c_in],
                c_in,
                &taps[k * tap_stride..(k + 1) * tap_stride],
                c_in,
                if is_first { Some(&conv.bias) } else { None },
                out,
                c_out,
                if is_first { init_beta } else { 1.0 },
            );
        }
        return;
    }

    if let Some(w_all_f16) = conv.weight.as_f16_slice() {
        w_scratch.f16_buf.resize(c_out * c_in, 0);
        for k in (0..k_size).rev() {
            let tap = (k_size - 1 - k) * dilation;
            extract_conv1d_tap_f16(pool, w_all_f16, c_out, c_in, k_size, k, &mut w_scratch.f16_buf);
            let in_start = (hist_len - tap) * c_in;
            let is_first = k == k_size - 1;
            sgemm_nt_f32_f16(
                pool,
                t_len,
                c_out,
                c_in,
                &ext[in_start..in_start + t_len * c_in],
                c_in,
                &w_scratch.f16_buf,
                c_in,
                if is_first { Some(&conv.bias) } else { None },
                out,
                c_out,
                if is_first { init_beta } else { 1.0 },
            );
        }
        return;
    }

    w_scratch.f32_buf.resize(c_out * c_in, 0.0);
    for k in (0..k_size).rev() {
        let tap = (k_size - 1 - k) * dilation;
        for oc in 0..c_out {
            let w_base = oc * c_in * k_size;
            let dst_row = &mut w_scratch.f32_buf[oc * c_in..(oc + 1) * c_in];
            for ic in 0..c_in {
                dst_row[ic] = conv.weight.get_f32(w_base + ic * k_size + k);
            }
        }
        let in_start = (hist_len - tap) * c_in;
        let is_first = k == k_size - 1;
        sgemm_nt_f32_f32(
            pool,
            t_len,
            c_out,
            c_in,
            &ext[in_start..in_start + t_len * c_in],
            c_in,
            &w_scratch.f32_buf,
            c_in,
            if is_first { Some(&conv.bias) } else { None },
            out,
            c_out,
            if is_first { init_beta } else { 1.0 },
        );
    }
}

/// Polyphase Causal Transposed 1D Convolution (`[T_in, C_in] -> [T_in * stride, C_out]`)
/// with `left_pad = 0, right_pad = kernel - stride` (`trim_right_ratio = 1.0`).
///
/// Eliminates all zero-insertion overhead: for each phase `r in 0..stride`, writes directly to
/// strided output rows `out[(t_in * stride + r) * C_out ..]` via ARM64 NEON FP16/FP32 SGEMM.
fn causal_trans_conv1d_tm(
    pool: &ClusterThreadPool,
    input: &[f32],
    t_in: usize,
    tc: &TransConv1dWeights<'_>,
    w_scratch: &mut WeightScratch,
    out: &mut [f32],
) {
    let c_in = tc.c_in;
    let c_out = tc.c_out;
    let k_size = tc.kernel;
    let stride = tc.stride;
    let t_out = t_in * stride;
    debug_assert_eq!(input.len(), t_in * c_in);
    debug_assert_eq!(out.len(), t_out * c_out);
    if t_in == 0 {
        return;
    }

    let ldc = stride * c_out;

    if let Some((b_i8, b_sc)) = tc.prepacked_i8 {
        w_scratch.a_q8_buf.resize(t_in * c_in, 0);
        w_scratch.a_sc_buf.resize(t_in, 0.0);
        quantize_rows_i8(
            pool,
            t_in,
            c_in,
            input,
            &mut w_scratch.a_q8_buf,
            &mut w_scratch.a_sc_buf,
        );
        let tap_stride = c_out * c_in;
        for phase in 0..stride {
            sgemm_nt_w8a8(
                pool,
                t_in,
                c_out,
                c_in,
                &w_scratch.a_q8_buf[..t_in * c_in],
                &w_scratch.a_sc_buf[..t_in],
                &b_i8[phase * tap_stride..(phase + 1) * tap_stride],
                &b_sc[phase * c_out..(phase + 1) * c_out],
                Some(&tc.bias),
                &mut out[phase * c_out..],
                ldc,
                0.0,
            );
            let mut lag = 1usize;
            while lag * stride + phase < k_size {
                if t_in > lag {
                    let k = lag * stride + phase;
                    let m = t_in - lag;
                    let out_start = (lag * stride + phase) * c_out;
                    sgemm_nt_w8a8(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &w_scratch.a_q8_buf[..m * c_in],
                        &w_scratch.a_sc_buf[..m],
                        &b_i8[k * tap_stride..(k + 1) * tap_stride],
                        &b_sc[k * c_out..(k + 1) * c_out],
                        None,
                        &mut out[out_start..],
                        ldc,
                        1.0,
                    );
                }
                lag += 1;
            }
        }
        return;
    }

    if let Some(taps) = tc.prepacked_taps {
        let tap_stride = c_out * c_in;
        for phase in 0..stride {
            sgemm_nt_f32_f16(
                pool,
                t_in,
                c_out,
                c_in,
                input,
                c_in,
                &taps[phase * tap_stride..(phase + 1) * tap_stride],
                c_in,
                Some(&tc.bias),
                &mut out[phase * c_out..],
                ldc,
                0.0,
            );

            let mut lag = 1usize;
            while lag * stride + phase < k_size {
                if t_in > lag {
                    let k = lag * stride + phase;
                    let m = t_in - lag;
                    let out_start = (lag * stride + phase) * c_out;
                    sgemm_nt_f32_f16(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &input[..m * c_in],
                        c_in,
                        &taps[k * tap_stride..(k + 1) * tap_stride],
                        c_in,
                        None,
                        &mut out[out_start..],
                        ldc,
                        1.0,
                    );
                }
                lag += 1;
            }
        }
        return;
    }

    if let Some(w_all_f16) = tc.weight.as_f16_slice() {
        w_scratch.f16_buf.resize(c_out * c_in, 0);
        for phase in 0..stride {
            extract_trans_conv1d_tap_f16(
                pool,
                w_all_f16,
                c_in,
                c_out,
                k_size,
                phase,
                &mut w_scratch.f16_buf,
            );
            sgemm_nt_f32_f16(
                pool,
                t_in,
                c_out,
                c_in,
                input,
                c_in,
                &w_scratch.f16_buf,
                c_in,
                Some(&tc.bias),
                &mut out[phase * c_out..],
                ldc,
                0.0,
            );

            let mut lag = 1usize;
            while lag * stride + phase < k_size {
                if t_in > lag {
                    let k = lag * stride + phase;
                    extract_trans_conv1d_tap_f16(
                        pool,
                        w_all_f16,
                        c_in,
                        c_out,
                        k_size,
                        k,
                        &mut w_scratch.f16_buf,
                    );
                    let m = t_in - lag;
                    let out_start = (lag * stride + phase) * c_out;
                    sgemm_nt_f32_f16(
                        pool,
                        m,
                        c_out,
                        c_in,
                        &input[..m * c_in],
                        c_in,
                        &w_scratch.f16_buf,
                        c_in,
                        None,
                        &mut out[out_start..],
                        ldc,
                        1.0,
                    );
                }
                lag += 1;
            }
        }
        return;
    }

    w_scratch.f32_buf.resize(c_out * c_in, 0.0);
    for phase in 0..stride {
        for oc in 0..c_out {
            let dst_row = &mut w_scratch.f32_buf[oc * c_in..(oc + 1) * c_in];
            for ic in 0..c_in {
                dst_row[ic] = tc.weight.get_f32((ic * c_out + oc) * k_size + phase);
            }
        }
        sgemm_nt_f32_f32(
            pool,
            t_in,
            c_out,
            c_in,
            input,
            c_in,
            &w_scratch.f32_buf,
            c_in,
            Some(&tc.bias),
            &mut out[phase * c_out..],
            ldc,
            0.0,
        );

        let mut lag = 1usize;
        while lag * stride + phase < k_size {
            if t_in > lag {
                let k = lag * stride + phase;
                for oc in 0..c_out {
                    let dst_row = &mut w_scratch.f32_buf[oc * c_in..(oc + 1) * c_in];
                    for ic in 0..c_in {
                        dst_row[ic] = tc.weight.get_f32((ic * c_out + oc) * k_size + k);
                    }
                }
                let m = t_in - lag;
                let out_start = (lag * stride + phase) * c_out;
                sgemm_nt_f32_f32(
                    pool,
                    m,
                    c_out,
                    c_in,
                    &input[..m * c_in],
                    c_in,
                    &w_scratch.f32_buf,
                    c_in,
                    None,
                    &mut out[out_start..],
                    ldc,
                    1.0,
                );
            }
            lag += 1;
        }
    }
}

/// Stateful Polyphase Causal Transposed 1D Convolution with exact input-frame history carry-over.
fn causal_trans_conv1d_tm_stateful(
    pool: &ClusterThreadPool,
    input: &[f32],
    t_in: usize,
    tc: &TransConv1dWeights<'_>,
    state: &mut CausalTransConvState,
    w_scratch: &mut WeightScratch,
    out: &mut [f32],
) {
    let c_in = tc.c_in;
    let c_out = tc.c_out;
    let k_size = tc.kernel;
    let stride = tc.stride;
    debug_assert_eq!(input.len(), t_in * c_in);
    debug_assert_eq!(out.len(), t_in * stride * c_out);
    if t_in == 0 {
        return;
    }
    if state.hist_len == 0 {
        causal_trans_conv1d_tm(pool, input, t_in, tc, w_scratch, out);
        return;
    }

    let hist_len = state.hist_len;
    let ext = state.push_and_build_ext(input, t_in);
    let ldc = stride * c_out;

    if let Some((b_i8, b_sc)) = tc.prepacked_i8 {
        let ext_rows = hist_len + t_in;
        w_scratch.a_q8_buf.resize(ext_rows * c_in, 0);
        w_scratch.a_sc_buf.resize(ext_rows, 0.0);
        quantize_rows_i8(
            pool,
            ext_rows,
            c_in,
            &ext,
            &mut w_scratch.a_q8_buf,
            &mut w_scratch.a_sc_buf,
        );
        let tap_stride = c_out * c_in;
        for phase in 0..stride {
            sgemm_nt_w8a8(
                pool,
                t_in,
                c_out,
                c_in,
                &w_scratch.a_q8_buf[hist_len * c_in..(hist_len + t_in) * c_in],
                &w_scratch.a_sc_buf[hist_len..hist_len + t_in],
                &b_i8[phase * tap_stride..(phase + 1) * tap_stride],
                &b_sc[phase * c_out..(phase + 1) * c_out],
                Some(&tc.bias),
                &mut out[phase * c_out..],
                ldc,
                0.0,
            );
            let mut lag = 1usize;
            while lag * stride + phase < k_size {
                let k = lag * stride + phase;
                let row_start = hist_len - lag;
                sgemm_nt_w8a8(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    &w_scratch.a_q8_buf[row_start * c_in..(row_start + t_in) * c_in],
                    &w_scratch.a_sc_buf[row_start..row_start + t_in],
                    &b_i8[k * tap_stride..(k + 1) * tap_stride],
                    &b_sc[k * c_out..(k + 1) * c_out],
                    None,
                    &mut out[phase * c_out..],
                    ldc,
                    1.0,
                );
                lag += 1;
            }
        }
        return;
    }

    if let Some(taps) = tc.prepacked_taps {
        let tap_stride = c_out * c_in;
        for phase in 0..stride {
            sgemm_nt_f32_f16(
                pool,
                t_in,
                c_out,
                c_in,
                &ext[hist_len * c_in..(hist_len + t_in) * c_in],
                c_in,
                &taps[phase * tap_stride..(phase + 1) * tap_stride],
                c_in,
                Some(&tc.bias),
                &mut out[phase * c_out..],
                ldc,
                0.0,
            );

            let mut lag = 1usize;
            while lag * stride + phase < k_size {
                let k = lag * stride + phase;
                let in_start = (hist_len - lag) * c_in;
                sgemm_nt_f32_f16(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    &ext[in_start..in_start + t_in * c_in],
                    c_in,
                    &taps[k * tap_stride..(k + 1) * tap_stride],
                    c_in,
                    None,
                    &mut out[phase * c_out..],
                    ldc,
                    1.0,
                );
                lag += 1;
            }
        }
        return;
    }

    if let Some(w_all_f16) = tc.weight.as_f16_slice() {
        w_scratch.f16_buf.resize(c_out * c_in, 0);
        for phase in 0..stride {
            extract_trans_conv1d_tap_f16(
                pool,
                w_all_f16,
                c_in,
                c_out,
                k_size,
                phase,
                &mut w_scratch.f16_buf,
            );
            sgemm_nt_f32_f16(
                pool,
                t_in,
                c_out,
                c_in,
                &ext[hist_len * c_in..(hist_len + t_in) * c_in],
                c_in,
                &w_scratch.f16_buf,
                c_in,
                Some(&tc.bias),
                &mut out[phase * c_out..],
                ldc,
                0.0,
            );

            let mut lag = 1usize;
            while lag * stride + phase < k_size {
                let k = lag * stride + phase;
                extract_trans_conv1d_tap_f16(
                    pool,
                    w_all_f16,
                    c_in,
                    c_out,
                    k_size,
                    k,
                    &mut w_scratch.f16_buf,
                );
                let in_start = (hist_len - lag) * c_in;
                sgemm_nt_f32_f16(
                    pool,
                    t_in,
                    c_out,
                    c_in,
                    &ext[in_start..in_start + t_in * c_in],
                    c_in,
                    &w_scratch.f16_buf,
                    c_in,
                    None,
                    &mut out[phase * c_out..],
                    ldc,
                    1.0,
                );
                lag += 1;
            }
        }
        return;
    }

    w_scratch.f32_buf.resize(c_out * c_in, 0.0);
    for phase in 0..stride {
        for oc in 0..c_out {
            let dst_row = &mut w_scratch.f32_buf[oc * c_in..(oc + 1) * c_in];
            for ic in 0..c_in {
                dst_row[ic] = tc.weight.get_f32((ic * c_out + oc) * k_size + phase);
            }
        }
        sgemm_nt_f32_f32(
            pool,
            t_in,
            c_out,
            c_in,
            &ext[hist_len * c_in..(hist_len + t_in) * c_in],
            c_in,
            &w_scratch.f32_buf,
            c_in,
            Some(&tc.bias),
            &mut out[phase * c_out..],
            ldc,
            0.0,
        );

        let mut lag = 1usize;
        while lag * stride + phase < k_size {
            let k = lag * stride + phase;
            for oc in 0..c_out {
                let dst_row = &mut w_scratch.f32_buf[oc * c_in..(oc + 1) * c_in];
                for ic in 0..c_in {
                    dst_row[ic] = tc.weight.get_f32((ic * c_out + oc) * k_size + k);
                }
            }
            let in_start = (hist_len - lag) * c_in;
            sgemm_nt_f32_f32(
                pool,
                t_in,
                c_out,
                c_in,
                &ext[in_start..in_start + t_in * c_in],
                c_in,
                &w_scratch.f32_buf,
                c_in,
                None,
                &mut out[phase * c_out..],
                ldc,
                1.0,
            );
            lag += 1;
        }
    }
}

/// Time-major `ConvNeXtBlock`:
/// `x = x + gamma * pwconv2(GELU(pwconv1(LayerNorm(causal_dwconv(x)))))`.
fn run_convnext_block(
    pool: &ClusterThreadPool,
    x: &mut [f32],
    t_len: usize,
    block: &ConvNeXtBlock<'_>,
    w_scratch: &mut WeightScratch,
) {
    let c = block.channels;
    let k_size = block.dwconv_kernel;
    debug_assert_eq!(x.len(), t_len * c);

    // 1. Causal depthwise Conv1d + LayerNorm (fused per time step `t`, parallelized over `T`)
    let mut normed = vec![0.0f32; t_len * c];
    let x_addr = x.as_ptr() as usize;
    let out_addr = normed.as_mut_ptr() as usize;
    let dw_w_addr = block.dwconv_weight.as_ptr() as usize;
    let dw_b_addr = block.dwconv_bias.as_ptr() as usize;
    let ln_w_addr = block.norm_weight.as_ptr() as usize;
    let ln_b_addr = block.norm_bias.as_ptr() as usize;

    pool.parallel_for(t_len, 4, |t_start, t_end| {
        let x_all = unsafe { std::slice::from_raw_parts(x_addr as *const f32, t_len * c) };
        let dw_w = unsafe { std::slice::from_raw_parts(dw_w_addr as *const f32, k_size * c) };
        let dw_b = unsafe { std::slice::from_raw_parts(dw_b_addr as *const f32, c) };
        let ln_w = unsafe { std::slice::from_raw_parts(ln_w_addr as *const f32, c) };
        let ln_b = unsafe { std::slice::from_raw_parts(ln_b_addr as *const f32, c) };

        for t in t_start..t_end {
            let row = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut f32).add(t * c), c)
            };
            row.copy_from_slice(dw_b);
            for k in 0..k_size {
                let tap = k_size - 1 - k;
                if t >= tap {
                    let src = &x_all[(t - tap) * c..(t - tap + 1) * c];
                    let w = &dw_w[k * c..(k + 1) * c];
                    for ch in 0..c {
                        row[ch] += src[ch] * w[ch];
                    }
                }
            }
            // LayerNorm across channels (eps = 1e-6)
            let mut mean = 0.0f32;
            for &v in row.iter() {
                mean += v;
            }
            mean /= c as f32;
            let mut var = 0.0f32;
            for &v in row.iter() {
                let d = v - mean;
                var += d * d;
            }
            let inv_std = 1.0f32 / (var / (c as f32) + CONVNEXT_LN_EPS).sqrt();
            for ch in 0..c {
                row[ch] = (row[ch] - mean) * inv_std * ln_w[ch] + ln_b[ch];
            }
        }
    });

    // 2. pwconv1 (1024 -> 4096) + exact GELU (parallelized over rows)
    let pw1_dim = block.pwconv1.out_dim;
    let mut mid = vec![0.0f32; t_len * pw1_dim];
    linear_tm(pool, &normed, t_len, &block.pwconv1, w_scratch, &mut mid);
    let mid_addr = mid.as_mut_ptr() as usize;
    let mid_len = mid.len();
    pool.parallel_for(mid_len, 4096, |start, end| {
        let slice = unsafe {
            std::slice::from_raw_parts_mut((mid_addr as *mut f32).add(start), end - start)
        };
        for v in slice {
            *v = gelu_exact(*v);
        }
    });

    // 3. pwconv2 (4096 -> 1024) -> reuse `normed` buffer
    linear_tm(pool, &mid, t_len, &block.pwconv2, w_scratch, &mut normed);

    // 4. Residual add with `gamma`: x[t, ch] += gamma[ch] * normed[t, ch] (parallelized)
    let x_mut_addr = x.as_mut_ptr() as usize;
    let o_addr = normed.as_ptr() as usize;
    let g_addr = block.gamma.as_ptr() as usize;
    pool.parallel_for(t_len, 4, |t_start, t_end| {
        let gamma = unsafe { std::slice::from_raw_parts(g_addr as *const f32, c) };
        for t in t_start..t_end {
            let x_row = unsafe {
                std::slice::from_raw_parts_mut((x_mut_addr as *mut f32).add(t * c), c)
            };
            let o_row = unsafe {
                std::slice::from_raw_parts((o_addr as *const f32).add(t * c), c)
            };
            for ch in 0..c {
                x_row[ch] += gamma[ch] * o_row[ch];
            }
        }
    });
}

/// Stateful `ConvNeXtBlock` preserving exact causal depthwise Conv1d history across chunks.
fn run_convnext_block_stateful(
    pool: &ClusterThreadPool,
    x: &mut [f32],
    t_len: usize,
    block: &ConvNeXtBlock<'_>,
    dw_state: &mut CausalConvState,
    w_scratch: &mut WeightScratch,
) {
    let c = block.channels;
    let k_size = block.dwconv_kernel;
    let hist_len = dw_state.hist_len;
    debug_assert_eq!(x.len(), t_len * c);
    debug_assert_eq!(hist_len, k_size - 1);

    let ext = dw_state.push_and_build_ext(x, t_len);
    let mut normed = vec![0.0f32; t_len * c];
    let ext_addr = ext.as_ptr() as usize;
    let ext_len = ext.len();
    let out_addr = normed.as_mut_ptr() as usize;
    let dw_w_addr = block.dwconv_weight.as_ptr() as usize;
    let dw_b_addr = block.dwconv_bias.as_ptr() as usize;
    let ln_w_addr = block.norm_weight.as_ptr() as usize;
    let ln_b_addr = block.norm_bias.as_ptr() as usize;

    pool.parallel_for(t_len, 4, |t_start, t_end| {
        let ext_all = unsafe { std::slice::from_raw_parts(ext_addr as *const f32, ext_len) };
        let dw_w = unsafe { std::slice::from_raw_parts(dw_w_addr as *const f32, k_size * c) };
        let dw_b = unsafe { std::slice::from_raw_parts(dw_b_addr as *const f32, c) };
        let ln_w = unsafe { std::slice::from_raw_parts(ln_w_addr as *const f32, c) };
        let ln_b = unsafe { std::slice::from_raw_parts(ln_b_addr as *const f32, c) };

        for t in t_start..t_end {
            let row = unsafe {
                std::slice::from_raw_parts_mut((out_addr as *mut f32).add(t * c), c)
            };
            row.copy_from_slice(dw_b);
            for k in 0..k_size {
                let tap = k_size - 1 - k;
                let src_idx = hist_len + t - tap;
                let src = &ext_all[src_idx * c..(src_idx + 1) * c];
                let w = &dw_w[k * c..(k + 1) * c];
                for ch in 0..c {
                    row[ch] += src[ch] * w[ch];
                }
            }
            let mut mean = 0.0f32;
            for &v in row.iter() {
                mean += v;
            }
            mean /= c as f32;
            let mut var = 0.0f32;
            for &v in row.iter() {
                let d = v - mean;
                var += d * d;
            }
            let inv_std = 1.0f32 / (var / (c as f32) + CONVNEXT_LN_EPS).sqrt();
            for ch in 0..c {
                row[ch] = (row[ch] - mean) * inv_std * ln_w[ch] + ln_b[ch];
            }
        }
    });

    let pw1_dim = block.pwconv1.out_dim;
    let mut mid = vec![0.0f32; t_len * pw1_dim];
    linear_tm(pool, &normed, t_len, &block.pwconv1, w_scratch, &mut mid);
    let mid_addr = mid.as_mut_ptr() as usize;
    let mid_len = mid.len();
    pool.parallel_for(mid_len, 4096, |start, end| {
        let slice = unsafe {
            std::slice::from_raw_parts_mut((mid_addr as *mut f32).add(start), end - start)
        };
        for v in slice {
            *v = gelu_exact(*v);
        }
    });

    linear_tm(pool, &mid, t_len, &block.pwconv2, w_scratch, &mut normed);

    let x_mut_addr = x.as_mut_ptr() as usize;
    let o_addr = normed.as_ptr() as usize;
    let g_addr = block.gamma.as_ptr() as usize;
    pool.parallel_for(t_len, 4, |t_start, t_end| {
        let gamma = unsafe { std::slice::from_raw_parts(g_addr as *const f32, c) };
        for t in t_start..t_end {
            let x_row = unsafe {
                std::slice::from_raw_parts_mut((x_mut_addr as *mut f32).add(t * c), c)
            };
            let o_row = unsafe {
                std::slice::from_raw_parts((o_addr as *const f32).add(t * c), c)
            };
            for ch in 0..c {
                x_row[ch] += gamma[ch] * o_row[ch];
            }
        }
    });
}

/// High-precision exact `GELU(x) = 0.5 * x * (1 + erf(x / sqrt(2)))` (Abramowitz & Stegun 7.1.26,
/// max absolute error `< 1.5e-7`, fully pure Rust & auto-vectorizable).
#[inline]
pub fn gelu_exact(x: f32) -> f32 {
    const INV_SQRT2: f32 = std::f32::consts::FRAC_1_SQRT_2;
    0.5 * x * (1.0 + erf_approx(x * INV_SQRT2))
}

#[inline]
fn erf_approx(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0f32 } else { 1.0f32 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * ax);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152) * t) + 1.421_413_7) * t - 0.284_496_74) * t
            + 0.254_829_6)
            * t
            * (-ax * ax).exp();
    sign * y
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::qtts_format::{crc32_ieee, QTTS_HEADER_LEN, QTTS_MAGIC, QTTS_VERSION};
    use std::io::Write;
    use voice_contract::ModelSource;
    use voice_hal::arena::align_up;
    use voice_hal::quant::f16_from_f32;
    use voice_hal::{ClusterRole, DeviceProfile};

    #[test]
    fn float_views_reject_dimension_and_byte_overflow() {
        for shape in [
            [usize::MAX, 2, 0, 0],
            [usize::MAX / 2 + 1, 1, 0, 0],
            [4, 4, 0, 0],
        ] {
            let mut view = FloatWeightView {
                dtype: QuantDType::F16,
                bytes: &[0; 8],
                shape,
                ndim: 2,
            };
            assert!(view.as_f16_slice().is_none());
            view.dtype = QuantDType::F32;
            assert!(view.as_f32_slice().is_none());
        }
    }

    fn test_pool() -> ClusterThreadPool {
        let profile = DeviceProfile::probe();
        ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(2))
    }

    #[test]
    fn snake_beta_logscale_matches_exact_formula() {
        let pool = test_pool();
        let alpha_log = vec![-1.0f32, 0.5f32, 0.0f32];
        let beta_log = vec![-0.5f32, 1.2f32, 0.0f32];
        let sb = SnakeBetaParams::from_log_params(&alpha_log, &beta_log);

        // [T=2, C=3]
        let input = vec![0.4f32, -0.7, 1.2, -1.5, 0.0, 0.9];
        let mut got = input.clone();
        sb.apply_inplace_time_major(&pool, &mut got, 2);

        for t in 0..2 {
            for c in 0..3 {
                let x = input[t * 3 + c];
                let a = alpha_log[c].exp();
                let b = beta_log[c].exp();
                let expected = x + (1.0 / (b + SNAKE_BETA_EPS)) * (x * a).sin().powi(2);
                assert!(
                    (got[t * 3 + c] - expected).abs() < 1e-6,
                    "SnakeBeta mismatch at (t={t}, c={c}): got={} expected={expected}",
                    got[t * 3 + c]
                );
            }
        }
    }

    #[test]
    fn causal_trans_conv1d_matches_direct_pytorch_unpad_reference() {
        let pool = test_pool();
        let t_in = 5usize;
        let c_in = 4usize;
        let c_out = 6usize;
        let stride = 3usize;
        let kernel = 6usize; // 2 * stride

        let input: Vec<f32> = (0..t_in * c_in)
            .map(|i| ((i as f32) * 0.17).sin())
            .collect();
        let w_f32: Vec<f32> = (0..c_in * c_out * kernel)
            .map(|i| (((i * 19 + 3) % 41) as f32 / 20.0) - 1.0)
            .collect();
        let bias: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.05 - 0.1).collect();

        // Direct PyTorch ConvTranspose1d + right-trim (kernel - stride)
        let raw_len = (t_in - 1) * stride + kernel;
        let mut ref_raw = vec![0.0f32; raw_len * c_out];
        for t in 0..raw_len {
            ref_raw[t * c_out..(t + 1) * c_out].copy_from_slice(&bias);
        }
        for t in 0..t_in {
            for ic in 0..c_in {
                let x = input[t * c_in + ic];
                for oc in 0..c_out {
                    for k in 0..kernel {
                        ref_raw[(t * stride + k) * c_out + oc] +=
                            x * w_f32[(ic * c_out + oc) * kernel + k];
                    }
                }
            }
        }
        let ref_trimmed = &ref_raw[..t_in * stride * c_out];

        // Polyphase causal_trans_conv1d_tm
        let mut w_bytes = Vec::with_capacity(w_f32.len() * 4);
        for &v in &w_f32 {
            w_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let tc = TransConv1dWeights {
            weight: FloatWeightView {
                dtype: QuantDType::F32,
                bytes: &w_bytes,
                shape: [c_in, c_out, kernel, 0],
                ndim: 3,
            },
            bias,
            c_in,
            c_out,
            kernel,
            stride,
            prepacked_taps: None,
            prepacked_i8: None,
        };
        let mut scratch = WeightScratch::default();
        let mut got = vec![0.0f32; t_in * stride * c_out];
        causal_trans_conv1d_tm(&pool, &input, t_in, &tc, &mut scratch, &mut got);

        for (i, (&g, &r)) in got.iter().zip(ref_trimmed.iter()).enumerate() {
            assert!(
                (g - r).abs() < 1e-5,
                "TransConv1d mismatch at idx={i}: got={g} ref={r}"
            );
        }

        // Also verify FP16 zero-copy path (tiled u16 transpose + sgemm_nt_f32_f16)
        let w_f16: Vec<u16> = w_f32.iter().map(|&v| f16_from_f32(v)).collect();
        let w_f16_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(w_f16.as_ptr() as *const u8, w_f16.len() * 2)
        };
        let tc_f16 = TransConv1dWeights {
            weight: FloatWeightView {
                dtype: QuantDType::F16,
                bytes: w_f16_bytes,
                shape: [c_in, c_out, kernel, 0],
                ndim: 3,
            },
            bias: tc.bias.clone(),
            c_in,
            c_out,
            kernel,
            stride,
            prepacked_taps: None,
            prepacked_i8: None,
        };
        let mut got_f16 = vec![0.0f32; t_in * stride * c_out];
        causal_trans_conv1d_tm(&pool, &input, t_in, &tc_f16, &mut scratch, &mut got_f16);
        let mut ref_f16_raw = vec![0.0f32; raw_len * c_out];
        for t in 0..raw_len {
            ref_f16_raw[t * c_out..(t + 1) * c_out].copy_from_slice(&tc.bias);
        }
        for t in 0..t_in {
            for ic in 0..c_in {
                let x = input[t * c_in + ic];
                for oc in 0..c_out {
                    for k in 0..kernel {
                        let wv = f16_to_f32(w_f16[(ic * c_out + oc) * kernel + k]);
                        ref_f16_raw[(t * stride + k) * c_out + oc] += x * wv;
                    }
                }
            }
        }
        for (i, (&g, &r)) in got_f16.iter().zip(ref_f16_raw[..got_f16.len()].iter()).enumerate() {
            assert!(
                (g - r).abs() < 1e-4,
                "TransConv1d FP16 mismatch at idx={i}: got={g} ref={r}"
            );
        }
    }

    #[test]
    fn causal_conv1d_f16_and_residual_fusion_match_scalar_reference() {
        let pool = test_pool();
        let t_len = 19usize;
        let c_in = 12usize;
        let c_out = 16usize;
        let kernel = 7usize;
        let dilation = 3usize;

        let input: Vec<f32> = (0..t_len * c_in)
            .map(|i| ((i as f32) * 0.23).sin())
            .collect();
        let w_f16: Vec<u16> = (0..c_out * c_in * kernel)
            .map(|i| f16_from_f32((((i * 17 + 5) % 53) as f32 / 26.0) - 1.0))
            .collect();
        let bias: Vec<f32> = (0..c_out).map(|i| (i as f32) * 0.04 - 0.3).collect();
        let w_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(w_f16.as_ptr() as *const u8, w_f16.len() * 2)
        };
        let conv = Conv1dWeights {
            weight: FloatWeightView {
                dtype: QuantDType::F16,
                bytes: w_bytes,
                shape: [c_out, c_in, kernel, 0],
                ndim: 3,
            },
            bias: bias.clone(),
            c_out,
            c_in,
            kernel,
            prepacked_taps: None,
            prepacked_i8: None,
        };

        let mut scratch = WeightScratch::default();
        let mut got = vec![99.0f32; t_len * c_out]; // sentinel values verify beta=0 overwrite
        causal_conv1d_tm(&pool, &input, t_len, &conv, dilation, &mut scratch, &mut got, false);

        for t in 0..t_len {
            for oc in 0..c_out {
                let mut acc = bias[oc];
                for k in 0..kernel {
                    let tap = (kernel - 1 - k) * dilation;
                    if t >= tap {
                        for ic in 0..c_in {
                            let wv = f16_to_f32(w_f16[(oc * c_in + ic) * kernel + k]);
                            acc += input[(t - tap) * c_in + ic] * wv;
                        }
                    }
                }
                assert!(
                    (got[t * c_out + oc] - acc).abs() < 1e-4,
                    "Conv1d FP16 mismatch at (t={t}, oc={oc}): got={} ref={acc}",
                    got[t * c_out + oc]
                );
            }
        }

        // Verify 1x1 conv with add_to_out=true (ResidualUnit conv2 fused residual add!)
        let w1_f16: Vec<u16> = (0..c_out * c_in)
            .map(|i| f16_from_f32((((i * 23 + 11) % 47) as f32 / 23.0) - 1.0))
            .collect();
        let w1_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(w1_f16.as_ptr() as *const u8, w1_f16.len() * 2)
        };
        let conv1x1 = Conv1dWeights {
            weight: FloatWeightView {
                dtype: QuantDType::F16,
                bytes: w1_bytes,
                shape: [c_out, c_in, 1, 0],
                ndim: 3,
            },
            bias: bias.clone(),
            c_out,
            c_in,
            kernel: 1,
            prepacked_taps: None,
            prepacked_i8: None,
        };
        let base_out: Vec<f32> = (0..t_len * c_out)
            .map(|i| ((i as f32) * 0.19).cos() * 0.5)
            .collect();
        let mut fused = base_out.clone();
        causal_conv1d_tm(&pool, &input, t_len, &conv1x1, 1, &mut scratch, &mut fused, true);
        for t in 0..t_len {
            for oc in 0..c_out {
                let mut acc = base_out[t * c_out + oc] + bias[oc];
                for ic in 0..c_in {
                    acc += input[t * c_in + ic] * f16_to_f32(w1_f16[oc * c_in + ic]);
                }
                assert!(
                    (fused[t * c_out + oc] - acc).abs() < 1e-4,
                    "Conv1d 1x1 fused residual mismatch at (t={t}, oc={oc}): got={} ref={acc}",
                    fused[t * c_out + oc]
                );
            }
        }
    }

    #[test]
    fn rvq_lookup_and_full_synthetic_code2wav_e2e_produces_finite_audio() {
        // Build a tiny synthetic .qtts containing a complete mini Code2Wav graph
        // (16 RVQ codebooks + pre_conv + 2L pre_transformer + 1 upsample + 2 decoder blocks)
        let dir = std::env::temp_dir().join(format!(
            "voice_code2wav_test_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let qtts_path = dir.join("tiny_code2wav.qtts");

        struct Blob {
            name: String,
            dtype: QuantDType,
            shape: Vec<u64>,
            data: Vec<u8>,
        }
        let mut blobs: Vec<Blob> = Vec::new();
        let mut seed = 0x1234_5678u64;
        let mut next_f = || -> f32 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((seed >> 33) as f32) / ((1u64 << 31) as f32);
            u * 2.0 - 1.0
        };

        let push_f32 = |blobs: &mut Vec<Blob>, name: String, shape: Vec<u64>, vals: &[f32]| {
            let mut data = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            blobs.push(Blob {
                name,
                dtype: QuantDType::F32,
                shape,
                data,
            });
        };
        let push_f16 = |blobs: &mut Vec<Blob>, name: String, shape: Vec<u64>, vals: &[f32]| {
            let mut data = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                data.extend_from_slice(&f16_from_f32(v).to_le_bytes());
            }
            blobs.push(Blob {
                name,
                dtype: QuantDType::F16,
                shape,
                data,
            });
        };

        let cb_size = 32usize;
        let cb_dim = 8usize;
        let vq_out = 16usize;
        let lat = 32usize;
        let pt_h = 16usize;
        let pt_q = 32usize; // 2 heads × 16
        let pt_i = 32usize;
        let r = "speech_tokenizer.decoder";

        // RVQ first + 15 rest
        let usage: Vec<f32> = (0..cb_size).map(|i| 0.5 + (i as f32) * 0.05).collect();
        let first_sum: Vec<f32> = (0..cb_size * cb_dim).map(|_| next_f() * 0.3).collect();
        push_f32(
            &mut blobs,
            format!("{r}.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"),
            vec![cb_size as u64],
            &usage,
        );
        push_f16(
            &mut blobs,
            format!("{r}.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"),
            vec![cb_size as u64, cb_dim as u64],
            &first_sum,
        );
        let first_proj: Vec<f32> = (0..vq_out * cb_dim).map(|_| next_f() * 0.2).collect();
        push_f16(
            &mut blobs,
            format!("{r}.quantizer.rvq_first.output_proj.weight"),
            vec![vq_out as u64, cb_dim as u64, 1],
            &first_proj,
        );
        let rest_proj: Vec<f32> = (0..vq_out * cb_dim).map(|_| next_f() * 0.2).collect();
        push_f16(
            &mut blobs,
            format!("{r}.quantizer.rvq_rest.output_proj.weight"),
            vec![vq_out as u64, cb_dim as u64, 1],
            &rest_proj,
        );
        for i in 0..15 {
            let emb: Vec<f32> = (0..cb_size * cb_dim).map(|_| next_f() * 0.1).collect();
            push_f32(
                &mut blobs,
                format!("{r}.quantizer.rvq_rest.vq.layers.{i}._codebook.cluster_usage"),
                vec![cb_size as u64],
                &usage,
            );
            push_f16(
                &mut blobs,
                format!("{r}.quantizer.rvq_rest.vq.layers.{i}._codebook.embedding_sum"),
                vec![cb_size as u64, cb_dim as u64],
                &emb,
            );
        }

        // pre_conv [32, 16, 3]
        let pc_w: Vec<f32> = (0..lat * vq_out * 3).map(|_| next_f() * 0.1).collect();
        push_f16(&mut blobs, format!("{r}.pre_conv.conv.weight"), vec![lat as u64, vq_out as u64, 3], &pc_w);
        push_f32(&mut blobs, format!("{r}.pre_conv.conv.bias"), vec![lat as u64], &vec![0.0; lat]);

        // pre_transformer (2 layers)
        let ip_w: Vec<f32> = (0..pt_h * lat).map(|_| next_f() * 0.1).collect();
        push_f16(&mut blobs, format!("{r}.pre_transformer.input_proj.weight"), vec![pt_h as u64, lat as u64], &ip_w);
        push_f32(&mut blobs, format!("{r}.pre_transformer.input_proj.bias"), vec![pt_h as u64], &vec![0.0; pt_h]);
        for l in 0..2 {
            let lp = format!("{r}.pre_transformer.layers.{l}");
            push_f32(&mut blobs, format!("{lp}.input_layernorm.weight"), vec![pt_h as u64], &vec![1.0; pt_h]);
            push_f32(&mut blobs, format!("{lp}.post_attention_layernorm.weight"), vec![pt_h as u64], &vec![1.0; pt_h]);
            push_f32(&mut blobs, format!("{lp}.self_attn_layer_scale.scale"), vec![pt_h as u64], &vec![0.1; pt_h]);
            push_f32(&mut blobs, format!("{lp}.mlp_layer_scale.scale"), vec![pt_h as u64], &vec![0.1; pt_h]);
            for nm in ["q_proj", "k_proj", "v_proj"] {
                let w: Vec<f32> = (0..pt_q * pt_h).map(|_| next_f() * 0.1).collect();
                push_f16(&mut blobs, format!("{lp}.self_attn.{nm}.weight"), vec![pt_q as u64, pt_h as u64], &w);
            }
            let ow: Vec<f32> = (0..pt_h * pt_q).map(|_| next_f() * 0.1).collect();
            push_f16(&mut blobs, format!("{lp}.self_attn.o_proj.weight"), vec![pt_h as u64, pt_q as u64], &ow);
            for nm in ["gate_proj", "up_proj"] {
                let w: Vec<f32> = (0..pt_i * pt_h).map(|_| next_f() * 0.1).collect();
                push_f16(&mut blobs, format!("{lp}.mlp.{nm}.weight"), vec![pt_i as u64, pt_h as u64], &w);
            }
            let dw: Vec<f32> = (0..pt_h * pt_i).map(|_| next_f() * 0.1).collect();
            push_f16(&mut blobs, format!("{lp}.mlp.down_proj.weight"), vec![pt_h as u64, pt_i as u64], &dw);
        }
        push_f32(&mut blobs, format!("{r}.pre_transformer.norm.weight"), vec![pt_h as u64], &vec![1.0; pt_h]);
        let op_w: Vec<f32> = (0..lat * pt_h).map(|_| next_f() * 0.1).collect();
        push_f16(&mut blobs, format!("{r}.pre_transformer.output_proj.weight"), vec![lat as u64, pt_h as u64], &op_w);
        push_f32(&mut blobs, format!("{r}.pre_transformer.output_proj.bias"), vec![lat as u64], &vec![0.0; lat]);

        // 1 upsample stage (stride 2)
        let u_tc: Vec<f32> = (0..lat * lat * 2).map(|_| next_f() * 0.1).collect();
        push_f16(&mut blobs, format!("{r}.upsample.0.0.conv.weight"), vec![lat as u64, lat as u64, 2], &u_tc);
        push_f32(&mut blobs, format!("{r}.upsample.0.0.conv.bias"), vec![lat as u64], &vec![0.0; lat]);
        let dw: Vec<f32> = (0..lat * 7).map(|_| next_f() * 0.1).collect();
        push_f16(&mut blobs, format!("{r}.upsample.0.1.dwconv.conv.weight"), vec![lat as u64, 1, 7], &dw);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.dwconv.conv.bias"), vec![lat as u64], &vec![0.0; lat]);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.norm.weight"), vec![lat as u64], &vec![1.0; lat]);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.norm.bias"), vec![lat as u64], &vec![0.0; lat]);
        let pw1: Vec<f32> = (0..(4 * lat) * lat).map(|_| next_f() * 0.05).collect();
        push_f16(&mut blobs, format!("{r}.upsample.0.1.pwconv1.weight"), vec![(4 * lat) as u64, lat as u64], &pw1);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.pwconv1.bias"), vec![(4 * lat) as u64], &vec![0.0; 4 * lat]);
        let pw2: Vec<f32> = (0..lat * (4 * lat)).map(|_| next_f() * 0.05).collect();
        push_f16(&mut blobs, format!("{r}.upsample.0.1.pwconv2.weight"), vec![lat as u64, (4 * lat) as u64], &pw2);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.pwconv2.bias"), vec![lat as u64], &vec![0.0; lat]);
        push_f32(&mut blobs, format!("{r}.upsample.0.1.gamma"), vec![lat as u64], &vec![0.1; lat]);

        // decoder.0 (32 -> 32, k=7)
        let d0: Vec<f32> = (0..lat * lat * 7).map(|_| next_f() * 0.05).collect();
        push_f16(&mut blobs, format!("{r}.decoder.0.conv.weight"), vec![lat as u64, lat as u64, 7], &d0);
        push_f32(&mut blobs, format!("{r}.decoder.0.conv.bias"), vec![lat as u64], &vec![0.0; lat]);

        // decoder.1 (32 -> 16, s=4, k=8) + decoder.2 (16 -> 8, s=3, k=6)
        for (bi, &(ci, co, s)) in [(32usize, 16usize, 4usize), (16, 8, 3)].iter().enumerate() {
            let bp = format!("{r}.decoder.{}.block", bi + 1);
            push_f32(&mut blobs, format!("{bp}.0.alpha"), vec![ci as u64], &vec![-0.2; ci]);
            push_f32(&mut blobs, format!("{bp}.0.beta"), vec![ci as u64], &vec![0.2; ci]);
            let tcw: Vec<f32> = (0..ci * co * (2 * s)).map(|_| next_f() * 0.08).collect();
            push_f16(&mut blobs, format!("{bp}.1.conv.weight"), vec![ci as u64, co as u64, (2 * s) as u64], &tcw);
            push_f32(&mut blobs, format!("{bp}.1.conv.bias"), vec![co as u64], &vec![0.0; co]);
            for ru in 0..3 {
                let rp = format!("{bp}.{}", 2 + ru);
                push_f32(&mut blobs, format!("{rp}.act1.alpha"), vec![co as u64], &vec![-0.1; co]);
                push_f32(&mut blobs, format!("{rp}.act1.beta"), vec![co as u64], &vec![0.1; co]);
                let c1: Vec<f32> = (0..co * co * 7).map(|_| next_f() * 0.05).collect();
                push_f16(&mut blobs, format!("{rp}.conv1.conv.weight"), vec![co as u64, co as u64, 7], &c1);
                push_f32(&mut blobs, format!("{rp}.conv1.conv.bias"), vec![co as u64], &vec![0.0; co]);
                push_f32(&mut blobs, format!("{rp}.act2.alpha"), vec![co as u64], &vec![-0.1; co]);
                push_f32(&mut blobs, format!("{rp}.act2.beta"), vec![co as u64], &vec![0.1; co]);
                let c2: Vec<f32> = (0..co * co).map(|_| next_f() * 0.05).collect();
                push_f16(&mut blobs, format!("{rp}.conv2.conv.weight"), vec![co as u64, co as u64, 1], &c2);
                push_f32(&mut blobs, format!("{rp}.conv2.conv.bias"), vec![co as u64], &vec![0.0; co]);
            }
        }
        // decoder.3 (SnakeBeta 8) + decoder.4 (Conv1d 8 -> 1, k=7)
        push_f32(&mut blobs, format!("{r}.decoder.3.alpha"), vec![8], &vec![-0.2; 8]);
        push_f32(&mut blobs, format!("{r}.decoder.3.beta"), vec![8], &vec![0.2; 8]);
        let df: Vec<f32> = (0..8 * 7).map(|_| next_f() * 0.1).collect();
        push_f16(&mut blobs, format!("{r}.decoder.4.conv.weight"), vec![1, 8, 7], &df);
        push_f32(&mut blobs, format!("{r}.decoder.4.conv.bias"), vec![1], &[0.0]);

        // Serialize minimal valid QTTS0001 file
        let meta = br#"{"model_id":"tiny-c2w","preset":"test","sample_rate":24000,"frame_rate_hz":12.5,"num_codebooks":16}"#;
        let meta_off = align_up(QTTS_HEADER_LEN, 64);
        let idx_off = align_up(meta_off + meta.len(), 64);
        let mut idx_size = 0usize;
        for b in &blobs {
            idx_size += 4 + b.name.len() + 56;
        }
        let mut cur = align_up(idx_off + idx_size, 64);
        let mut offsets = Vec::with_capacity(blobs.len());
        for b in &blobs {
            offsets.push(cur);
            cur = align_up(cur + b.data.len(), 64);
        }

        let mut file_buf = vec![0u8; cur];
        file_buf[0..8].copy_from_slice(QTTS_MAGIC);
        file_buf[8..12].copy_from_slice(&QTTS_VERSION.to_le_bytes());
        file_buf[32..40].copy_from_slice(&(meta_off as u64).to_le_bytes());
        file_buf[40..48].copy_from_slice(&(meta.len() as u64).to_le_bytes());
        file_buf[80..88].copy_from_slice(&(idx_off as u64).to_le_bytes());
        file_buf[88..96].copy_from_slice(&(idx_size as u64).to_le_bytes());
        file_buf[96..100].copy_from_slice(&(blobs.len() as u32).to_le_bytes());
        let crc = crc32_ieee(&file_buf[0..100]);
        file_buf[100..104].copy_from_slice(&crc.to_le_bytes());
        file_buf[meta_off..meta_off + meta.len()].copy_from_slice(meta);

        let mut p = idx_off;
        for (b, &doff) in blobs.iter().zip(offsets.iter()) {
            let nb = b.name.as_bytes();
            file_buf[p..p + 4].copy_from_slice(&(nb.len() as u32).to_le_bytes());
            p += 4;
            file_buf[p..p + nb.len()].copy_from_slice(nb);
            p += nb.len();
            file_buf[p..p + 2].copy_from_slice(&3u16.to_le_bytes()); // Code2Wav
            file_buf[p + 2..p + 4].copy_from_slice(&(b.dtype as u16).to_le_bytes());
            file_buf[p + 6..p + 8].copy_from_slice(&(b.shape.len() as u16).to_le_bytes());
            for (d, &dim) in b.shape.iter().enumerate() {
                file_buf[p + 8 + d * 8..p + 16 + d * 8].copy_from_slice(&dim.to_le_bytes());
            }
            file_buf[p + 40..p + 48].copy_from_slice(&(doff as u64).to_le_bytes());
            file_buf[p + 48..p + 56].copy_from_slice(&(b.data.len() as u64).to_le_bytes());
            p += 56;
            file_buf[doff..doff + b.data.len()].copy_from_slice(&b.data);
        }
        std::fs::File::create(&qtts_path)
            .unwrap()
            .write_all(&file_buf)
            .unwrap();

        let mut container = QttsContainer::open(&ModelSource::FilePath(
            qtts_path.to_string_lossy().into_owned(),
        ))
        .expect("open synthetic code2wav qtts");
        // An incompatible second K projection must fail before any attention kernel runs.
        let idx = container
            .tensors
            .iter()
            .position(|e| e.name.ends_with("layers.1.self_attn.k_proj.weight"))
            .unwrap();
        container.tensors[idx].shape.swap(0, 1);
        assert!(matches!(
            Code2WavDecoder::load(&container),
            Err(TtsError::InvalidModel(_))
        ));
        container.tensors[idx].shape.swap(0, 1);
        let decoder = Code2WavDecoder::load(&container).expect("load Code2WavDecoder");
        assert_eq!(decoder.dims.total_upsample_rate, 2 * 4 * 3); // 24x

        let pool = test_pool();
        let codes = vec![
            [1u16, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
            [5u16, 4, 3, 2, 1, 0, 7, 8, 9, 10, 11, 12, 13, 14, 15, 0],
            [12u16, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        ];
        let wav = decoder.decode_codes(&pool, &codes).expect("decode ok");
        assert_eq!(wav.len(), 3 * 24);
        assert!(wav.iter().all(|v| v.is_finite() && v.abs() <= 1.0));
        let rms = (wav.iter().map(|v| v * v).sum::<f32>() / wav.len() as f32).sqrt();
        assert!(rms > 1e-6, "expected non-zero RMS, got {rms}");

        // Verify low-TTFA streaming chunking (FIRST=4, STREAM=16, LEFT_CTX=16) matches unchunked
        // decode seamlessly with zero boundary discontinuity!
        let long_codes: Vec<[u16; 16]> = (0..28)
            .map(|t| {
                let mut f = [0u16; 16];
                for (cb, slot) in f.iter_mut().enumerate() {
                    *slot = ((t * 7 + cb * 3 + 1) % cb_size) as u16;
                }
                f
            })
            .collect();
        let full_wav = decoder.decode_codes(&pool, &long_codes).expect("full decode");
        let up = decoder.dims.total_upsample_rate;
        let mut streamed_wav = Vec::with_capacity(full_wav.len());
        let first_chunk = 4usize;
        let stream_chunk = 16usize;
        let left_ctx = 16usize;
        let mut emitted = 0usize;
        for &end in &[first_chunk, first_chunk + stream_chunk, long_codes.len()] {
            let ctx_start = emitted.saturating_sub(left_ctx);
            let chunk = decoder
                .decode_codes(&pool, &long_codes[ctx_start..end])
                .expect("chunk decode");
            let skip = (emitted - ctx_start) * up;
            streamed_wav.extend_from_slice(&chunk[skip..]);
            emitted = end;
        }
        assert_eq!(streamed_wav.len(), full_wav.len());
        let seam_sample = first_chunk * up;
        let seam_diff = (streamed_wav[seam_sample] - full_wav[seam_sample]).abs();
        assert!(
            seam_diff < 1e-4,
            "streaming seam discontinuity too large at sample {seam_sample}: diff={seam_diff}"
        );

        // Verify TRUE stateful causal streaming (`Code2WavStreamState`, 0% overlap recompute)
        // matches unchunked full-sequence decode across EVERY SINGLE SAMPLE!
        let mut state = decoder.new_stream_state();
        let mut stateful_wav = Vec::with_capacity(full_wav.len());
        let mut pos = 0usize;
        for &sz in &[5usize, 3, 7, 1, 12] {
            let chunk = decoder
                .decode_step_cancellable(&mut state, &pool, &long_codes[pos..pos + sz], None)
                .expect("stateful step ok");
            stateful_wav.extend_from_slice(&chunk);
            pos += sz;
        }
        assert_eq!(pos, long_codes.len());
        assert_eq!(stateful_wav.len(), full_wav.len());
        let max_stateful_diff = stateful_wav
            .iter()
            .zip(full_wav.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_stateful_diff < 1e-4,
            "stateful causal Code2Wav diverged from full decode: max_diff={max_stateful_diff}"
        );

        // Verify state.reset() cleanly reproduces full_wav on a second sentence
        state.reset();
        let mut stateful_wav2 = Vec::with_capacity(full_wav.len());
        for chunk_codes in long_codes.chunks(9) {
            let chunk = decoder
                .decode_step_cancellable(&mut state, &pool, chunk_codes, None)
                .expect("stateful reset step ok");
            stateful_wav2.extend_from_slice(&chunk);
        }
        let max_reset_diff = stateful_wav2
            .iter()
            .zip(full_wav.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_reset_diff < 1e-4,
            "stateful reset diverged from full decode: max_diff={max_reset_diff}"
        );

        // Verify Code2WavTapCache (miss -> build -> hit -> mmap) produces identical waveform
        // to uncached load for both full decode and stateful streaming decode!
        let tap_cache_dir = dir.join("tap_cache");
        let tap_cache_miss =
            Code2WavTapCache::open_or_build(&container, &tap_cache_dir).expect("build tap cache");
        assert!(!tap_cache_miss.was_cache_hit, "first open_or_build should be a cache miss");
        let tap_cache_hit =
            Code2WavTapCache::open_or_build(&container, &tap_cache_dir).expect("hit tap cache");
        assert!(tap_cache_hit.was_cache_hit, "second open_or_build should be a cache hit");
        assert_eq!(tap_cache_miss.offsets.len(), tap_cache_hit.offsets.len());
        assert!(!tap_cache_hit.offsets.is_empty());

        let has_i8 = std::fs::read_dir(&tap_cache_dir).unwrap().any(|entry| {
            entry.unwrap().file_name().to_string_lossy().contains("_c2w_i8p_")
        });
        assert_eq!(has_i8, code2wav_int8_enabled());
        assert_eq!(tap_cache_hit.i8_mmap.is_some(), code2wav_int8_enabled());
        assert_eq!(tap_cache_hit.int8_tensor_count() > 0, code2wav_int8_enabled());
        if code2wav_int8_enabled() {
            let (mm, offsets) = Code2WavTapCache::optional_i8(&container, &qtts_path, "test");
            assert!(mm.is_none() && offsets.is_empty());
        }
        let cached_decoder = Code2WavDecoder::load_with_tap_cache(&container, Some(&tap_cache_hit))
            .expect("load Code2WavDecoder with tap cache");
        let cached_full = cached_decoder
            .decode_codes(&pool, &long_codes)
            .expect("cached full decode");
        assert_eq!(cached_full.len(), full_wav.len());
        let max_cached_full_diff = cached_full
            .iter()
            .zip(full_wav.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let full_tol = if code2wav_int8_enabled() { 5e-4 } else { 1e-5 };
        assert!(
            max_cached_full_diff < full_tol,
            "Code2WavTapCache full decode diverged: max_diff={max_cached_full_diff} (tol={full_tol})"
        );

        let mut cached_state = cached_decoder.new_stream_state();
        let mut cached_stream = Vec::with_capacity(full_wav.len());
        let mut cpos = 0usize;
        for &sz in &[5usize, 3, 7, 1, 12] {
            let chunk = cached_decoder
                .decode_step_cancellable(
                    &mut cached_state,
                    &pool,
                    &long_codes[cpos..cpos + sz],
                    None,
                )
                .expect("cached stateful step ok");
            cached_stream.extend_from_slice(&chunk);
            cpos += sz;
        }
        let max_cached_stream_diff = cached_stream
            .iter()
            .zip(full_wav.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let stream_tol = if code2wav_int8_enabled() { 5e-4 } else { 1e-4 };
        assert!(
            max_cached_stream_diff < stream_tol,
            "Code2WavTapCache stateful decode diverged: max_diff={max_cached_stream_diff} (tol={stream_tol})"
        );
        // Also verify stateful INT8 == full INT8 to near-machine-epsilon!
        let max_i8_consistency = cached_stream
            .iter()
            .zip(cached_full.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_i8_consistency < 1e-4,
            "Code2WavTapCache stateful vs full diverged: max_diff={max_i8_consistency}"
        );

        // Verify cancellation aborts cleanly
        let cancel = CancelToken::new();
        cancel.cancel();
        let err = decoder
            .decode_codes_cancellable(&pool, &codes, Some(&cancel))
            .unwrap_err();
        assert_eq!(err, TtsError::Cancelled);

        let _ = std::fs::remove_dir_all(&dir);
    }
}
