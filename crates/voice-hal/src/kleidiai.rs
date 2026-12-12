//! Safe Rust bridge over the compiled Arm KleidiAI v1.34.0 C/ASM static library
//! (`DotProd`, `i8mm`, `SME2`) and portable x86_64/Scalar fallback.

use std::ffi::c_void;

use crate::arena::StaticArena;
use crate::quant::{CanonicalQ4G32, DEFAULT_GROUP_SIZE};
use crate::thread_pool::ClusterThreadPool;
use crate::topology::IsaTier;
use crate::ComputeBackend;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct KaiLayoutInfo {
    pub packed_bytes: usize,
    pub nr: usize,
    pub kr: usize,
    pub sr: usize,
    pub n_step: usize,
    pub rhs_packed_stride: usize,
}

extern "C" {
    fn voice_kai_has_arm_kernels() -> u32;
    fn voice_kai_layout_info(
        isa_tag: u32,
        n: usize,
        k: usize,
        bl: usize,
        out_info: *mut KaiLayoutInfo,
    ) -> i32;
    fn voice_kai_repack_q4_g32(
        isa_tag: u32,
        n: usize,
        k: usize,
        bl: usize,
        rhs_qsu4_nxk: *const u8,
        scales_bf16: *const u16,
        bias_opt: *const f32,
        rhs_packed_out: *mut c_void,
        rhs_packed_capacity: usize,
    ) -> i32;
    fn voice_kai_lhs_packed_size(isa_tag: u32, m: usize, k: usize) -> usize;
    fn voice_kai_pack_lhs_f32(
        isa_tag: u32,
        m: usize,
        k: usize,
        lhs_f32: *const f32,
        lhs_packed_out: *mut c_void,
        lhs_packed_capacity: usize,
    ) -> i32;
    fn voice_kai_matmul_q4_g32_slice(
        isa_tag: u32,
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        bl: usize,
        lhs_packed: *const c_void,
        rhs_packed: *const c_void,
        dst_f32: *mut f32,
        dst_stride_elems: usize,
    ) -> i32;
    pub(crate) fn voice_kai_quantize_lhs_q8_g32(
        m: usize,
        k: usize,
        bl: usize,
        lhs_f32: *const f32,
        lhs_q8_out: *mut i8,
        lhs_scales_out: *mut f32,
    ) -> i32;
    pub(crate) fn voice_kai_matmul_q8_g32_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        bl: usize,
        lhs_q8: *const i8,
        lhs_scales: *const f32,
        rhs_q8_nxk: *const i8,
        rhs_scales_bf16: *const u16,
        dst_f32: *mut f32,
        dst_stride_elems: usize,
    ) -> i32;
    pub(crate) fn voice_kai_matmul_q8_g32_i8mm_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        bl: usize,
        lhs_q8: *const i8,
        lhs_scales: *const f32,
        rhs_q8_nxk: *const i8,
        rhs_scales_bf16: *const u16,
        dst_f32: *mut f32,
        dst_stride_elems: usize,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_f32_f32_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b: *const f32,
        b_stride: usize,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_f32_f32_bias_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b: *const f32,
        b_stride: usize,
        bias_opt: *const f32,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_f32_f16_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b_f16: *const u16,
        b_stride: usize,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_sgemm_nt_f32_f16_bias_slice(
        m: usize,
        n_start: usize,
        n_count: usize,
        k: usize,
        a: *const f32,
        a_stride: usize,
        b_f16: *const u16,
        b_stride: usize,
        bias_opt: *const f32,
        c: *mut f32,
        c_stride: usize,
        beta: f32,
    ) -> i32;
    pub(crate) fn voice_kai_snake_beta_f32(
        src: *const f32,
        dst: *mut f32,
        frames: usize,
        channels: usize,
        alpha_exp: *const f32,
        inv_beta: *const f32,
    ) -> i32;
}

/// Returns `true` if this binary links real Arm KleidiAI AArch64 C/ASM microkernels.
pub fn has_arm_kleidiai_kernels() -> bool {
    unsafe { voice_kai_has_arm_kernels() != 0 }
}

/// Query exact repacked RHS tile parameters and byte size for `(isa, n, k, bl)`.
pub fn query_q4_layout(isa: IsaTier, n: usize, k: usize, bl: usize) -> Result<KaiLayoutInfo, String> {
    let mut info = KaiLayoutInfo::default();
    let rc = unsafe { voice_kai_layout_info(isa.kleidiai_isa_tag(), n, k, bl, &mut info) };
    if rc != 0 {
        return Err(format!("voice_kai_layout_info failed (rc={rc}, n={n}, k={k}, bl={bl})"));
    }
    Ok(info)
}

/// Repack canonical `Q4_0_G32` (`qsu4c32s1s0` nibbles + `bf16` scales) into `dst_buf`.
pub fn repack_q4_g32_into(
    isa: IsaTier,
    n: usize,
    k: usize,
    bl: usize,
    rhs_qsu4_nxk: &[u8],
    scales_bf16: &[u16],
    bias_opt: Option<&[f32]>,
    dst_buf: &mut [u8],
) -> Result<KaiLayoutInfo, String> {
    let info = query_q4_layout(isa, n, k, bl)?;
    if rhs_qsu4_nxk.len() < n * (k / 2) {
        return Err("rhs_qsu4_nxk buffer too small".into());
    }
    if scales_bf16.len() < n * (k / bl) {
        return Err("scales_bf16 buffer too small".into());
    }
    if dst_buf.len() < info.packed_bytes {
        return Err(format!(
            "dst_buf too small: {} < {}",
            dst_buf.len(),
            info.packed_bytes
        ));
    }
    let bias_ptr = match bias_opt {
        Some(b) => {
            if b.len() != n {
                return Err("bias length mismatch".into());
            }
            b.as_ptr()
        }
        None => std::ptr::null(),
    };
    let rc = unsafe {
        voice_kai_repack_q4_g32(
            isa.kleidiai_isa_tag(),
            n,
            k,
            bl,
            rhs_qsu4_nxk.as_ptr(),
            scales_bf16.as_ptr(),
            bias_ptr,
            dst_buf.as_mut_ptr() as *mut c_void,
            dst_buf.len(),
        )
    };
    if rc != 0 {
        return Err(format!("voice_kai_repack_q4_g32 failed (rc={rc})"));
    }
    Ok(info)
}

/// Owned repacked `Q4_0_G32` weight matrix ready for `KleidiCpuBackend` execution.
#[derive(Debug, Clone)]
pub struct RepackedQ4Matrix {
    pub isa: IsaTier,
    pub n: usize,
    pub k: usize,
    pub bl: usize,
    pub layout: KaiLayoutInfo,
    pub data: Vec<u8>,
}

/// Borrowed view over a repacked `Q4_0_G32` matrix (e.g. directly inside an `mmap`'d `.repack` file).
#[derive(Debug, Clone, Copy)]
pub struct RepackedQ4View<'a> {
    pub isa: IsaTier,
    pub n: usize,
    pub k: usize,
    pub bl: usize,
    pub layout: KaiLayoutInfo,
    pub data: &'a [u8],
}

impl RepackedQ4Matrix {
    pub fn from_canonical(
        isa: IsaTier,
        canonical: &CanonicalQ4G32,
        bias_opt: Option<&[f32]>,
    ) -> Result<Self, String> {
        let layout = query_q4_layout(isa, canonical.n, canonical.k, canonical.group_size)?;
        let mut data = vec![0u8; layout.packed_bytes];
        repack_q4_g32_into(
            isa,
            canonical.n,
            canonical.k,
            canonical.group_size,
            &canonical.quants_qsu4,
            &canonical.scales_bf16,
            bias_opt,
            &mut data,
        )?;
        Ok(Self {
            isa,
            n: canonical.n,
            k: canonical.k,
            bl: canonical.group_size,
            layout,
            data,
        })
    }

    pub fn quantize_and_repack(
        isa: IsaTier,
        weights_nxk_f32: &[f32],
        n: usize,
        k: usize,
        bias_opt: Option<&[f32]>,
    ) -> Result<Self, String> {
        let canonical = CanonicalQ4G32::quantize_from_f32(weights_nxk_f32, n, k, DEFAULT_GROUP_SIZE);
        Self::from_canonical(isa, &canonical, bias_opt)
    }

    pub fn as_view(&self) -> RepackedQ4View<'_> {
        RepackedQ4View {
            isa: self.isa,
            n: self.n,
            k: self.k,
            bl: self.bl,
            layout: self.layout,
            data: &self.data,
        }
    }
}

/// Primary CPU `ComputeBackend` powered by Arm KleidiAI (`SME2 -> i8mm -> sdot`) with portable fallback.
#[derive(Debug, Clone, Copy)]
pub struct KleidiCpuBackend {
    isa_tier: IsaTier,
}

impl KleidiCpuBackend {
    pub fn new(isa_tier: IsaTier) -> Self {
        Self { isa_tier }
    }

    /// Execute `dst[M, N] = lhs[M, K] * rhs[N, K]^T` using a zero-allocation `StaticArena`
    /// for packed LHS and parallel N-column slicing across `pool`.
    pub fn matmul_q4_g32(
        &self,
        pool: &ClusterThreadPool,
        arena: &StaticArena,
        m: usize,
        lhs_f32: &[f32],
        rhs: RepackedQ4View<'_>,
        dst_f32: &mut [f32],
    ) {
        debug_assert_eq!(lhs_f32.len(), m * rhs.k);
        debug_assert_eq!(dst_f32.len(), m * rhs.n);
        debug_assert_eq!(rhs.isa, self.isa_tier);

        let isa_tag = self.isa_tier.kleidiai_isa_tag();
        let lhs_bytes = unsafe { voice_kai_lhs_packed_size(isa_tag, m, rhs.k) };

        arena.with_temp_bytes(lhs_bytes, |lhs_packed| {
            let rc = unsafe {
                voice_kai_pack_lhs_f32(
                    isa_tag,
                    m,
                    rhs.k,
                    lhs_f32.as_ptr(),
                    lhs_packed.as_mut_ptr() as *mut c_void,
                    lhs_packed.len(),
                )
            };
            debug_assert_eq!(rc, 0, "voice_kai_pack_lhs_f32 failed");

            let lhs_ptr = lhs_packed.as_ptr() as usize;
            let rhs_ptr = rhs.data.as_ptr() as usize;
            let dst_ptr = dst_f32.as_mut_ptr() as usize;
            let n_step = rhs.layout.n_step.max(4);
            let grain = (n_step * 4).min(rhs.n.max(n_step));

            pool.parallel_for(rhs.n, grain, |n_start, n_end| {
                let n_count = n_end - n_start;
                // Safety: each worker writes disjoint columns `[n_start, n_end)` of every row in `dst_f32`.
                let rc_slice = unsafe {
                    voice_kai_matmul_q4_g32_slice(
                        isa_tag,
                        m,
                        n_start,
                        n_count,
                        rhs.k,
                        rhs.bl,
                        lhs_ptr as *const c_void,
                        rhs_ptr as *const c_void,
                        dst_ptr as *mut f32,
                        rhs.n,
                    )
                };
                debug_assert_eq!(rc_slice, 0);
            });
        });
    }
}

impl ComputeBackend for KleidiCpuBackend {
    fn name(&self) -> &'static str {
        if has_arm_kleidiai_kernels() {
            match self.isa_tier {
                IsaTier::ArmSme2 => "kleidiai-arm64-sme2",
                IsaTier::ArmI8mm => "kleidiai-arm64-i8mm",
                IsaTier::ArmDotProd => "kleidiai-arm64-dotprod",
                _ => "kleidiai-portable",
            }
        } else {
            "kleidiai-portable-ref"
        }
    }

    fn isa_tier(&self) -> IsaTier {
        self.isa_tier
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::thread_pool::ClusterRole;
    use crate::topology::DeviceProfile;

    #[test]
    fn matmul_q4_matches_fp32_reference_for_b1_and_b4() {
        let profile = DeviceProfile::probe();
        let backend = KleidiCpuBackend::new(profile.isa_tier);
        let pool = ClusterThreadPool::for_role(&profile, ClusterRole::PerfSteady, Some(4));
        let arena = StaticArena::new(256 * 1024);

        let n = 64;
        let k = 128;
        let weights: Vec<f32> = (0..n * k)
            .map(|i| (((i * 31 + 7) % 101) as f32 / 50.0) - 1.0)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let canonical = CanonicalQ4G32::quantize_from_f32(&weights, n, k, 32);
        let deq_weights = canonical.dequantize_to_f32();
        let repacked =
            RepackedQ4Matrix::from_canonical(profile.isa_tier, &canonical, Some(&bias))
                .expect("repack ok");

        for m in [1usize, 4usize] {
            let lhs: Vec<f32> = (0..m * k)
                .map(|i| (((i * 17 + 3) % 97) as f32 / 48.0) - 1.0)
                .collect();
            let mut out = vec![0.0f32; m * n];
            backend.matmul_q4_g32(&pool, &arena, m, &lhs, repacked.as_view(), &mut out);

            // Compute both FP32 reference and dequantized-Q4 reference
            let mut ref_fp32 = vec![0.0f32; m * n];
            let mut ref_deq = vec![0.0f32; m * n];
            for row in 0..m {
                for col in 0..n {
                    let mut s_fp32 = bias[col];
                    let mut s_deq = bias[col];
                    for kk in 0..k {
                        s_fp32 += lhs[row * k + kk] * weights[col * k + kk];
                        s_deq += lhs[row * k + kk] * deq_weights[col * k + kk];
                    }
                    ref_fp32[row * n + col] = s_fp32;
                    ref_deq[row * n + col] = s_deq;
                }
            }

            let cos_fp32 = cosine_sim(&ref_fp32, &out);
            let cos_deq = cosine_sim(&ref_deq, &out);
            assert!(
                cos_fp32 > 0.98,
                "m={m} cosine similarity vs FP32 too low: {cos_fp32}"
            );
            assert!(
                cos_deq > 0.9995,
                "m={m} cosine similarity vs dequantized Q4 too low: {cos_deq}"
            );
        }
    }

    fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        dot / (na.sqrt() * nb.sqrt())
    }
}
