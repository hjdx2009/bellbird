//! Coarse-grained static diffusion subgraph abstraction (`PatchDiffusionSolver`) and
//! closed heterogeneous execution profiles (`ExecutionProfile`).
//!
//! Design principles (see `docs/HETEROGENEOUS_ARCHITECTURE.md`):
//! - Closed `ExecutionProfile` enum (`CpuOnly` | `HybridHtpLocDiT`) — no open Cartesian matrix.
//! - Intent-level whole-patch solver (`solve_patches`) supporting `batch >= 1` and deterministic
//!   host-generated `init_noise` for bit-exact CPU vs HTP SNR comparisons.
//! - Zero-overhead fallback to `CpuOnly` whenever NPU hardware, plugin `.so`, or cached context
//!   is unavailable.

use std::ffi::c_char;
use std::fmt;
use std::path::Path;
use std::sync::Arc;

use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_hal::plugin_abi::{
    AccelInfo, AccelPerfHint, AccelPluginLibrary, AccelRunParams, AccelSubgraphHandle,
    AccelTensorIn, AccelTensorOut,
};
use voice_hal::{ClusterThreadPool, DeviceProfile};

/// Closed execution profile: only silicon-validated combinations are representable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProfile {
    /// 100% built-in CPU KleidiAI (+ optional INT8 vocoder) fallback.
    #[default]
    CpuOnly,
    /// v1 heterogeneous profile: CPU (LM + AudioVAE) + Qualcomm Hexagon HTP (LocDiT).
    HybridHtpLocDiT { hexagon_arch: u16 },
}

impl ExecutionProfile {
    /// Returns true when `LocDiT` (`feat_decoder.*`) is offloaded to an external accelerator,
    /// enabling single-owner weight residency (CPU skips binding `feat_decoder.*`).
    pub const fn offloads_loc_dit(&self) -> bool {
        matches!(self, Self::HybridHtpLocDiT { .. })
    }
}

impl fmt::Display for ExecutionProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuOnly => f.write_str("CpuOnly"),
            Self::HybridHtpLocDiT { hexagon_arch } => {
                write!(f, "HybridHtpLocDiT(v{hexagon_arch})")
            }
        }
    }
}

/// Performance hint passed down to the accelerator plugin per patch solve.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PerfHint {
    Burst,
    #[default]
    Sustained,
    Balanced,
    Eco,
}

impl PerfHint {
    pub const fn to_abi(self) -> AccelPerfHint {
        match self {
            Self::Burst => AccelPerfHint::Burst,
            Self::Sustained => AccelPerfHint::Sustained,
            Self::Balanced => AccelPerfHint::Balanced,
            Self::Eco => AccelPerfHint::Eco,
        }
    }

    pub fn from_str_name(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "burst" => Some(Self::Burst),
            "sustained" => Some(Self::Sustained),
            "balanced" => Some(Self::Balanced),
            "eco" => Some(Self::Eco),
            _ => None,
        }
    }

    pub const fn from_thermal(level: ThermalLevel) -> Self {
        match level {
            ThermalLevel::None => Self::Sustained,
            ThermalLevel::Light => Self::Balanced,
            ThermalLevel::Moderate | ThermalLevel::Severe | ThermalLevel::Critical => Self::Eco,
        }
    }
}

impl fmt::Display for PerfHint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Burst => f.write_str("burst"),
            Self::Sustained => f.write_str("sustained"),
            Self::Balanced => f.write_str("balanced"),
            Self::Eco => f.write_str("eco"),
        }
    }
}

/// Tensor buffer view; v1 uses `HostF32` while reserving `DeviceBuf` for future zero-copy handoff.
#[derive(Debug, Clone, Copy)]
pub enum TensorView<'a> {
    HostF32(&'a [f32]),
    #[allow(dead_code)]
    DeviceBuf {
        backend_tag: u32,
        handle: u64,
        byte_len: usize,
    },
}

impl<'a> TensorView<'a> {
    pub fn as_host_f32(&self) -> Result<&'a [f32], TtsError> {
        match self {
            Self::HostF32(slice) => Ok(slice),
            Self::DeviceBuf { .. } => Err(TtsError::InvalidArgument(
                "DeviceBuf TensorView is not supported by this host solver".into(),
            )),
        }
    }
}

/// Complete intent-level input for solving `batch_size` acoustic patches `[B, P, D]`.
pub struct PatchSolveInput<'a> {
    pub batch_size: usize,
    pub patch_size: usize,
    pub feat_dim: usize,
    /// Conditioning vector `[B, mu_dim]` (`mu_dim = dit_h` for VoxCPM 1.5, `2 * dit_h` for VoxCPM2).
    pub mu: TensorView<'a>,
    /// Previous patch conditioning `[B, P, D]`.
    pub prefix_cond: &'a [f32],
    /// Deterministic Gaussian initial noise `[B, P, D]` generated on host from seed.
    pub init_noise: &'a [f32],
    /// Number of Euler/CFM diffusion steps (e.g. 6, or 1–2 for distilled models).
    pub steps: usize,
    pub cfg_scale: f32,
    pub use_cfg_zero_star: bool,
    pub perf_hint: PerfHint,
}

/// Coarse-grained static diffusion solver trait (symmetric with `StreamingDecoder`).
pub trait PatchDiffusionSolver: Send + Sync {
    fn backend_name(&self) -> &str;
    fn supported_batches(&self) -> &[usize];
    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],
        pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;
}

/// Validate input shapes/cancellation, invoke `solver.solve_patches`, and verify finite outputs.
pub fn solve_patches_checked(
    solver: &dyn PatchDiffusionSolver,
    input: &PatchSolveInput<'_>,
    out_patches: &mut [f32],
    pool: &ClusterThreadPool,
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    validate_patch_solve_io(solver.supported_batches(), input, out_patches)?;
    solver.solve_patches(input, out_patches, pool, cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !out_patches.iter().all(|v| v.is_finite()) {
        return Err(TtsError::Internal(format!(
            "LocDiT solver `{}` produced non-finite output",
            solver.backend_name()
        )));
    }
    Ok(())
}

fn validate_patch_solve_io(
    supported_batches: &[usize],
    input: &PatchSolveInput<'_>,
    out_patches: &[f32],
) -> Result<usize, TtsError> {
    if input.batch_size == 0 || !supported_batches.contains(&input.batch_size) {
        return Err(TtsError::InvalidArgument(format!(
            "unsupported LocDiT batch_size={} (supported={supported_batches:?})",
            input.batch_size
        )));
    }
    if input.steps == 0 {
        return Err(TtsError::InvalidArgument(
            "LocDiT steps must be >= 1".into(),
        ));
    }
    if input.patch_size == 0 || input.feat_dim == 0 {
        return Err(TtsError::InvalidArgument(
            "LocDiT patch_size and feat_dim must be >= 1".into(),
        ));
    }
    if !input.cfg_scale.is_finite() {
        return Err(TtsError::InvalidArgument(
            "LocDiT cfg_scale must be finite".into(),
        ));
    }
    let expected_pd = input
        .batch_size
        .checked_mul(input.patch_size)
        .and_then(|v| v.checked_mul(input.feat_dim))
        .ok_or_else(|| TtsError::InvalidArgument("LocDiT tensor size overflow".into()))?;
    if input.prefix_cond.len() != expected_pd {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT prefix_cond len {} != expected {expected_pd}",
            input.prefix_cond.len()
        )));
    }
    if input.init_noise.len() != expected_pd {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT init_noise len {} != expected {expected_pd}",
            input.init_noise.len()
        )));
    }
    if out_patches.len() != expected_pd {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT out_patches len {} != expected {expected_pd}",
            out_patches.len()
        )));
    }
    let mu = input.mu.as_host_f32()?;
    if mu.is_empty() || mu.len() % input.batch_size != 0 {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT mu len {} is not a positive multiple of batch_size {}",
            mu.len(),
            input.batch_size
        )));
    }
    Ok(mu.len() / input.batch_size)
}

/// Accelerator plugin-backed `PatchDiffusionSolver` (`voice_accel_v1` C-ABI).
pub struct PluginLocDiTSolver {
    handle: AccelSubgraphHandle,
    info: AccelInfo,
    model_fp: [u8; 16],
    supported_batches: Vec<usize>,
}

impl PluginLocDiTSolver {
    pub fn new(handle: AccelSubgraphHandle, model_fp: [u8; 16]) -> Self {
        let info = handle.info().clone();
        let max_b = (info.max_batch as usize).max(1);
        let supported_batches = (1..=max_b).collect();
        Self {
            handle,
            info,
            model_fp,
            supported_batches,
        }
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }
}

impl PatchDiffusionSolver for PluginLocDiTSolver {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn supported_batches(&self) -> &[usize] {
        &self.supported_batches
    }

    fn solve_patches(
        &self,
        input: &PatchSolveInput<'_>,
        out_patches: &mut [f32],
        _pool: &ClusterThreadPool,
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let mu_dim = validate_patch_solve_io(&self.supported_batches, input, out_patches)?;
        let mu = input.mu.as_host_f32()?;

        let b_u32 = u32::try_from(input.batch_size)
            .map_err(|_| TtsError::InvalidArgument("batch_size exceeds u32".into()))?;
        let mu_dim_u32 = u32::try_from(mu_dim)
            .map_err(|_| TtsError::InvalidArgument("mu_dim exceeds u32".into()))?;
        let p_u32 = u32::try_from(input.patch_size)
            .map_err(|_| TtsError::InvalidArgument("patch_size exceeds u32".into()))?;
        let d_u32 = u32::try_from(input.feat_dim)
            .map_err(|_| TtsError::InvalidArgument("feat_dim exceeds u32".into()))?;
        let steps_u32 = u32::try_from(input.steps)
            .map_err(|_| TtsError::InvalidArgument("steps exceeds u32".into()))?;

        let params = AccelRunParams::new(
            b_u32,
            steps_u32,
            input.cfg_scale,
            input.use_cfg_zero_star,
            input.perf_hint.to_abi(),
        );

        let inputs = [
            AccelTensorIn {
                name: b"mu\0".as_ptr() as *const c_char,
                data: mu.as_ptr(),
                rank: 2,
                dims: [b_u32, mu_dim_u32, 0, 0],
            },
            AccelTensorIn {
                name: b"prefix_cond\0".as_ptr() as *const c_char,
                data: input.prefix_cond.as_ptr(),
                rank: 3,
                dims: [b_u32, p_u32, d_u32, 0],
            },
            AccelTensorIn {
                name: b"init_noise\0".as_ptr() as *const c_char,
                data: input.init_noise.as_ptr(),
                rank: 3,
                dims: [b_u32, p_u32, d_u32, 0],
            },
        ];

        let outputs = [AccelTensorOut {
            name: b"out_patch\0".as_ptr() as *const c_char,
            data: out_patches.as_mut_ptr(),
            rank: 3,
            dims: [b_u32, p_u32, d_u32, 0],
        }];

        self.handle
            .run(&params, &inputs, &outputs)
            .map_err(|e| TtsError::Internal(format!("LocDiT plugin `{}` error: {e}", self.info.backend_name)))?;

        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if !out_patches.iter().all(|v| v.is_finite()) {
            return Err(TtsError::Internal(format!(
                "LocDiT plugin `{}` produced non-finite output",
                self.info.backend_name
            )));
        }
        Ok(())
    }
}

/// Resolve the closed VoxCPM execution profile before binding weights so CPU can skip
/// `feat_decoder.*` when `HybridHtpLocDiT` is active (single-owner weight residency).
///
/// Any missing plugin, hardware mismatch, probe error, or subgraph open error falls back
/// deterministically to `ExecutionProfile::CpuOnly`.
pub fn resolve_voxcpm_profile(
    profile: &DeviceProfile,
    plugin_dir: Option<&Path>,
    cache_dir: &Path,
    model_fp: [u8; 16],
    subgraph_id: &str,
) -> (ExecutionProfile, Option<Arc<dyn PatchDiffusionSolver>>) {
    let Some(dir) = plugin_dir else {
        return (ExecutionProfile::CpuOnly, None);
    };

    if profile.npu.qualcomm_arch().is_none() && !profile.npu.fast_rpc_accessible {
        eprintln!(
            "[voice-hetero] no Qualcomm Hexagon NPU / FastRPC detected; falling back to CpuOnly"
        );
        return (ExecutionProfile::CpuOnly, None);
    }

    let lib = match AccelPluginLibrary::load(dir) {
        Ok(lib) => Arc::new(lib),
        Err(err) => {
            eprintln!("[voice-hetero] plugin load failed ({err}); falling back to CpuOnly");
            return (ExecutionProfile::CpuOnly, None);
        }
    };

    let hexagon_arch = if lib.info().hexagon_arch > 0 {
        lib.info().hexagon_arch
    } else if let Some(arch) = profile.npu.qualcomm_arch() {
        arch
    } else {
        eprintln!(
            "[voice-hetero] plugin `{}` reported hexagon_arch=0; falling back to CpuOnly",
            lib.info().backend_name
        );
        return (ExecutionProfile::CpuOnly, None);
    };

    let handle = match AccelSubgraphHandle::open(lib, dir, cache_dir, model_fp, subgraph_id) {
        Ok(h) => h,
        Err(err) => {
            eprintln!(
                "[voice-hetero] subgraph `{subgraph_id}` open failed ({err}); falling back to CpuOnly"
            );
            return (ExecutionProfile::CpuOnly, None);
        }
    };

    let solver: Arc<dyn PatchDiffusionSolver> = Arc::new(PluginLocDiTSolver::new(handle, model_fp));
    (
        ExecutionProfile::HybridHtpLocDiT { hexagon_arch },
        Some(solver),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use voice_hal::{ClusterRole, IsaFeatures, NpuCapability, NpuVendor};

    struct MockSolver {
        emit_nan: bool,
        batches: Vec<usize>,
    }

    impl PatchDiffusionSolver for MockSolver {
        fn backend_name(&self) -> &str {
            "mock-htp"
        }

        fn supported_batches(&self) -> &[usize] {
            &self.batches
        }

        fn solve_patches(
            &self,
            input: &PatchSolveInput<'_>,
            out_patches: &mut [f32],
            _pool: &ClusterThreadPool,
            cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            for (dst, &n) in out_patches.iter_mut().zip(input.init_noise.iter()) {
                *dst = if self.emit_nan { f32::NAN } else { n * 0.5 + 1.0 };
            }
            Ok(())
        }
    }

    #[test]
    fn execution_profile_offload_flag_and_display() {
        let cpu = ExecutionProfile::CpuOnly;
        assert!(!cpu.offloads_loc_dit());
        assert_eq!(cpu.to_string(), "CpuOnly");

        let htp = ExecutionProfile::HybridHtpLocDiT { hexagon_arch: 69 };
        assert!(htp.offloads_loc_dit());
        assert_eq!(htp.to_string(), "HybridHtpLocDiT(v69)");
    }

    #[test]
    fn resolve_falls_back_to_cpu_when_plugin_missing_or_no_npu() {
        let cache = Path::new("/tmp");
        let fp = [7u8; 16];

        // 1. plugin_dir = None -> silent CpuOnly
        let host_profile = DeviceProfile::from_classified("x86_64", IsaFeatures::default(), 4, vec![]);
        let (ep, solver) = resolve_voxcpm_profile(&host_profile, None, cache, fp, "voxcpm2.locdit.b1");
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert!(solver.is_none());

        // 2. plugin_dir = Some(missing) on non-NPU host -> CpuOnly
        let missing = Path::new("/tmp/voice-models-missing-plugin-9999");
        let (ep, solver) =
            resolve_voxcpm_profile(&host_profile, Some(missing), cache, fp, "voxcpm2.locdit.b1");
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert!(solver.is_none());

        // 3. plugin_dir = Some(missing) on simulated Qualcomm NPU -> exercises dlopen path & falls back
        let qcom_profile = host_profile.with_npu(NpuCapability {
            vendor: NpuVendor::QualcommHexagon { arch: 69 },
            fast_rpc_accessible: true,
        });
        let (ep, solver) =
            resolve_voxcpm_profile(&qcom_profile, Some(missing), cache, fp, "voxcpm2.locdit.b1");
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert!(solver.is_none());
    }

    #[test]
    fn checked_solver_validates_shapes_nan_and_cancellation() {
        let pool = ClusterThreadPool::with_cores(ClusterRole::AllNonLittle, vec![0]);
        let cancel = CancelToken::new();
        let mu = vec![0.1f32; 16];
        let cond = vec![0.2f32; 8]; // B=1, P=2, D=4
        let noise = vec![0.3f32; 8];
        let mut out = vec![0.0f32; 8];

        let good_solver = MockSolver {
            emit_nan: false,
            batches: vec![1],
        };
        let input = PatchSolveInput {
            batch_size: 1,
            patch_size: 2,
            feat_dim: 4,
            mu: TensorView::HostF32(&mu),
            prefix_cond: &cond,
            init_noise: &noise,
            steps: 6,
            cfg_scale: 2.0,
            use_cfg_zero_star: true,
            perf_hint: PerfHint::Balanced,
        };
        solve_patches_checked(&good_solver, &input, &mut out, &pool, &cancel).unwrap();
        assert!((out[0] - 1.15).abs() < 1e-6);

        // Shape mismatch rejected
        let mut short_out = vec![0.0f32; 4];
        assert!(matches!(
            solve_patches_checked(&good_solver, &input, &mut short_out, &pool, &cancel),
            Err(TtsError::InvalidArgument(_))
        ));

        // Unsupported batch rejected
        let bad_batch = PatchSolveInput {
            batch_size: 2,
            ..input
        };
        assert!(matches!(
            solve_patches_checked(&good_solver, &bad_batch, &mut out, &pool, &cancel),
            Err(TtsError::InvalidArgument(_))
        ));

        // NaN output rejected
        let nan_solver = MockSolver {
            emit_nan: true,
            batches: vec![1],
        };
        assert!(matches!(
            solve_patches_checked(&nan_solver, &input, &mut out, &pool, &cancel),
            Err(TtsError::Internal(_))
        ));

        // Cancelled token rejected
        cancel.cancel();
        assert_eq!(
            solve_patches_checked(&good_solver, &input, &mut out, &pool, &cancel),
            Err(TtsError::Cancelled)
        );
    }
}
