//! Coarse-grained static diffusion subgraph abstraction (`PatchDiffusionSolver`) and
//! closed heterogeneous execution profiles (`ExecutionProfile`).
//!
//! Design principles (see `docs/HETEROGENEOUS_ARCHITECTURE.md`):
//! - Closed `ExecutionProfile` enum (`CpuOnly` | `HybridHtpLocDiT`) — no open Cartesian matrix.
//! - Intent-level whole-patch solver (`solve_patches`) supporting `batch >= 1` and deterministic
//!   host-generated `init_noise` for bit-exact CPU vs HTP SNR comparisons.
//! - Zero-overhead fallback to `CpuOnly` whenever NPU hardware, plugin `.so`, or cached context
//!   is unavailable.

use std::ffi::CStr;
use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_hal::plugin_abi::{
    AccelInfo, AccelPerfHint, AccelPluginLibrary, AccelRunParams, AccelSubgraphHandle, TensorIn,
    TensorOut,
};
use voice_hal::{ClusterThreadPool, DeviceProfile, NpuCapability};

/// Closed execution profile: only silicon-validated combinations are representable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExecutionProfile {
    /// 100% built-in CPU KleidiAI (+ optional INT8 vocoder) fallback.
    #[default]
    CpuOnly,
    /// v1 heterogeneous profile: CPU (LM + AudioVAE) + Qualcomm Hexagon HTP (LocDiT + optional LocEnc).
    HybridHtpLocDiT { hexagon_arch: u16 },
    /// v2 Full-NPU profile (Hexagon v73+/v79 native W4A16): HTP runs base_lm + res_lm + LocDiT + LocEnc;
    /// CPU runs only scalar glue + single-core INT8 AudioVAE.
    FullHtpVox2 { hexagon_arch: u16 },
}

impl ExecutionProfile {
    /// Returns true when `LocDiT` (`feat_decoder.*`) is offloaded to an external accelerator,
    /// enabling single-owner weight residency (CPU skips binding `feat_decoder.*`).
    pub const fn offloads_loc_dit(&self) -> bool {
        matches!(
            self,
            Self::HybridHtpLocDiT { .. } | Self::FullHtpVox2 { .. }
        )
    }

    /// Returns true when `base_lm` and `residual_lm` are offloaded to an external accelerator,
    /// enabling single-owner weight residency (CPU skips binding `base_lm.*` & `residual_lm.*`).
    pub const fn offloads_lm(&self) -> bool {
        matches!(self, Self::FullHtpVox2 { .. })
    }
}

impl fmt::Display for ExecutionProfile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CpuOnly => f.write_str("CpuOnly"),
            Self::HybridHtpLocDiT { hexagon_arch } => {
                write!(f, "HybridHtpLocDiT(v{hexagon_arch})")
            }
            Self::FullHtpVox2 { hexagon_arch } => {
                write!(f, "FullHtpVox2(v{hexagon_arch})")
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

/// Shared runtime health latch for an accelerator backend.
///
/// Serializes device execution with health/cancellation checks and poisoning so concurrent
/// streams sharing a resident handle never touch a failing device after another stream poisons it,
/// and subsequent synthesis requests transparently recover onto CPU.
#[derive(Debug, Default)]
pub struct AccelBackendHealth {
    poisoned: AtomicBool,
    exec_lock: std::sync::Mutex<()>,
}

impl AccelBackendHealth {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn is_poisoned(&self) -> bool {
        self.poisoned.load(Ordering::Acquire)
    }

    pub fn poison(&self) {
        self.poisoned.store(true, Ordering::Release);
    }

    /// Execute a single accelerator call inside the shared serialization boundary so health check,
    /// cancellation check, device invocation, finite-output verification, and failure poisoning
    /// cannot race across concurrent streams.
    pub fn execute_guarded<F>(
        &self,
        stage: &str,
        backend_name: &str,
        cancel: &CancelToken,
        run_and_validate: F,
    ) -> Result<(), TtsError>
    where
        F: FnOnce() -> Result<bool, String>,
    {
        let _guard = self.exec_lock.lock().unwrap_or_else(|e| e.into_inner());
        if self.is_poisoned() {
            return Err(TtsError::Internal(format!(
                "{stage} plugin `{backend_name}` disabled after prior backend failure"
            )));
        }
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        match run_and_validate() {
            Ok(true) => {
                if cancel.is_cancelled() {
                    return Err(TtsError::Cancelled);
                }
                Ok(())
            }
            Ok(false) => {
                self.poison();
                Err(TtsError::Internal(format!(
                    "{stage} plugin `{backend_name}` produced non-finite output"
                )))
            }
            Err(e) => {
                self.poison();
                Err(TtsError::Internal(format!(
                    "{stage} plugin `{backend_name}` error: {e}"
                )))
            }
        }
    }
}

/// Pure profile selection decision (HAL-authoritative; never upgrades or infers an arch from
/// packaged plugin libraries).
///
/// Returns `(ExecutionProfile, reason)` where `reason` is `"ok"` on HTP activation or a concise
/// diagnostic fallback reason when staying on `ExecutionProfile::CpuOnly`.
pub fn select_execution_profile(
    hal_npu: NpuCapability,
    plugin_probe: Result<u16, &str>,
    graph_open_ok: bool,
    backend_poisoned: bool,
) -> (ExecutionProfile, &'static str) {
    if backend_poisoned {
        return (ExecutionProfile::CpuOnly, "backend_poisoned");
    }
    let Some(hal_arch) = hal_npu.qualcomm_arch() else {
        return (ExecutionProfile::CpuOnly, "unknown_or_non_qualcomm_device");
    };
    if !hal_npu.fast_rpc_accessible {
        return (ExecutionProfile::CpuOnly, "fast_rpc_inaccessible");
    }
    let plugin_arch = match plugin_probe {
        Ok(a) if a > 0 => a,
        Ok(_) => return (ExecutionProfile::CpuOnly, "plugin_arch_unknown"),
        Err(_) => return (ExecutionProfile::CpuOnly, "plugin_probe_failed"),
    };
    if plugin_arch != hal_arch {
        return (ExecutionProfile::CpuOnly, "arch_conflict");
    }
    if !graph_open_ok {
        return (ExecutionProfile::CpuOnly, "graph_init_failed");
    }
    (
        ExecutionProfile::HybridHtpLocDiT {
            hexagon_arch: hal_arch,
        },
        "ok",
    )
}

/// Accelerator plugin-backed `PatchDiffusionSolver` (`voice_accel_v1` C-ABI).
pub struct PluginLocDiTSolver {
    handle: AccelSubgraphHandle,
    info: AccelInfo,
    model_fp: [u8; 16],
    supported_batches: Vec<usize>,
    health: Arc<AccelBackendHealth>,
}

impl PluginLocDiTSolver {
    pub fn new(handle: AccelSubgraphHandle, model_fp: [u8; 16]) -> Self {
        let max_b = (handle.info().max_batch as usize).max(1);
        Self::with_max_batch_and_health(handle, model_fp, max_b, Arc::new(AccelBackendHealth::new()))
    }

    pub fn with_max_batch(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
    ) -> Self {
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_batch,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch_and_health(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let info = handle.info().clone();
        let max_b = max_batch.max(1);
        let supported_batches = (1..=max_b).collect();
        Self {
            handle,
            info,
            model_fp,
            supported_batches,
            health,
        }
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }

    pub fn is_poisoned(&self) -> bool {
        self.health.is_poisoned()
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

        let name_mu = CStr::from_bytes_with_nul(b"mu\0").expect("static NUL");
        let name_cond = CStr::from_bytes_with_nul(b"prefix_cond\0").expect("static NUL");
        let name_noise = CStr::from_bytes_with_nul(b"init_noise\0").expect("static NUL");
        let name_out = CStr::from_bytes_with_nul(b"out_patch\0").expect("static NUL");

        let inputs = [
            TensorIn::new(name_mu, mu, 2, [b_u32, mu_dim_u32, 0, 0]),
            TensorIn::new(name_cond, input.prefix_cond, 3, [b_u32, p_u32, d_u32, 0]),
            TensorIn::new(name_noise, input.init_noise, 3, [b_u32, p_u32, d_u32, 0]),
        ];
        self.health
            .execute_guarded("LocDiT", &self.info.backend_name, cancel, || {
                {
                    let mut outputs = [TensorOut::new(
                        name_out,
                        out_patches,
                        3,
                        [b_u32, p_u32, d_u32, 0],
                    )];
                    self.handle
                        .run(&params, &inputs, &mut outputs)
                        .map_err(|e| e.to_string())?;
                }
                Ok(out_patches.iter().all(|v| v.is_finite()))
            })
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

    let Some(hal_arch) = profile.npu.qualcomm_arch() else {
        eprintln!(
            "[voice-hetero] HAL did not identify a supported Qualcomm Hexagon SoC; staying on CpuOnly"
        );
        return (ExecutionProfile::CpuOnly, None);
    };
    if !profile.npu.fast_rpc_accessible {
        eprintln!(
            "[voice-hetero] FastRPC is not accessible on this device; staying on CpuOnly"
        );
        return (ExecutionProfile::CpuOnly, None);
    }

    let lib = match AccelPluginLibrary::load_for_arch(dir, Some(hal_arch)) {
        Ok(lib) => Arc::new(lib),
        Err(err) => {
            eprintln!("[voice-hetero] plugin load failed ({err}); falling back to CpuOnly");
            return (ExecutionProfile::CpuOnly, None);
        }
    };

    let (ep, reason) = select_execution_profile(
        profile.npu,
        Ok(lib.info().hexagon_arch),
        true,
        false,
    );
    if !ep.offloads_loc_dit() {
        eprintln!("[voice-hetero] profile selection declined HTP ({reason}); staying on CpuOnly");
        return (ExecutionProfile::CpuOnly, None);
    }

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
    (ep, Some(solver))
}

/// Complete intent-level input for encoding `batch_size` acoustic patches `[B, P, D]`
/// into LM-space conditioning embeddings `[B, H_lm]` (`feat_encoder` + `enc_to_lm_proj`).
pub struct PatchEncodeInput<'a> {
    pub batch_size: usize,
    pub patch_size: usize,
    pub feat_dim: usize,
    /// Acoustic latent patches `[B, P, D]` in row-major `[b, p, d]` layout.
    pub patch_feat: &'a [f32],
    pub perf_hint: PerfHint,
}

/// Coarse-grained static patch encoder trait (`feat_encoder` + `enc_to_lm_proj`),
/// symmetric with `PatchDiffusionSolver`.
pub trait PatchEncoder: Send + Sync {
    fn backend_name(&self) -> &str;
    fn max_batch(&self) -> usize;
    fn encode_patches(
        &self,
        input: &PatchEncodeInput<'_>,
        out_lm_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;
}

/// Validate input/output lengths and cancellation, invoke `encoder.encode_patches`,
/// and reject any non-finite outputs.
pub fn encode_patches_checked(
    encoder: &dyn PatchEncoder,
    input: &PatchEncodeInput<'_>,
    out_lm_embed: &mut [f32],
    cancel: &CancelToken,
) -> Result<(), TtsError> {
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    validate_patch_encode_io(encoder.max_batch(), input, out_lm_embed)?;
    encoder.encode_patches(input, out_lm_embed, cancel)?;
    if cancel.is_cancelled() {
        return Err(TtsError::Cancelled);
    }
    if !out_lm_embed.iter().all(|v| v.is_finite()) {
        return Err(TtsError::Internal(format!(
            "LocEnc encoder `{}` produced non-finite output",
            encoder.backend_name()
        )));
    }
    Ok(())
}

fn validate_patch_encode_io(
    max_batch: usize,
    input: &PatchEncodeInput<'_>,
    out_lm_embed: &[f32],
) -> Result<usize, TtsError> {
    if input.batch_size == 0 || input.batch_size > max_batch {
        return Err(TtsError::InvalidArgument(format!(
            "unsupported LocEnc batch_size={} (max_batch={max_batch})",
            input.batch_size
        )));
    }
    if input.patch_size == 0 || input.feat_dim == 0 {
        return Err(TtsError::InvalidArgument(
            "LocEnc patch_size and feat_dim must be >= 1".into(),
        ));
    }
    let expected_in = input
        .batch_size
        .checked_mul(input.patch_size)
        .and_then(|v| v.checked_mul(input.feat_dim))
        .ok_or_else(|| TtsError::InvalidArgument("LocEnc input tensor size overflow".into()))?;
    if input.patch_feat.len() != expected_in {
        return Err(TtsError::InvalidArgument(format!(
            "LocEnc patch_feat len {} != expected {expected_in}",
            input.patch_feat.len()
        )));
    }
    if out_lm_embed.is_empty() || out_lm_embed.len() % input.batch_size != 0 {
        return Err(TtsError::InvalidArgument(format!(
            "LocEnc out_lm_embed len {} is not a positive multiple of batch_size {}",
            out_lm_embed.len(),
            input.batch_size
        )));
    }
    Ok(out_lm_embed.len() / input.batch_size)
}

/// Accelerator plugin-backed `PatchEncoder` (`voice_accel_v1` C-ABI).
///
/// Invokes subgraph `"patch_feat"` (`[B, P, D]`) -> `"lm_embed"` (`[B, H_lm]`).
pub struct PluginPatchEncoder {
    handle: AccelSubgraphHandle,
    info: AccelInfo,
    model_fp: [u8; 16],
    max_batch: usize,
    health: Arc<AccelBackendHealth>,
}

impl PluginPatchEncoder {
    pub fn new(handle: AccelSubgraphHandle, model_fp: [u8; 16]) -> Self {
        let max_b = (handle.info().max_batch as usize).max(1);
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_b,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
    ) -> Self {
        Self::with_max_batch_and_health(
            handle,
            model_fp,
            max_batch,
            Arc::new(AccelBackendHealth::new()),
        )
    }

    pub fn with_max_batch_and_health(
        handle: AccelSubgraphHandle,
        model_fp: [u8; 16],
        max_batch: usize,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let info = handle.info().clone();
        Self {
            handle,
            info,
            model_fp,
            max_batch: max_batch.max(1),
            health,
        }
    }

    pub fn info(&self) -> &AccelInfo {
        &self.info
    }

    pub fn model_fingerprint(&self) -> [u8; 16] {
        self.model_fp
    }
}

impl PatchEncoder for PluginPatchEncoder {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn max_batch(&self) -> usize {
        self.max_batch
    }

    fn encode_patches(
        &self,
        input: &PatchEncodeInput<'_>,
        out_lm_embed: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        let h_lm = validate_patch_encode_io(self.max_batch, input, out_lm_embed)?;

        let b_u32 = u32::try_from(input.batch_size)
            .map_err(|_| TtsError::InvalidArgument("batch_size exceeds u32".into()))?;
        let p_u32 = u32::try_from(input.patch_size)
            .map_err(|_| TtsError::InvalidArgument("patch_size exceeds u32".into()))?;
        let d_u32 = u32::try_from(input.feat_dim)
            .map_err(|_| TtsError::InvalidArgument("feat_dim exceeds u32".into()))?;
        let h_u32 = u32::try_from(h_lm)
            .map_err(|_| TtsError::InvalidArgument("h_lm exceeds u32".into()))?;

        let name_in = CStr::from_bytes_with_nul(b"patch_feat\0").expect("static NUL");
        let name_out = CStr::from_bytes_with_nul(b"lm_embed\0").expect("static NUL");

        let params = AccelRunParams::new(b_u32, 1, 1.0, false, input.perf_hint.to_abi());
        let inputs = [TensorIn::new(
            name_in,
            input.patch_feat,
            3,
            [b_u32, p_u32, d_u32, 0],
        )];
        self.health
            .execute_guarded("LocEnc", &self.info.backend_name, cancel, || {
                {
                    let mut outputs = [TensorOut::new(
                        name_out,
                        out_lm_embed,
                        2,
                        [b_u32, h_u32, 0, 0],
                    )];
                    self.handle
                        .run(&params, &inputs, &mut outputs)
                        .map_err(|e| e.to_string())?;
                }
                Ok(out_lm_embed.iter().all(|v| v.is_finite()))
            })
    }
}

/// Coarse-grained static-KV autoregressive LM accelerator (`base_lm` 28L + `residual_lm` 8L).
///
/// The accelerator owns persistent KV buffers internally (reset automatically at `pos == 0`),
/// keeping cross-FFI I/O to 8 KB hidden vectors per step.
pub trait LmBackboneAccel: Send + Sync {
    fn backend_name(&self) -> &str;
    fn max_seq(&self) -> usize;

    fn step_base(
        &self,
        x_in: &[f32],
        pos: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;

    fn step_res(
        &self,
        x_in: &[f32],
        pos: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;
}

/// Plugin-backed 3-shard W4A16 LM accelerator (`base_lm.p0` + `base_lm.p1` + `res_lm`).
pub struct PluginLmBackbone {
    base_p0: AccelSubgraphHandle,
    base_p1: AccelSubgraphHandle,
    res_lm: AccelSubgraphHandle,
    info: AccelInfo,
    max_seq: usize,
    health: Arc<AccelBackendHealth>,
}

impl PluginLmBackbone {
    pub const STATIC_MAX_SEQ: usize = 256;
    pub const HIDDEN_DIM: usize = 2048;
    pub const HEAD_DIM: usize = 128;

    pub fn new(
        base_p0: AccelSubgraphHandle,
        base_p1: AccelSubgraphHandle,
        res_lm: AccelSubgraphHandle,
        health: Arc<AccelBackendHealth>,
    ) -> Self {
        let info = base_p0.info().clone();
        Self {
            base_p0,
            base_p1,
            res_lm,
            info,
            max_seq: Self::STATIC_MAX_SEQ,
            health,
        }
    }
}

impl LmBackboneAccel for PluginLmBackbone {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn step_base(
        &self,
        x_in: &[f32],
        pos: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP base_lm pos={pos} exceeds static KV max_seq={}",
                self.max_seq
            )));
        }
        if x_in.len() != Self::HIDDEN_DIM
            || x_out.len() != Self::HIDDEN_DIM
            || cos_t.len() != Self::HEAD_DIM
            || sin_t.len() != Self::HEAD_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm input/output tensor length mismatch".into(),
            ));
        }

        let name_x_in = CStr::from_bytes_with_nul(b"x_in\0").expect("static NUL");
        let name_cos = CStr::from_bytes_with_nul(b"cos_t\0").expect("static NUL");
        let name_sin = CStr::from_bytes_with_nul(b"sin_t\0").expect("static NUL");
        let name_x_out = CStr::from_bytes_with_nul(b"x_out\0").expect("static NUL");

        let params = AccelRunParams::new(1, pos as u32, 1.0, false, perf_hint.to_abi());
        let h_dim = Self::HIDDEN_DIM as u32;
        let hd = Self::HEAD_DIM as u32;

        self.health
            .execute_guarded("BaseLM", &self.info.backend_name, cancel, || {
                let mut h_mid = [0.0f32; Self::HIDDEN_DIM];
                {
                    let in0 = [
                        TensorIn::new(name_x_in, x_in, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(name_cos, cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(name_sin, sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out0 = [TensorOut::new(name_x_out, &mut h_mid, 3, [1, 1, h_dim, 0])];
                    self.base_p0
                        .run(&params, &in0, &mut out0)
                        .map_err(|e| e.to_string())?;
                }
                {
                    let in1 = [
                        TensorIn::new(name_x_in, &h_mid, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(name_cos, cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(name_sin, sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out1 = [TensorOut::new(name_x_out, x_out, 3, [1, 1, h_dim, 0])];
                    self.base_p1
                        .run(&params, &in1, &mut out1)
                        .map_err(|e| e.to_string())?;
                }
                Ok(x_out.iter().all(|v| v.is_finite()))
            })
    }

    fn step_res(
        &self,
        x_in: &[f32],
        pos: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP res_lm pos={pos} exceeds static KV max_seq={}",
                self.max_seq
            )));
        }
        if x_in.len() != Self::HIDDEN_DIM || x_out.len() != Self::HIDDEN_DIM {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm input/output tensor length mismatch".into(),
            ));
        }

        let name_x_in = CStr::from_bytes_with_nul(b"x_in\0").expect("static NUL");
        let name_x_out = CStr::from_bytes_with_nul(b"x_out\0").expect("static NUL");

        let params = AccelRunParams::new(1, pos as u32, 1.0, false, perf_hint.to_abi());
        let h_dim = Self::HIDDEN_DIM as u32;

        self.health
            .execute_guarded("ResLM", &self.info.backend_name, cancel, || {
                {
                    let ins = [TensorIn::new(name_x_in, x_in, 3, [1, 1, h_dim, 0])];
                    let mut outs = [TensorOut::new(name_x_out, x_out, 3, [1, 1, h_dim, 0])];
                    self.res_lm
                        .run(&params, &ins, &mut outs)
                        .map_err(|e| e.to_string())?;
                }
                Ok(x_out.iter().all(|v| v.is_finite()))
            })
    }
}

/// Resolved bundle of optional HTP subgraph handles for VoxCPM (`LocDiT` + optional `LocEnc`,
/// `B=1` + optional `B=4`, plus optional Full-NPU `base_lm`/`res_lm` on native-W4A16 Hexagon),
/// governed by the strictly closed `ExecutionProfile`.
#[derive(Default)]
pub struct VoxCpmHtpBundle {
    pub profile: ExecutionProfile,
    pub loc_dit_b1: Option<Arc<dyn PatchDiffusionSolver>>,
    pub loc_dit_b4: Option<Arc<dyn PatchDiffusionSolver>>,
    pub loc_enc_b1: Option<Arc<dyn PatchEncoder>>,
    pub loc_enc_b4: Option<Arc<dyn PatchEncoder>>,
    pub lm_backbone: Option<Arc<dyn LmBackboneAccel>>,
    pub health: Arc<AccelBackendHealth>,
}

impl VoxCpmHtpBundle {
    pub fn cpu_only() -> Self {
        Self::default()
    }
}

/// Resolve optional HTP subgraph handles for VoxCPM (`locdit.b1`, plus optional `locdit.b4`,
/// `locenc.b1`, and `locenc.b4`), keeping `ExecutionProfile` strictly closed and HAL-authoritative.
pub fn resolve_voxcpm_htp_bundle(
    profile: &DeviceProfile,
    plugin_dir: Option<&Path>,
    cache_dir: &Path,
    model_fp: [u8; 16],
    is_v2: bool,
    enable_locenc: bool,
    enable_batch4: bool,
) -> VoxCpmHtpBundle {
    let Some(dir) = plugin_dir else {
        return VoxCpmHtpBundle::cpu_only();
    };

    let Some(hal_arch) = profile.npu.qualcomm_arch() else {
        eprintln!(
            "[voice-hetero] HAL did not identify a supported Qualcomm Hexagon SoC; staying on CpuOnly"
        );
        return VoxCpmHtpBundle::cpu_only();
    };
    if !profile.npu.fast_rpc_accessible {
        eprintln!("[voice-hetero] FastRPC is not accessible on this device; staying on CpuOnly");
        return VoxCpmHtpBundle::cpu_only();
    }

    let lib = match AccelPluginLibrary::load_for_arch(dir, Some(hal_arch)) {
        Ok(lib) => Arc::new(lib),
        Err(err) => {
            eprintln!("[voice-hetero] plugin load failed ({err}); falling back to CpuOnly");
            return VoxCpmHtpBundle::cpu_only();
        }
    };

    let (ep, reason) = select_execution_profile(
        profile.npu,
        Ok(lib.info().hexagon_arch),
        true,
        false,
    );
    if !ep.offloads_loc_dit() {
        eprintln!("[voice-hetero] profile selection declined HTP ({reason}); staying on CpuOnly");
        return VoxCpmHtpBundle::cpu_only();
    }

    let health = Arc::new(AccelBackendHealth::new());
    let prefix = if is_v2 { "voxcpm2" } else { "voxcpm15" };
    let locdit_b1_id = format!("{prefix}.locdit.b1");
    let loc_dit_b1_handle =
        match AccelSubgraphHandle::open(Arc::clone(&lib), dir, cache_dir, model_fp, &locdit_b1_id) {
            Ok(h) => h,
            Err(err) => {
                eprintln!(
                    "[voice-hetero] subgraph `{locdit_b1_id}` open failed ({err}); falling back to CpuOnly"
                );
                return VoxCpmHtpBundle::cpu_only();
            }
        };
    let loc_dit_b1: Arc<dyn PatchDiffusionSolver> = Arc::new(
        PluginLocDiTSolver::with_max_batch_and_health(
            loc_dit_b1_handle,
            model_fp,
            1,
            Arc::clone(&health),
        ),
    );

    let loc_dit_b4 = if enable_batch4 {
        let locdit_b4_id = format!("{prefix}.locdit.b4");
        match AccelSubgraphHandle::open(Arc::clone(&lib), dir, cache_dir, model_fp, &locdit_b4_id) {
            Ok(h) => {
                let solver: Arc<dyn PatchDiffusionSolver> = Arc::new(
                    PluginLocDiTSolver::with_max_batch_and_health(
                        h,
                        model_fp,
                        4,
                        Arc::clone(&health),
                    ),
                );
                Some(solver)
            }
            Err(err) => {
                eprintln!(
                    "[voice-hetero] optional subgraph `{locdit_b4_id}` unavailable ({err}); B=4 will loop B=1"
                );
                None
            }
        }
    } else {
        None
    };

    let loc_enc_b1 = if enable_locenc {
        let locenc_b1_id = format!("{prefix}.locenc.b1");
        match AccelSubgraphHandle::open(Arc::clone(&lib), dir, cache_dir, model_fp, &locenc_b1_id) {
            Ok(h) => {
                let enc: Arc<dyn PatchEncoder> = Arc::new(
                    PluginPatchEncoder::with_max_batch_and_health(
                        h,
                        model_fp,
                        1,
                        Arc::clone(&health),
                    ),
                );
                Some(enc)
            }
            Err(err) => {
                eprintln!(
                    "[voice-hetero] optional subgraph `{locenc_b1_id}` unavailable ({err}); LocEnc stays on CPU"
                );
                None
            }
        }
    } else {
        None
    };

    let loc_enc_b4 = if enable_locenc && enable_batch4 {
        let locenc_b4_id = format!("{prefix}.locenc.b4");
        match AccelSubgraphHandle::open(Arc::clone(&lib), dir, cache_dir, model_fp, &locenc_b4_id) {
            Ok(h) => {
                let enc: Arc<dyn PatchEncoder> = Arc::new(
                    PluginPatchEncoder::with_max_batch_and_health(
                        h,
                        model_fp,
                        4,
                        Arc::clone(&health),
                    ),
                );
                Some(enc)
            }
            Err(err) => {
                eprintln!(
                    "[voice-hetero] optional subgraph `{locenc_b4_id}` unavailable ({err}); B=4 LocEnc will fall back"
                );
                None
            }
        }
    } else {
        None
    };

    // Declarative Full-NPU LM offload: only on native-W4A16 Hexagon SoCs (v73/v75/v79/v81)
    // when pure B=1 LocDiT + LocEnc are active and all 3 LM shards open cleanly.
    let allow_htp_lm = std::env::var("VOICE_HTP_LM")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let native_w4a16 = profile
        .npu
        .hexagon_capabilities()
        .is_some_and(|c| c.native_w4a16);
    let (ep, lm_backbone) = if is_v2 && !enable_batch4 && loc_enc_b1.is_some() && native_w4a16 && allow_htp_lm {
        match (
            AccelSubgraphHandle::open(Arc::clone(&lib), dir, cache_dir, model_fp, "voxcpm2.base_lm.p0"),
            AccelSubgraphHandle::open(Arc::clone(&lib), dir, cache_dir, model_fp, "voxcpm2.base_lm.p1"),
            AccelSubgraphHandle::open(Arc::clone(&lib), dir, cache_dir, model_fp, "voxcpm2.res_lm"),
        ) {
            (Ok(p0), Ok(p1), Ok(res)) => {
                eprintln!(
                    "[voice-hetero] Full-NPU VoxCPM2 active on Hexagon v{hal_arch} (base_lm.p0 + base_lm.p1 + res_lm + locdit.b1 + locenc.b1)"
                );
                let lm: Arc<dyn LmBackboneAccel> =
                    Arc::new(PluginLmBackbone::new(p0, p1, res, Arc::clone(&health)));
                (
                    ExecutionProfile::FullHtpVox2 {
                        hexagon_arch: hal_arch,
                    },
                    Some(lm),
                )
            }
            (r0, r1, r2) => {
                let first_err = r0
                    .err()
                    .or_else(|| r1.err())
                    .or_else(|| r2.err())
                    .map(|e| e.to_string())
                    .unwrap_or_default();
                eprintln!(
                    "[voice-hetero] optional Full-NPU LM shards unavailable ({first_err}); staying on {ep}"
                );
                (ep, None)
            }
        }
    } else {
        (ep, None)
    };

    VoxCpmHtpBundle {
        profile: ep,
        loc_dit_b1: Some(loc_dit_b1),
        loc_dit_b4,
        loc_enc_b1,
        loc_enc_b4,
        lm_backbone,
        health,
    }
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
        assert!(!cpu.offloads_lm());
        assert_eq!(cpu.to_string(), "CpuOnly");

        let htp = ExecutionProfile::HybridHtpLocDiT { hexagon_arch: 69 };
        assert!(htp.offloads_loc_dit());
        assert!(!htp.offloads_lm());
        assert_eq!(htp.to_string(), "HybridHtpLocDiT(v69)");

        let full = ExecutionProfile::FullHtpVox2 { hexagon_arch: 79 };
        assert!(full.offloads_loc_dit());
        assert!(full.offloads_lm());
        assert_eq!(full.to_string(), "FullHtpVox2(v79)");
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

    struct MockPatchEncoder {
        emit_nan: bool,
        max_b: usize,
    }

    impl PatchEncoder for MockPatchEncoder {
        fn backend_name(&self) -> &str {
            "mock-htp-locenc"
        }

        fn max_batch(&self) -> usize {
            self.max_b
        }

        fn encode_patches(
            &self,
            input: &PatchEncodeInput<'_>,
            out_lm_embed: &mut [f32],
            cancel: &CancelToken,
        ) -> Result<(), TtsError> {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let h_lm = out_lm_embed.len() / input.batch_size;
            let pd = input.patch_size * input.feat_dim;
            for b in 0..input.batch_size {
                let sum: f32 = input.patch_feat[b * pd..(b + 1) * pd].iter().sum();
                for j in 0..h_lm {
                    out_lm_embed[b * h_lm + j] = if self.emit_nan {
                        f32::NAN
                    } else {
                        sum + j as f32
                    };
                }
            }
            Ok(())
        }
    }

    #[test]
    fn checked_patch_encoder_validates_shapes_batch_nan_and_cancellation() {
        let cancel = CancelToken::new();
        let good_enc = MockPatchEncoder {
            emit_nan: false,
            max_b: 4,
        };
        let feats = vec![1.0f32; 2 * 4 * 3]; // B=2, P=4, D=3 (sum per batch = 12.0)
        let mut out = vec![0.0f32; 2 * 8]; // B=2, H_lm=8
        let input = PatchEncodeInput {
            batch_size: 2,
            patch_size: 4,
            feat_dim: 3,
            patch_feat: &feats,
            perf_hint: PerfHint::Sustained,
        };
        encode_patches_checked(&good_enc, &input, &mut out, &cancel).unwrap();
        assert!((out[0] - 12.0).abs() < 1e-6);
        assert!((out[8 + 3] - 15.0).abs() < 1e-6);

        // Batch exceeding max_batch rejected
        let big_feats = vec![1.0f32; 5 * 4 * 3];
        let mut big_out = vec![0.0f32; 5 * 8];
        let bad_batch = PatchEncodeInput {
            batch_size: 5,
            patch_feat: &big_feats,
            ..input
        };
        assert!(matches!(
            encode_patches_checked(&good_enc, &bad_batch, &mut big_out, &cancel),
            Err(TtsError::InvalidArgument(_))
        ));

        // Input length mismatch rejected
        let bad_in = PatchEncodeInput {
            patch_feat: &feats[..10],
            ..input
        };
        assert!(matches!(
            encode_patches_checked(&good_enc, &bad_in, &mut out, &cancel),
            Err(TtsError::InvalidArgument(_))
        ));

        // Output length not multiple of batch_size rejected
        let mut bad_out = vec![0.0f32; 7];
        assert!(matches!(
            encode_patches_checked(&good_enc, &input, &mut bad_out, &cancel),
            Err(TtsError::InvalidArgument(_))
        ));

        // NaN rejected
        let nan_enc = MockPatchEncoder {
            emit_nan: true,
            max_b: 4,
        };
        assert!(matches!(
            encode_patches_checked(&nan_enc, &input, &mut out, &cancel),
            Err(TtsError::Internal(_))
        ));

        // Cancelled token rejected
        cancel.cancel();
        assert_eq!(
            encode_patches_checked(&good_enc, &input, &mut out, &cancel),
            Err(TtsError::Cancelled)
        );
    }

    #[test]
    fn resolve_htp_bundle_falls_back_gracefully_to_cpu_only() {
        let cache = Path::new("/tmp");
        let fp = [9u8; 16];
        let host_profile = DeviceProfile::from_classified("x86_64", IsaFeatures::default(), 4, vec![]);
        let b1 = resolve_voxcpm_htp_bundle(&host_profile, None, cache, fp, true, true, true);
        assert_eq!(b1.profile, ExecutionProfile::CpuOnly);
        assert!(b1.loc_dit_b1.is_none());
        assert!(b1.loc_dit_b4.is_none());
        assert!(b1.loc_enc_b1.is_none());
        assert!(b1.loc_enc_b4.is_none());

        let missing = Path::new("/tmp/voice-models-missing-plugin-9999");
        let qcom_profile = host_profile.with_npu(NpuCapability {
            vendor: NpuVendor::QualcommHexagon { arch: 69 },
            fast_rpc_accessible: true,
        });
        let b2 = resolve_voxcpm_htp_bundle(&qcom_profile, Some(missing), cache, fp, true, true, true);
        assert_eq!(b2.profile, ExecutionProfile::CpuOnly);
        assert!(b2.loc_dit_b1.is_none());
        assert!(b2.loc_enc_b1.is_none());
    }

    #[test]
    fn pr1_device_compatibility_and_poison_regression_matrix() {
        // Case 1: v69 device identified via Android SoC property (sysfs unreadable) + v69/v81 bundle -> selects v69, never v81.
        let hal_v69_arch = NpuCapability::resolve_qualcomm_arch(Some("SM8475"), None, None);
        assert_eq!(hal_v69_arch, Some(69));
        let hal_v69 = NpuCapability {
            vendor: NpuVendor::QualcommHexagon { arch: 69 },
            fast_rpc_accessible: true,
        };
        let (ep, reason) = select_execution_profile(hal_v69, Ok(69), true, false);
        assert_eq!(ep, ExecutionProfile::HybridHtpLocDiT { hexagon_arch: 69 });
        assert_eq!(reason, "ok");

        // Case 2: v69 device + v81-only bundle -> probe mismatch / conflict -> CpuOnly.
        let (ep, reason) = select_execution_profile(hal_v69, Err("missing v69 pair"), true, false);
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert_eq!(reason, "plugin_probe_failed");

        // Case 3: Conflicting probe results (HAL v69 vs plugin v81) -> CpuOnly (never trust newer bundled lib).
        let (ep, reason) = select_execution_profile(hal_v69, Ok(81), true, false);
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert_eq!(reason, "arch_conflict");

        // Case 4: Unknown / non-Qualcomm device (e.g. MediaTek / x86) -> CpuOnly.
        let unknown = NpuCapability {
            vendor: NpuVendor::None,
            fast_rpc_accessible: true,
        };
        let (ep, reason) = select_execution_profile(unknown, Ok(79), true, false);
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert_eq!(reason, "unknown_or_non_qualcomm_device");

        // Case 5: Failed graph initialization -> CpuOnly.
        let (ep, reason) = select_execution_profile(hal_v69, Ok(69), false, false);
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert_eq!(reason, "graph_init_failed");

        // Case 6: Poisoned backend after runtime error -> CpuOnly on subsequent request.
        let health = AccelBackendHealth::new();
        assert!(!health.is_poisoned());
        health.poison();
        assert!(health.is_poisoned());
        let (ep, reason) = select_execution_profile(hal_v69, Ok(69), true, health.is_poisoned());
        assert_eq!(ep, ExecutionProfile::CpuOnly);
        assert_eq!(reason, "backend_poisoned");
    }

    #[test]
    fn guarded_execution_serializes_poison_and_cancellation_for_queued_streams() {
        use std::sync::atomic::AtomicUsize;
        use std::sync::Barrier;

        let health = Arc::new(AccelBackendHealth::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let entered = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        let h1 = Arc::clone(&health);
        let c1 = Arc::clone(&calls);
        let e1 = Arc::clone(&entered);
        let r1 = Arc::clone(&release);
        let tok1 = CancelToken::new();
        let t1 = std::thread::spawn(move || {
            h1.execute_guarded("LocDiT", "mock-htp", &tok1, || {
                c1.fetch_add(1, Ordering::SeqCst);
                e1.wait();
                r1.wait();
                Err("simulated device fault".into())
            })
        });

        // Wait until stream A holds exec_lock inside the failing device call.
        entered.wait();

        // Stream B queues behind exec_lock while health still looks healthy, then must see
        // poisoned immediately upon acquiring exec_lock without invoking the failing backend.
        let h2 = Arc::clone(&health);
        let c2 = Arc::clone(&calls);
        let tok2 = CancelToken::new();
        let t2 = std::thread::spawn(move || {
            h2.execute_guarded("LocDiT", "mock-htp", &tok2, || {
                c2.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            })
        });

        // Give stream B a moment to block on exec_lock before releasing stream A.
        std::thread::sleep(std::time::Duration::from_millis(20));
        release.wait();

        let res1 = t1.join().unwrap();
        let res2 = t2.join().unwrap();
        assert!(matches!(res1, Err(TtsError::Internal(ref m)) if m.contains("simulated device fault")));
        assert!(matches!(res2, Err(TtsError::Internal(ref m)) if m.contains("disabled after prior backend failure")));
        assert!(health.is_poisoned());
        assert_eq!(calls.load(Ordering::SeqCst), 1, "queued stream B must never re-enter failing handle");

        // Also verify a cancelled caller waiting on a healthy backend does not invoke the device.
        let healthy = Arc::new(AccelBackendHealth::new());
        let calls2 = Arc::new(AtomicUsize::new(0));
        let entered2 = Arc::new(Barrier::new(2));
        let release2 = Arc::new(Barrier::new(2));
        let ha = Arc::clone(&healthy);
        let ca = Arc::clone(&calls2);
        let ea = Arc::clone(&entered2);
        let ra = Arc::clone(&release2);
        let toka = CancelToken::new();
        let ta = std::thread::spawn(move || {
            ha.execute_guarded("LocEnc", "mock-htp", &toka, || {
                ca.fetch_add(1, Ordering::SeqCst);
                ea.wait();
                ra.wait();
                Ok(true)
            })
        });
        entered2.wait();

        let hb = Arc::clone(&healthy);
        let cb = Arc::clone(&calls2);
        let tokb = CancelToken::new();
        let tokb_cancel = tokb.clone();
        let tb = std::thread::spawn(move || {
            hb.execute_guarded("LocEnc", "mock-htp", &tokb, || {
                cb.fetch_add(1, Ordering::SeqCst);
                Ok(true)
            })
        });
        std::thread::sleep(std::time::Duration::from_millis(20));
        tokb_cancel.cancel();
        release2.wait();

        assert!(ta.join().unwrap().is_ok());
        assert_eq!(tb.join().unwrap(), Err(TtsError::Cancelled));
        assert!(!healthy.is_poisoned());
        assert_eq!(calls2.load(Ordering::SeqCst), 1);
    }
}
