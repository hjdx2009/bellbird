//! Coarse-grained static diffusion subgraph abstraction (`PatchDiffusionSolver`) and
//! closed heterogeneous execution profiles (`ExecutionProfile`).
//!
//! Design principles (see `docs/HETEROGENEOUS_ARCHITECTURE.md`):
//! - Closed `ExecutionProfile` enum (`CpuOnly` | `HybridHtpLocDiT`) — no open Cartesian matrix.
//! - Intent-level whole-patch solver (`solve_patches`) supporting `batch >= 1` and deterministic
//!   host-generated `init_noise` for bit-exact CPU vs HTP SNR comparisons.
//! - Zero-overhead fallback to `CpuOnly` whenever NPU hardware, plugin `.so`, or cached context
//!   is unavailable.

use std::fmt;
use std::path::{Path, PathBuf};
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

/// Complete intent-level input for solving `batch_size` acoustic patches `[B, P, D]`.
pub struct PatchSolveInput<'a> {
    pub batch_size: usize,
    pub patch_size: usize,
    pub feat_dim: usize,
    /// Conditioning vector `[B, mu_dim]` (`mu_dim = dit_h` for VoxCPM 1.5, `2 * dit_h` for VoxCPM2).
    pub mu: &'a [f32],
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
    if input.mu.is_empty() || !input.mu.len().is_multiple_of(input.batch_size) {
        return Err(TtsError::InvalidArgument(format!(
            "LocDiT mu len {} is not a positive multiple of batch_size {}",
            input.mu.len(),
            input.batch_size
        )));
    }
    Ok(input.mu.len() / input.batch_size)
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

/// Accelerator plugin-backed `PatchDiffusionSolver` (`voice_accel_v2` C-ABI).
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

        let name_mu = c"mu";
        let name_cond = c"prefix_cond";
        let name_noise = c"init_noise";
        let name_out = c"out_patch";

        let inputs = [
            TensorIn::new(name_mu, input.mu, 2, [b_u32, mu_dim_u32, 0, 0]),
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
    if out_lm_embed.is_empty() || !out_lm_embed.len().is_multiple_of(input.batch_size) {
        return Err(TtsError::InvalidArgument(format!(
            "LocEnc out_lm_embed len {} is not a positive multiple of batch_size {}",
            out_lm_embed.len(),
            input.batch_size
        )));
    }
    Ok(out_lm_embed.len() / input.batch_size)
}

/// Accelerator plugin-backed `PatchEncoder` (`voice_accel_v2` C-ABI).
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

        let name_in = c"patch_feat";
        let name_out = c"lm_embed";

        let params = AccelRunParams::new(b_u32, 0, 1.0, false, input.perf_hint.to_abi());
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

/// Exclusive non-blocking utterance permit guarding stateful accelerator KV buffers.
///
/// Full-NPU LM handles own a single mutable KV buffer whose lifetime spans an entire utterance
/// (including caller-provided streaming callbacks). Failing fast on contention guarantees a slow
/// consumer or re-entrant callback can never deadlock another stream or corrupt KV state.
#[derive(Debug, Default)]
struct LmSessionGate {
    busy: AtomicBool,
}

struct LmSessionPermit<'a> {
    gate: &'a LmSessionGate,
}

impl Drop for LmSessionPermit<'_> {
    fn drop(&mut self) {
        self.gate.busy.store(false, Ordering::Release);
    }
}

impl LmSessionGate {
    fn try_acquire<'a>(
        &'a self,
        backend_name: &str,
        health: &AccelBackendHealth,
        cancel: &CancelToken,
    ) -> Result<LmSessionPermit<'a>, TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if health.is_poisoned() {
            return Err(TtsError::Internal(format!(
                "HTP LM ({backend_name}) disabled after prior backend failure"
            )));
        }
        if self
            .busy
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(TtsError::Internal(format!(
                "HTP LM ({backend_name}) busy with another active synthesis stream"
            )));
        }
        Ok(LmSessionPermit { gate: self })
    }
}

/// Exclusive per-utterance session over a stateful static-KV LM accelerator.
///
/// Holding `&mut dyn LmBackboneSession` statically guarantees no other stream can reset or
/// overwrite the accelerator's persistent KV cache until the utterance ends or cancels.
pub trait LmBackboneSession {
    fn max_seq(&self) -> usize;

    #[allow(clippy::too_many_arguments)]
    fn step_base(
        &mut self,
        x_in: &[f32],
        pos: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;

    fn step_res(
        &mut self,
        x_in: &[f32],
        pos: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError>;

    /// Chunked causal prefill for `base_lm` (`seq_len` tokens starting at `start_pos`).
    /// Default implementation loops `step_base`; HTP implementations submit 16-token chunks.
    #[allow(clippy::too_many_arguments)]
    fn prefill_base(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = PluginLmBackbone::HIDDEN_DIM;
        let hd = PluginLmBackbone::HEAD_DIM;
        for q in 0..seq_len {
            self.step_base(
                &x_in[q * h..(q + 1) * h],
                start_pos + q,
                &cos_t[q * hd..(q + 1) * hd],
                &sin_t[q * hd..(q + 1) * hd],
                perf_hint,
                &mut x_out[q * h..(q + 1) * h],
                cancel,
            )?;
        }
        Ok(())
    }

    /// Chunked causal prefill for `residual_lm` (`seq_len` tokens starting at `start_pos`).
    fn prefill_res(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        let h = PluginLmBackbone::HIDDEN_DIM;
        for q in 0..seq_len {
            self.step_res(
                &x_in[q * h..(q + 1) * h],
                start_pos + q,
                perf_hint,
                &mut x_out[q * h..(q + 1) * h],
                cancel,
            )?;
        }
        Ok(())
    }
}

/// Coarse-grained static-KV autoregressive LM accelerator (`base_lm` 28L + `residual_lm` 8L).
///
/// The accelerator owns persistent KV buffers internally (reset automatically at `pos == 0`),
/// keeping cross-FFI I/O to 8 KB hidden vectors per step. Callers must acquire an exclusive
/// utterance-scoped [`LmBackboneSession`] before invoking `step_base` / `step_res`.
pub trait LmBackboneAccel: Send + Sync {
    fn backend_name(&self) -> &str;
    fn max_seq(&self) -> usize;
    fn acquire_session<'a>(
        &'a self,
        cancel: &CancelToken,
    ) -> Result<Box<dyn LmBackboneSession + 'a>, TtsError>;
}

/// Plugin-backed 3-shard W4A16 LM accelerator (`base_lm.p0` + `base_lm.p1` + `res_lm`).
pub struct PluginLmBackbone {
    base_p0: AccelSubgraphHandle,
    base_p1: AccelSubgraphHandle,
    res_lm: AccelSubgraphHandle,
    info: AccelInfo,
    max_seq: usize,
    health: Arc<AccelBackendHealth>,
    session_gate: LmSessionGate,
}

impl PluginLmBackbone {
    pub const STATIC_MAX_SEQ: usize = 256;
    pub const PREFILL_CHUNK: usize = 16;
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
            session_gate: LmSessionGate::default(),
        }
    }
}

struct PluginLmSession<'a> {
    parent: &'a PluginLmBackbone,
    _permit: LmSessionPermit<'a>,
}

impl LmBackboneAccel for PluginLmBackbone {
    fn backend_name(&self) -> &str {
        &self.info.backend_name
    }

    fn max_seq(&self) -> usize {
        self.max_seq
    }

    fn acquire_session<'a>(
        &'a self,
        cancel: &CancelToken,
    ) -> Result<Box<dyn LmBackboneSession + 'a>, TtsError> {
        let permit = self
            .session_gate
            .try_acquire(&self.info.backend_name, &self.health, cancel)?;
        Ok(Box::new(PluginLmSession {
            parent: self,
            _permit: permit,
        }))
    }
}

impl LmBackboneSession for PluginLmSession<'_> {
    fn max_seq(&self) -> usize {
        self.parent.max_seq
    }

    fn step_base(
        &mut self,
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
        if pos >= self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP base_lm pos={pos} exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        if x_in.len() != PluginLmBackbone::HIDDEN_DIM
            || x_out.len() != PluginLmBackbone::HIDDEN_DIM
            || cos_t.len() != PluginLmBackbone::HEAD_DIM
            || sin_t.len() != PluginLmBackbone::HEAD_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm input/output tensor length mismatch".into(),
            ));
        }

        let params = AccelRunParams::for_lm_step(pos as u32, perf_hint.to_abi());
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let hd = PluginLmBackbone::HEAD_DIM as u32;

        self.parent
            .health
            .execute_guarded("BaseLM", &self.parent.info.backend_name, cancel, || {
                let mut h_mid = [0.0f32; PluginLmBackbone::HIDDEN_DIM];
                {
                    let in0 = [
                        TensorIn::new(c"x_in", x_in, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(c"cos_t", cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(c"sin_t", sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out0 = [TensorOut::new(c"x_out", &mut h_mid, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .base_p0
                        .run(&params, &in0, &mut out0)
                        .map_err(|e| e.to_string())?;
                }
                {
                    let in1 = [
                        TensorIn::new(c"x_in", &h_mid, 3, [1, 1, h_dim, 0]),
                        TensorIn::new(c"cos_t", cos_t, 4, [1, 1, 1, hd]),
                        TensorIn::new(c"sin_t", sin_t, 4, [1, 1, 1, hd]),
                    ];
                    let mut out1 = [TensorOut::new(c"x_out", x_out, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .base_p1
                        .run(&params, &in1, &mut out1)
                        .map_err(|e| e.to_string())?;
                }
                Ok(x_out.iter().all(|v| v.is_finite()))
            })
    }

    fn step_res(
        &mut self,
        x_in: &[f32],
        pos: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if pos >= self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP res_lm pos={pos} exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        if x_in.len() != PluginLmBackbone::HIDDEN_DIM
            || x_out.len() != PluginLmBackbone::HIDDEN_DIM
        {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm input/output tensor length mismatch".into(),
            ));
        }

        let params = AccelRunParams::for_lm_step(pos as u32, perf_hint.to_abi());
        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;

        self.parent
            .health
            .execute_guarded("ResLM", &self.parent.info.backend_name, cancel, || {
                {
                    let ins = [TensorIn::new(c"x_in", x_in, 3, [1, 1, h_dim, 0])];
                    let mut outs = [TensorOut::new(c"x_out", x_out, 3, [1, 1, h_dim, 0])];
                    self.parent
                        .res_lm
                        .run(&params, &ins, &mut outs)
                        .map_err(|e| e.to_string())?;
                }
                Ok(x_out.iter().all(|v| v.is_finite()))
            })
    }

    fn prefill_base(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        cos_t: &[f32],
        sin_t: &[f32],
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if seq_len == 0 {
            return Ok(());
        }
        if start_pos.saturating_add(seq_len) > self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP base_lm prefill [{start_pos}..+{seq_len}) exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        let expected_h = seq_len.saturating_mul(PluginLmBackbone::HIDDEN_DIM);
        let expected_hd = seq_len.saturating_mul(PluginLmBackbone::HEAD_DIM);
        if x_in.len() != expected_h
            || x_out.len() != expected_h
            || cos_t.len() != expected_hd
            || sin_t.len() != expected_hd
        {
            return Err(TtsError::InvalidArgument(
                "HTP base_lm prefill tensor length mismatch".into(),
            ));
        }

        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let hd = PluginLmBackbone::HEAD_DIM as u32;
        let mut h_mid = vec![0.0f32; PluginLmBackbone::PREFILL_CHUNK * PluginLmBackbone::HIDDEN_DIM];
        let mut offset = 0usize;
        while offset < seq_len {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let chunk = (seq_len - offset).min(PluginLmBackbone::PREFILL_CHUNK);
            let cur_pos = start_pos + offset;
            let params = AccelRunParams::for_lm_step(cur_pos as u32, perf_hint.to_abi());
            let x_slice = &x_in[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let out_slice = &mut x_out[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let cos_slice = &cos_t[offset * PluginLmBackbone::HEAD_DIM
                ..(offset + chunk) * PluginLmBackbone::HEAD_DIM];
            let sin_slice = &sin_t[offset * PluginLmBackbone::HEAD_DIM
                ..(offset + chunk) * PluginLmBackbone::HEAD_DIM];
            let mid_slice = &mut h_mid[..chunk * PluginLmBackbone::HIDDEN_DIM];
            let c_u32 = chunk as u32;

            self.parent.health.execute_guarded(
                "BaseLM",
                &self.parent.info.backend_name,
                cancel,
                || {
                    {
                        let in0 = [
                            TensorIn::new(c"x_in", x_slice, 3, [1, c_u32, h_dim, 0]),
                            TensorIn::new(c"cos_t", cos_slice, 4, [1, 1, c_u32, hd]),
                            TensorIn::new(c"sin_t", sin_slice, 4, [1, 1, c_u32, hd]),
                        ];
                        let mut out0 =
                            [TensorOut::new(c"x_out", mid_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .base_p0
                            .run(&params, &in0, &mut out0)
                            .map_err(|e| e.to_string())?;
                    }
                    {
                        let in1 = [
                            TensorIn::new(c"x_in", mid_slice, 3, [1, c_u32, h_dim, 0]),
                            TensorIn::new(c"cos_t", cos_slice, 4, [1, 1, c_u32, hd]),
                            TensorIn::new(c"sin_t", sin_slice, 4, [1, 1, c_u32, hd]),
                        ];
                        let mut out1 =
                            [TensorOut::new(c"x_out", out_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .base_p1
                            .run(&params, &in1, &mut out1)
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(out_slice.iter().all(|v| v.is_finite()))
                },
            )?;
            offset += chunk;
        }
        Ok(())
    }

    fn prefill_res(
        &mut self,
        x_in: &[f32],
        start_pos: usize,
        seq_len: usize,
        perf_hint: PerfHint,
        x_out: &mut [f32],
        cancel: &CancelToken,
    ) -> Result<(), TtsError> {
        if seq_len == 0 {
            return Ok(());
        }
        if start_pos.saturating_add(seq_len) > self.parent.max_seq {
            return Err(TtsError::InvalidArgument(format!(
                "HTP res_lm prefill [{start_pos}..+{seq_len}) exceeds static KV max_seq={}",
                self.parent.max_seq
            )));
        }
        let expected_h = seq_len.saturating_mul(PluginLmBackbone::HIDDEN_DIM);
        if x_in.len() != expected_h || x_out.len() != expected_h {
            return Err(TtsError::InvalidArgument(
                "HTP res_lm prefill tensor length mismatch".into(),
            ));
        }

        let h_dim = PluginLmBackbone::HIDDEN_DIM as u32;
        let mut offset = 0usize;
        while offset < seq_len {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
            let chunk = (seq_len - offset).min(PluginLmBackbone::PREFILL_CHUNK);
            let cur_pos = start_pos + offset;
            let params = AccelRunParams::for_lm_step(cur_pos as u32, perf_hint.to_abi());
            let x_slice = &x_in[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let out_slice = &mut x_out[offset * PluginLmBackbone::HIDDEN_DIM
                ..(offset + chunk) * PluginLmBackbone::HIDDEN_DIM];
            let c_u32 = chunk as u32;

            self.parent.health.execute_guarded(
                "ResLM",
                &self.parent.info.backend_name,
                cancel,
                || {
                    {
                        let ins = [TensorIn::new(c"x_in", x_slice, 3, [1, c_u32, h_dim, 0])];
                        let mut outs =
                            [TensorOut::new(c"x_out", out_slice, 3, [1, c_u32, h_dim, 0])];
                        self.parent
                            .res_lm
                            .run(&params, &ins, &mut outs)
                            .map_err(|e| e.to_string())?;
                    }
                    Ok(out_slice.iter().all(|v| v.is_finite()))
                },
            )?;
            offset += chunk;
        }
        Ok(())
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

/// Explicit configuration for resolving optional Qualcomm Hexagon HTP subgraphs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HtpOffloadConfig {
    /// Directory containing `libvoice_plugin_qnn.so` (`None` uses Android sibling auto-discovery
    /// in pipelines, or stays `CpuOnly` in standalone resolution).
    pub plugin_dir: Option<PathBuf>,
    /// Offload 12-layer `LocEnc` (`feat_encoder` + `enc_to_lm_proj`) when available.
    pub enable_locenc: bool,
    /// Also open `B=4` batched HTP subgraphs (used by batched CLI benchmarks).
    pub enable_batch4: bool,
    /// Offload Full-NPU `base_lm` + `res_lm` shards on native-W4A16 Hexagon SoCs (v73+).
    pub enable_lm: bool,
    /// Initial HTP performance hint used when opening QNN sessions.
    pub initial_perf_hint: PerfHint,
}

impl Default for HtpOffloadConfig {
    fn default() -> Self {
        Self {
            plugin_dir: None,
            enable_locenc: true,
            enable_batch4: false,
            enable_lm: true,
            initial_perf_hint: PerfHint::Balanced,
        }
    }
}

/// Resolve optional HTP subgraph handles for VoxCPM (`locdit.b1`, plus optional `locdit.b4`,
/// `locenc.b1`, `locenc.b4`, and Full-NPU `base_lm`/`res_lm`), keeping `ExecutionProfile`
/// strictly closed and HAL-authoritative.
pub fn resolve_voxcpm_htp_bundle(
    profile: &DeviceProfile,
    cache_dir: &Path,
    model_fp: [u8; 16],
    is_v2: bool,
    config: &HtpOffloadConfig,
) -> VoxCpmHtpBundle {
    let Some(dir) = config.plugin_dir.as_deref() else {
        return VoxCpmHtpBundle::cpu_only();
    };

    let Some(hal_arch) = profile.npu.qualcomm_arch() else {
        crate::diagnostics::log(|| {
            "[voice-hetero] HAL did not identify a supported Qualcomm Hexagon SoC; staying on CpuOnly"
                .into()
        });
        return VoxCpmHtpBundle::cpu_only();
    };
    if !profile.npu.fast_rpc_accessible {
        crate::diagnostics::log(|| {
            "[voice-hetero] FastRPC is not accessible on this device; staying on CpuOnly".into()
        });
        return VoxCpmHtpBundle::cpu_only();
    }

    let lib = match AccelPluginLibrary::load_for_arch(dir, Some(hal_arch)) {
        Ok(lib) => Arc::new(lib),
        Err(err) => {
            crate::diagnostics::log(|| {
                format!("[voice-hetero] plugin load failed ({err}); falling back to CpuOnly")
            });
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
        crate::diagnostics::log(|| {
            format!("[voice-hetero] profile selection declined HTP ({reason}); staying on CpuOnly")
        });
        return VoxCpmHtpBundle::cpu_only();
    }

    let init_perf = config.initial_perf_hint.to_abi();
    let health = Arc::new(AccelBackendHealth::new());
    let prefix = if is_v2 { "voxcpm2" } else { "voxcpm15" };
    let open = |subgraph_id: &str| {
        AccelSubgraphHandle::open_with_perf(
            Arc::clone(&lib),
            dir,
            cache_dir,
            model_fp,
            subgraph_id,
            init_perf,
        )
    };
    let open_optional = |enabled: bool, subgraph_id: &str, fallback_note: &str| {
        if !enabled {
            return None;
        }
        match open(subgraph_id) {
            Ok(handle) => Some(handle),
            Err(err) => {
                crate::diagnostics::log(|| {
                    format!(
                        "[voice-hetero] optional subgraph `{subgraph_id}` unavailable ({err}); {fallback_note}"
                    )
                });
                None
            }
        }
    };

    let locdit_b1_id = format!("{prefix}.locdit.b1");
    let loc_dit_b1_handle = match open(&locdit_b1_id) {
        Ok(h) => h,
        Err(err) => {
            crate::diagnostics::log(|| {
                format!(
                    "[voice-hetero] subgraph `{locdit_b1_id}` open failed ({err}); falling back to CpuOnly"
                )
            });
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

    let loc_dit_b4: Option<Arc<dyn PatchDiffusionSolver>> = open_optional(
        config.enable_batch4,
        &format!("{prefix}.locdit.b4"),
        "B=4 will loop B=1",
    )
    .map(|h| {
        Arc::new(PluginLocDiTSolver::with_max_batch_and_health(
            h,
            model_fp,
            4,
            Arc::clone(&health),
        )) as Arc<dyn PatchDiffusionSolver>
    });

    let loc_enc_b1: Option<Arc<dyn PatchEncoder>> = open_optional(
        config.enable_locenc,
        &format!("{prefix}.locenc.b1"),
        "LocEnc stays on CPU",
    )
    .map(|h| {
        Arc::new(PluginPatchEncoder::with_max_batch_and_health(
            h,
            model_fp,
            1,
            Arc::clone(&health),
        )) as Arc<dyn PatchEncoder>
    });

    let loc_enc_b4: Option<Arc<dyn PatchEncoder>> = open_optional(
        config.enable_locenc && config.enable_batch4,
        &format!("{prefix}.locenc.b4"),
        "B=4 LocEnc will fall back",
    )
    .map(|h| {
        Arc::new(PluginPatchEncoder::with_max_batch_and_health(
            h,
            model_fp,
            4,
            Arc::clone(&health),
        )) as Arc<dyn PatchEncoder>
    });

    // Declarative Full-NPU LM offload: only on native-W4A16 Hexagon SoCs (v73/v75/v79/v81)
    // when pure B=1 LocDiT + LocEnc are active and all 3 LM shards open cleanly (short-circuiting
    // on the first failure so unused shards are never loaded).
    let native_w4a16 = profile
        .npu
        .hexagon_capabilities()
        .is_some_and(|c| c.native_w4a16);
    let (ep, lm_backbone) = if is_v2
        && !config.enable_batch4
        && loc_enc_b1.is_some()
        && native_w4a16
        && config.enable_lm
    {
        let shards = open("voxcpm2.base_lm.p0").and_then(|p0| {
            open("voxcpm2.base_lm.p1")
                .and_then(|p1| open("voxcpm2.res_lm").map(|res| (p0, p1, res)))
        });
        match shards {
            Ok((p0, p1, res)) => {
                crate::diagnostics::log(|| format!(
                    "[voice-hetero] Full-NPU VoxCPM2 active on Hexagon v{hal_arch} (base_lm.p0 + base_lm.p1 + res_lm + locdit.b1 + locenc.b1)"
                ));
                let lm: Arc<dyn LmBackboneAccel> =
                    Arc::new(PluginLmBackbone::new(p0, p1, res, Arc::clone(&health)));
                (
                    ExecutionProfile::FullHtpVox2 {
                        hexagon_arch: hal_arch,
                    },
                    Some(lm),
                )
            }
            Err(first_err) => {
                crate::diagnostics::log(|| format!(
                    "[voice-hetero] optional Full-NPU LM shards unavailable ({first_err}); staying on {ep}"
                ));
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
            mu: &mu,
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

        // 1. plugin_dir = None -> silent CpuOnly
        let b1 = resolve_voxcpm_htp_bundle(
            &host_profile,
            cache,
            fp,
            true,
            &HtpOffloadConfig {
                plugin_dir: None,
                enable_locenc: true,
                enable_batch4: true,
                ..HtpOffloadConfig::default()
            },
        );
        assert_eq!(b1.profile, ExecutionProfile::CpuOnly);
        assert!(b1.loc_dit_b1.is_none());
        assert!(b1.loc_dit_b4.is_none());
        assert!(b1.loc_enc_b1.is_none());
        assert!(b1.loc_enc_b4.is_none());

        // 2. plugin_dir = Some(missing) on non-NPU host -> CpuOnly
        let missing = PathBuf::from("/tmp/voice-models-missing-plugin-9999");
        let b2 = resolve_voxcpm_htp_bundle(
            &host_profile,
            cache,
            fp,
            true,
            &HtpOffloadConfig {
                plugin_dir: Some(missing.clone()),
                enable_locenc: false,
                enable_batch4: false,
                ..HtpOffloadConfig::default()
            },
        );
        assert_eq!(b2.profile, ExecutionProfile::CpuOnly);
        assert!(b2.loc_dit_b1.is_none());

        // 3. plugin_dir = Some(missing) on simulated Qualcomm NPU -> exercises dlopen path & falls back
        let qcom_profile = host_profile.with_npu(NpuCapability {
            vendor: NpuVendor::QualcommHexagon { arch: 69 },
            fast_rpc_accessible: true,
        });
        let b3 = resolve_voxcpm_htp_bundle(
            &qcom_profile,
            cache,
            fp,
            true,
            &HtpOffloadConfig {
                plugin_dir: Some(missing),
                enable_locenc: true,
                enable_batch4: true,
                ..HtpOffloadConfig::default()
            },
        );
        assert_eq!(b3.profile, ExecutionProfile::CpuOnly);
        assert!(b3.loc_dit_b1.is_none());
        assert!(b3.loc_enc_b1.is_none());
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

    #[test]
    fn lm_session_gate_rejects_contending_stream_and_recovers_after_drop() {
        use std::sync::Barrier;

        struct MockStatefulLm {
            gate: LmSessionGate,
            health: Arc<AccelBackendHealth>,
            trace: Arc<std::sync::Mutex<Vec<(char, usize)>>>,
        }

        struct MockStatefulSession<'a> {
            _permit: LmSessionPermit<'a>,
            trace: Arc<std::sync::Mutex<Vec<(char, usize)>>>,
            tag: char,
        }

        impl LmBackboneSession for MockStatefulSession<'_> {
            fn max_seq(&self) -> usize {
                16
            }

            fn step_base(
                &mut self,
                _x_in: &[f32],
                pos: usize,
                _cos_t: &[f32],
                _sin_t: &[f32],
                _perf_hint: PerfHint,
                x_out: &mut [f32],
                _cancel: &CancelToken,
            ) -> Result<(), TtsError> {
                self.trace.lock().unwrap().push((self.tag, pos));
                x_out.fill(pos as f32);
                Ok(())
            }

            fn step_res(
                &mut self,
                _x_in: &[f32],
                pos: usize,
                _perf_hint: PerfHint,
                x_out: &mut [f32],
                _cancel: &CancelToken,
            ) -> Result<(), TtsError> {
                x_out.fill(pos as f32);
                Ok(())
            }
        }

        let lm = Arc::new(MockStatefulLm {
            gate: LmSessionGate::default(),
            health: Arc::new(AccelBackendHealth::new()),
            trace: Arc::new(std::sync::Mutex::new(Vec::new())),
        });
        let acquired = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));

        // Stream A holds the stateful LM session while blocked in a slow downstream callback.
        let lm_a = Arc::clone(&lm);
        let acq_a = Arc::clone(&acquired);
        let rel_a = Arc::clone(&release);
        let tok_a = CancelToken::new();
        let t_a = std::thread::spawn(move || -> Result<(), TtsError> {
            let permit = lm_a.gate.try_acquire("mock-htp", &lm_a.health, &tok_a)?;
            let mut sess = MockStatefulSession {
                _permit: permit,
                trace: Arc::clone(&lm_a.trace),
                tag: 'A',
            };
            let mut out = [0.0f32; 4];
            sess.step_base(&[0.0; 4], 0, &[0.0; 2], &[0.0; 2], PerfHint::Balanced, &mut out, &tok_a)?;
            acq_a.wait();
            // Simulate slow consumer backpressure; re-entrant attempt from same thread also fails fast.
            assert!(matches!(
                lm_a.gate.try_acquire("mock-htp", &lm_a.health, &tok_a),
                Err(TtsError::Internal(ref m)) if m.contains("busy")
            ));
            rel_a.wait();
            sess.step_base(&[0.0; 4], 1, &[0.0; 2], &[0.0; 2], PerfHint::Balanced, &mut out, &tok_a)?;
            sess.step_res(&[0.0; 4], 1, PerfHint::Balanced, &mut out, &tok_a)?;
            Ok(())
        });

        // Wait deterministically until Stream A owns the lease (zero timing assumptions).
        acquired.wait();

        // Stream B requests synthesis while A is stalled -> immediate bounded busy rejection.
        let tok_b = CancelToken::new();
        assert!(matches!(
            lm.gate.try_acquire("mock-htp", &lm.health, &tok_b),
            Err(TtsError::Internal(ref m)) if m.contains("busy")
        ));

        // Pre-cancelled caller reports Cancelled rather than busy.
        let tok_c = CancelToken::new();
        tok_c.cancel();
        assert_eq!(
            lm.gate.try_acquire("mock-htp", &lm.health, &tok_c).err(),
            Some(TtsError::Cancelled)
        );

        // Release Stream A -> permit drops cleanly and subsequent Stream D acquires and runs.
        release.wait();
        t_a.join().unwrap().unwrap();

        let tok_d = CancelToken::new();
        {
            let permit = lm.gate.try_acquire("mock-htp", &lm.health, &tok_d).unwrap();
            let mut sess = MockStatefulSession {
                _permit: permit,
                trace: Arc::clone(&lm.trace),
                tag: 'D',
            };
            let mut out = [0.0f32; 4];
            sess.step_base(&[0.0; 4], 0, &[0.0; 2], &[0.0; 2], PerfHint::Balanced, &mut out, &tok_d)
                .unwrap();
        }

        assert_eq!(
            *lm.trace.lock().unwrap(),
            vec![('A', 0), ('A', 1), ('D', 0)],
            "stateful LM utterances must never interleave KV writes"
        );

        // Poisoned health must reject subsequent acquisition immediately.
        lm.health.poison();
        let tok_e = CancelToken::new();
        assert!(matches!(
            lm.gate.try_acquire("mock-htp", &lm.health, &tok_e),
            Err(TtsError::Internal(ref m)) if m.contains("disabled after prior backend failure")
        ));
    }
}
