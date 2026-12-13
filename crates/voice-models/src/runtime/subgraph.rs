//! Coarse-grained static diffusion/encoder/LM subgraph abstractions and closed heterogeneous
//! execution profiles (`ExecutionProfile`).
//!
//! Design principles (see `docs/HETEROGENEOUS_ARCHITECTURE.md`):
//! - Closed `ExecutionProfile` enum (`CpuOnly` | `HybridHtpLocDiT`) — no open Cartesian matrix.
//! - Intent-level whole-patch solver (`solve_patches`) supporting `batch >= 1` and deterministic
//!   host-generated `init_noise` for bit-exact CPU vs HTP SNR comparisons.
//! - Zero-overhead fallback to `CpuOnly` whenever NPU hardware, plugin `.so`, or cached context
//!   is unavailable.

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use voice_contract::{CancelToken, ThermalLevel, TtsError};
use voice_hal::plugin_abi::AccelPerfHint;
use voice_hal::{ClusterThreadPool, NpuCapability};

mod plugin;
#[cfg(test)]
mod tests;

pub use plugin::{
    resolve_voxcpm_htp_bundle, PluginLmBackbone, PluginLocDiTSolver, PluginPatchEncoder,
};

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

/// Exclusive per-utterance session over a stateful static-KV LM accelerator.
///
/// Holding `&mut dyn LmBackboneSession` statically guarantees no other stream can reset or
/// overwrite the accelerator's persistent KV cache until the utterance ends or cancels.
pub trait LmBackboneSession {
    fn max_seq(&self) -> usize;

    /// Returns true if the accelerator's persistent KV buffer already holds the verified
    /// prefix `(prefix_hash, prefix_len)` at positions `0..prefix_len`.
    fn has_cached_prefix(&self, _prefix_hash: u64, _prefix_len: usize) -> bool {
        false
    }

    /// Record that positions `0..prefix_len` of the persistent KV buffer now hold the
    /// verified prefix `prefix_hash` for both `base_lm` and `res_lm`.
    fn mark_prefix_cached(&mut self, _prefix_hash: u64, _prefix_len: usize) {}

    /// Invalidate any recorded persistent KV prefix snapshot.
    fn clear_cached_prefix(&mut self) {}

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
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if seq_len == 0 {
            return Ok(());
        }
        match start_pos.checked_add(seq_len) {
            Some(end) if end <= self.max_seq() => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "prefill_base range [{start_pos}..+{seq_len}) exceeds max_seq={}",
                    self.max_seq()
                )));
            }
        }
        if x_in.is_empty() || !x_in.len().is_multiple_of(seq_len) || x_out.len() != x_in.len() {
            return Err(TtsError::InvalidArgument(format!(
                "prefill_base slice length mismatch: seq_len={seq_len}, x_in={}, x_out={}",
                x_in.len(),
                x_out.len()
            )));
        }
        if cos_t.is_empty() || !cos_t.len().is_multiple_of(seq_len) || sin_t.len() != cos_t.len() {
            return Err(TtsError::InvalidArgument(format!(
                "prefill_base RoPE slice mismatch: seq_len={seq_len}, cos={}, sin={}",
                cos_t.len(),
                sin_t.len()
            )));
        }
        let h = x_in.len() / seq_len;
        let hd = cos_t.len() / seq_len;
        for q in 0..seq_len {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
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
        if cancel.is_cancelled() {
            return Err(TtsError::Cancelled);
        }
        if seq_len == 0 {
            return Ok(());
        }
        match start_pos.checked_add(seq_len) {
            Some(end) if end <= self.max_seq() => {}
            _ => {
                return Err(TtsError::InvalidArgument(format!(
                    "prefill_res range [{start_pos}..+{seq_len}) exceeds max_seq={}",
                    self.max_seq()
                )));
            }
        }
        if x_in.is_empty() || !x_in.len().is_multiple_of(seq_len) || x_out.len() != x_in.len() {
            return Err(TtsError::InvalidArgument(format!(
                "prefill_res slice length mismatch: seq_len={seq_len}, x_in={}, x_out={}",
                x_in.len(),
                x_out.len()
            )));
        }
        let h = x_in.len() / seq_len;
        for q in 0..seq_len {
            if cancel.is_cancelled() {
                return Err(TtsError::Cancelled);
            }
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

